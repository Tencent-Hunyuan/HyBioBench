"""Lossless packing of anonymous PDB coordinate columns, including text exceptions.

Integer units are exactly the existing PDB's 0.001 Angstrom precision. Original
non-coordinate bytes and noncanonical coordinate fields are preserved. Agents
receive the fully restored PDBs, never these packed records.
"""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

MAGIC = b'COFOLD-PDB-8\n'
POSITIVES = np.array([f'{i:4d}'.encode() for i in range(10000)], dtype='S4')
NEGATIVES = np.array([('  -0' if i == 0 else f'{-i:4d}').encode() for i in range(1000)], dtype='S4')
FRACTIONS = np.array([f'{i:03d}'.encode() for i in range(1000)], dtype='S3')
EXCEPTION = np.dtype([('index', '<u4'), ('text', 'S8')])


def fields(integers):
    integers = np.asarray(integers).reshape(-1)
    absolute = np.abs(integers.astype(np.int64))
    whole = absolute // 1000
    negative = integers < 0
    if np.any(whole[negative] >= len(NEGATIVES)) or np.any(whole[~negative] >= len(POSITIVES)):
        raise ValueError('coordinate exceeds the original fixed PDB field width')
    prefix = POSITIVES[whole].copy()
    prefix[negative] = NEGATIVES[whole[negative]]
    result = np.empty((len(integers), 8), dtype='S1')
    result[:, :4] = prefix.view('S1').reshape(-1, 4)
    result[:, 4] = b'.'
    result[:, 5:] = FRACTIONS[absolute % 1000].view('S1').reshape(-1, 3)
    return result.view('S8').reshape(-1)


def coordinate_blocks(raw):
    for chunk in raw.split(b'TER\n'):
        if chunk.startswith(b'ATOM  '):
            if len(chunk) % 79:
                raise ValueError('unexpected anonymous ATOM record length')
            block = np.frombuffer(chunk, dtype='S1').reshape(-1, 79)
            if np.any(block[:, 78] != b'\n'):
                raise ValueError('unexpected ATOM newline')
            yield block


def encode(raw):
    blocks = list(coordinate_blocks(raw))
    if not blocks:
        raise ValueError('PDB contains no atom records')
    original = np.concatenate([b[:, 30:54].copy().view('S8').reshape(-1) for b in blocks])
    integers = np.rint(original.astype(np.float64) * 1000).astype('<i4')
    canonical = fields(integers)
    changed = np.flatnonzero(canonical != original)
    exceptions = np.empty(len(changed), dtype=EXCEPTION)
    exceptions['index'] = changed
    exceptions['text'] = original[changed]
    chunks = raw.split(b'TER\n')
    for index, chunk in enumerate(chunks):
        if chunk.startswith(b'ATOM  '):
            array = np.frombuffer(chunk, dtype='S1').reshape(-1, 79).copy()
            array[:, 30:54] = b' '
            chunks[index] = array.tobytes()
    template = b'TER\n'.join(chunks)
    xyz = integers.reshape(-1, 3)
    delta = np.diff(xyz, axis=0, prepend=np.zeros((1, 3), dtype='<i4')).astype('<i4')
    return template, delta.T.tobytes(), exceptions.tobytes(), len(xyz), len(exceptions)


def decode(template, delta, exceptions, atoms):
    differences = np.frombuffer(delta, dtype='<i4').reshape(3, atoms).T
    integers = np.cumsum(differences, axis=0, dtype=np.int64)
    coordinates = fields(integers)
    exceptional = np.frombuffer(exceptions, dtype=EXCEPTION)
    if len(exceptional):
        coordinates[exceptional['index']] = exceptional['text']
    chunks, offset = template.split(b'TER\n'), 0
    for index, chunk in enumerate(chunks):
        if chunk.startswith(b'ATOM  '):
            block = np.frombuffer(chunk, dtype='S1').reshape(-1, 79).copy()
            count = len(block)
            block[:, 30:54] = coordinates[offset:offset + 3 * count].view('S1').reshape(-1, 24)
            offset += 3 * count
            chunks[index] = block.tobytes()
    if offset != 3 * atoms:
        raise ValueError('atom/template count differs')
    return b'TER\n'.join(chunks)


def record(stream, kind, metadata, payload):
    header = json.dumps(metadata, separators=(',', ':')).encode()
    stream.write(struct.pack('<cIQ', kind, len(header), len(payload)))
    stream.write(header)
    stream.write(payload)


def read_exact(stream, size):
    value = stream.read(size)
    if len(value) != size:
        raise ValueError('truncated packed PDB record')
    return value


def records(stream):
    if read_exact(stream, len(MAGIC)) != MAGIC:
        raise ValueError('unknown packed PDB format')
    templates = {}
    while prefix := stream.read(13):
        if len(prefix) != 13:
            raise ValueError('truncated record header')
        kind, header_size, size = struct.unpack('<cIQ', prefix)
        metadata = json.loads(read_exact(stream, header_size))
        payload = read_exact(stream, size)
        if kind == b'T':
            templates[metadata['template']] = payload
        elif kind == b'M':
            coordinate_bytes = metadata['atoms'] * 12
            raw = decode(templates[metadata['template']], payload[:coordinate_bytes], payload[coordinate_bytes:], metadata['atoms'])
            if len(raw) != metadata['bytes'] or hashlib.sha256(raw).hexdigest() != metadata['sha256']:
                raise ValueError('restored PDB byte hash differs')
            yield metadata, raw
        else:
            raise ValueError('unknown packed record type')


def restore(packed, output):
    packed, output = Path(packed), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    with packed.open('rb') as stream:
        for metadata, raw in records(stream):
            name = metadata['model_id']
            if not name.startswith('m') or not name[1:].isdigit():
                raise ValueError('unexpected anonymous model identity')
            destination = output / (name + '.pdb')
            with destination.open('xb') as target:
                target.write(raw)
            count += 1
    return count
