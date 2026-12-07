"""Restore authenticated packed inputs to complete PDB/FASTA/MSA files."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time

import pdb_codec


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def pool_ids(name):
    if not re.fullmatch(r'P\d{2}', name):
        raise ValueError('unexpected pool name')
    return 'C' + name[1:]


def restore_pool(job):
    compressed, out, pool, expected = job
    converted = pool_ids(pool)
    destination = out / 'structures' / converted
    destination.mkdir(parents=True, exist_ok=True)
    marker = out / '.restored' / (converted + '.json')
    if marker.is_file():
        record = json.loads(marker.read_text())
        if record['compressed_sha256'] == sha(compressed) and record['models'] == len(expected):
            actual = {p.name for p in destination.glob('*.pdb')}
            if actual == {'c' + mid[1:] + '.pdb' for mid in expected}:
                return record
        raise ValueError('completed pool changed: ' + converted)
    process = subprocess.Popen(['xz', '-dc', str(compressed)], stdout=subprocess.PIPE)
    seen, atoms = set(), 0
    try:
        for metadata, raw in pdb_codec.records(process.stdout):
            model = metadata['model_id']
            if model in seen or model not in expected:
                raise ValueError('unexpected or duplicate model ' + pool + '/' + model)
            identity = expected[model]
            if len(raw) != int(identity['bytes']) or hashlib.sha256(raw).hexdigest() != identity['sha256']:
                raise ValueError('source PDB hash mismatch ' + pool + '/' + model)
            target = destination / ('c' + model[1:] + '.pdb')
            if target.exists():
                if sha(target) != identity['sha256']:
                    raise ValueError('partial restored PDB changed: ' + str(target))
            else:
                temporary = target.with_suffix('.pdb.tmp')
                temporary.write_bytes(raw)
                temporary.replace(target)
            seen.add(model)
            atoms += metadata['atoms']
        process.stdout.close()
        if process.wait() != 0:
            raise RuntimeError('compressed pool restoration failed')
    except BaseException:
        process.terminate()
        process.wait()
        raise
    if seen != set(expected):
        raise ValueError('restored pool membership mismatch')
    result = dict(complex_id=converted, models=len(seen), atoms=atoms,
                  compressed_sha256=sha(compressed),
                  restored_pdb_hashes_checked=len(seen))
    write_json(marker, result)
    return result


def restore(args):
    started = time.monotonic()
    data, out = args.data.resolve(), args.out.resolve()
    manifest = json.loads((data / 'manifest.json').read_text())
    archive = data / manifest['archive']
    if archive.stat().st_size != manifest['archive_bytes'] or sha(archive) != manifest['archive_sha256']:
        raise ValueError('public archive identity mismatch; fetch the actual Git LFS object first')
    out.mkdir(parents=True, exist_ok=True)
    completed = out / 'restoration_validation.json'
    if completed.is_file():
        result = json.loads(completed.read_text())
        if result['archive_sha256'] != manifest['archive_sha256'] or result['models'] != manifest['models']:
            raise ValueError('work directory belongs to a different dataset')
        print('Reusing complete restored input:', out, flush=True)
        return result
    packed = out / '.packed'
    marker = packed / 'extraction_validation.json'
    allowed = {r['path']: r for r in manifest['archive_member_hashes']}
    if not marker.is_file():
        packed.mkdir(exist_ok=True)
        process = subprocess.Popen(['xz', '-T', str(args.workers), '-dc', str(archive)], stdout=subprocess.PIPE)
        seen = set()
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as tar:
                for member in tar:
                    name = member.name
                    path = Path(name)
                    if name in seen or name not in allowed or path.is_absolute() or '..' in path.parts or not member.isfile():
                        raise ValueError('unsafe or unexpected public archive member: ' + name)
                    identity = allowed[name]
                    if member.size != identity['bytes']:
                        raise ValueError('member length mismatch: ' + name)
                    target = packed / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(target.suffix + '.tmp')
                    with tar.extractfile(member) as source, temporary.open('wb') as dest:
                        shutil.copyfileobj(source, dest, length=1 << 20)
                    if sha(temporary) != identity['sha256']:
                        raise ValueError('member hash mismatch: ' + name)
                    temporary.replace(target)
                    seen.add(name)
            process.stdout.close()
            if process.wait() != 0 or seen != set(allowed):
                raise ValueError('public archive extraction incomplete')
        except BaseException:
            process.terminate()
            process.wait()
            raise
        write_json(marker, dict(archive_sha256=manifest['archive_sha256'], members=len(seen)))
    elif json.loads(marker.read_text())['archive_sha256'] != manifest['archive_sha256']:
        raise ValueError('cached compressed input belongs to a different archive')
    expected = {}
    with (packed / 'input_hashes.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['path'].startswith('structures/'):
                _, pool, model = row['path'].split('/')
                expected.setdefault(pool, {})[Path(model).stem] = row
    if sum(map(len, expected.values())) != manifest['models'] or len(expected) != manifest['pools']:
        raise ValueError('coordinate manifest counts mismatch')
    (out / '.restored').mkdir(exist_ok=True)
    for name in ['models', 'targets']:
        shutil.copyfile(data / f'public_{name}.csv', out / (name + '.csv'))
    for source in sorted((packed / 'visible/sequences').glob('*.fasta')):
        target = out / 'sequences' / (pool_ids(source.stem) + '.fasta')
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
    # MSA files preserve row indices, query sequences and alignment bytes; only
    # the anonymous pool path and corresponding metadata values are renamed.
    for source in sorted((packed / 'visible/msa').rglob('*')):
        if not source.is_file():
            continue
        relative = source.relative_to(packed / 'visible')
        parts = [pool_ids(p) if re.fullmatch(r'P\d{2}', p) else p for p in relative.parts]
        target = out / Path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = source.read_bytes()
        if source.suffix in {'.json', '.csv'}:
            text = raw.decode('utf-8')
            for i in range(1, 37):
                text = text.replace(f'P{i:02d}', f'C{i:02d}')
            raw = text.encode('utf-8')
        target.write_bytes(raw)
    jobs = [(packed / 'packed' / (p + '.cqa.xz'), out, p, local)
            for p, local in sorted(expected.items())]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(restore_pool, job) for job in jobs]):
            value = future.result()
            results.append(value)
            print('Restored full PDBs:', value['complex_id'], value['models'], flush=True)
    result = dict(version=manifest['version'], archive_sha256=manifest['archive_sha256'],
        models=sum(r['models'] for r in results), pools=len(results),
        restored_pdb_hashes_checked=sum(r['restored_pdb_hashes_checked'] for r in results),
        atoms=sum(r['atoms'] for r in results), complete_pdb_bytes_preserved=True,
        msa_included=True, archive_programs_executed=False,
        wall_seconds=time.monotonic() - started, output=str(out))
    write_json(completed, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('/app/data'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=30)
    restore(parser.parse_args())
