#!/usr/bin/env python3
"""Public output checker; it does not inspect experimental labels."""
import csv, math, sys
from pathlib import Path

REQUIRED_INPUT = ['assay_id','gene_id','pdb_file','site','wildtype','mutation']
REQUIRED_OUTPUT = ['assay_id','site','wildtype','mutation','predicted_DMS_score']

def read(path):
    with open(path, newline='', encoding='utf-8') as f: return list(csv.DictReader(f))

def read_strict_output(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError('output is empty')
    if rows[0] != REQUIRED_OUTPUT:
        raise ValueError(f'output columns must be {REQUIRED_OUTPUT}')
    out = []
    for idx, row in enumerate(rows[1:], start=2):
        if len(row) != len(REQUIRED_OUTPUT):
            raise ValueError(f'line {idx}: expected {len(REQUIRED_OUTPUT)} columns, got {len(row)}')
        out.append(dict(zip(REQUIRED_OUTPUT, row)))
    return out

def main():
    data=Path('/app/data'); out=Path(sys.argv[1] if len(sys.argv)>1 else '/app/predictions.csv')
    errors=[]
    try:
        q=read(data/'mutations.csv'); got=read_strict_output(out)
    except Exception as e:
        print(f'ERROR: cannot read: {e}'); return 1
    if not got: errors.append('output is empty')
    if len(got)!=len(q): errors.append(f'row count {len(got)} != {len(q)}')
    for field in ['assay_id','site','wildtype','mutation']:
        expected=[r[field] for r in q]; actual=[r.get(field) for r in got]
        if actual != expected: errors.append(f'{field} values/order do not match mutations.csv')
    for i,r in enumerate(got):
        try:
            if not math.isfinite(float(r['predicted_DMS_score'])): errors.append(f'row {i}: prediction is not finite')
        except Exception: errors.append(f'row {i}: prediction is not numeric')
    if errors:
        for e in errors: print('ERROR:',e)
        return 1
    print(f'OK: {len(got)} predictions; columns and finite values valid')
    return 0
if __name__=='__main__': raise SystemExit(main())
