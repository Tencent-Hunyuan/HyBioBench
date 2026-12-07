#!/usr/bin/env python3
"""Reproduce the public-label reference from the complete supplied input."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import statistics
import time

from _common import data_root, extract_input, read_csv, worker_count
from consensus import run_features
from interfaces import run_interfaces
from model import fit_model
from msa import run_msa, support_pool
from structure import extract, target_info


def main():
    started = time.monotonic()
    data = data_root()
    workers = worker_count()
    work = Path(os.environ.get('PCQE_REFERENCE_WORK', '/tmp/pcqe-reference'))
    output = Path(os.environ.get('COFOLD_RESULTS_ROOT', '/app/results'))
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    models = read_csv(data / 'public_models.csv')
    split = {r['complex_id']: r['split'] for r in read_csv(data / 'public_split_info.csv')}
    average = statistics.mean(float(r['dockq']) for r in read_csv(data / 'public_labels.csv'))
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['complex_id', 'candidate_id', 'dockq_pred'])
        writer.writerows((r['complex_id'], r['candidate_id'], f'{average:.10f}')
                         for r in models if split[r['complex_id']] == 'test')
    root = extract_input(work / 'input')
    benchmark = []
    for cid in ('C11', 'C23', 'C35', 'C17', 'C29', 'C30', 'C33'):
        info = target_info(root, cid)
        before = time.monotonic()
        extract(root / 'structures' / cid / 'c0001.pdb', info)
        benchmark.append(dict(complex_id=cid, seconds=time.monotonic() - before))
    measured = {r['complex_id']: r['seconds'] for r in benchmark}
    estimate = sum(measured.get(r['complex_id'], statistics.median(measured.values()))
                   for r in models) / workers
    budget = dict(benchmark=benchmark, estimated_feature_seconds=estimate,
                  budget_seconds=7200, validation_reserve_seconds=600, workers=workers,
                  restore_seconds=time.monotonic() - started)
    (output / 'time_budget.json').write_text(json.dumps(budget, indent=2) + '\n')
    print('Time allocation', json.dumps(budget), flush=True)
    run_features(data, root, work, workers)
    run_msa(root, work, workers=min(4, workers))
    for row in read_csv(data / 'public_targets.csv'):
        support_pool(root, work, row['complex_id'])
    run_interfaces(root, work, workers)
    fit_model(data, work, output)
    (output / 'runtime.json').write_text(json.dumps(dict(
        wall_seconds=time.monotonic() - started, workers=workers,
        restored_input=str(root), test_labels_accessed=False), indent=2) + '\n')
    print('Reference complete', round(time.monotonic() - started, 2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
