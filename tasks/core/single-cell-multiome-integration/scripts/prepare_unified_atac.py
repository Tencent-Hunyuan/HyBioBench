#!/usr/bin/env python3
"""Map rest-defined benchmark peaks to the integrated RDS ATAC assay."""

from __future__ import annotations

import argparse
import bisect
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import build_consensus  # noqa: E402


def parse_feature(value: str) -> tuple[str, int, int]:
    chrom, start, end = value.strip().rsplit("-", 2)
    return chrom, int(start), int(end)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--atac-features", type=Path, required=True)
    parser.add_argument("--blacklist-bed", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    consensus, _ = build_consensus(
        args.raw_dir.resolve(), ccre_bed=None, blacklist_bed=args.blacklist_bed
    )

    by_chrom: dict[str, list[tuple[int, int, int]]] = {}
    with args.atac_features.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            chrom, start, end = parse_feature(line)
            by_chrom.setdefault(chrom, []).append((start, end, index))
    for entries in by_chrom.values():
        entries.sort()
    starts = {
        chrom: [entry[0] for entry in entries]
        for chrom, entries in by_chrom.items()
    }

    mapped_rows = []
    for row in consensus.itertuples(index=False):
        entries = by_chrom.get(row.chrom, [])
        chrom_starts = starts.get(row.chrom, [])
        stop = bisect.bisect_left(chrom_starts, int(row.end))
        best: tuple[int, int] | None = None
        position = max(0, bisect.bisect_right(chrom_starts, int(row.start)) - 1)
        while position < stop:
            source_start, source_end, source_index = entries[position]
            overlap = min(int(row.end), source_end) - max(int(row.start), source_start)
            if overlap > 0 and (best is None or overlap > best[0]):
                best = (overlap, source_index)
            position += 1
        if best is not None:
            mapped_rows.append({
                "consensus_index": int(row.consensus_index),
                "atac_feature_index": best[1] + 1,
                "overlap_bp": best[0],
            })

    mapping = consensus.merge(pd.DataFrame(mapped_rows), on="consensus_index", how="left")
    unmapped = int(mapping["atac_feature_index"].isna().sum())
    mapping.to_csv(output / "candidate_map.tsv", sep="\t", index=False)
    print(
        f"rest-defined candidates={len(mapping):,}; "
        f"mapped to unified assay={len(mapping) - unmapped:,}; unmapped={unmapped:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
