#!/usr/bin/env python3
"""Build the public and hidden benchmark data from GSE282266 matrices."""

from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


SEED = 282266
CONDITIONS = ("rest", "act_2.5", "act_5", "act_15")
TIMEPOINTS = {"rest": "0", "act_2.5": "t1", "act_5": "t2", "act_15": "t3"}
CONDITION_VALUES = {
    "rest": {"rest", "resting", "0", "0h"},
    "act_2.5": {"2", "2.5", "2.5h", "act_2.5"},
    "act_5": {"5", "5h", "act_5"},
    "act_15": {"15", "15h", "act_15"},
}
DATASET_NAMES = {
    (condition, donor): f"d{donor}_{timepoint}"
    for donor in range(1, 5)
    for condition, timepoint in (
        ("rest", "0h"),
        ("act_2.5", "2.5h"),
        ("act_5", "5h"),
        ("act_15", "15h"),
    )
}


def find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lookup = {str(col).lower(): str(col) for col in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(f"none of {candidates!r} found in metadata columns")


def normalize_barcode(value: str) -> str:
    match = re.search(r"([ACGTN]{16})(?:-\d+)?", str(value).upper())
    if match:
        return match.group(1)
    return str(value).split("_", 1)[0].upper()


def broad_cell_type(label: str) -> str:
    value = str(label).strip().lower().replace("-", "_")
    if "stress" in value or value in {"nan", "none", ""}:
        return "Other"
    if "treg" in value or "regulatory" in value:
        return "Treg"
    if "naive" in value:
        return "Naive"
    if "tcm/tem" in value or "tcm_tem" in value:
        return "TEM"
    if value.startswith("tcm") or "braking" in value or "central_memory" in value:
        return "TCM"
    if any(token in value for token in (
        "tem", "th1", "th2", "th17", "mhcii", "ctl", "effector", "cytotoxic"
    )):
        return "TEM"
    return "Other"


def normalize_condition(value: str) -> str:
    value = str(value).strip().lower()
    for condition, aliases in CONDITION_VALUES.items():
        if value in aliases:
            return condition
    raise ValueError(f"unrecognized condition value: {value!r}")


def read_features(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["feature_id", "name", "feature_type", "chrom", "start", "end"],
        dtype={"feature_id": str, "name": str, "feature_type": str, "chrom": str},
    )


def read_barcodes(path: Path) -> list[str]:
    with gzip.open(path, "rt") as handle:
        return [line.strip() for line in handle if line.strip()]


def sample_prefix(condition: str, donor: int) -> str:
    return f"GSE282266_{condition}_set_{donor}"


def build_consensus(
    raw_dir: Path,
    ccre_bed: Path | None,
    blacklist_bed: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[list[int], list[int], list[int]]]]:
    """Combine rest-only peak components with unscreened promoter-proximal cCREs."""
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    first_features: pd.DataFrame | None = None
    for donor in range(1, 5):
        features = read_features(raw_dir / f"{sample_prefix('rest', donor)}_features.tsv.gz")
        if first_features is None:
            first_features = features
        peaks = features.loc[
            (features["feature_type"] == "Peaks")
            & (~features["chrom"].isin(["chrM", "chrY"]))
        ]
        for row in peaks.itertuples(index=False):
            intervals[row.chrom].append((int(row.start), int(row.end)))

    merged: list[tuple[str, int, int]] = []
    for chrom in sorted(intervals, key=lambda c: (len(c), c)):
        ordered = sorted(intervals[chrom])
        start, end = ordered[0]
        for next_start, next_end in ordered[1:]:
            if next_start <= end:
                end = max(end, next_end)
            else:
                merged.append((chrom, start, end))
                start, end = next_start, next_end
        merged.append((chrom, start, end))

    entries = [(chrom, start, end, "rest") for chrom, start, end in merged]
    if ccre_bed is not None:
        assert first_features is not None
        genes = first_features.loc[first_features["feature_type"] == "Gene Expression"]
        gene_positions: dict[str, list[int]] = defaultdict(list)
        for row in genes.itertuples(index=False):
            if row.chrom not in {"chrM", "chrY", "nan"}:
                gene_positions[row.chrom].append((int(row.start) + int(row.end)) // 2)
        for chrom in gene_positions:
            gene_positions[chrom].sort()
        rest_by_chrom: dict[str, tuple[list[int], list[int]]] = {}
        for chrom in intervals:
            chrom_merged = [(start, end) for c, start, end in merged if c == chrom]
            rest_by_chrom[chrom] = (
                [start for start, _ in chrom_merged],
                [end for _, end in chrom_merged],
            )
        ccre = pd.read_csv(ccre_bed, sep="\t", header=None, comment="#", usecols=[0, 1, 2])
        ccre.columns = ["chrom", "start", "end"]
        proximal_ccre: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for row in ccre.itertuples(index=False):
            chrom, start, end = str(row.chrom), int(row.start), int(row.end)
            if chrom not in gene_positions or chrom not in rest_by_chrom:
                continue
            center = (start + end) // 2
            positions = gene_positions[chrom]
            gene_pos = bisect.bisect_left(positions, center)
            nearest = min(
                (
                    abs(center - positions[index])
                    for index in (gene_pos - 1, gene_pos)
                    if 0 <= index < len(positions)
                ),
                default=np.inf,
            )
            if nearest > 100_000:
                continue
            proximal_ccre[chrom].append((start, end))
        retained_ccre = []
        for chrom, chrom_intervals in proximal_ccre.items():
            ordered = sorted(chrom_intervals)
            start, end = ordered[0]
            merged_ccre = []
            for next_start, next_end in ordered[1:]:
                if next_start <= end:
                    end = max(end, next_end)
                else:
                    merged_ccre.append((start, end))
                    start, end = next_start, next_end
            merged_ccre.append((start, end))
            rest_starts, rest_ends = rest_by_chrom[chrom]
            for start, end in merged_ccre:
                rest_pos = bisect.bisect_right(rest_starts, end - 1) - 1
                if rest_pos >= 0 and rest_ends[rest_pos] > start:
                    continue
                retained_ccre.append((chrom, start, end, "ccre"))
        entries.extend(retained_ccre)

    blacklist: dict[str, tuple[list[int], list[int]]] = {}
    if blacklist_bed is not None:
        blocked = pd.read_csv(
            blacklist_bed, sep="\t", header=None, comment="#", usecols=[0, 1, 2]
        )
        blocked.columns = ["chrom", "start", "end"]
        for chrom, part in blocked.groupby("chrom"):
            part = part.sort_values("start")
            blacklist[str(chrom)] = (
                part["start"].astype(int).tolist(),
                part["end"].astype(int).tolist(),
            )

    entries.sort(key=lambda item: (len(item[0]), item[0], item[1], item[2]))
    rows = []
    lookup_lists: dict[str, list[list[int]]] = defaultdict(lambda: [[], [], []])
    for chrom, source_start, source_end, source in entries:
        center = (source_start + source_end) // 2
        start = max(0, center - 250)
        end = start + 500
        if chrom in blacklist:
            blocked_starts, blocked_ends = blacklist[chrom]
            blocked_pos = bisect.bisect_right(blocked_starts, end - 1) - 1
            if blocked_pos >= 0 and blocked_ends[blocked_pos] > start:
                continue
        index = len(rows)
        rows.append({
            "consensus_index": index,
            "chrom": chrom,
            "start": start,
            "end": end,
            "source_start": source_start,
            "source_end": source_end,
            "source": source,
        })
        lookup_lists[chrom][0].append(source_start)
        lookup_lists[chrom][1].append(source_end)
        lookup_lists[chrom][2].append(index)
    lookup = {
        chrom: (values[0], values[1], values[2])
        for chrom, values in lookup_lists.items()
    }
    return pd.DataFrame(rows), lookup


def peak_mapping(
    features: pd.DataFrame,
    lookup: dict[str, tuple[list[int], list[int], list[int]]],
    n_consensus: int,
) -> sparse.csr_matrix:
    peak_features = features.loc[features["feature_type"] == "Peaks"].reset_index()
    target_rows, source_cols = [], []
    for source_col, row in enumerate(peak_features.itertuples(index=False)):
        if row.chrom not in lookup:
            continue
        starts, ends, indices = lookup[row.chrom]
        source_start, source_end = int(row.start), int(row.end)
        # Sample-specific 10x peaks do not share exact boundaries. Map by
        # genomic overlap rather than by source-peak center; the latter drops
        # narrow cCRE candidates when a stimulated peak overlaps them
        # asymmetrically.
        pos = bisect.bisect_right(ends, source_start)
        while pos < len(starts) and starts[pos] < source_end:
            if ends[pos] > source_start:
                target_rows.append(indices[pos])
                source_cols.append(source_col)
            pos += 1
    return sparse.csr_matrix(
        (np.ones(len(target_rows), dtype=np.int8), (target_rows, source_cols)),
        shape=(n_consensus, len(peak_features)),
    )


def load_metadata(path: Path) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    meta = pd.read_csv(path, dtype=str)
    barcode_col = find_column(meta, ("cell_barcode", "barcode", "cell", "cell_id"))
    dataset_col = find_column(meta, ("dataset", "library", "sample", "orig.ident"))
    donor_col = find_column(meta, ("Donor", "donor", "individual"))
    condition_col = find_column(meta, ("Condition", "condition", "timepoint", "time"))
    type_col = find_column(meta, ("celltype", "celltype2", "CellType", "cell_type"))
    source_donor = meta[donor_col].astype(str).str.strip()
    if "celltype_donor0" in meta.columns:
        is_control = (
            meta["celltype_donor0"].astype(str).str.strip().str.lower()
            == "donor0"
        )
        source_donor = source_donor.mask(is_control, "Donor0")
    normalized = pd.DataFrame({
        "source_barcode": meta[barcode_col].map(normalize_barcode),
        "source_dataset": meta[dataset_col].astype(str).str.lower().str.strip(),
        "source_donor": source_donor,
        "source_condition": meta[condition_col].map(normalize_condition),
        "cell_type": meta[type_col].map(broad_cell_type),
        "fine_cell_type": meta[type_col].astype(str),
    })
    # Donor0/the fifth donor was physically kept resting before being spiked
    # into every library. Some metadata exports attach the library timepoint to
    # all barcodes, so enforce the control donor's biological condition here.
    control_mask = normalized["source_donor"].map(donor_alias) == "ctrl"
    normalized.loc[control_mask, "source_condition"] = "rest"
    by_dataset: dict[str, dict[str, int]] = {}
    for dataset, part in normalized.groupby("source_dataset", sort=False):
        if part["source_barcode"].duplicated().any():
            raise ValueError(f"duplicate normalized barcodes in dataset {dataset}")
        by_dataset[dataset] = dict(zip(part["source_barcode"], part.index))
    return normalized, by_dataset


def metadata_for_sample(
    condition: str,
    donor: int,
    barcodes: list[str],
    meta: pd.DataFrame,
    by_dataset: dict[str, dict[str, int]],
) -> tuple[np.ndarray, pd.DataFrame]:
    dataset = DATASET_NAMES[(condition, donor)]
    if dataset not in by_dataset:
        raise ValueError(f"metadata does not contain expected dataset {dataset}")
    barcode_to_row = by_dataset[dataset]
    columns, rows = [], []
    for column, barcode in enumerate(barcodes):
        key = normalize_barcode(barcode)
        if key in barcode_to_row:
            columns.append(column)
            rows.append(barcode_to_row[key])
    if len(rows) < 100:
        raise ValueError(f"only {len(rows)} cells aligned for {condition}/set_{donor}")
    sample_meta = meta.loc[rows].reset_index(drop=True).copy()
    donor_counts = sample_meta["source_donor"].map(donor_alias).value_counts()
    expected_donor = f"donor_{donor}"
    unexpected = set(donor_counts.index) - {expected_donor, "ctrl"}
    if unexpected or donor_counts.get(expected_donor, 0) < 100 or donor_counts.get("ctrl", 0) < 10:
        raise ValueError(
            f"unexpected donor composition for dataset {dataset}: "
            f"{donor_counts.to_dict()}"
        )
    sample_meta["raw_barcode"] = [barcodes[column] for column in columns]
    sample_meta["sample_condition"] = condition
    sample_meta["sample_set"] = donor
    sample_meta["dataset"] = dataset
    return np.asarray(columns, dtype=np.int64), sample_meta


def read_matrix(path: Path) -> sparse.csc_matrix:
    with gzip.open(path, "rb") as handle:
        matrix = mmread(handle)
    return sparse.csc_matrix(matrix, dtype=np.int32)


def stable_cell_id(dataset: str, barcode: str) -> str:
    digest = hashlib.sha256(f"tb-science-282266|{dataset}|{barcode}".encode()).hexdigest()
    return f"C{digest[:15]}"


def donor_alias(value: str) -> str:
    normalized = str(value).strip().lower()
    if "ctrl" in normalized or "control" in normalized:
        return "ctrl"
    match = re.search(r"(\d+)", normalized)
    if not match:
        raise ValueError(f"cannot parse donor from {value!r}")
    number = int(match.group(1))
    # The manuscript calls the shared spike-in "the fifth donor", while the
    # released analysis labels it Donor0. Accept both conventions.
    return "ctrl" if number in {0, 5} else f"donor_{number}"


def cache_fingerprint(paths: list[Path | None]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        if path is None:
            digest.update(b"<none>")
            continue
        digest.update(str(path.resolve()).encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--ccre-bed", type=Path)
    parser.add_argument("--blacklist-bed", type=Path)
    parser.add_argument("--target-count", type=int, default=20_000)
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    task_dir = args.task_dir.resolve()
    cache_root = (args.cache_dir or raw_dir / "benchmark_cache").resolve()
    fingerprint = cache_fingerprint([
        args.metadata,
        args.ccre_bed,
        args.blacklist_bed,
        Path(__file__),
    ])
    cache_dir = cache_root / fingerprint
    cache_dir.mkdir(parents=True, exist_ok=True)
    public_dir = task_dir / "environment" / "data"
    verifier_public_dir = task_dir / "tests" / "public_data"
    hidden_dir = task_dir / "tests" / "hidden"
    evidence_dir = task_dir / ".build_cache" / "summary"
    for directory in (public_dir, verifier_public_dir, hidden_dir, evidence_dir):
        directory.mkdir(parents=True, exist_ok=True)

    meta, by_dataset = load_metadata(args.metadata)
    consensus, lookup = build_consensus(
        raw_dir, args.ccre_bed, args.blacklist_bed
    )
    n_consensus = len(consensus)
    print(f"Rest-only consensus peaks: {n_consensus:,}")

    sample_records: list[pd.DataFrame] = []
    gene_features: pd.DataFrame | None = None
    cache_manifest = []
    for condition in CONDITIONS:
        for donor in range(1, 5):
            prefix = sample_prefix(condition, donor)
            feature_path = raw_dir / f"{prefix}_features.tsv.gz"
            barcode_path = raw_dir / f"{prefix}_barcodes.tsv.gz"
            matrix_path = raw_dir / f"{prefix}_matrix.mtx.gz"
            features = read_features(feature_path)
            genes = features.loc[features["feature_type"] == "Gene Expression"].reset_index(drop=True)
            if gene_features is None:
                gene_features = genes
            elif not np.array_equal(gene_features["feature_id"], genes["feature_id"]):
                raise ValueError(f"gene feature order differs in {prefix}")
            barcodes = read_barcodes(barcode_path)
            selected_columns, sample_meta = metadata_for_sample(
                condition, donor, barcodes, meta, by_dataset
            )
            sample_meta["cell_id"] = [
                stable_cell_id(dataset, barcode)
                for dataset, barcode in zip(sample_meta["dataset"], sample_meta["raw_barcode"])
            ]

            rna_cache = cache_dir / f"{prefix}_rna.npz"
            atac_cache = cache_dir / f"{prefix}_atac_consensus.npz"
            if not rna_cache.exists() or not atac_cache.exists():
                print(f"Reading {prefix}: {len(selected_columns):,} retained cells")
                matrix = read_matrix(matrix_path)
                if matrix.shape[1] != len(barcodes) or matrix.shape[0] != len(features):
                    raise ValueError(f"matrix dimensions do not match annotations for {prefix}")
                n_genes = len(genes)
                selected = matrix[:, selected_columns]
                rna = selected[:n_genes].T.tocsr()
                source_atac = selected[n_genes:]
                mapping = peak_mapping(features, lookup, n_consensus)
                atac = (mapping @ source_atac).T.tocsr()
                sparse.save_npz(rna_cache, rna, compressed=True)
                sparse.save_npz(atac_cache, atac, compressed=True)
                del matrix, selected, rna, source_atac, mapping, atac
            sample_meta["cache_prefix"] = prefix
            sample_records.append(sample_meta)
            cache_manifest.append({
                "prefix": prefix,
                "condition": condition,
                "set": donor,
                "cells": len(sample_meta),
            })

    assert gene_features is not None
    cells = pd.concat(sample_records, ignore_index=True)
    cells["donor"] = cells["source_donor"].map(donor_alias)
    cells["timepoint"] = cells["source_condition"].map(TIMEPOINTS)
    cells["group"] = np.where(
        cells["source_condition"] == "rest", "resting_multiome", "stimulated_rna"
    )
    batch_order = np.random.default_rng(SEED).permutation(sorted(cells["dataset"].unique()))
    batch_aliases = {dataset: f"batch_{i + 1:02d}" for i, dataset in enumerate(batch_order)}
    cells["batch"] = cells["dataset"].map(batch_aliases)

    # Select target peaks using only cells whose biological condition is resting.
    accessible_counts = np.zeros(n_consensus, dtype=np.int64)
    resting_count = 0
    for part in sample_records:
        atac = sparse.load_npz(cache_dir / f"{part['cache_prefix'].iloc[0]}_atac_consensus.npz")
        # Target selection may only use the four physically resting libraries.
        mask = part["sample_condition"].to_numpy() == "rest"
        binary = atac[mask].copy()
        binary.data[:] = 1
        accessible_counts += np.asarray(binary.sum(axis=0)).ravel().astype(np.int64)
        resting_count += int(mask.sum())
    rest_rate_all = accessible_counts / resting_count

    rng = np.random.default_rng(SEED)
    strata = (
        (0.0, 0.01),
        (0.01, 0.05),
        (0.05, 0.20),
        (0.20, np.inf),
    )
    per_stratum = args.target_count // len(strata)
    selected_targets: list[int] = []
    for lower, upper in strata:
        candidates = np.flatnonzero(
            (rest_rate_all >= lower) & (rest_rate_all < upper)
        )
        if len(candidates) < per_stratum:
            raise ValueError(
                f"rest-accessibility stratum [{lower}, {upper}) has only "
                f"{len(candidates)} candidates; need {per_stratum}"
            )
        selected_targets.extend(
            rng.choice(candidates, size=per_stratum, replace=False).tolist()
        )
    if len(selected_targets) != args.target_count:
        raise ValueError(
            "target-count must be divisible by four to preserve exact strata"
        )
    selected_targets = rng.permutation(selected_targets).astype(np.int64)
    target_peak_ids = [f"P{i + 1:05d}" for i in range(len(selected_targets))]
    target_index_to_id = dict(zip(selected_targets.tolist(), target_peak_ids))

    # Assemble and independently shuffle public RNA and resting ATAC matrices.
    rna_parts, visible_atac_parts, visible_meta_parts = [], [], []
    all_meta_parts, all_target_atac_parts = [], []
    for part in sample_records:
        prefix = part["cache_prefix"].iloc[0]
        rna_parts.append(sparse.load_npz(cache_dir / f"{prefix}_rna.npz"))
        target_atac = sparse.load_npz(cache_dir / f"{prefix}_atac_consensus.npz")[:, selected_targets]
        all_target_atac_parts.append(target_atac)
        visible_mask = part["source_condition"].to_numpy() == "rest"
        visible_atac_parts.append(target_atac[visible_mask])
        visible_meta_parts.append(part.loc[visible_mask])
        all_meta_parts.append(part)
    rna_matrix = sparse.vstack(rna_parts, format="csr")
    all_target_atac = sparse.vstack(all_target_atac_parts, format="csr")
    visible_atac = sparse.vstack(visible_atac_parts, format="csr")
    ordered_meta = pd.concat(all_meta_parts, ignore_index=True)
    visible_meta = pd.concat(visible_meta_parts, ignore_index=True)
    if not np.array_equal(ordered_meta["cell_id"], cells["cell_id"]):
        raise ValueError("internal cell ordering mismatch")

    rna_perm = rng.permutation(len(cells))
    rna_adata = ad.AnnData(
        X=rna_matrix[rna_perm],
        obs=pd.DataFrame(index=cells.iloc[rna_perm]["cell_id"].to_numpy()),
        var=pd.DataFrame(index=gene_features["feature_id"].astype(str).to_numpy()),
    )
    rna_adata.write_h5ad(public_dir / "rna.h5ad", compression="gzip")
    atac_perm = rng.permutation(len(visible_meta))
    atac_adata = ad.AnnData(
        X=visible_atac[atac_perm],
        obs=pd.DataFrame(index=visible_meta.iloc[atac_perm]["cell_id"].to_numpy()),
        var=pd.DataFrame(index=np.asarray(target_peak_ids)),
    )
    atac_adata.write_h5ad(public_dir / "atac.h5ad", compression="gzip")

    public_cells = cells[["cell_id", "group", "donor", "batch", "timepoint"]].sample(
        frac=1, random_state=SEED
    )
    public_cells.to_csv(public_dir / "cells.csv", index=False)
    visible_types = visible_meta[["cell_id", "cell_type"]].sample(frac=1, random_state=SEED + 1)
    visible_types.to_csv(public_dir / "resting_cell_types.csv", index=False)

    selected_peak_frame = consensus.iloc[selected_targets].copy()
    selected_peak_frame["peak_id"] = target_peak_ids
    selected_peak_frame["gc"] = np.nan
    selected_peak_frame[["chrom", "start", "end", "peak_id", "gc"]].to_csv(
        public_dir / "peaks.bed", sep="\t", header=False, index=False, na_rep="nan"
    )
    (public_dir / "target_peaks.txt").write_text(
        "\n".join(target_peak_ids) + "\n", encoding="utf-8"
    )
    gene_features[["chrom", "start", "end", "feature_id"]].assign(strand=".").to_csv(
        public_dir / "genes.bed", sep="\t", header=False, index=False
    )

    target_rows = pd.DataFrame([
        {
            "row_id": f"R{row + 1:02d}",
            "cell_type": cell_type,
            "timepoint": timepoint,
        }
        for row, (cell_type, timepoint) in enumerate(
            (cell_type, timepoint)
            for cell_type in ("Naive", "TCM", "TEM", "Treg")
            for timepoint in ("t1", "t2", "t3")
        )
    ])
    target_rows.to_csv(public_dir / "targets.tsv", sep="\t", index=False)

    # Hidden truth: donor-paired accessibility-rate changes.
    n_rows, n_peaks = len(target_rows), len(target_peak_ids)
    donor_delta = np.full((4, n_rows, n_peaks), np.nan, dtype=np.float32)
    rest_rate = np.zeros((n_rows, n_peaks), dtype=np.float32)
    stim_rate = np.zeros((n_rows, n_peaks), dtype=np.float32)
    all_access = all_target_atac.copy()
    all_access.data[:] = 1
    ctrl_all_mask = cells["donor"].to_numpy() == "ctrl"
    ctrl_prior = np.asarray(all_access[ctrl_all_mask].mean(axis=0)).ravel()
    ctrl_offsets = {}
    shrinkage = 100.0
    for condition in CONDITIONS[1:]:
        for donor_number in range(1, 5):
            active_ctrl = (
                ctrl_all_mask
                & (cells["sample_condition"].to_numpy() == condition)
                & (cells["sample_set"].to_numpy() == donor_number)
            )
            resting_ctrl = (
                ctrl_all_mask
                & (cells["sample_condition"].to_numpy() == "rest")
                & (cells["sample_set"].to_numpy() == donor_number)
            )
            if active_ctrl.sum() < 30 or resting_ctrl.sum() < 30:
                raise ValueError(
                    f"insufficient shared-control cells for {condition}/set_{donor_number}"
                )
            active_count = np.asarray(all_access[active_ctrl].sum(axis=0)).ravel()
            resting_count_for_batch = np.asarray(
                all_access[resting_ctrl].sum(axis=0)
            ).ravel()
            active_posterior = (
                active_count + shrinkage * ctrl_prior
            ) / (active_ctrl.sum() + shrinkage)
            resting_posterior = (
                resting_count_for_batch + shrinkage * ctrl_prior
            ) / (resting_ctrl.sum() + shrinkage)
            ctrl_offsets[(condition, donor_number)] = (
                active_posterior - resting_posterior
            )
    timepoint_to_condition = {value: key for key, value in TIMEPOINTS.items()}
    for row_index, target in target_rows.iterrows():
        donor_rest_rates, donor_stim_rates = [], []
        for donor_number in range(1, 5):
            donor_name = f"donor_{donor_number}"
            rest_mask = (
                (cells["donor"].to_numpy() == donor_name)
                & (cells["timepoint"].to_numpy() == "0")
                & (cells["cell_type"].to_numpy() == target["cell_type"])
            )
            stim_mask = (
                (cells["donor"].to_numpy() == donor_name)
                & (cells["timepoint"].to_numpy() == target["timepoint"])
                & (cells["cell_type"].to_numpy() == target["cell_type"])
            )
            if rest_mask.sum() < 30 or stim_mask.sum() < 30:
                continue
            donor_rest = np.asarray(all_access[rest_mask].mean(axis=0)).ravel()
            donor_stim = np.asarray(all_access[stim_mask].mean(axis=0)).ravel()
            condition = timepoint_to_condition[target["timepoint"]]
            donor_delta[donor_number - 1, row_index] = (
                donor_stim
                - donor_rest
                - ctrl_offsets[(condition, donor_number)]
            )
            donor_rest_rates.append(donor_rest)
            donor_stim_rates.append(donor_stim)
        if len(donor_rest_rates) < 3:
            raise ValueError(
                f"fewer than three usable donors for {target['cell_type']}/{target['timepoint']}"
            )
        rest_rate[row_index] = np.mean(donor_rest_rates, axis=0)
        stim_rate[row_index] = np.mean(donor_stim_rates, axis=0)
    delta = np.nanmean(donor_delta, axis=0).astype(np.float32)
    positive_donors = np.nansum(donor_delta > 0, axis=0)
    negative_donors = np.nansum(donor_delta < 0, axis=0)
    significant_open = (delta >= 0.05) & (positive_donors >= 3)
    significant_close = (delta <= -0.05) & (negative_donors >= 3)
    np.savez_compressed(
        hidden_dir / "truth_core.npz",
        delta=delta,
        rest_rate=rest_rate,
        stim_rate=stim_rate,
        donor_delta=donor_delta,
        significant_open=significant_open,
        significant_close=significant_close,
    )
    stimulated_reference = cells.loc[
        cells["group"] == "stimulated_rna", ["cell_id", "cell_type"]
    ].sample(frac=1, random_state=SEED + 2)
    stimulated_reference.to_csv(hidden_dir / "reference_annotations.csv", index=False)

    for filename in ("cells.csv", "targets.tsv", "target_peaks.txt", "motifs.tsv"):
        source = public_dir / filename
        if source.exists():
            shutil.copy2(source, verifier_public_dir / filename)
    consensus.to_csv(evidence_dir / "rest_consensus_peaks.tsv.gz", sep="\t", index=False)
    selected_peak_frame[[
        "peak_id", "source", "source_start", "source_end"
    ]].to_csv(evidence_dir / "target_peak_provenance.tsv", sep="\t", index=False)
    pd.DataFrame(cache_manifest).to_csv(evidence_dir / "sample_manifest.csv", index=False)
    evidence = {
        "source_accession": "GSE282266",
        "cache_fingerprint": fingerprint,
        "retained_cells": int(len(cells)),
        "visible_resting_cells": int((cells["group"] == "resting_multiome").sum()),
        "hidden_stimulated_cells": int((cells["group"] == "stimulated_rna").sum()),
        "candidate_peaks": int(n_consensus),
        "rest_only_consensus_peaks": int((consensus["source"] == "rest").sum()),
        "ccre_only_candidates": int((consensus["source"] == "ccre").sum()),
        "target_peaks": int(len(target_peak_ids)),
        "target_source_counts": {
            str(key): int(value)
            for key, value in consensus.iloc[selected_targets]["source"].value_counts().items()
        },
        "target_stratum_counts": {
            "0_to_1_percent": int((rest_rate_all[selected_targets] < 0.01).sum()),
            "1_to_5_percent": int(
                ((rest_rate_all[selected_targets] >= 0.01) & (rest_rate_all[selected_targets] < 0.05)).sum()
            ),
            "5_to_20_percent": int(
                ((rest_rate_all[selected_targets] >= 0.05) & (rest_rate_all[selected_targets] < 0.20)).sum()
            ),
            "over_20_percent": int((rest_rate_all[selected_targets] >= 0.20).sum()),
        },
        "significant_open_counts": significant_open.sum(axis=1).astype(int).tolist(),
        "significant_close_counts": significant_close.sum(axis=1).astype(int).tolist(),
    }
    (evidence_dir / "dataset_summary.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
