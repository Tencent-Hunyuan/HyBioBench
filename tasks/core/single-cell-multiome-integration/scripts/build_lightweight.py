#!/usr/bin/env python3
"""Build a memory-light public dataset from the already extracted unified ATAC matrix.

The full Seurat RDS is never opened. RNA is read one library at a time, reduced to the
sampled cells immediately, and cached under the workspace data directory.
"""

from __future__ import annotations

import argparse
import bisect
import gc
import gzip
import hashlib
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


SEED = 282266
TYPES = ("Naive", "TCM", "TEM", "Treg")
TIMEPOINTS = {"0h": "0", "2.5h": "t1", "5h": "t2", "15h": "t3"}
LIBRARY_TIMEPOINT = {"t1": "2.5h", "t2": "5h", "t3": "15h"}
LIBRARIES = [
    ("rest", donor, f"d{donor}_0h", f"GSE282266_rest_set_{donor}")
    for donor in range(1, 5)
] + [
    (condition, donor, f"d{donor}_{suffix}", f"GSE282266_{condition}_set_{donor}")
    for condition, suffix in (("act_2.5", "2.5h"), ("act_5", "5h"), ("act_15", "15h"))
    for donor in range(1, 5)
]


def normalize_barcode(value: str) -> str:
    match = re.search(r"([ACGTN]{16})", str(value).upper())
    if not match:
        raise ValueError(f"barcode has no 16-bp sequence: {value!r}")
    return match.group(1)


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


def stable_cell_id(dataset: str, barcode: str) -> str:
    digest = hashlib.sha256(f"tb-science-282266|{dataset}|{barcode}".encode()).hexdigest()
    return f"C{digest[:15]}"


def read_barcodes(path: Path) -> list[str]:
    with gzip.open(path, "rt") as handle:
        return [normalize_barcode(line) for line in handle if line.strip()]


def read_gene_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path, sep="\t", header=None,
        names=["feature_id", "name", "feature_type", "chrom", "start", "end"],
        dtype=str,
    )
    genes = frame.loc[frame["feature_type"] == "Gene Expression"].copy()
    genes["start"] = genes["start"].astype(int)
    genes["end"] = genes["end"].astype(int)
    return genes.reset_index(drop=True)


def jaspar_names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            fields = line[1:].split()
            if len(fields) > 1:
                names.add(fields[1].split("::", 1)[0].upper())
    return names


def select_cells(cells: pd.DataFrame, max_per_group: int, rng: np.random.Generator) -> np.ndarray:
    control = cells["celltype_donor0"].astype(str).str.strip().str.lower().eq("donor0")
    chosen = [np.flatnonzero(control.to_numpy())]
    experimental = cells.loc[~control]
    for _, group in experimental.groupby(["donor_id", "biological_timepoint", "cell_type"], sort=False):
        indices = group.index.to_numpy()
        if len(indices) > max_per_group:
            indices = rng.choice(indices, size=max_per_group, replace=False)
        chosen.append(np.asarray(indices, dtype=np.int64))
    return np.sort(np.concatenate(chosen))


def select_peaks(peaks: pd.DataFrame, count: int, rng: np.random.Generator) -> np.ndarray:
    if count % 4:
        raise ValueError("target count must be divisible by four")
    bounds = ((0.0, 0.01), (0.01, 0.05), (0.05, 0.20), (0.20, np.inf))
    selected = []
    per_stratum = count // 4
    for lower, upper in bounds:
        candidates = np.flatnonzero((peaks["rest_rate"] >= lower) & (peaks["rest_rate"] < upper))
        if len(candidates) < per_stratum:
            raise ValueError(f"stratum [{lower}, {upper}) has only {len(candidates)} peaks")
        selected.extend(rng.choice(candidates, size=per_stratum, replace=False))
    return rng.permutation(np.asarray(selected, dtype=np.int64))


def select_genes(
    genes: pd.DataFrame,
    peaks: pd.DataFrame,
    tf_names: set[str],
    detected: np.ndarray,
    n_cells: int,
    max_genes: int,
) -> np.ndarray:
    centers = ((peaks["start"].to_numpy() + peaks["end"].to_numpy()) // 2).astype(int)
    cis = np.zeros(len(genes), dtype=bool)
    tss = ((genes["start"].to_numpy() + genes["end"].to_numpy()) // 2).astype(int)
    for chrom in peaks["chrom"].drop_duplicates():
        gene_index = np.flatnonzero(genes["chrom"].to_numpy() == chrom)
        if len(gene_index) == 0:
            continue
        order = np.argsort(tss[gene_index])
        ordered_index = gene_index[order]
        ordered_tss = tss[ordered_index]
        for center in centers[peaks["chrom"].to_numpy() == chrom]:
            left = bisect.bisect_left(ordered_tss, center - 100_000)
            right = bisect.bisect_right(ordered_tss, center + 100_000)
            cis[ordered_index[left:right]] = True
    names = genes["name"].astype(str).str.upper()
    is_tf = names.isin(tf_names).to_numpy() | names.str.split("-").str[0].isin(tf_names).to_numpy()
    rate = detected / max(n_cells, 1)
    priority = np.zeros(len(genes), dtype=np.int8)
    priority[is_tf] = 3
    priority[cis & ~is_tf] = 2
    priority[(priority == 0) & (rate >= 0.01)] = 1
    ranking = np.lexsort((-rate, -priority))
    keep = ranking[:max_genes]
    if priority[keep].min() == 0 and (priority > 0).sum() > max_genes:
        raise ValueError("max-genes is too small to retain TF and cis-candidate genes")
    return np.sort(keep)


def extract_library_rna(
    raw_dir: Path,
    prefix: str,
    dataset: str,
    selected: pd.DataFrame,
    gene_ids: pd.Series,
    cache_path: Path,
) -> int:
    barcodes = read_barcodes(raw_dir / f"{prefix}_barcodes.tsv.gz")
    library_genes = read_gene_table(raw_dir / f"{prefix}_features.tsv.gz")
    if not library_genes["feature_id"].equals(gene_ids):
        raise ValueError(f"gene order differs in {prefix}")
    n_genes = len(gene_ids)
    if len(barcodes) != len(set(barcodes)):
        raise ValueError(f"duplicate barcodes in {prefix}")
    column_of = {barcode: column for column, barcode in enumerate(barcodes)}
    part = selected.loc[selected["dataset"] == dataset]
    missing = [barcode for barcode in part["barcode"] if barcode not in column_of]
    if missing:
        raise ValueError(f"{len(missing)} selected cells missing from {prefix}")
    columns = np.asarray([column_of[barcode] for barcode in part["barcode"]], dtype=np.int64)
    order = np.argsort(columns)
    with gzip.open(raw_dir / f"{prefix}_matrix.mtx.gz", "rb") as handle:
        matrix = sparse.csc_matrix(mmread(handle), dtype=np.int32)
    if matrix.shape[0] < n_genes or matrix.shape[1] != len(barcodes):
        raise ValueError(f"unexpected matrix shape {matrix.shape} for {prefix}")
    rna = matrix[:n_genes, columns[order]].T.tocsr()
    del matrix
    gc.collect()
    sparse.save_npz(cache_path, rna, compressed=True)
    manifest = {
        "dataset": dataset,
        "cell_positions": part.index.to_numpy()[order].astype(np.int64),
    }
    np.save(cache_path.with_suffix(".positions.npy"), manifest["cell_positions"])
    print(f"{prefix}: retained {rna.shape[0]:,} cells", flush=True)
    del rna
    gc.collect()
    return len(columns)


def donor_paired_truth(
    cells: pd.DataFrame,
    access: sparse.csr_matrix,
    test_donors: tuple[int, ...] = (3, 4),
) -> dict[str, np.ndarray]:
    binary = access.copy()
    binary.data[:] = 1
    control = cells["donor"].to_numpy() == "ctrl"
    prior = np.asarray(binary[control].mean(axis=0)).ravel()
    shrinkage = 100.0
    offsets = {}
    for timepoint in ("t1", "t2", "t3"):
        for donor_number in test_donors:
            batch = cells["source_dataset"].to_numpy() == f"d{donor_number}_{LIBRARY_TIMEPOINT[timepoint]}"
            active = control & batch
            resting = control & (cells["source_dataset"].to_numpy() == f"d{donor_number}_0h")
            if active.sum() < 30 or resting.sum() < 30:
                raise ValueError(f"insufficient control cells for donor {donor_number}/{timepoint}")
            active_rate = (np.asarray(binary[active].sum(axis=0)).ravel() + shrinkage * prior) / (active.sum() + shrinkage)
            resting_rate = (np.asarray(binary[resting].sum(axis=0)).ravel() + shrinkage * prior) / (resting.sum() + shrinkage)
            offsets[(timepoint, donor_number)] = active_rate - resting_rate

    n_rows, n_peaks = 12, binary.shape[1]
    donor_delta = np.full((len(test_donors), n_rows, n_peaks), np.nan, dtype=np.float32)
    rest_rate = np.zeros((n_rows, n_peaks), dtype=np.float32)
    stim_rate = np.zeros((n_rows, n_peaks), dtype=np.float32)
    row = 0
    for cell_type in TYPES:
        for timepoint in ("t1", "t2", "t3"):
            resting_rates, stimulated_rates = [], []
            for d_idx, donor_number in enumerate(test_donors):
                donor = f"donor_{donor_number}"
                labels = cells["cell_type"].to_numpy()
                donors = cells["donor"].to_numpy()
                times = cells["timepoint"].to_numpy()
                rest = (donors == donor) & (times == "0") & (labels == cell_type)
                stim = (donors == donor) & (times == timepoint) & (labels == cell_type)
                if rest.sum() < 30 or stim.sum() < 30:
                    continue
                rest_values = np.asarray(binary[rest].mean(axis=0)).ravel()
                stim_values = np.asarray(binary[stim].mean(axis=0)).ravel()
                donor_delta[d_idx, row] = stim_values - rest_values - offsets[(timepoint, donor_number)]
                resting_rates.append(rest_values)
                stimulated_rates.append(stim_values)
            if len(resting_rates) < len(test_donors):
                raise ValueError(f"missing held-out test donor for {cell_type}/{timepoint}")
            rest_rate[row] = np.mean(resting_rates, axis=0)
            stim_rate[row] = np.mean(stimulated_rates, axis=0)
            row += 1
    delta = np.nanmean(donor_delta, axis=0).astype(np.float32)
    positive = np.nansum(donor_delta > 0, axis=0)
    negative = np.nansum(donor_delta < 0, axis=0)
    return {
        "delta": delta,
        "rest_rate": rest_rate,
        "stim_rate": stim_rate,
        "donor_delta": donor_delta,
        "significant_open": (delta >= 0.05) & (positive >= len(test_donors)),
        "significant_close": (delta <= -0.05) & (negative >= len(test_donors)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--atac-dir", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--jaspar", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--max-cells-per-group", type=int, default=180)
    parser.add_argument("--target-count", type=int, default=10_000)
    parser.add_argument("--max-genes", type=int, default=8_000)
    args = parser.parse_args()

    raw_dir, atac_dir = args.raw_dir.resolve(), args.atac_dir.resolve()
    task_dir, cache_dir = args.task_dir.resolve(), args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    public_dir = task_dir / "environment" / "data"
    hidden_dir = task_dir / "tests" / "hidden"
    evidence_dir = task_dir / ".build_cache" / "summary"
    for directory in (public_dir, hidden_dir, evidence_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    cells = pd.read_csv(atac_dir / "atac_cells.csv.gz", dtype=str)
    cells["atac_row"] = np.arange(len(cells))
    cells["barcode"] = cells["rds_cell_id"].map(normalize_barcode)
    control = cells["celltype_donor0"].str.strip().str.lower().eq("donor0")
    cells["donor_id"] = np.where(control, "ctrl", "donor_" + cells["donor"].str.extract(r"(\d+)", expand=False))
    cells["biological_timepoint"] = np.where(control, "0h", cells["timepoint"])
    cells["cell_type"] = cells["celltype"].map(broad_cell_type)
    if cells.duplicated(["dataset", "barcode"]).any():
        raise ValueError("dataset/barcode keys are not unique")
    # Two Seurat barcodes collide across libraries after removing the merge suffix.
    # They are not used for either modality.
    library_barcodes = {
        dataset: set(read_barcodes(raw_dir / f"{prefix}_barcodes.tsv.gz"))
        for _, _, dataset, prefix in LIBRARIES
    }
    aligned = [
        barcode in library_barcodes[dataset]
        for dataset, barcode in zip(cells["dataset"], cells["barcode"])
    ]
    dropped = int(len(cells) - sum(aligned))
    if dropped > 10:
        raise ValueError(f"{dropped} cells do not match their library barcodes")
    cells = cells.loc[aligned].reset_index(drop=True)
    print(f"Dropped {dropped} ambiguous cells before sampling", flush=True)
    peaks = pd.read_csv(atac_dir / "selected_peaks.tsv", sep="\t")
    # Peak draws consume the seed first, matching the scale test that kept
    # at least 200 significant openings per target row.
    peak_index = select_peaks(peaks, args.target_count, rng)
    cell_index = select_cells(cells, args.max_cells_per_group, rng)
    selected = cells.iloc[cell_index].reset_index(drop=True)
    selected_peaks = peaks.iloc[peak_index].reset_index(drop=True)
    peak_ids = [f"P{i + 1:05d}" for i in range(len(selected_peaks))]
    print(f"Sampled cells={len(selected):,}; target peaks={len(peak_ids):,}", flush=True)

    atac_cache = cache_dir / "sampled_atac.npz"
    if not atac_cache.exists():
        atac_rows = selected["atac_row"].to_numpy()
        atac = sparse.load_npz(atac_dir / "atac_counts.npz").tocsr()[atac_rows][:, peak_index]
        sparse.save_npz(atac_cache, atac, compressed=True)
        print(f"ATAC subset stored: {atac.shape}, nnz={atac.nnz:,}", flush=True)
        del atac
        gc.collect()

    genes = read_gene_table(raw_dir / "GSE282266_rest_set_1_features.tsv.gz")
    detected = np.zeros(len(genes), dtype=np.int64)
    covered = np.zeros(len(selected), dtype=bool)
    for _, _, dataset, prefix in LIBRARIES:
        rna_cache = cache_dir / f"{prefix}_rna.npz"
        if not rna_cache.exists():
            extract_library_rna(raw_dir, prefix, dataset, selected, genes["feature_id"], rna_cache)
        part_positions = np.load(rna_cache.with_suffix(".positions.npy"))
        covered[part_positions] = True
        rna = sparse.load_npz(rna_cache)
        binary = rna.copy()
        binary.data[:] = 1
        detected += np.asarray(binary.sum(axis=0)).ravel()
        del rna, binary
        gc.collect()
    if not covered.all():
        raise ValueError(f"{int((~covered).sum())} sampled cells were not found in RNA libraries")

    gene_index = select_genes(
        genes, selected_peaks, jaspar_names(args.jaspar), detected, len(selected), args.max_genes
    )
    selected_genes = genes.iloc[gene_index].reset_index(drop=True)
    print(f"Retained genes={len(selected_genes):,}", flush=True)

    pieces = []
    piece_positions = []
    for *_, prefix in LIBRARIES:
        part_positions = np.load(cache_dir / f"{prefix}_rna.positions.npy")
        pieces.append(sparse.load_npz(cache_dir / f"{prefix}_rna.npz")[:, gene_index])
        piece_positions.append(part_positions)
    rna = sparse.vstack(pieces, format="csr")
    all_positions = np.concatenate(piece_positions)
    reorder = np.argsort(all_positions)
    rna = rna[reorder]
    if not np.array_equal(all_positions[reorder], np.arange(len(selected))):
        raise ValueError("RNA rows do not align with sampled cells")
    del pieces
    gc.collect()

    selected["cell_id"] = [
        stable_cell_id(dataset, barcode)
        for dataset, barcode in zip(selected["dataset"], selected["barcode"])
    ]
    selected["donor"] = selected["donor_id"]
    selected["timepoint"] = selected["biological_timepoint"].map(TIMEPOINTS)
    is_resting = selected["timepoint"].to_numpy() == "0"
    is_ref_stim = (~is_resting) & selected["donor"].isin(("donor_1", "donor_2")).to_numpy()
    selected["group"] = np.where(
        is_resting,
        "resting_multiome",
        np.where(is_ref_stim, "reference_multiome", "stimulated_rna"),
    )
    batch_order = rng.permutation(sorted(selected["dataset"].unique()))
    selected["batch"] = selected["dataset"].map({
        dataset: f"batch_{i + 1:02d}" for i, dataset in enumerate(batch_order)
    })
    selected["source_dataset"] = selected["dataset"]

    atac = sparse.load_npz(atac_cache)
    rna_order = rng.permutation(len(selected))
    gene_ids = selected_genes["feature_id"].astype(str).to_numpy()
    ad.AnnData(
        X=rna[rna_order],
        obs=pd.DataFrame(index=selected.iloc[rna_order]["cell_id"].to_numpy()),
        var=pd.DataFrame(index=gene_ids),
    ).write_h5ad(public_dir / "rna.h5ad", compression="gzip")
    has_atac = is_resting | is_ref_stim
    atac_order = rng.permutation(int(has_atac.sum()))
    ad.AnnData(
        X=atac[has_atac][atac_order],
        obs=pd.DataFrame(index=selected.loc[has_atac].iloc[atac_order]["cell_id"].to_numpy()),
        var=pd.DataFrame(index=np.asarray(peak_ids)),
    ).write_h5ad(public_dir / "atac.h5ad", compression="gzip")

    public_cells = selected[["cell_id", "group", "donor", "batch", "timepoint"]].copy()
    public_cells.loc[is_ref_stim, "timepoint"] = "stimulated"
    public_cells.sample(
        frac=1, random_state=SEED
    ).to_csv(public_dir / "cells.csv", index=False)
    selected.loc[is_resting, ["cell_id", "cell_type"]].sample(
        frac=1, random_state=SEED + 1
    ).to_csv(public_dir / "resting_cell_types.csv", index=False)
    existing_gc = np.nan
    if (public_dir / "peaks.bed").exists():
        old_peaks = pd.read_csv(
            public_dir / "peaks.bed", sep="\t", header=None,
            names=["chrom", "start", "end", "peak_id", "gc"],
        )
        if len(old_peaks) == len(peak_ids) and np.isfinite(old_peaks["gc"]).all():
            existing_gc = old_peaks["gc"].to_numpy()
    pd.DataFrame({
        "chrom": selected_peaks["chrom"], "start": selected_peaks["start"],
        "end": selected_peaks["end"], "peak_id": peak_ids, "gc": existing_gc,
    }).to_csv(public_dir / "peaks.bed", sep="\t", header=False, index=False, na_rep="nan")
    (public_dir / "target_peaks.txt").write_text("\n".join(peak_ids) + "\n", encoding="utf-8")
    selected_genes.assign(strand=".")[["chrom", "start", "end", "feature_id", "strand"]].to_csv(
        public_dir / "genes.bed", sep="\t", header=False, index=False
    )
    targets = pd.DataFrame([
        {"row_id": f"R{i + 1:02d}", "cell_type": cell_type, "timepoint": timepoint}
        for i, (cell_type, timepoint) in enumerate(
            (cell_type, timepoint) for cell_type in TYPES for timepoint in ("t1", "t2", "t3")
        )
    ])
    targets.to_csv(public_dir / "targets.tsv", sep="\t", index=False)
    verifier_public_dir = task_dir / "tests" / "public_data"
    verifier_public_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cells.csv", "targets.tsv", "target_peaks.txt"):
        (verifier_public_dir / name).write_bytes((public_dir / name).read_bytes())
    selected.loc[selected["group"] == "stimulated_rna", ["cell_id", "cell_type"]].sample(
        frac=1, random_state=SEED + 2
    ).to_csv(hidden_dir / "reference_annotations.csv", index=False)

    truth = donor_paired_truth(selected, atac)
    np.savez_compressed(hidden_dir / "truth_core.npz", **truth)
    summary = {
        "cells": int(len(selected)),
        "resting_cells": int(is_resting.sum()),
        "reference_multiome_cells": int(is_ref_stim.sum()),
        "stimulated_rna_cells": int((selected["group"] == "stimulated_rna").sum()),
        "genes": int(len(selected_genes)),
        "target_peaks": int(len(peak_ids)),
        "minimum_significant_open": int(truth["significant_open"].sum(axis=1).min()),
        "median_significant_open": int(np.median(truth["significant_open"].sum(axis=1))),
        "max_cells_per_group": args.max_cells_per_group,
    }
    (evidence_dir / "lightweight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
