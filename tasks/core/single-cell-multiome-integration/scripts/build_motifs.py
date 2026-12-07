#!/usr/bin/env python3
"""Scan JASPAR motifs in target peaks and construct hidden motif truth."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from twobitreader import TwoBitFile


BASES = np.asarray(list("ACGT"))
COMPLEMENT = str.maketrans("ACGT", "TGCA")
SEQUENCES: list[str] = []


def parse_jaspar(path: Path) -> list[dict]:
    motifs: list[dict] = []
    current: dict | None = None
    row_pattern = re.compile(r"^([ACGT])\s*\[\s*(.*?)\s*\]\s*$")
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith(">"):
            if current is not None:
                motifs.append(current)
            fields = line[1:].split(maxsplit=1)
            current = {
                "matrix_id": fields[0],
                "tf_name": fields[1] if len(fields) > 1 else fields[0],
                "pfm": {},
            }
        else:
            match = row_pattern.match(line)
            if match and current is not None:
                current["pfm"][match.group(1)] = np.asarray(
                    [float(value) for value in match.group(2).split()]
                )
    if current is not None:
        motifs.append(current)
    return [motif for motif in motifs if set(motif["pfm"]) == set(BASES)]


def pfm_to_regex(pfm: dict[str, np.ndarray]) -> str:
    counts = np.vstack([pfm[base] for base in BASES]) + 0.5
    probabilities = counts / counts.sum(axis=0, keepdims=True)
    information = 2.0 + np.sum(
        probabilities * np.log2(np.maximum(probabilities, 1e-12)), axis=0
    )
    informative = np.flatnonzero(information >= 0.20)
    if len(informative):
        counts = counts[:, informative[0] : informative[-1] + 1]
        probabilities = probabilities[:, informative[0] : informative[-1] + 1]
    tokens = []
    for column in range(counts.shape[1]):
        maximum = probabilities[:, column].max()
        allowed = BASES[
            (probabilities[:, column] >= maximum * 0.35)
            & (probabilities[:, column] >= 0.08)
        ]
        if len(allowed) == 1:
            tokens.append(str(allowed[0]))
        elif len(allowed) == 4:
            tokens.append("[ACGT]")
        else:
            tokens.append("[" + "".join(allowed.tolist()) + "]")
    return "".join(tokens)


def reverse_complement_regex(pattern: str) -> str:
    tokens = re.findall(r"\[[ACGT]+\]|[ACGT]", pattern)
    reverse = []
    for token in reversed(tokens):
        if token.startswith("["):
            bases = sorted(set(token[1:-1].translate(COMPLEMENT)))
            reverse.append("[" + "".join(bases) + "]")
        else:
            reverse.append(token.translate(COMPLEMENT))
    return "".join(reverse)


def scan_one(item: tuple[int, str]) -> tuple[int, np.ndarray]:
    motif_index, pattern = item
    reverse = reverse_complement_regex(pattern)
    matcher = re.compile(f"(?:{pattern}|{reverse})")
    matches = np.fromiter(
        (index for index, sequence in enumerate(SEQUENCES) if matcher.search(sequence)),
        dtype=np.int32,
    )
    return motif_index, matches


def infer_family(tf_name: str) -> str:
    name = tf_name.upper()
    rules = (
        (("FOS", "JUN", "BATF", "ATF"), "bZIP / AP-1"),
        (("NFKB", "REL"), "Rel homology region factors"),
        (("NFAT",), "NFAT-related factors"),
        (("STAT",), "STAT factors"),
        (("IRF",), "Interferon-regulatory factors"),
        (("KLF", "SP1", "SP2", "SP3", "SP4"), "C2H2 zinc finger / KLF-SP"),
        (("FOX",), "Forkhead box factors"),
        (("TCF", "LEF"), "TCF-LEF factors"),
        (("RUNX",), "Runt domain factors"),
        (("GATA",), "GATA zinc finger factors"),
        (("EGR",), "EGR zinc finger factors"),
        (("NR4A",), "NR4A nuclear receptors"),
        (("ETS", "ELF", "ERG", "FLI", "GABP"), "ETS domain factors"),
        (("HOX", "POU", "PAX", "NKX", "DLX"), "Homeodomain factors"),
    )
    for prefixes, family in rules:
        if any(token in name for token in prefixes):
            return family
    return f"Other / {tf_name.split('::')[0]}"


def fetch_family(motif: dict) -> tuple[str, str]:
    matrix_id = motif["matrix_id"]
    try:
        with urllib.request.urlopen(
            f"https://jaspar.elixir.no/api/v1/matrix/{matrix_id}/", timeout=30
        ) as response:
            payload = json.load(response)
        family = payload.get("family") or payload.get("class") or ["Unclassified"]
        return matrix_id, " / ".join(str(value) for value in family)
    except Exception:
        return matrix_id, infer_family(motif["tf_name"])


def matched_background_z(
    delta: np.ndarray,
    matches: sparse.csc_matrix,
    gc: np.ndarray,
    rest_rate: np.ndarray,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gc_bin = np.clip(np.digitize(gc, np.quantile(gc, [0.2, 0.4, 0.6, 0.8])), 0, 4)
    truth = np.zeros((delta.shape[0], matches.shape[1]), dtype=np.float32)
    for motif_index in range(matches.shape[1]):
        hit = matches.indices[matches.indptr[motif_index] : matches.indptr[motif_index + 1]]
        if len(hit) < 5:
            continue
        non_hit = np.ones(delta.shape[1], dtype=bool)
        non_hit[hit] = False
        for row in range(delta.shape[0]):
            rate_bin = np.digitize(rest_rate[row], [0.01, 0.05, 0.20])
            joint_bin = gc_bin * 4 + rate_bin
            pools = {
                value: np.flatnonzero((joint_bin == value) & non_hit)
                for value in np.unique(joint_bin)
            }
            fallback = np.flatnonzero(non_hit)
            backgrounds = []
            for _ in range(50):
                sampled = []
                for value, count in zip(
                    *np.unique(joint_bin[hit], return_counts=True)
                ):
                    pool = pools.get(int(value), np.empty(0, dtype=np.int64))
                    if len(pool) == 0:
                        pool = fallback
                    sampled.extend(
                        rng.choice(pool, size=int(count), replace=len(pool) < count)
                    )
                backgrounds.append(delta[row, np.asarray(sampled)].mean())
            backgrounds = np.asarray(backgrounds)
            denominator = max(backgrounds.std(ddof=1), 1e-4)
            truth[row, motif_index] = (
                delta[row, hit].mean() - backgrounds.mean()
            ) / denominator
    return truth


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--jaspar", type=Path, required=True)
    parser.add_argument("--genome-2bit", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-prevalence", type=float, default=0.005)
    parser.add_argument("--max-prevalence", type=float, default=0.80)
    parser.add_argument("--recompute-truth-only", action="store_true")
    args = parser.parse_args()

    task_dir = args.task_dir.resolve()
    public_dir = task_dir / "environment" / "data"
    verifier_public_dir = task_dir / "tests" / "public_data"
    hidden_dir = task_dir / "tests" / "hidden"
    evidence_dir = task_dir / ".build_cache" / "summary"
    verifier_public_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    peaks = pd.read_csv(
        public_dir / "peaks.bed",
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "peak_id", "gc"],
    )
    if args.recompute_truth_only and (public_dir / "motif_matches.h5ad").exists() and np.isfinite(peaks["gc"]).all():
        gc = peaks["gc"].to_numpy(dtype=np.float64)
        matrix = ad.read_h5ad(public_dir / "motif_matches.h5ad").X.tocsc()
        shutil.copy2(public_dir / "motifs.tsv", verifier_public_dir / "motifs.tsv")
        core = np.load(hidden_dir / "truth_core.npz")
        motif_z = matched_background_z(
            core["delta"].astype(np.float64),
            matrix,
            gc,
            core["rest_rate"].astype(np.float64),
            seed=2024,
        )
        np.savez_compressed(
            hidden_dir / "truth.npz",
            delta=core["delta"],
            rest_rate=core["rest_rate"],
            stim_rate=core["stim_rate"],
            donor_delta=core["donor_delta"],
            significant_open=core["significant_open"],
            significant_close=core["significant_close"],
            motif_z=motif_z,
        )
        print("Recomputed truth.npz motif_z from existing motif_matches.h5ad", flush=True)
        return 0
    genome = TwoBitFile(str(args.genome_2bit.resolve()))
    global SEQUENCES
    SEQUENCES = [
        str(genome[row.chrom][int(row.start) : int(row.end)]).upper()
        for row in peaks.itertuples(index=False)
    ]
    valid_base_counts = np.asarray([
        sum(base in "ACGT" for base in sequence) for sequence in SEQUENCES
    ])
    gc = np.asarray([
        (sequence.count("G") + sequence.count("C")) / max(valid, 1)
        for sequence, valid in zip(SEQUENCES, valid_base_counts)
    ])
    peaks["gc"] = gc
    peaks.to_csv(public_dir / "peaks.bed", sep="\t", header=False, index=False)

    motifs = parse_jaspar(args.jaspar)
    patterns = [pfm_to_regex(motif["pfm"]) for motif in motifs]
    print(f"Scanning {len(patterns)} JASPAR motifs across {len(SEQUENCES)} peaks")
    rows, cols = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for motif_index, matched_peaks in executor.map(
            scan_one, enumerate(patterns), chunksize=1
        ):
            rows.extend(matched_peaks.tolist())
            cols.extend([motif_index] * len(matched_peaks))
    matrix = sparse.csc_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(len(peaks), len(motifs)),
    )
    prevalence = np.asarray((matrix > 0).mean(axis=0)).ravel()
    keep = (prevalence >= args.min_prevalence) & (prevalence <= args.max_prevalence)
    matrix = matrix[:, keep]
    motifs = [motif for motif, retain in zip(motifs, keep) if retain]
    prevalence = prevalence[keep]
    print(f"Retained {len(motifs)} informative motifs")

    with ThreadPoolExecutor(max_workers=min(24, args.workers * 3)) as executor:
        families = dict(executor.map(fetch_family, motifs))
    rng = np.random.default_rng(2024)
    order = rng.permutation(len(motifs))
    matrix = matrix[:, order]
    motifs = [motifs[index] for index in order]
    prevalence = prevalence[order]
    motif_ids = [f"M{i + 1:04d}" for i in range(len(motifs))]
    motif_frame = pd.DataFrame({
        "motif_id": motif_ids,
        "tf_name": [motif["tf_name"] for motif in motifs],
        "tf_family": [
            families.get(motif["matrix_id"], "Unclassified") for motif in motifs
        ],
    })
    motif_frame.to_csv(public_dir / "motifs.tsv", sep="\t", index=False)
    motif_adata = ad.AnnData(
        X=matrix.tocsr(),
        obs=pd.DataFrame(index=peaks["peak_id"].astype(str)),
        var=pd.DataFrame(index=np.asarray(motif_ids)),
    )
    motif_adata.write_h5ad(public_dir / "motif_matches.h5ad", compression="gzip")
    shutil.copy2(public_dir / "motifs.tsv", verifier_public_dir / "motifs.tsv")

    core = np.load(hidden_dir / "truth_core.npz")
    motif_z = matched_background_z(
        core["delta"].astype(np.float64),
        matrix,
        gc,
        core["rest_rate"].astype(np.float64),
        seed=2024,
    )
    np.savez_compressed(
        hidden_dir / "truth.npz",
        delta=core["delta"],
        rest_rate=core["rest_rate"],
        stim_rate=core["stim_rate"],
        donor_delta=core["donor_delta"],
        significant_open=core["significant_open"],
        significant_close=core["significant_close"],
        motif_z=motif_z,
    )
    (evidence_dir / "motif_summary.json").write_text(
        json.dumps({
            "jaspar_input_profiles": int(len(keep)),
            "retained_profiles": int(len(motifs)),
            "minimum_prevalence": args.min_prevalence,
            "maximum_prevalence": args.max_prevalence,
            "prevalence_quantiles": np.quantile(
                prevalence, [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
        }, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
