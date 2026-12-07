#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser

SCHEMA_VERSION = 1
GRAPH_CUTOFF = 10.0
MIN_PATCH_SIZE = 4
MAX_PATCH_SIZE = 20
MAX_CANDIDATES = 3
MAX_PAIRWISE_JACCARD = 0.35
MAX_TOTAL_UNIQUE_RESIDUES = 50


def load_targets(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return sorted(csv.DictReader(handle), key=lambda r: r["target_id"])


def load_surface_graphs(
    data_dir: Path, targets: list[dict[str, str]]
) -> tuple[dict[str, set[int]], dict[str, dict[int, set[int]]]]:
    rows_by_target: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with (data_dir / "surface_residues.csv").open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows_by_target[row["target_id"]].append(
                (int(row["residue_index"]), str(row["pdb_residue_id"]).strip())
            )
    parser = PDBParser(QUIET=True)
    surface_sets: dict[str, set[int]] = {}
    graphs: dict[str, dict[int, set[int]]] = {}
    for row in targets:
        tid = row["target_id"]
        chain_id = row["antigen_chain"]
        structure = parser.get_structure(tid, str(data_dir / row["structure_path"]))
        model = next(structure.get_models())
        chain = model[chain_id] if chain_id in model else next(model.get_chains())
        res_map = {
            f"{res.id[1]}{res.id[2].strip()}": np.asarray(res["CA"].coord, dtype=float)
            for res in chain.get_residues()
            if res.id[0] == " " and "CA" in res
        }
        items = sorted(rows_by_target[tid], key=lambda x: x[0])
        indices = [idx for idx, _ in items]
        coords = np.asarray([res_map[pdb_id] for _, pdb_id in items], dtype=float)
        surface_sets[tid] = set(indices)
        adj: dict[int, set[int]] = {idx: set() for idx in indices}
        if len(indices) > 1:
            dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
            for i, u in enumerate(indices):
                for j, v in enumerate(indices):
                    if i != j and float(dmat[i, j]) <= GRAPH_CUTOFF + 1e-6:
                        adj[u].add(v)
        graphs[tid] = adj
    return surface_sets, graphs


def is_connected(nodes: set[int], graph: dict[int, set[int]]) -> bool:
    start = next(iter(nodes))
    visited = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in graph.get(cur, ()):
            if nxt in nodes and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == len(nodes)


def jaccard(a: set[int], b: set[int]) -> float:
    union = len(a | b)
    return 0.0 if union == 0 else len(a & b) / union


def validate(predictions_path: Path, data_dir: Path) -> list[str]:
    if not predictions_path.exists():
        return [f"Missing predictions file: {predictions_path}"]
    try:
        payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON: {exc}"]
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        return [f"schema_version must be {SCHEMA_VERSION}"]
    raw_targets = payload.get("targets")
    if not isinstance(raw_targets, dict):
        return ["targets must be a mapping"]

    targets = load_targets(data_dir / "targets.csv")
    surface_sets, graphs = load_surface_graphs(data_dir, targets)
    errors: list[str] = []
    for row in targets:
        tid = row["target_id"]
        if tid not in raw_targets:
            errors.append(f"{tid}: missing in targets")
            continue
        cands = raw_targets[tid]
        if not isinstance(cands, list) or not (1 <= len(cands) <= MAX_CANDIDATES):
            errors.append(f"{tid}: expected 1..{MAX_CANDIDATES} candidates")
            continue
        parsed: list[tuple[float, int, set[int]]] = []
        for idx, item in enumerate(cands):
            if not isinstance(item, dict):
                errors.append(f"{tid}[{idx}]: not an object")
                continue
            if "confidence" not in item:
                errors.append(f"{tid}[{idx}]: missing confidence")
                continue
            conf = item["confidence"]
            if (
                isinstance(conf, bool)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
                or not (0.0 <= float(conf) <= 1.0)
            ):
                errors.append(f"{tid}[{idx}]: invalid confidence")
                continue
            res = item.get("residue_indices")
            if not isinstance(res, list) or not res or any(isinstance(r, bool) or not isinstance(r, int) for r in res):
                errors.append(f"{tid}[{idx}]: invalid residue_indices")
                continue
            if len(set(res)) != len(res):
                errors.append(f"{tid}[{idx}]: duplicate residue_indices")
                continue
            rset = set(res)
            if not (MIN_PATCH_SIZE <= len(rset) <= MAX_PATCH_SIZE):
                errors.append(f"{tid}[{idx}]: size {len(rset)} outside [{MIN_PATCH_SIZE}, {MAX_PATCH_SIZE}]")
                continue
            if not rset.issubset(surface_sets[tid]):
                errors.append(f"{tid}[{idx}]: non-surface residues predicted")
                continue
            if not is_connected(rset, graphs[tid]):
                errors.append(f"{tid}[{idx}]: disconnected patch on 10A surface graph")
                continue
            parsed.append((float(conf), idx, rset))

        parsed.sort(key=lambda x: (-x[0], x[1]))
        accepted: list[set[int]] = []
        union_set: set[int] = set()
        for _conf, idx, rset in parsed:
            if any(jaccard(rset, prev) > MAX_PAIRWISE_JACCARD + 1e-9 for prev in accepted):
                errors.append(f"{tid}[{idx}]: pairwise Jaccard > {MAX_PAIRWISE_JACCARD}")
                continue
            if len(union_set | rset) > MAX_TOTAL_UNIQUE_RESIDUES:
                errors.append(f"{tid}[{idx}]: total unique residues > {MAX_TOTAL_UNIQUE_RESIDUES}")
                continue
            accepted.append(rset)
            union_set |= rset
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate epitope predictions against a dataset directory.")
    parser.add_argument("--predictions", type=Path, default=Path("/app/output/predictions.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("/app/data/dev"))
    args = parser.parse_args()

    errors = validate(args.predictions, args.data_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"VALID: {args.predictions} passed all structural and schema checks against {args.data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
