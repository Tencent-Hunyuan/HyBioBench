#!/usr/bin/env python3
"""Materialize external benchmark data assets before building task Docker images.

Downloads open-licensed large assets from GitHub Releases (reassembling split
archives with per-part and whole-file SHA-256 verification) and official
third-party model repositories using only the Python standard library.

Usage:
    python3 scripts/fetch_data.py --list
    python3 scripts/fetch_data.py --task genome-amr-prediction
    python3 scripts/fetch_data.py --task protein-complex-quality-estimation
    python3 scripts/fetch_data.py --local-release-dir /path/to/data-v1.0
    python3 scripts/fetch_data.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GITHUB_REPO = "Tencent-Hunyuan/HyBioBench"
DEFAULT_RELEASE_TAG = "data-v1.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_manifests() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted((ROOT / "tasks").glob("*/*/environment/data/DATA_MANIFEST.json")):
        task_name = p.parents[2].name
        out[task_name] = p
    return out


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".downloading")
    req = urllib.request.Request(url, headers={"User-Agent": "hybiobench-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        next_report = 128 * 1024 * 1024
        while True:
            buf = resp.read(4 * 1024 * 1024)
            if not buf:
                break
            fh.write(buf)
            done += len(buf)
            if total and done >= next_report:
                print(f"    {dest.name}: {done / 1e6:.1f} / {total / 1e6:.1f} MB ({100.0 * done / total:.1f}%)", flush=True)
                next_report += 128 * 1024 * 1024
    tmp.replace(dest)


def safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"Refusing symlink in archive: {member.name}")
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
                raise RuntimeError(f"Refusing path traversal in archive: {member.name}")
        tf.extractall(dest_dir)


def materialize_file(
    entry: dict,
    dest: Path,
    cache_dir: Path,
    github_repo: str,
    release_tag: str,
    local_release_dir: Path | None,
) -> bool:
    want_sha = entry.get("sha256", "")
    direct_url = entry.get("direct_url", "")
    parts = entry.get("parts", [])

    if direct_url:
        print(f"  [fetch] {direct_url} -> {dest.name}", flush=True)
        download_url(direct_url, dest)
        if want_sha and sha256_file(dest) != want_sha:
            dest.unlink(missing_ok=True)
            print(f"  [error] SHA-256 verification failed for {dest.name}", file=sys.stderr)
            return False
        return True

    if not parts:
        print(f"  [error] manifest entry missing parts and direct_url: {entry}", file=sys.stderr)
        return False

    base_url = f"https://github.com/{github_repo}/releases/download/{release_tag}"

    # Single-asset file (no splitting required)
    if len(parts) == 1:
        part = parts[0]
        asset = part["asset"]
        part_sha = part.get("sha256", want_sha)
        if local_release_dir is not None:
            src_local = local_release_dir / asset
            if not src_local.is_file():
                print(f"  [error] missing in --local-release-dir: {src_local}", file=sys.stderr)
                return False
            if part_sha and sha256_file(src_local) != part_sha:
                print(f"  [error] SHA-256 mismatch for {src_local}", file=sys.stderr)
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_local, dest)
            print(f"  [copy] {asset} -> {dest.name}", flush=True)
            return True

        url = f"{base_url}/{asset}"
        print(f"  [fetch] {url}", flush=True)
        download_url(url, dest)
        if part_sha and sha256_file(dest) != part_sha:
            dest.unlink(missing_ok=True)
            print(f"  [error] SHA-256 verification failed for {asset}", file=sys.stderr)
            return False
        return True

    # Multi-part split archive (>1.8 GiB): fetch/verify each part, reassemble, verify whole SHA-256
    part_paths: list[Path] = []
    downloaded_parts: list[Path] = []
    for part in parts:
        asset = part["asset"]
        part_sha = part.get("sha256", "")
        if local_release_dir is not None:
            p_path = local_release_dir / asset
            if not p_path.is_file():
                print(f"  [error] missing part in --local-release-dir: {p_path}", file=sys.stderr)
                return False
            if part_sha and sha256_file(p_path) != part_sha:
                print(f"  [error] SHA-256 mismatch for {p_path}", file=sys.stderr)
                return False
            part_paths.append(p_path)
            continue

        cached = cache_dir / asset
        if cached.is_file() and (not part_sha or sha256_file(cached) == part_sha):
            print(f"  [cached] {asset}", flush=True)
            part_paths.append(cached)
            downloaded_parts.append(cached)
            continue

        url = f"{base_url}/{asset}"
        print(f"  [fetch] {url}", flush=True)
        download_url(url, cached)
        if part_sha and sha256_file(cached) != part_sha:
            cached.unlink(missing_ok=True)
            print(f"  [error] SHA-256 verification failed for part {asset}", file=sys.stderr)
            return False
        part_paths.append(cached)
        downloaded_parts.append(cached)

    print(f"  [assemble] {len(part_paths)} parts -> {dest.name}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dest.with_suffix(dest.suffix + ".assembling")
    whole_h = hashlib.sha256()
    with tmp_out.open("wb") as out:
        for p_path in part_paths:
            with p_path.open("rb") as inp:
                while True:
                    buf = inp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    whole_h.update(buf)
    if want_sha and whole_h.hexdigest() != want_sha:
        tmp_out.unlink(missing_ok=True)
        print(f"  [error] reassembled SHA-256 mismatch for {dest.name}", file=sys.stderr)
        return False
    tmp_out.replace(dest)
    for dp in downloaded_parts:
        dp.unlink(missing_ok=True)
    return True


def process_task(
    task: str,
    manifest_path: Path,
    github_repo: str,
    release_tag: str,
    local_release_dir: Path | None,
    verify_only: bool,
) -> int:
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    hosting = meta.get("hosting", "github_release")
    task_root = manifest_path.parents[2]
    print(f"[{task}] hosting={hosting} files={len(meta.get('files', []))}")

    if hosting == "build_script":
        print(f"  Built locally from original source ({meta.get('data_license')}).")
        helper = next(
            (task_root / name for name in ("prepare_data.py", "prepare_papers.py") if (task_root / name).is_file()),
            None,
        )
        if helper is not None:
            extra = " --casf2016-dir /path/to/CASF-2016" if (task == "protein-ligand-affinity-ranking" and not verify_only) else ""
            print(f"  Run: python3 {helper.relative_to(ROOT)}" + (" --verify-only" if verify_only else extra))
        else:
            print(f"  See {task_root.relative_to(ROOT)}/DATA_LICENSE.md for download instructions.")
        return 0

    tag = release_tag or meta.get("release_tag") or DEFAULT_RELEASE_TAG
    repo = github_repo or meta.get("github_repo") or DEFAULT_GITHUB_REPO
    cache_dir = task_root / ".fetch_cache"
    ok = True

    for entry in meta.get("files", []):
        want_sha = entry.get("sha256", "")
        extract_to = entry.get("extract_to", "")
        verify_marker = entry.get("verify_marker", "")
        rel_path = entry.get("local_path", "")

        # Archive entries extracted into a directory
        if extract_to:
            marker_path = task_root / verify_marker if verify_marker else None
            if marker_path and marker_path.exists():
                print(f"  [ok] extracted ({verify_marker})")
                continue
            if verify_only:
                print(f"  [missing] archive -> extract to {extract_to}")
                ok = False
                continue
            archive_name = entry.get("archive_name") or (entry["parts"][0]["asset"] if entry.get("parts") else "archive.tar")
            tmp_archive = cache_dir / archive_name
            if not materialize_file(entry, tmp_archive, cache_dir, repo, tag, local_release_dir):
                ok = False
                continue
            print(f"  [extract] {tmp_archive.name} -> {extract_to}", flush=True)
            safe_extract_tar(tmp_archive, task_root / extract_to)
            tmp_archive.unlink(missing_ok=True)
            continue

        # Direct file placement
        dest = task_root / rel_path
        if dest.is_file():
            got = sha256_file(dest)
            if not want_sha or got == want_sha:
                print(f"  [ok] {rel_path}")
                continue
            print(f"  [mismatch] {rel_path}: got {got[:12]}, expected {want_sha[:12]}")
            if verify_only:
                ok = False
                continue
        elif verify_only:
            print(f"  [missing] {rel_path}")
            ok = False
            continue

        if not materialize_file(entry, dest, cache_dir, repo, tag, local_release_dir):
            ok = False

    if cache_dir.is_dir() and not any(cache_dir.iterdir()):
        cache_dir.rmdir()
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch external HyBioBench task datasets from GitHub Releases.")
    ap.add_argument("--list", action="store_true", help="List tasks with external data manifests.")
    ap.add_argument("--task", action="append", help="Specific task ID(s) to fetch (default: all).")
    ap.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO, help="GitHub repository hosting release assets.")
    ap.add_argument("--release-tag", default=DEFAULT_RELEASE_TAG, help="GitHub Release tag (default: data-v1.0).")
    ap.add_argument("--local-release-dir", type=Path, default=None, help="Optional local directory containing staged release assets for offline testing.")
    ap.add_argument("--verify-only", action="store_true", help="Verify local files without downloading.")
    args = ap.parse_args()

    manifests = discover_manifests()
    if args.list:
        for t, p in manifests.items():
            m = json.loads(p.read_text(encoding="utf-8"))
            print(f"{t:<42} hosting={m.get('hosting'):<15} files={len(m.get('files', [])):<2} size={m.get('full_data_size')}")
        return 0

    selected = args.task or list(manifests.keys())
    rc = 0
    for t in selected:
        if t not in manifests:
            print(f"No external data manifest for task: {t}", file=sys.stderr)
            rc = 1
            continue
        rc |= process_task(t, manifests[t], args.github_repo, args.release_tag, args.local_release_dir, args.verify_only)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
