#!/usr/bin/env python3
"""Validate the public PP1/BS4 evidence-review contract."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = next((p for p in (ROOT / "data", ROOT / "app" / "data", ROOT / "environment" / "data") if p.is_dir()), ROOT / "data")
FAMILIES = ("PP1", "BS4")
STRENGTHS = ("Supporting", "Moderate", "Strong")
STATUSES = {"met", "not_met", "insufficient_information", "conflicting_evidence"}
COUNTS = ("affected_family", "segregated_count", "informative_segregations", "informative_meioses")

def fail(message: str) -> None:
    raise SystemExit(message)

def code_for(family: str, strength: str) -> str:
    if family == "PP1":
        return "PP1" if strength == "Supporting" else f"PP1_{strength}"
    return "BS4" if strength == "Strong" else f"BS4_{strength}"

def check_decision(value: object, family: str) -> None:
    if not isinstance(value, dict) or set(value) != {"status", "strength", "code"}:
        fail(f"{family}: expected exactly status/strength/code")
    if value["status"] not in STATUSES:
        fail(f"{family}: invalid status")
    if value["status"] == "met":
        if value["strength"] not in STRENGTHS or value["code"] != code_for(family, value["strength"]):
            fail(f"{family}: inconsistent met decision")
    elif value["strength"] is not None or value["code"] is not None:
        fail(f"{family}: non-met decisions require null strength/code")

def main() -> int:
    if len(sys.argv) != 2:
        fail("usage: schema_check.py RESULTS_DIR")
    result_dir = Path(sys.argv[1])
    with (DATA / "variants.tsv").open(encoding="utf-8", newline="") as stream:
        public = list(csv.DictReader(stream, delimiter="\t"))
    ids = {row["case_id"] for row in public}
    by_id = {row["case_id"]: row for row in public}
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    pages = {Path(row["file"]).name: row["pages"] for row in manifest["papers"]}

    def load(name: str) -> object:
        path = result_dir / name
        if path.is_symlink() or not path.is_file():
            fail(f"missing or unsafe {name}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            fail(f"invalid {name}: {error}")

    answers = load("answers.json")
    if answers.get("schema_version") != "1.0":
        fail("schema_version must be 1.0")
    ar = answers.get("answers")
    if not isinstance(ar, list):
        fail("answers must be a list")
    aidx = {row.get("case_id"): row for row in ar if isinstance(row, dict)}
    if set(aidx) != ids or len(aidx) != len(ar):
        fail("case IDs must cover input exactly once")
    for case_id in ids:
        row = aidx[case_id]
        if set(row) != {"case_id", *FAMILIES, *COUNTS}:
            fail(f"{case_id}: answer keys mismatch")
        for field in COUNTS:
            value = row[field]
            if value is not None and (type(value) is not int or value < 0):
                fail(f"{case_id}: invalid {field}")
        for family in FAMILIES:
            check_decision(row[family], family)
        if row["PP1"]["status"] == "met" and row["BS4"]["status"] == "met":
            fail(f"{case_id}: PP1 and BS4 cannot both have status 'met' on the same variant-paper case; use 'conflicting_evidence' when families conflict")

    if (result_dir / "review.json").is_file():
        reviews = load("review.json")
        if reviews.get("schema_version") != "1.0":
            fail("review.json schema_version must be 1.0")
        rr = reviews.get("reviews")
        if not isinstance(rr, list):
            fail("reviews must be a list")
        ridx = {row.get("case_id"): row for row in rr if isinstance(row, dict)}
        if set(ridx) != ids or len(ridx) != len(rr):
            fail("review case IDs must cover input exactly once")
        for case_id in ids:
            review = ridx[case_id]
            if review.get("manual_verification") is not False or not isinstance(review.get("summary"), str) or not review["summary"].strip():
                fail(f"{case_id}: invalid summary/manual_verification")
            for key in ("figures", "limitations"):
                if not isinstance(review.get(key), list) or any(not isinstance(x, str) for x in review[key]):
                    fail(f"{case_id}: {key} must be strings")
            for key in ("individuals", "families", "events"):
                if not isinstance(review.get(key), list) or any(not isinstance(x, dict) for x in review[key]):
                    fail(f"{case_id}: {key} must be objects")
            paper = Path(by_id[case_id]["paper_path"]).name
            max_page = pages.get(paper)
            if not isinstance(max_page, int):
                fail(f"{case_id}: paper missing from manifest")
            sources = review.get("sources")
            if not isinstance(sources, list) or not sources:
                fail(f"{case_id}: at least one source is required")
            seen = set()
            for source in sources:
                if not isinstance(source, dict) or any(not isinstance(source.get(k), str) or not source[k].strip() for k in ("source_id", "location", "quote")):
                    fail(f"{case_id}: invalid source")
                if source["source_id"] in seen:
                    fail(f"{case_id}: duplicate source_id")
                seen.add(source["source_id"])
                if type(source.get("pdf_page")) is not int or not 1 <= source["pdf_page"] <= max_page:
                    fail(f"{case_id}: invalid source page")

    print(json.dumps({"valid": True, "cases": len(ids)}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
