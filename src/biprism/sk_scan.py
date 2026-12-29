"""PRE-MIS-008 Stage 0: which NQ-Open rows has no earlier study used? CPU only, write-once.

    python -m biprism.sk_scan --lab-root <lab-root> [--repo-root <clone>]

It scans every text file of the lab's experiments, workspace and docs folders, and the clone if
given, for ``nqopen-NNNNN`` ids. This is wider than the earlier scans on purpose: an id that
appears anywhere counts as used. A file that names most of the table is reported and not counted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from biprism.mis4_stage1_draw import ID_PATTERN, _walk
from biprism.nqopen import usable_ids
from biprism.sk_data import NQ_SHA256, load_nqopen

FULL_TABLE_LIMIT = 60_000
NEEDED_SQ123 = 3_000
NEEDED_SQ4 = 16_000
OUTPUT = Path("experiments") / "Splits" / "mis8-exclusion-scan.json"


def scan_folder(base: Path) -> tuple[set[str], int, list[str]]:
    ids: set[str] = set()
    files, skipped = 0, []
    if not base.is_dir():
        return ids, files, skipped
    for path in _walk(base):
        if path.name.startswith("mis8-"):
            continue  # this study's own outputs
        files += 1
        found = set(ID_PATTERN.findall(path.read_text(encoding="utf-8", errors="replace")))
        if len(found) > FULL_TABLE_LIMIT:
            skipped.append(str(path))
            continue
        ids |= found
    return ids, files, skipped


def summarize(rows: list[dict], used: set[str]) -> dict:
    unique, dropped = usable_ids(rows)
    unused = sorted(set(unique) - used)
    return {
        "table_rows": len(rows),
        "rows_dropped_repeated_question": dropped,
        "used_ids": len(used),
        "eligible_unused": len(unused),
        "enough_for_sq123": len(unused) >= NEEDED_SQ123,
        "enough_for_sq123_and_full_sq4_draw": len(unused) >= NEEDED_SQ123 + NEEDED_SQ4,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path)
    args = parser.parse_args(argv)
    out = args.lab_root / OUTPUT
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    bases = {name: args.lab_root / name for name in ("experiments", "workspace", "docs")}
    if args.repo_root:
        bases["clone"] = args.repo_root
    if not bases["experiments"].is_dir():
        raise SystemExit("no experiments folder under --lab-root: wrong folder?")
    used: set[str] = set()
    sources = {}
    for name, base in bases.items():
        ids, files, skipped = scan_folder(base)
        used |= ids
        sources[name] = {"files": files, "ids": len(ids), "skipped_full_tables": skipped}
    payload = {"study": "PRE-MIS-008", "table_sha256": NQ_SHA256, "sources": sources}
    payload |= summarize(load_nqopen(args.lab_root), used)
    payload["used"] = sorted(used)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
    print(json.dumps({k: v for k, v in payload.items() if k != "used"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
