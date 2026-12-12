"""PRE-GEN-001: list the SHA-256 of every file the freeze tag covers (CPU, no model).

python pre-gen-001-freeze-manifest.py REPO_ROOT LAB_ROOT OUT.json

REPO_ROOT holds docs/ and configs/; LAB_ROOT holds experiments/ (outside git). Refuses to
overwrite OUT and to run if a listed file is missing.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_FILES = [
    "configs/gen_study_1.toml",
    "docs/preregistration/PRE-GEN-001.md",
    "docs/preregistration/PRE-GEN-001-runbook.md",
    "docs/validation/pre-gen-001-draw.json",
    "docs/validation/pre-causal-001-draw.json",
]
LAB_FILES = [
    "experiments/Runs/gen-dev-ids.json",
    "experiments/Frozen/gen-G1-C.npz",
    "experiments/Frozen/gen-G1-C.json",
    "experiments/Frozen/gen-X-C.npz",
    "experiments/Frozen/gen-X-C.json",
    "experiments/Frozen/gen-G4-L.npz",
    "experiments/Frozen/gen-G4-L.json",
    "experiments/Frozen/gen-G4-C.npz",
    "experiments/Frozen/gen-G4-C.json",
    "experiments/Frozen/frozen-causal-1.npz",
    "experiments/Labels/gen-gate/gate-G4-report.json",
    "experiments/Labels/gen-gate/gate-G1-report.json",
    "experiments/Labels/gen-gate/gate-X-report.json",
    "experiments/Labels/gen-gate/gate-G4-blind.json",
    "experiments/Labels/gen-gate/gate-G1-blind.json",
    "experiments/Labels/gen-gate/gate-X-blind.json",
    "experiments/Runs/gen-check-G4.json",
    "experiments/Runs/gen-check-G1.json",
    "experiments/Runs/gen-check-X.json",
    "experiments/Runs/gen-dev-G4/vectors.npz",
    "experiments/Runs/gen-dev-G1/vectors.npz",
    "experiments/Runs/gen-dev-X-r2/vectors.npz",
    "experiments/Runs/gen-dev-G4/answers.j1.jsonl",
    "experiments/Runs/gen-dev-G1/answers.j1.jsonl",
    "experiments/Runs/gen-dev-X-r2/answers.j1.jsonl",
    "experiments/Runs/gen-dev-G4/judgments.jsonl",
    "experiments/Runs/gen-dev-G1/judgments.jsonl",
    "experiments/Runs/gen-dev-X-r2/judgments.jsonl",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(repo: Path, lab: Path) -> dict:
    entries, missing = [], []
    for base, names in ((repo, REPO_FILES), (lab, LAB_FILES)):
        for name in names:
            path = base / name
            if not path.is_file():
                missing.append(str(path))
                continue
            entries.append(
                {"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    if missing:
        raise SystemExit("missing files: " + ", ".join(missing))
    return {"study": "PRE-GEN-001", "files": entries}


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        raise SystemExit(__doc__)
    out = Path(argv[3])
    if out.exists():
        raise SystemExit(f"{out} already exists")
    manifest = build(Path(argv[1]), Path(argv[2]))
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(manifest["files"]), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
