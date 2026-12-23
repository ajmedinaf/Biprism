"""Compare the files that each freeze manifest pins with the files in this checkout.

    uv run --locked python scripts/check_freezes.py

Files that a manifest names but the repository does not hold (weights, datasets, laboratory outputs)
are counted, not checked. A difference that ``KNOWN`` explains is reported and accepted only while
the file keeps the recorded content. Some hashes were taken on Windows, so a file whose CRLF version
matches is reported as explained. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "docs" / "preregistration"

# (manifest, file): (SHA-256 of the current content, reason). See docs/errata.md.
KNOWN = {
    ("PRE-MIS-001-freeze.json", "docs/preregistration/PRE-MIS-001.md"): (
        "53094a6dd97f13194bd15e2d5372badbf3a428d294c240e0ab272096c3c5bbfa",
        "dated deviations and the outcome were appended after the freeze (043b8d5)",
    ),
    ("PRE-MIS-006-JUDGING-freeze.json", "src/biprism/mis6_judge.py"): (
        "87c61861469e9e4b1834668ae1adf98059053e2e23e01479814bb28b3431d7fd",
        "a command-line entry point was added after the hash was taken; same logic",
    ),
}


def pinned(manifest: dict) -> list[tuple[str, str]]:
    """Every (path, SHA-256) pair of a manifest that names a repository file."""
    out: list[tuple[str, str]] = []

    def visit(node, inside_model: bool) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item, inside_model)
        elif isinstance(node, dict):
            path = node.get("path") or node.get("file")
            digest = node.get("sha256")
            if path and digest and not inside_model:
                out.append((path, digest))
            for key, value in node.items():
                if isinstance(value, str) and "." in key and not inside_model and len(value) == 64:
                    out.append((key, value))
                else:
                    visit(value, inside_model or key in {"model", "sources", "weights_sha256"})

    visit(manifest, False)
    return out


def locate(name: str) -> Path | None:
    """A path as the manifest writes it, or a bare protocol name."""
    name = name.replace("\\", "/")
    for path in (ROOT / name, PRE / name):
        if path.is_file():
            return path
    return None


def check() -> tuple[list[str], list[str], int, int]:
    """Problems, explained differences, matching files and files outside the repository."""
    problems, explained, matching, outside = [], [], 0, 0
    for source in sorted(PRE.glob("*freeze.json")):
        for name, expected in pinned(json.loads(source.read_text(encoding="utf-8"))):
            path = locate(name)
            if path is None:
                outside += 1
                continue
            content = path.read_bytes().replace(b"\r\n", b"\n")
            actual = hashlib.sha256(content).hexdigest()
            windows = hashlib.sha256(content.replace(b"\n", b"\r\n")).hexdigest()
            known = KNOWN.get((source.name, path.relative_to(ROOT).as_posix()))
            if actual == expected:
                matching += 1
            elif windows == expected:
                explained.append(f"{source.name}: {name}: hash taken with CRLF line endings")
            elif known and known[0] == actual:
                explained.append(f"{source.name}: {name}: {known[1]}")
            else:
                problems.append(f"{source.name}: {name} does not match its frozen hash")
    return problems, explained, matching, outside


def main() -> int:
    problems, explained, matching, outside = check()
    print(f"{matching} files match, {len(explained)} explained, {outside} not in the repository")
    print(
        "\n".join([*(f"explained: {e}" for e in explained), *(f"PROBLEM: {p}" for p in problems)])
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
