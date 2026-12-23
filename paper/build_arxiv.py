"""Compile the paper and pack the arXiv upload: sources, .bbl and PDF figures.

    uv run --locked python paper/build_arxiv.py            # needs ``tectonic`` on the PATH

Writes paper/main.pdf and paper/arxiv-bundle.tar.gz. The archive has fixed dates and owners, so the
same sources give the same bytes.
"""

from __future__ import annotations

import gzip
import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent


def main() -> int:
    engine = shutil.which("tectonic")
    if engine is None:
        print("tectonic is not installed: https://tectonic-typesetting.github.io", file=sys.stderr)
        return 1
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    if "@@" in tex:
        print("main.tex still has placeholders", file=sys.stderr)
        return 1
    figures = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        subprocess.run(
            [engine, "--keep-intermediates", "--outdir", str(out), str(PAPER / "main.tex")],
            check=True,
        )
        shutil.copy(out / "main.pdf", PAPER / "main.pdf")
        files = {
            "main.tex": PAPER / "main.tex",
            "main.bbl": out / "main.bbl",
            "references.bib": PAPER / "references.bib",
            **{f"figures/{name}": PAPER / "figures" / name for name in figures},
        }
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tar:
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), 0o644
                tar.addfile(info, io.BytesIO(data))
    packed = gzip.compress(raw.getvalue(), mtime=0)
    (PAPER / "arxiv-bundle.tar.gz").write_bytes(packed)
    print(f"arxiv-bundle.tar.gz: {len(files)} files, {len(packed) / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
