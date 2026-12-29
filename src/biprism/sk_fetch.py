"""PRE-MIS-008: download the pinned dataset files of the cleared datasets and check their hashes.

python -m biprism.sk_fetch --lab-root <lab-root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from biprism.sk_data import DATA_DIRS, LICENCES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    args = parser.parse_args(argv)
    for name, entry in json.loads(LICENCES.read_text(encoding="utf-8"))["datasets"].items():
        if not entry["cleared"]:
            print(f"{name}: skipped, licence not cleared")
            continue
        for remote, expected in entry["files"].items():
            target = args.lab_root / DATA_DIRS[name] / remote.split("/")[-1]
            if not target.exists():
                url = (
                    f"https://huggingface.co/datasets/{entry['repo']}"
                    f"/resolve/{entry['revision']}/{remote}"
                )
                with urllib.request.urlopen(url) as response:
                    content = response.read()
                if hashlib.sha256(content).hexdigest() != expected:
                    raise SystemExit(f"{url}: SHA-256 differs from the record")
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(content)
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise SystemExit(f"{target}: SHA-256 differs from the record")
            print(f"{name}: {target} ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
