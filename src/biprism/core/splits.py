"""Seeded, grouped development/evaluation splits stored as a manifest.

Standard library only. The whole group goes to one side; the side is decided by a
hash of the seed and the group name, so it does not depend on row order.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class SplitError(RuntimeError):
    """Raised when a split rule is broken."""


def assign_group(group: str, seed: int, eval_fraction: float = 0.4) -> str:
    """Return ``"evaluation"`` or ``"development"`` for one group name."""
    if not 0 < eval_fraction < 1:
        raise ValueError("eval_fraction must be in (0, 1)")
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "evaluation" if value < eval_fraction else "development"


def build_split(
    rows: list[dict], group_key: str, id_key: str, seed: int = 42, eval_fraction: float = 0.4
) -> dict:
    """Build a split manifest: row ids per side, group lists and a content hash."""
    ids: dict[str, list[str]] = {"development": [], "evaluation": []}
    groups: dict[str, set[str]] = {"development": set(), "evaluation": set()}
    seen: set[str] = set()
    for row in rows:
        row_id, group = str(row[id_key]), str(row[group_key])
        if row_id in seen:
            raise SplitError(f"duplicate row id: {row_id}")
        seen.add(row_id)
        side = assign_group(group, seed, eval_fraction)
        ids[side].append(row_id)
        groups[side].add(group)
    if groups["development"] & groups["evaluation"]:
        raise SplitError("a group appears on both sides")
    body = {
        "seed": seed,
        "eval_fraction": eval_fraction,
        "group_key": group_key,
        "development": sorted(ids["development"]),
        "evaluation": sorted(ids["evaluation"]),
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def save_split(manifest: dict, path: str | Path) -> Path:
    """Write a split manifest once; refuse to overwrite."""
    target = Path(path)
    if target.exists():
        raise SplitError(f"split manifest already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return target


def load_side(manifest_path: str | Path, side: str, freeze_tag: str | None = None) -> list[str]:
    """Return row ids of one side. The evaluation side needs a freeze tag."""
    if side not in ("development", "evaluation"):
        raise ValueError("side must be 'development' or 'evaluation'")
    if side == "evaluation" and not freeze_tag:
        raise SplitError("evaluation split is locked until a freeze tag is given")
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return list(data[side])
