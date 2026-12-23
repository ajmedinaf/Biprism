"""Check whether cheap observable facts already determine the outcome. Numpy only.

A gain "beyond behaviour" means little if a table of discrete behavioural facts predicts the outcome
perfectly. ``lookup_rival`` builds that table on development rows and scores it on held-out rows. Run
it before freezing a protocol, with every fact that the study design makes available.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence

import numpy as np


def lookup_rival(
    dev_facts: Sequence[Hashable], dev_y, held_facts: Sequence[Hashable], held_y
) -> dict[str, float | int]:
    """Score the development mean of each combination of facts on held-out rows.

    ``facts`` holds one hashable value per row, for example ``(neutral_letter, chosen_letter)``.
    Combinations not seen in development get the development base rate and are counted.
    """
    dev_y, held_y = np.asarray(dev_y, dtype=float), np.asarray(held_y, dtype=float)
    if len(dev_facts) != dev_y.size or len(held_facts) != held_y.size:
        raise ValueError("facts and outcomes must have the same length")
    if dev_y.size == 0 or held_y.size == 0:
        raise ValueError("both sides need at least one row")
    if not np.isin(np.concatenate([dev_y, held_y]), (0.0, 1.0)).all():
        raise ValueError("outcomes must be 0 or 1")
    seen: dict[Hashable, list[float]] = defaultdict(list)
    for fact, value in zip(dev_facts, dev_y, strict=True):
        seen[fact].append(value)
    table = {fact: float(np.mean(values)) for fact, values in seen.items()}
    base = float(dev_y.mean())
    p = np.array([table.get(fact, base) for fact in held_facts])
    return {
        "n_held": int(held_y.size),
        "cells": len(table),
        "unseen_rows": sum(fact not in table for fact in held_facts),
        "brier": float(np.mean((p - held_y) ** 2)),
        "brier_base_rate": float(np.mean((base - held_y) ** 2)),
        "accuracy": float(np.mean((p >= 0.5) == (held_y == 1))),
    }
