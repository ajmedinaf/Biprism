"""PRE-MIS-005 (Line 2, Stage 2): key-letter projection, refitted gate and the frozen decision rule.

Pure numpy, no model. The run (generation, probe fitting on real residuals, bootstrap) happens on
the lab machine; this module holds the parts that the frozen protocol fixes exactly, so they can be
tested on synthetic arrays. Section numbers refer to docs/preregistration/PRE-MIS-005-STAGE2-2026-12-22.md.

* ``key_subspace``: section 3.2. Centred 4-class probe weights, orthonormal basis of rank at most 3.
* ``project_out``: section 3.2 and 3.3. Orthogonal projection of residuals off that subspace.
* ``gate_passes``: section 3.4. Refitted-probe held-out accuracy must lie in [0.20, 0.30].
* ``decide``: section 2 and 3.4. Returns "cannot be established", "supported" or "not supported".
"""

from __future__ import annotations

from typing import Literal

import numpy as np

N_CLASSES = 4  # A, B, C, D
MAX_RANK = 3  # section 3.2: a centred 4-class probe spans at most three directions
CHANCE = 0.25
GATE_HALF_WIDTH = 0.05  # section 3.4: 0.25 +/- 0.05, inclusive
GAIN_THRESHOLD = 0.01  # section 2, same as Stage 1

Decision = Literal["cannot be established", "supported", "not supported"]


def key_subspace(class_weights: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis (d, r) of the centred class-weight directions, r <= 3.

    ``class_weights`` has shape (4, d): one weight vector per key letter from the probe fitted on
    development rows. Centring removes the common component, so the rank is at most 3.
    """
    w = np.asarray(class_weights, dtype=np.float64)
    if w.shape[0] != N_CLASSES:
        raise ValueError(f"expected {N_CLASSES} class weight vectors, got {w.shape[0]}")
    centred = w - w.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    rank = int(np.sum(s > tol * max(1.0, s.max(initial=0.0))))
    rank = min(rank, MAX_RANK)
    return vt[:rank].T.copy()


def project_out(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove the component of each row of ``x`` (n, d) that lies in the span of ``basis`` (d, r)."""
    x = np.asarray(x, dtype=np.float64)
    if basis.shape[1] == 0:
        return x.copy()
    return x - (x @ basis) @ basis.T


def gate_passes(refit_probe_accuracy: float) -> bool:
    """Section 3.4: the refitted probe's held-out accuracy must lie in [0.20, 0.30] inclusive."""
    lo, hi = CHANCE - GATE_HALF_WIDTH, CHANCE + GATE_HALF_WIDTH
    return lo - 1e-12 <= refit_probe_accuracy <= hi + 1e-12


def decide(
    gate_ok: bool,
    gain_m1_projected_lower: float,
    gain_m1_projected: float,
    gain_m1c_projected: float,
) -> Decision:
    """Section 2 and 3.4, applied as written.

    * Gate fails: "cannot be established" (no null is reported).
    * Supported when the lower 95% bound of the projected M1 gain is above 0.01 and the projected M1
      gain is not smaller than the projected neutral-control gain M1c.
    * Otherwise "not supported". The frozen text defines no third outcome.
    """
    if not gate_ok:
        return "cannot be established"
    if gain_m1_projected_lower > GAIN_THRESHOLD and gain_m1_projected >= gain_m1c_projected:
        return "supported"
    return "not supported"
