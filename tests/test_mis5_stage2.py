"""CPU tests for PRE-MIS-005 (Stage 2) on synthetic arrays. No model, GPU or dataset."""

import numpy as np
import pytest

from biprism.mis5_stage2 import decide, gate_passes, key_subspace, project_out


def _weights(d: int = 50, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(4, d))


def test_key_subspace_has_rank_three_and_is_orthonormal() -> None:
    basis = key_subspace(_weights())
    assert basis.shape == (50, 3)
    assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-10)


def test_projected_residuals_have_no_component_on_the_probe_directions() -> None:
    w = _weights()
    basis = key_subspace(w)
    x = np.random.default_rng(1).normal(size=(100, 50))
    z = project_out(x, basis)
    assert np.allclose(z @ basis, 0.0, atol=1e-10)
    centred = w - w.mean(axis=0, keepdims=True)
    assert np.allclose(z @ centred.T, 0.0, atol=1e-8)


def test_projection_is_idempotent() -> None:
    basis = key_subspace(_weights())
    x = np.random.default_rng(2).normal(size=(10, 50))
    once = project_out(x, basis)
    assert np.allclose(project_out(once, basis), once)


def test_projection_keeps_directions_orthogonal_to_the_subspace() -> None:
    basis = key_subspace(_weights())
    complement = np.eye(50) - basis @ basis.T
    x = complement @ np.random.default_rng(3).normal(size=50)
    assert np.allclose(project_out(x[None, :], basis)[0], x)


def test_zero_weights_give_an_empty_basis_and_identity_projection() -> None:
    basis = key_subspace(np.ones((4, 8)))  # identical class vectors: centred part is zero
    assert basis.shape == (8, 0)
    x = np.arange(16, dtype=float).reshape(2, 8)
    assert np.array_equal(project_out(x, basis), x)


def test_wrong_number_of_classes_is_rejected() -> None:
    with pytest.raises(ValueError):
        key_subspace(np.zeros((3, 5)))


@pytest.mark.parametrize(
    "acc, expected",
    [(0.25, True), (0.20, True), (0.30, True), (0.1999, False), (0.3001, False), (0.864, False)],
)
def test_gate_boundaries_are_inclusive_at_0_20_and_0_30(acc: float, expected: bool) -> None:
    assert gate_passes(acc) is expected


def test_failed_gate_is_never_reported_as_a_null() -> None:
    assert decide(False, 0.5, 0.5, 0.0) == "cannot be established"


def test_supported_needs_lower_bound_above_threshold_and_m1_not_below_m1c() -> None:
    assert decide(True, 0.012, 0.13, 0.08) == "supported"
    assert decide(True, 0.010, 0.13, 0.08) == "not supported"  # lower bound equal, not above
    assert decide(True, 0.012, 0.07, 0.08) == "not supported"  # M1 smaller than M1c
    assert decide(True, 0.012, 0.08, 0.08) == "supported"  # equal is allowed


def _synthetic(n: int = 400, d: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n // 4), 4)
    key = rng.integers(0, 4, size=n)
    signal = rng.normal(size=(n, d))
    # Key-letter information that projection must remove.
    key_dirs = rng.normal(size=(4, d))
    x_b = signal + 2.0 * key_dirs[key]
    x_c = signal + 2.0 * key_dirs[key] * 0.5
    m0 = rng.normal(size=(n, 2))
    wrong = (rng.random(n) < 0.5).astype(int)
    return x_b, x_c, m0, key, wrong, groups


def test_split_groups_keeps_whole_groups_and_is_seeded() -> None:
    from biprism.mis5_stage2 import split_groups

    groups = np.repeat(np.arange(50), 4)
    a = split_groups(groups)
    assert np.array_equal(a, split_groups(groups))  # deterministic
    for g in np.unique(groups):
        assert len(set(a[groups == g])) == 1  # whole groups on one side
    assert 0.3 < a.mean() < 0.5


def test_run_stage2_plumbing_on_synthetic_arrays() -> None:
    from biprism.mis5_stage2 import run_stage2

    x_b, x_c, m0, key, wrong, groups = _synthetic()
    out = run_stage2(x_b, x_c, m0, key, wrong, groups)
    assert out["rank"] <= 3
    assert out["decision"] in {"cannot be established", "supported", "not supported"}
    lo, hi = out["gain_m1_projected_ci95"]
    assert lo <= hi
