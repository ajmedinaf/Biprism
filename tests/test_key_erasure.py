"""Synthetic checks of the exploratory erasure curve: the answer is known by construction."""

import numpy as np

from biprism.key_erasure import erasure_curve, leace_eraser


def _arrays(n: int = 1200, d: int = 24, copies: int = 2, seed: int = 0) -> dict:
    """The key is written ``copies`` times in separate, unequally strong 4-dim blocks."""
    rng = np.random.default_rng(seed)
    key = rng.integers(0, 4, n)
    x = rng.normal(size=(n, d))
    for c in range(copies):
        x[:, 4 * c : 4 * c + 4] += (4.0 / (c + 1)) * np.eye(4)[key]
    letter = np.where(rng.random(n) < 0.5, key, rng.integers(0, 4, n))
    return {
        "x_instructed": x,
        "key": key,
        "wrong": (letter != key).astype(int),
        "m0": np.eye(4)[letter][:, 1:],
        "groups": np.array([f"g{i % 30}" for i in range(n)]),
    }


def test_leace_equalises_class_means_and_keeps_other_directions() -> None:
    a = _arrays()
    x, key = a["x_instructed"], a["key"]
    erased = leace_eraser(x, key)(x)
    means = np.stack([erased[key == k].mean(axis=0) for k in range(4)])
    assert np.abs(means - means.mean(axis=0)).max() < 1e-8
    assert np.linalg.matrix_rank(x - erased, tol=1e-6) == 3
    assert np.allclose(erased[:, 12:], x[:, 12:], atol=0.5)


def test_inlp_reaches_chance_and_random_removal_does_not() -> None:
    out = erasure_curve(_arrays(), split_seed=1, boot_seed=2, max_steps=8, stride=1)
    first, last = out["inlp"][0], out["inlp"][-1]
    assert first["removed"] == 0 and first["key_accuracy"] > 0.9
    assert last["key_accuracy"] <= 0.30
    assert out["random_control"][-1]["key_accuracy"] > 0.6
    assert out["leace"]["key_accuracy"] < 0.35
    # the outcome depends on the residual only through the key, so the gain must go with it
    assert abs(last["gain"]) < 0.02
