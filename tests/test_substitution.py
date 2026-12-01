import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from biprism.sae import from_arrays  # noqa: E402
from biprism.substitution import all_logits, logit_shift, substitute_logits  # noqa: E402
from tests.test_baseline import encode, tiny_model  # noqa: E402


def sae_for(d, scale=1.0, threshold=-1e9):
    return from_arrays(
        {
            "w_enc": np.eye(d) * scale,
            "w_dec": np.eye(d) / scale,
            "b_enc": np.zeros(d),
            "b_dec": np.zeros(d),
            "threshold": np.full(d, threshold),
        }
    )


def test_exact_sae_leaves_logits_nearly_unchanged():
    model = tiny_model()
    ids, mask, _ = encode("hello world")
    plain = all_logits(model, ids, mask)
    substituted, store = substitute_logits(model, ids, mask, 2, sae_for(32))
    shift = logit_shift(plain, substituted)
    assert shift["top1_agreement"] == 1.0
    assert shift["max_abs_logit_diff"] < 1e-4
    assert store["x"].shape[-1] == 32


def test_destructive_sae_changes_logits():
    model = tiny_model()
    ids, mask, _ = encode("hello world")
    plain = all_logits(model, ids, mask)
    broken = sae_for(32, threshold=1e9)
    substituted, _ = substitute_logits(model, ids, mask, 2, broken)
    assert logit_shift(plain, substituted)["max_abs_logit_diff"] > 1e-3


def test_hook_is_removed_after_use():
    model = tiny_model()
    ids, mask, _ = encode("hello")
    before = all_logits(model, ids, mask)
    substitute_logits(model, ids, mask, 2, sae_for(32, threshold=1e9))
    assert np.array_equal(before, all_logits(model, ids, mask))


def test_kl_is_zero_for_identical_logits():
    z = np.random.default_rng(0).normal(size=(3, 7)).astype(np.float32)
    assert logit_shift(z, z)["mean_kl"] == pytest.approx(0.0, abs=1e-9)
