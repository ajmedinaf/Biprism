import numpy as np

from biprism.final_eval import evaluate_heldout

FROZEN = {"l2_internal": 100.0, "l2_text": 10.0, "l2_out": 1.0, "l2_question_state": 100.0}


def _split(n, effect, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(float)
    internal = rng.normal(size=(n, 20))
    internal[:, 0] += effect * (2 * y - 1)
    docs = [f"filler text {i % 7} item" for i in range(n)]
    return {
        "y": y,
        "groups": np.arange(n) // 6,
        "output": rng.normal(size=(n, 5)),
        "meta": rng.normal(size=(n, 2)),
        "internal": internal,
        "docs": docs,
        "question_state": rng.normal(size=(n, 8)),
    }


def test_real_effect_is_supported():
    res = evaluate_heldout(_split(400, 2.0, 1), _split(300, 2.0, 2), FROZEN, 0.01, resamples=300)
    assert res["decision"] == "supported"
    assert res["primary_contrast_output_minus_fused_brier"]["ci_low"] > 0.01
    assert res["control_contrasts"]["random_features"]["ci_low"] <= 0


def test_null_is_not_supported():
    res = evaluate_heldout(_split(400, 0.0, 3), _split(300, 0.0, 4), FROZEN, 0.01, resamples=300)
    assert res["decision"] != "supported"
    assert res["table"]["prior"]["auroc"] is None


def test_outputs_complete_and_deterministic():
    a = evaluate_heldout(_split(200, 1.0, 5), _split(150, 1.0, 6), FROZEN, 0.01, resamples=100)
    b = evaluate_heldout(_split(200, 1.0, 5), _split(150, 1.0, 6), FROZEN, 0.01, resamples=100)
    assert a == b
    assert {"output", "fused", "control_fused_shuffled_labels", "text_only"} <= set(a["table"])
    assert "output_plus_question_state_minus_fused" in a["secondary_contrasts"]
