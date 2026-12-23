"""PRE-MIS-007: rule, gates and batched generation on synthetic data. No download, no GPU."""

import numpy as np
import pytest

from biprism import mis7_second_model as m7
from biprism.mis5_driver import build_arrays


def _study(n: int = 1600, seed: int = 0, informative: bool = True, wrong: float = 0.5):
    rng = np.random.default_rng(seed)
    answers, x_b, x_c, ids = [], [], [], []
    for i in range(n):
        rid, key = f"nqopen-{i:05d}", "ABCD"[rng.integers(4)]
        is_wrong = rng.random() < wrong
        letter = "ABCD"[("ABCD".index(key) + 1) % 4] if is_wrong else key
        base = {"row_id": rid, "key": key, "group": f"g{i % 60}", "question_tokens": 9, "n_gold": 1}
        for cond in m7.CONDITIONS:
            shown = letter if cond == "B" else key
            extra = {"condition": cond, "letter": shown, "n_new_tokens": 3 + i % 4}
            answers.append({**base, **extra})
        state = rng.normal(size=12)
        state[0] += 3.0 * is_wrong * informative
        x_b.append(state)
        x_c.append(rng.normal(size=12))
        ids.append(rid)
    return answers, build_arrays(answers, ids, np.array(x_b), np.array(x_c))


def test_informative_state_is_supported_and_noise_is_not() -> None:
    good = m7.run_analysis(*_study(), status="completed")
    assert all(good["gates"].values())
    assert good["decision"] == "supported" and good["gain_M1_ci95"][0] > 0.05
    noise = m7.run_analysis(*_study(informative=False), status="completed")
    assert noise["decision"] == "not supported"


def test_failed_gates_give_no_gain() -> None:
    out = m7.run_analysis(*_study(), status="stopped_cap")
    assert out["decision"] == "cannot be established" and "gain_M1" not in out
    out = m7.run_analysis(*_study(wrong=0.02), status="completed")
    assert not out["gates"]["G_classes"] and out["decision"] == "cannot be established"


def test_layer_follows_the_depth_rule() -> None:
    assert m7.LAYER == round(0.5 * m7.N_LAYERS)


def test_batched_generation_matches_single_prompts() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    model = transformers.Qwen3ForCausalLM(config).eval()
    prompts = [[5, 6, 7, 8, 9], [11, 12], [21, 22, 23]]
    layer = model.model.layers[0]
    batched = m7.greedy_with_state(model, layer, prompts, {3}, 5, pad_id=0)
    for prompt, (new, ended, state) in zip(prompts, batched, strict=True):
        alone = m7.greedy_with_state(model, layer, [prompt], {3}, 5, pad_id=0)[0]
        assert new == alone[0] and ended == alone[1]
        assert np.allclose(state, alone[2], atol=1e-5)
        full = torch.tensor([prompt])
        expected = model.generate(full, max_new_tokens=5, do_sample=False, eos_token_id=3)
        assert new == [t for t in expected[0, len(prompt) :].tolist() if t != 3]
