"""The cached and replayed reports of SQ4, on a tiny random Gemma 3 on the CPU."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from biprism.sk_model import Runner, kl_stats, unit_vector  # noqa: E402


class Tokens:
    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(map(str, tokens))


@pytest.fixture(scope="module")
def runner():
    torch.manual_seed(0)
    text = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=26,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    vision = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
    )
    config = transformers.Gemma3Config(
        text_config=text, vision_config=vision, mm_tokens_per_image=4, image_token_index=63
    )
    config._attn_implementation = "eager"
    model = transformers.Gemma3ForConditionalGeneration(config).eval()
    return Runner(model, Tokens(), None, [5, 6, 7], {1}, 10, 11)


PROMPT = [2, 20, 21, 22, 23]


def reports(runner, disrupt):
    run = runner.generate(PROMPT, 6, disrupt=disrupt)
    cached = runner.cached_margin(run.pop("cache"))
    clean = runner.replay(PROMPT, run["tokens"], (1, 4), dists=True)
    return run, cached, clean


def test_without_disruption_cached_equals_replay(runner):
    run, cached, clean = reports(runner, None)
    assert run["tokens"]
    assert cached == pytest.approx(clean["margin"], abs=1e-5)
    zero = torch.zeros(32)
    zeroed, cached_zero, _ = reports(runner, (9, zero))
    assert zeroed["tokens"] == run["tokens"]
    assert cached_zero == pytest.approx(cached, abs=1e-6)
    assert kl_stats(zeroed["dists"], clean["clean_dists"])[1] == pytest.approx(0, abs=1e-5)
    assert clean["p1"].shape == (17, 32) and clean["p3"].shape == (17, 32)
    assert clean["layer0"].shape == (32,)


def test_disruption_reaches_the_cache_but_not_the_replay(runner):
    vector = torch.from_numpy(unit_vector((1, 2, 3), 32) * 50)
    run, cached, clean = reports(runner, (9, vector))
    assert abs(cached - clean["margin"]) > 1e-4
    assert kl_stats(run["dists"], clean["clean_dists"])[0] > 0
    assert run["last_norms"].shape == (17,)
    assert runner.probe.vector is None


def test_unit_vectors_are_seeded():
    assert np.array_equal(unit_vector((1, 2), 8), unit_vector((1, 2), 8))
    assert np.linalg.norm(unit_vector((1, 2), 8)) == pytest.approx(1)
