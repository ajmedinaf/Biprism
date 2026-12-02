import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from biprism.baseline import compare_runs, resolve_layer, run_fixture  # noqa: E402
from biprism.capture import CaptureError  # noqa: E402


def tiny_model(seed=0):
    from transformers import (
        Gemma3Config,
        Gemma3ForConditionalGeneration,
        Gemma3TextConfig,
        SiglipVisionConfig,
    )

    torch.manual_seed(seed)
    text = Gemma3TextConfig(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=8,
        max_position_embeddings=64,
    )
    vision = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
    )
    config = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4)
    return Gemma3ForConditionalGeneration(config).eval()


def encode(text):
    ids = torch.tensor([[2] + [3 + (ord(c) % 200) for c in text][:10]])
    return ids, torch.ones_like(ids), f"<bos>{text}"


PROMPTS = [{"id": "a", "text": "hello"}, {"id": "b", "text": "second prompt"}]


def test_layer_is_resolved_and_bad_layer_fails():
    model = tiny_model()
    module, path = resolve_layer(model, 2)
    assert path == "model.language_model.layers[2]"
    with pytest.raises(CaptureError):
        resolve_layer(model, 99)


def test_hook_does_not_change_the_logits(tmp_path):
    results = run_fixture(tiny_model(), encode, PROMPTS, 2, tmp_path)
    assert all(r.exact_equal and r.argmax_agree for r in results)


def test_two_processes_with_the_same_weights_agree(tmp_path):
    run_fixture(tiny_model(0), encode, PROMPTS, 2, tmp_path / "a")
    run_fixture(tiny_model(0), encode, PROMPTS, 2, tmp_path / "b")
    rows = compare_runs(tmp_path / "a", tmp_path / "b", ["a", "b"])
    assert all(r["same_tokens"] and r["max_abs_diff"] == 0.0 for r in rows)


def test_different_weights_are_detected(tmp_path):
    run_fixture(tiny_model(0), encode, PROMPTS, 2, tmp_path / "a")
    run_fixture(tiny_model(1), encode, PROMPTS, 2, tmp_path / "b")
    rows = compare_runs(tmp_path / "a", tmp_path / "b", ["a"])
    assert rows[0]["max_abs_diff"] > 0.0
