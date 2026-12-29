"""The Stage 0 driver from end to end on a tiny random model and invented rows (CPU)."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from biprism import sk_stage0  # noqa: E402
from biprism.sk_model import Runner  # noqa: E402


class Tokens:
    """One token per character."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [2 + ord(c) % 60 for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(map(str, tokens))


def tiny_runner():
    torch.manual_seed(1)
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
    tokens = Tokens()

    def encode(text):
        ids = torch.tensor([tokens(text)["input_ids"]])
        return ids, torch.ones_like(ids), text

    return Runner(model, tokens, encode, [5, 6, 7], {1}, 10, 11)


def test_driver_runs_every_step_and_reports(tmp_path, monkeypatch):
    monkeypatch.setitem(sk_stage0.data.MAX_NEW_TOKENS, "nqopen", 5)
    monkeypatch.setattr(sk_stage0, "C_GRID", (0.6,))
    monkeypatch.setattr(sk_stage0, "SAMPLES", 2)
    runner = tiny_runner()
    run = tmp_path / sk_stage0.RUNS / "t"
    rows = [
        {"row_id": f"nqopen-{i:05d}", "question": f"question {i}", "aliases": [f"key{i}"]}
        for i in range(6)
    ]
    forced = sk_stage0.data.forced_answers("nqopen", rows, 1)
    for i, row in enumerate(rows):
        record, arrays = sk_stage0.answer_item(runner, "nqopen", row, forced[i], i, i < 2)
        record["correct"] = i % 3 != 0  # the random model knows nothing
        (run / "items").mkdir(parents=True, exist_ok=True)
        with (run / "items" / f"{row['row_id']}.npz").open("wb") as handle:
            sk_stage0.np.savez_compressed(handle, **arrays)
        sk_stage0.write_new(run / "items" / f"{row['row_id']}.json", record)
    assert {"p1", "p2", "p3", "layer0", "forced_p3", "neutral_p1"} <= set(arrays)

    # A random model is never correct, so give the grid a flip rate inside its bounds.
    answers = iter([True, False] * 1000)
    monkeypatch.setattr(sk_stage0.data, "is_correct", lambda *a, **k: next(answers))
    sk_stage0.sq4(runner, run, rows, tuple(range(8, 25)))
    assert len(list((run / "sq4").glob("*.json"))) == 4 * 4
    sk_stage0.report(tmp_path, "t")
    out = json.loads((run / "stage0-report.json").read_text(encoding="utf-8"))
    assert out["noop_share_within_0.01"] == 1.0
    assert out["pipeline"]["rows_missing_positions"] == []
    assert out["dispersion"]["required_items"] >= 1800
    assert out["cost"]["total_hours"] >= 0
    sheet = json.loads((run / "audit-blind-sheet.json").read_text(encoding="utf-8"))
    assert all(r["correct"] is None for r in sheet["rows"])


def test_report_of_a_run_without_sq4(tmp_path, monkeypatch):
    monkeypatch.setitem(sk_stage0.data.MAX_NEW_TOKENS, "gsm8k", 5)
    runner = tiny_runner()
    run = tmp_path / sk_stage0.RUNS / "g"
    rows = [
        {"row_id": f"gsm8k-train-{i:05d}", "question": f"q {i}", "aliases": [str(i)]}
        for i in range(3)
    ]
    forced = sk_stage0.data.forced_answers("gsm8k", rows, 1)
    (run / "items").mkdir(parents=True)
    for i, row in enumerate(rows):
        record, arrays = sk_stage0.answer_item(runner, "gsm8k", row, forced[i], i, False)
        with (run / "items" / f"{row['row_id']}.npz").open("wb") as handle:
            sk_stage0.np.savez_compressed(handle, **arrays)
        sk_stage0.write_new(run / "items" / f"{row['row_id']}.json", record)
    sk_stage0.report(tmp_path, "g")
    out = json.loads((run / "stage0-report.json").read_text(encoding="utf-8"))
    assert "greedy" in out["mean_seconds"]["gsm8k"] and "cost" not in out
