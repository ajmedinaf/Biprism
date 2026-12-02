import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import numpy as np  # noqa: E402

from biprism.answers import output_features, run_answers  # noqa: E402
from biprism.capture import CaptureError  # noqa: E402
from tests.test_baseline import encode as raw_encode  # noqa: E402
from tests.test_baseline import tiny_model  # noqa: E402


def test_output_features_known_case():
    logits = np.log(np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]]))
    feats = output_features(logits, [0, 1])
    assert feats["first_token_logprob"] == pytest.approx(np.log(0.5))
    assert feats["mean_logprob"] == pytest.approx((np.log(0.5) + np.log(0.8)) / 2)
    assert feats["mean_margin"] == pytest.approx((np.log(0.5 / 0.25) + np.log(0.8 / 0.1)) / 2)
    assert feats["mean_entropy"] > 0


def _enc(text):
    ids, mask, ser = raw_encode(text)
    return ids, mask, ser


def test_run_answers_writes_and_refuses_overwrite(tmp_path):
    model = tiny_model()
    rows = [{"row_id": "r0", "question": "why"}, {"row_id": "r1", "question": "what now"}]
    n = run_answers(model, _enc, lambda ids: str(ids), rows, 2, tmp_path, max_new_tokens=5)
    assert n == 2
    lines = [json.loads(x) for x in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert [r["row_id"] for r in lines] == ["r0", "r1"]
    data = np.load(tmp_path / "vectors.npz")
    assert data["last"].shape == (2, 32) and data["mean"].shape == (2, 32)
    assert data["prompt_last"].shape == (2, 32)
    assert np.isfinite(data["last"]).all()
    with pytest.raises(CaptureError):
        run_answers(model, _enc, str, rows, 2, tmp_path)


def test_answers_are_repeatable(tmp_path):
    model = tiny_model()
    rows = [{"row_id": "r0", "question": "same"}]
    run_answers(model, _enc, str, rows, 2, tmp_path / "a", max_new_tokens=5)
    run_answers(model, _enc, str, rows, 2, tmp_path / "b", max_new_tokens=5)
    a = np.load(tmp_path / "a" / "vectors.npz")["last"]
    b = np.load(tmp_path / "b" / "vectors.npz")["last"]
    assert np.array_equal(a, b)
