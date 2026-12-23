"""Batching equivalence on synthetic arrays (CPU only, no model).

For a batch of prompts with different lengths, the padded batch must give the same per-row
results as running each row alone, for both padding sides and all intervention modes.
"""

import numpy as np
import pytest

from biprism.core.capture import CaptureError, pad_batch, readout_positions, unpad_rows
from biprism.core.intervene import InterveneError, ablate, apply_rows, steer

ROWS = [[5, 6, 7], [8, 9], [1, 2, 3, 4]]
HIDDEN = 6


def _fake_hidden(rows: list[list[int]], seed: int = 0) -> np.ndarray:
    """Deterministic per-token activations keyed by token id, so padding cannot leak in."""
    table = np.random.default_rng(seed).standard_normal((20, HIDDEN)).astype(np.float32)
    return table[np.asarray(rows)]


@pytest.mark.parametrize("side", ["right", "left"])
def test_pad_batch_masks_padding_and_keeps_real_tokens(side: str) -> None:
    ids, mask = pad_batch(ROWS, pad_id=0, padding_side=side)
    assert all(len(r) == 4 for r in ids)
    for row, m, original in zip(ids, mask, ROWS):
        assert sum(m) == len(original)
        real = [t for t, keep in zip(row, m) if keep == 1]
        assert real == original


@pytest.mark.parametrize("side", ["right", "left"])
def test_readout_is_last_real_token(side: str) -> None:
    _, mask = pad_batch(ROWS, pad_id=0, padding_side=side)
    positions = readout_positions(mask)
    for pos, row in zip(positions, mask):
        assert row[pos] == 1
        assert all(m == 0 for m in row[pos + 1 :])


def test_batch_of_one_is_the_single_prompt_path() -> None:
    ids, mask = pad_batch([ROWS[1]], pad_id=0)
    assert ids == [ROWS[1]] and mask == [[1, 1]]
    assert readout_positions(mask) == [1]


@pytest.mark.parametrize("side", ["right", "left"])
def test_padded_batch_matches_single_rows(side: str) -> None:
    ids, mask = pad_batch(ROWS, pad_id=0, padding_side=side)
    batch = _fake_hidden(ids)
    per_row = unpad_rows(batch, mask)
    for got, original in zip(per_row, ROWS):
        np.testing.assert_array_equal(got, _fake_hidden([original]).reshape(-1, HIDDEN))


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("mode", ["noop", "steer", "ablate"])
def test_intervention_on_batch_equals_per_row(side: str, mode: str) -> None:
    rng = np.random.default_rng(1)
    d = rng.standard_normal(HIDDEN).astype(np.float32)
    d /= np.linalg.norm(d)
    ids, mask = pad_batch(ROWS, pad_id=0, padding_side=side)
    batched = apply_rows(_fake_hidden(ids), mask, mode, d, 2.0, 0.3)
    batched_rows = unpad_rows(batched, mask)
    for row_ids, got in zip(ROWS, batched_rows):
        single = apply_rows(_fake_hidden([row_ids]), [[1] * len(row_ids)], mode, d, 2.0, 0.3)
        np.testing.assert_allclose(got, single[0], rtol=0, atol=1e-6)


def test_padding_positions_are_left_unchanged() -> None:
    d = np.eye(HIDDEN, dtype=np.float32)[0]
    ids, mask = pad_batch(ROWS, pad_id=0, padding_side="right")
    hidden = _fake_hidden(ids)
    out = apply_rows(hidden, mask, "steer", d, 5.0, 0.0)
    pad = ~np.asarray(mask, dtype=bool)
    np.testing.assert_array_equal(out[pad], hidden[pad])


def test_single_row_steer_and_ablate_match_core_functions() -> None:
    d = np.eye(HIDDEN, dtype=np.float32)[2]
    x = _fake_hidden([ROWS[0]]).reshape(-1, HIDDEN)
    np.testing.assert_allclose(
        apply_rows(x[None], [[1, 1, 1]], "steer", d, 1.5, 0.0)[0], steer(x, d, 1.5)
    )
    np.testing.assert_allclose(
        apply_rows(x[None], [[1, 1, 1]], "ablate", d, 1.5, 0.2)[0], ablate(x, d, 0.2)
    )


def test_invalid_inputs_are_refused() -> None:
    with pytest.raises(CaptureError):
        pad_batch([[1], []], pad_id=0)
    with pytest.raises(CaptureError):
        pad_batch(ROWS, pad_id=0, padding_side="middle")
    with pytest.raises(CaptureError):
        readout_positions([[0, 0]])
    with pytest.raises(InterveneError):
        apply_rows(_fake_hidden([[1, 2]]), [[1, 1]], "steer", None, 1.0, 0.0)
