import numpy as np
import pytest

from biprism.capture import (
    ActivationRecorder,
    CaptureError,
    CaptureMeta,
    load_capture,
    save_capture,
    validate_capture,
)
from biprism.provenance import ProvenanceError

HIDDEN = 8


def meta(prompt_id="p1"):
    return CaptureMeta(
        prompt_id, layer=17, site="resid_post", source_dtype="bfloat16", hidden_size=HIDDEN
    )


def activation(seq=4):
    return np.arange(seq * HIDDEN, dtype=np.float32).reshape(1, seq, HIDDEN)


class FakeHandle:
    def __init__(self, module):
        self.module = module

    def remove(self):
        self.module.hooks.clear()


class FakeModule:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return FakeHandle(self)

    def forward(self, output):
        results = [hook(self, (), output) for hook in self.hooks]
        return output, results


def test_hook_is_read_only_and_copies():
    module, recorder = FakeModule(), ActivationRecorder()
    recorder.attach(module)
    original = activation()
    output, results = module.forward((original,))
    assert results == [None]
    original[:] = 0
    assert recorder.single().max() > 0
    assert output[0] is original


def test_exactly_one_capture_is_required():
    module, recorder = FakeModule(), ActivationRecorder()
    recorder.attach(module)
    with pytest.raises(CaptureError):
        recorder.single()
    module.forward(activation())
    module.forward(activation())
    with pytest.raises(CaptureError):
        recorder.single()


def test_remove_detaches_the_hook():
    module, recorder = FakeModule(), ActivationRecorder()
    recorder.attach(module)
    recorder.remove()
    module.forward(activation())
    assert recorder.captures == []


def test_validation_catches_misalignment_and_nonfinite():
    ok = activation()
    validate_capture(ok, [1, 2, 3, 4], [1, 1, 1, 1], HIDDEN)
    with pytest.raises(CaptureError):
        validate_capture(ok, [1, 2, 3], [1, 1, 1], HIDDEN)
    with pytest.raises(CaptureError):
        validate_capture(ok, [1, 2, 3, 4], [1, 1, 0, 1], HIDDEN)
    bad = ok.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(CaptureError):
        validate_capture(bad, [1, 2, 3, 4], [1, 1, 1, 1], HIDDEN)
    with pytest.raises(CaptureError):
        validate_capture(ok[:, :, :4], [1, 2, 3, 4], [1, 1, 1, 1], HIDDEN)


def test_save_and_load_round_trip(tmp_path):
    save_capture(tmp_path, meta(), [5, 6, 7, 8], [1, 1, 1, 1], activation())
    loaded_meta, arrays = load_capture(tmp_path, "p1")
    assert loaded_meta == meta()
    assert arrays["token_ids"].tolist() == [5, 6, 7, 8]
    assert np.array_equal(arrays["activation"], activation())


def test_saving_twice_is_refused(tmp_path):
    save_capture(tmp_path, meta(), [1, 2, 3, 4], [1, 1, 1, 1], activation())
    with pytest.raises(ProvenanceError):
        save_capture(tmp_path, meta(), [1, 2, 3, 4], [1, 1, 1, 1], activation())


def test_corruption_is_detected(tmp_path):
    path = save_capture(tmp_path, meta(), [1, 2, 3, 4], [1, 1, 1, 1], activation())
    with path.open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(CaptureError, match="checksum"):
        load_capture(tmp_path, "p1")
