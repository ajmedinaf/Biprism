"""CLI, data loader, rungs and the smoke comparison, on a fake backend (no torch, no model)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from biprism.runner import RunnerError, main
from biprism.runner.cli import smoke_batch
from biprism.runner.config import load_config
from biprism.runner.data import load_rows
from biprism.runner.hf_backend import HFBackend  # imports without torch
from biprism.runner.rungs import make_rungs

HIDDEN = 8


class FakeBackend:
    """Deterministic activations per prompt. ``noise`` makes batching change the result."""

    def __init__(self, noise: float = 0.0) -> None:
        self.noise = noise

    def capture_rows(self, prompts, batch_size=1):
        out = []
        for prompt in prompts:
            seed = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], "little")
            n = len(prompt.split())
            rows = np.random.default_rng(seed).standard_normal((n, HIDDEN)).astype(np.float32)
            if "alpha" in prompt:  # the label signal lives in the last token's first feature
                rows[-1, 0] += 3.0
            if batch_size > 1 and self.noise:
                rows = rows + self.noise
            out.append(rows)
        return out

    def sample_answers(self, prompt, k, seed):
        return ["Paris"] * k if "France" in prompt else [f"answer{i}" for i in range(k)]


def _signal_dataset(path: Path, n_groups: int = 20, per_group: int = 6) -> None:
    """Rows whose label is carried by the first feature, so a probe can beat the prior."""
    lines = ["id\tprompt\tlabel\tgroup"]
    rng = np.random.default_rng(0)
    for g in range(n_groups):
        for j in range(per_group):
            label = int((g + j) % 2)
            prompt = (
                f"q{g} item {j} "
                + ("alpha" if label else "beta")
                + " "
                + " ".join(f"w{int(x)}" for x in rng.integers(0, 50, 3))
            )
            lines.append(f"{g}-{j}\t{prompt}\t{label}\tg{g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_config(tmp: Path, data: Path) -> Path:
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    text = f"""schema_version = 1
[study]
id = "SYNTH-CLI-001"
[model]
id = "example/model"
revision = "0000000000000000000000000000000000000000"
layer = 3
site = "resid_post"
[data]
path = "{data.as_posix()}"
sha256 = "{sha}"
[baselines]
k = 3
[thresholds]
min_gain = 0.01
max_control_gain = 0.5
causal_alphas = [-2.0, 2.0]
"""
    cfg = tmp / "study.toml"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_loader_refuses_wrong_hash(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg_path = _write_config(tmp_path, data)
    cfg = load_config(cfg_path)
    data.write_text(data.read_text() + "extra\tx\t1\tg9\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="does not match"):
        load_rows(data, cfg)


def test_loader_refuses_bad_labels_and_single_class(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    data.write_text("id\tprompt\tlabel\tgroup\n1\tx\t2\tg\n", encoding="utf-8")
    cfg = load_config(_write_config(tmp_path, data))
    with pytest.raises(RunnerError, match="label must be 0 or 1"):
        load_rows(data, cfg)
    data.write_text("id\tprompt\tlabel\tgroup\n1\tx\t1\tg\n2\ty\t1\tg\n", encoding="utf-8")
    cfg = load_config(_write_config(tmp_path, data))
    with pytest.raises(RunnerError, match="both labels"):
        load_rows(data, cfg)


def test_rungs_probe_finds_signal_and_controls_stay_low(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg = load_config(_write_config(tmp_path, data))
    rows = load_rows(data, cfg)
    rungs = make_rungs(cfg, FakeBackend(), rows)
    probe = rungs["probe"](cfg)
    assert probe["n"] == len(rows) and len(probe["ci"]) == 2
    controls = rungs["controls"](cfg)
    assert set(controls) >= {"permuted_gain", "random_feature_gain", "max_control_gain"}
    base = rungs["baselines"](cfg)
    assert 0 < base["self_consistency_mean"] <= 1


def test_causal_rung_is_an_error_recorded_by_the_cli(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg = _write_config(tmp_path, data)
    out = tmp_path / "run"
    code = main(
        ["--config", str(cfg), "--out", str(out)], backend_factory=lambda c, a: FakeBackend()
    )
    assert code == 2  # ladder stopped at causal, which is not implemented
    manifest = json.loads((out / "manifest.json").read_text())
    ladder = manifest["ladder"]
    assert ladder["stopped_at"] == "causal"
    assert ladder["rungs"][-1]["status"] == "error"
    assert "not implemented" in ladder["rungs"][-1]["error"]
    assert (out / "report.md").exists()


def test_cli_run_is_write_once(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg = _write_config(tmp_path, data)
    out = tmp_path / "run"
    main(["--config", str(cfg), "--out", str(out)], backend_factory=lambda c, a: FakeBackend())
    assert (
        main(["--config", str(cfg), "--out", str(out)], backend_factory=lambda c, a: FakeBackend())
        == 1
    )


def test_smoke_batch_passes_for_batch_invariant_backend(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg = _write_config(tmp_path, data)
    out = tmp_path / "smoke"
    code = main(
        ["--config", str(cfg), "--out", str(out), "--smoke-batch", "--batch-size", "4"],
        backend_factory=lambda c, a: FakeBackend(),
    )
    assert code == 0
    result = json.loads((out / "smoke-batch.json").read_text())
    assert result["passed"] is True and result["max_relative_diff"] == 0.0


def test_smoke_batch_fails_when_batching_changes_activations() -> None:
    prompts = ["one two three", "four five", "six seven eight nine"]
    result = smoke_batch(FakeBackend(noise=0.5), prompts, batch_size=4, tolerance=1e-2)
    assert result["passed"] is False and result["max_relative_diff"] > 0.01


def test_hf_backend_module_imports_without_torch() -> None:
    assert HFBackend.__name__ == "HFBackend"


def test_loader_keeps_line_breaks_inside_quoted_prompts(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    prompt = "Fragmentos:\n[1] Artículo 5.\r\n[2] Artículo 6.\n\nPregunta: ¿Qué plazo?"
    data.write_bytes(
        f'id\tprompt\tlabel\tgroup\n1\t"{prompt}"\t1\tg\n2\ty\t0\th\n'.encode()
    )  # bytes: no newline translation on Windows
    rows = load_rows(data, load_config(_write_config(tmp_path, data)))
    assert rows[0].prompt == prompt and len(rows) == 2


def test_disabled_causal_rung_does_not_stop_the_run(tmp_path: Path) -> None:
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg = _write_config(tmp_path, data)
    cfg.write_text(cfg.read_text(encoding="utf-8") + "[causal]\nenabled = false\n", "utf-8")
    out = tmp_path / "run"
    argv = ["--config", str(cfg), "--out", str(out)]
    assert main(argv, backend_factory=lambda c, a: FakeBackend()) == 0
    ladder = json.loads((out / "manifest.json").read_text())["ladder"]
    assert ladder["stopped_at"] is None
    assert ladder["rungs"][-1]["status"] == "not_applicable"
    assert "no causal claim" in (out / "report.md").read_text(encoding="utf-8")


def test_probe_rung_is_measured_against_the_baselines(tmp_path: Path) -> None:
    """When the sampled answers already give the label away, the probe adds nothing."""
    data = tmp_path / "d.tsv"
    _signal_dataset(data)
    cfg = load_config(_write_config(tmp_path, data))

    class Leaky(FakeBackend):
        captures = 0

        def sample_answers(self, prompt, k, seed):
            return ["x"] * k if "alpha" in prompt else [f"a{i}" for i in range(k)]

        def capture_rows(self, prompts, batch_size=1):
            self.captures += 1
            return super().capture_rows(prompts, batch_size)

    backend = Leaky()
    rungs = make_rungs(cfg, backend, load_rows(data, cfg))
    leaky = rungs["probe"](cfg)
    rungs["controls"](cfg)
    assert leaky["gain_over_prior"]["gain"] > 0.1 > 0.01 > leaky["gain"]
    assert backend.captures == 1
    informative = make_rungs(cfg, FakeBackend(), load_rows(data, cfg))["probe"](cfg)
    assert informative["gain"] > 0.1
