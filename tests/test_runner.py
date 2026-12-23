"""Runner tests on synthetic inputs. No model, no GPU, no network."""

from pathlib import Path

import pytest

from biprism.runner import RunnerError, load_config, render_markdown, run_ladder, write_run
from biprism.runner.config import SCHEMA_VERSION, parse_config
from biprism.runner.ladder import RUNGS

FIXTURE = Path(__file__).parent / "fixtures" / "runner-v1.toml"
SHA = "a" * 64


def _good_rungs() -> dict:
    return {
        "baselines": lambda c: {"self_consistency": 0.5},
        "probe": lambda c: {"gain": 0.03, "ci": [0.02, 0.04]},
        "controls": lambda c: {"max_control_gain": 0.005},
        "causal": lambda c: {"target_effect": 0.2, "controls_ok": True},
    }


def test_fixture_is_valid_schema_v1() -> None:
    config = load_config(FIXTURE)
    assert config.study_id == "SYNTH-RUNNER-001"
    assert config.layer == 17 and config.baseline_k == 5
    assert config.causal_alphas == (-2.0, 2.0)
    assert len(config.config_sha256) == 64


def test_config_hash_is_hash_of_file_bytes() -> None:
    import hashlib

    assert load_config(FIXTURE).config_sha256 == hashlib.sha256(FIXTURE.read_bytes()).hexdigest()


def test_schema_version_is_one() -> None:
    assert SCHEMA_VERSION == 1


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda t: t.replace("schema_version = 1", "schema_version = 2"), "schema_version"),
        (lambda t: t + "\n[extra]\nx = 1\n", "unknown top-level"),
        (lambda t: t.replace("k = 5", "k = 1"), "at least 2"),
        (lambda t: t.replace("k = 5", 'k = "5"'), "must be int"),
        (lambda t: t.replace("min_gain = 0.01", "min_gain = 0"), "gains must be positive"),
        (
            lambda t: t.replace("causal_alphas = [-2.0, 2.0]", "causal_alphas = [2.0, 2.0]"),
            "negative and a positive",
        ),
        (lambda t: t.replace('site = "resid_post"', 'site = "mlp"'), "site must be"),
        (lambda t: t.replace('sha256 = "0123', 'sha256 = "XYZ'), "64 lowercase hex"),
        (
            lambda t: t.replace("[baselines]\nk = 5\n", "[baselines]\nk = 5\nextra = 1\n"),
            "unknown keys",
        ),
        (lambda t: t.replace("layer = 17\n", ""), "missing key 'layer'"),
    ],
)
def test_invalid_configs_are_refused(mutate, message: str) -> None:
    text = mutate(FIXTURE.read_text(encoding="utf-8"))
    with pytest.raises(RunnerError, match=message):
        parse_config(text, SHA)


def test_invalid_toml_is_refused() -> None:
    with pytest.raises(RunnerError, match="invalid TOML"):
        parse_config("schema_version = ", SHA)


def test_ladder_runs_all_rungs_when_criteria_pass() -> None:
    config = load_config(FIXTURE)
    record = run_ladder(config, _good_rungs())
    assert [r["rung"] for r in record["rungs"]] == list(RUNGS)
    assert all(r["status"] == "passed" for r in record["rungs"])
    assert record["stopped_at"] is None


def test_probe_below_threshold_stops_ladder() -> None:
    config = load_config(FIXTURE)
    rungs = _good_rungs()
    rungs["probe"] = lambda c: {"gain": 0.005, "ci": [-0.01, 0.02]}
    record = run_ladder(config, rungs)
    assert record["stopped_at"] == "probe"
    assert [r["rung"] for r in record["rungs"]] == ["baselines", "probe"]
    assert record["rungs"][-1]["status"] == "not_passed"


def test_control_leak_is_not_passed() -> None:
    config = load_config(FIXTURE)
    rungs = _good_rungs()
    rungs["controls"] = lambda c: {"max_control_gain": 0.05}
    record = run_ladder(config, rungs)
    assert record["stopped_at"] == "controls"


def test_raising_rung_is_recorded_as_error_not_hidden() -> None:
    config = load_config(FIXTURE)
    rungs = _good_rungs()

    def broken(_config):
        raise ValueError("boom")

    rungs["controls"] = broken
    record = run_ladder(config, rungs)
    entry = record["rungs"][-1]
    assert entry["status"] == "error"
    assert "ValueError: boom" in entry["error"]
    assert record["stopped_at"] == "controls"


def test_missing_rung_is_refused() -> None:
    config = load_config(FIXTURE)
    rungs = _good_rungs()
    del rungs["causal"]
    with pytest.raises(KeyError):
        run_ladder(config, rungs)


def test_write_run_is_write_once(tmp_path: Path) -> None:
    config = load_config(FIXTURE)
    record = run_ladder(config, _good_rungs())
    run = tmp_path / "run-1"
    manifest = write_run(run, config, record)
    assert manifest.exists() and (run / "report.md").exists()
    with pytest.raises(RunnerError, match="already contains files"):
        write_run(run, config, record)


def test_report_states_the_stop_and_errors() -> None:
    config = load_config(FIXTURE)
    rungs = _good_rungs()
    rungs["probe"] = lambda c: {"gain": 0.0, "ci": [-0.1, 0.1]}
    record = run_ladder(config, rungs)
    manifest = {
        "study_id": config.study_id,
        "model": {"id": config.model_id, "revision": config.model_revision},
        "layer": config.layer,
        "site": config.site,
        "data": {"path": config.data_path, "sha256": config.data_sha256},
        "config_sha256": config.config_sha256,
        "written_utc": "2026-01-01T00:00:00+00:00",
        "ladder": record,
    }
    text = render_markdown(manifest)
    assert "stopped at **probe**" in text
    assert "| probe | not_passed |" in text
