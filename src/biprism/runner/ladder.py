"""Evidence Ladder orchestrator.

Four evidence rungs run in fixed order. Each rung is a callable injected by the caller, so the
ladder can be tested on CPU with synthetic results and no model. The fifth step, the manifest
and report, is written by ``manifest.write_run`` and ``report.render_markdown``.

Statuses: ``passed`` (criterion met), ``not_passed`` (ran, criterion not met), ``error``
(the rung raised). A rung that is not ``passed`` stops the ladder: later rungs depend on it,
and the stop is recorded. Nothing is retried. With ``[causal] enabled = false`` the causal rung
is recorded as ``not_applicable`` and does not stop the ladder.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Mapping
from typing import Any

from biprism.runner.config import RunnerConfig

RUNGS = ("baselines", "probe", "controls", "causal")

Rung = Callable[[RunnerConfig], Mapping[str, Any]]


def _judge(rung: str, result: Mapping[str, Any], config: RunnerConfig) -> str:
    if rung == "baselines":
        return "passed"  # descriptive; always recorded
    if rung == "probe":
        lower = result["ci"][0]
        return "passed" if lower > config.min_gain else "not_passed"
    if rung == "controls":
        return "passed" if result["max_control_gain"] <= config.max_control_gain else "not_passed"
    if rung == "causal":
        return "passed" if result["controls_ok"] else "not_passed"
    raise KeyError(rung)


def run_ladder(config: RunnerConfig, rungs: Mapping[str, Rung]) -> dict[str, Any]:
    """Run the rungs in order and return the ladder record (not yet written)."""
    missing = [name for name in RUNGS if name not in rungs]
    if missing:
        raise KeyError(f"missing rung callables: {missing}")
    record: dict[str, Any] = {"rungs": [], "stopped_at": None}
    for name in RUNGS:
        if name == "causal" and not config.causal_enabled:
            record["rungs"].append(
                {"rung": name, "status": "not_applicable", "result": None, "error": None}
            )
            continue
        try:
            result = dict(rungs[name](config))
            status = _judge(name, result, config)
            entry = {"rung": name, "status": status, "result": result, "error": None}
        except Exception as error:  # noqa: BLE001 - failures are recorded, never hidden
            entry = {
                "rung": name,
                "status": "error",
                "result": None,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(limit=5),
            }
        record["rungs"].append(entry)
        if entry["status"] != "passed":
            record["stopped_at"] = name
            break
    return record
