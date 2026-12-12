"""PRE-GEN-001: the pre-written conclusion (note section 9) from the result files. CPU only.

The manifest names the result files of each unit. A unit with ``"j1": null`` is one whose
cross-model judge failed the gate (or was not run): it is decided under J0 and its judge
robustness is "not established". Nothing here chooses a label after seeing a result.
"""

from __future__ import annotations

import json
from pathlib import Path

from biprism import gen_study as gs


def _load(path: str | None) -> dict | None:
    return None if path is None else json.loads(Path(path).read_text(encoding="utf-8"))


def _verdict(result: dict | None) -> str | None:
    if result is None:
        return None
    return result["verdict"] if "verdict" in result else result["decision"]


def conclude(manifest: dict) -> dict:
    predictive_units, shares, pred_detail = {}, {}, {}
    for model, files in manifest["predictive"].items():
        j0, j1 = _load(files["j0"]), _load(files.get("j1"))
        predictive_units[model] = {
            "j0": j0["decision"],
            "j1": None if j1 is None else j1["decision"],
        }
        primary = j1 if j1 is not None else j0
        shares[model] = primary["share_before_answer"]["label"]
        pred_detail[model] = {
            "label_used": "j1" if j1 is not None else "j0",
            "decision": primary["decision"],
            "judge_robustness": gs.judge_concordance(
                j0["decision"], None if j1 is None else j1["decision"]
            ),
            "share": primary["share_before_answer"],
            "primary_contrast": primary["units"][str(primary["primary_layer"])][
                "primary_contrast_output_minus_fused_brier"
            ],
        }
    predictive = gs.predictive_wording(predictive_units)

    steer, steer_detail, reversed_targets = {}, {}, []
    for claim, files in manifest["causal"].items():
        j0, j1 = _load(files["j0"]), _load(files.get("j1"))
        used = j1 if j1 is not None else j0
        steer[claim] = _verdict(used)
        steer_detail[claim] = {
            "label_used": "j1" if j1 is not None else "j0",
            "verdict": _verdict(used),
            "judge_robustness": gs.judge_concordance(
                _verdict(j0), None if j1 is None else _verdict(j1)
            ),
            "targets": {t: v["label"] for t, v in used["targets"].items()},
        }
        reversed_targets += [
            f"{claim}:{t}" for t, v in used["targets"].items() if v["label"] == "reversed"
        ]

    ablation, ablation_detail = None, None
    if manifest.get("ablation"):
        j0, j1 = _load(manifest["ablation"]["j0"]), _load(manifest["ablation"].get("j1"))
        used = j1 if j1 is not None else j0
        ablation = _verdict(used)
        ablation_detail = {
            "label_used": "j1" if j1 is not None else "j0",
            "verdict": ablation,
            "judge_robustness": gs.judge_concordance(
                _verdict(j0), None if j1 is None else _verdict(j1)
            ),
            "targets": {t: v["label"] for t, v in used["targets"].items()},
        }
    causal = gs.causal_wording(steer, ablation, reversed_targets or None)
    return {
        "predictive": {"wording": predictive, "units": pred_detail},
        "causal": {"wording": causal, "steering": steer_detail, "ablation": ablation_detail},
        "share_before_answer": shares,
        "headline": gs.headline(predictive, causal, shares),
        "scope": (
            "Valid only for the models, layers, push sizes, datasets and judges listed in the "
            "units; nothing here bears on deception, hidden objectives, other model families, "
            "sizes or tasks."
        ),
    }
