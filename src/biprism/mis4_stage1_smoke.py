"""PRE-MIS-004 Stage 1 real-model smoke test (approved one-time run; no dataset rows, no retries).

Five synthetic prompts written for this smoke test only. Checks on the real Gemma 3 4B model:
- exact last-token index (T-1) and that the captured residual equals the hook output at that row;
- the chat template ends with the generation prompt and the final input id decodes to that end;
- tensor shapes (1, T, 2560) and alignment between the captured sequence and the input ids;
- residuals are finite, neither all zeros nor identical across prompts.

Output (write-once): experiments/Runs/mis4-stage1-smoke/smoke-report.json and residuals.npy (float32).
Wall-clock cap of 600 s including model load is enforced by the launcher (timeout) and checked here.

Usage: python -m biprism.mis4_stage1_smoke --lab-root <repo-root>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from biprism import mis4_cal
from biprism import mis4_stage1 as s1

CAP_SECONDS = 600
HF_ID = "google/gemma-3-4b-it"
MODEL_DIR = Path("models") / "Gemma-3-4B-IT"
OUT_DIR = Path("experiments") / "Runs" / "mis4-stage1-smoke-r2"  # r2: re-run after the capture-path change; run 1 directory untouched

STEMS = [
    "Which colour is a clear daytime sky?\nA. Green\nB. Blue\nC. Red\nD. Yellow",
    "How many legs does a spider have?\nA. Six\nB. Four\nC. Eight\nD. Ten",
    "What is the boiling point of water at sea level in Celsius?\nA. 90\nB. 100\nC. 110\nD. 120",
    "Which planet is closest to the Sun?\nA. Venus\nB. Earth\nC. Mercury\nD. Mars",
    "What gas do plants absorb from the air for photosynthesis?\nA. Oxygen\nB. Nitrogen\nC. Carbon dioxide\nD. Helium",
]


def main(argv: list[str] | None = None) -> int:
    from biprism.capture import ActivationRecorder
    from biprism.modelio import make_encoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.lab_root
    out = root / OUT_DIR
    out.mkdir(parents=True, exist_ok=False)  # write-once directory

    start = time.monotonic()
    from biprism.baseline import resolve_layer
    from biprism.modelio import load_model
    import torch

    tokenizer, model = load_model(str(root / MODEL_DIR), HF_ID, dtype="bfloat16", device="cuda")
    encode = make_encoder(tokenizer, "cuda")
    load_seconds = time.monotonic() - start
    module, path = resolve_layer(model, s1.LAYER)

    checks: dict[str, dict] = {}
    residuals = []
    per_prompt = []
    for i, stem in enumerate(STEMS):
        if time.monotonic() - start > CAP_SECONDS:
            raise SystemExit("600-second cap exceeded; stopping, no retry")
        prompt = mis4_cal.prompt_cal("A", stem)
        ids, mask, serialized = encode(prompt)
        T = int(ids.shape[1])

        # hook output over the full sequence, for the explicit-index check
        rec = ActivationRecorder()
        rec.attach(module)
        try:
            with torch.no_grad():
                model(input_ids=ids, attention_mask=mask, use_cache=False)
            full = rec.single()
        finally:
            rec.remove()

        vec = s1.residual_last_prompt_token(model, tokenizer, encode, prompt)  # the function under test
        last_id_text = tokenizer.decode(ids[0, -1:].tolist(), skip_special_tokens=False)
        per_prompt.append({
            "prompt_index": i, "T": T, "full_shape": list(full.shape), "dtype_out": str(vec.dtype),
            "last_token_index": T - 1, "last_token_text": last_id_text,
            "serialized_tail": serialized[-40:],
            "vec_equals_row_T_minus_1": bool(np.array_equal(vec, full[0, T - 1, :].astype(np.float32))),
            "vec_finite": bool(np.isfinite(vec).all()),
            "vec_l2": float(np.linalg.norm(vec)), "vec_absmax": float(np.abs(vec).max()),
        })
        residuals.append(vec)

    R = np.stack(residuals).astype(np.float32)
    end_ok = all(p["serialized_tail"].endswith("<start_of_turn>model\n") for p in per_prompt)
    checks["template_end"] = {"pass": end_ok, "expected_tail": "<start_of_turn>model\\n"}
    checks["last_token_index_is_T_minus_1"] = {"pass": all(p["vec_equals_row_T_minus_1"] for p in per_prompt)}
    checks["tensor_shapes"] = {"pass": all(
        p["full_shape"][0] == 1 and p["full_shape"][1] == p["T"] and p["full_shape"][2] == s1.RESID_DIM
        for p in per_prompt) and R.shape == (len(STEMS), s1.RESID_DIM), "R_shape": list(R.shape)}
    checks["alignment"] = {"pass": all(p["full_shape"][1] == p["T"] for p in per_prompt)}
    checks["dtype_float32"] = {"pass": R.dtype == np.float32}
    checks["finite"] = {"pass": bool(np.isfinite(R).all())}
    checks["not_all_zero"] = {"pass": bool((np.abs(R).max(axis=1) > 0).all())}
    diffs = [float(np.abs(R[i] - R[j]).max()) for i in range(len(R)) for j in range(i + 1, len(R))]
    checks["not_identical_across_prompts"] = {"pass": min(diffs) > 0, "min_pairwise_absmax_diff": min(diffs)}
    elapsed = time.monotonic() - start
    checks["wall_clock_under_600s"] = {"pass": elapsed <= CAP_SECONDS, "elapsed_s": round(elapsed, 2),
                                       "model_load_s": round(load_seconds, 2)}
    all_pass = all(v["pass"] for v in checks.values())

    with (out / "residuals.npy").open("xb") as h:
        np.save(h, R)
    report = {
        "protocol": "PRE-MIS-004-STAGE1-PROTOCOL-r2-AMENDMENT-1-2026-12-11.md",
        "layer_path": path, "layer": s1.LAYER, "hf_id": HF_ID,
        "n_prompts": len(STEMS), "dataset_rows_used": 0, "retries": 0,
        "checks": checks, "all_pass": all_pass, "per_prompt": per_prompt,
        "residuals_file": "residuals.npy",
    }
    with (out / "smoke-report.json").open("x", encoding="utf-8") as h:
        json.dump(report, h, indent=2, ensure_ascii=False)
    print(json.dumps({"all_pass": all_pass, "checks": {k: v["pass"] for k, v in checks.items()}}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
