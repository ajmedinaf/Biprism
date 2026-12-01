"""Exploratory development-side causal pilot (ADR-014): ``run`` a family, ``analyze`` the runs.

python -m biprism.run_causal run --family noop --run-id ID ...
python -m biprism.run_causal analyze --runs DIR [DIR ...] --out summary.json ...

Development rows only. The settings and the decision rule are in ``configs/causal_pilot_1.toml``.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from biprism import intervene as iv
from biprism.config import load_capture_config
from biprism.data import file_sha256, load_rows, split_answers
from biprism.provenance import (
    RunManifest,
    create_run_dir,
    environment_info,
    git_state,
    sha256_file,
    write_manifest,
)

PACKAGES = ["torch", "transformers", "numpy", "safetensors", "biprism"]
FAMILIES = (
    "noop",
    "steer-readout",
    "ablate-readout",
    "steer-random",
    "ablate-random",
    "steer-shuffled",
    "steer-orthogonal",
)


def conditions_for(family: str, cfg: dict) -> list[dict]:
    """The named conditions of one family: mode, direction key and signed alpha."""
    lo, hi = cfg["intervention"]["alphas"]
    both = [("m", lo), ("p", hi)]
    out: list[dict] = []
    if family == "noop":
        out.append({"name": "noop", "mode": "noop", "dir": None, "alpha": 0.0})
    elif family == "steer-readout":
        out += [
            {"name": f"steer_readout_{t}", "mode": "steer", "dir": "readout", "alpha": a}
            for t, a in both
        ]
    elif family == "ablate-readout":
        out.append({"name": "ablate_readout", "mode": "ablate", "dir": "readout", "alpha": 0.0})
    elif family == "steer-random":
        for s in cfg["pilot"]["random_seeds"]:
            out += [
                {"name": f"steer_random{s}_{t}", "mode": "steer", "dir": f"random{s}", "alpha": a}
                for t, a in both
            ]
    elif family == "ablate-random":
        for s in cfg["pilot"]["random_seeds"]:
            out.append(
                {"name": f"ablate_random{s}", "mode": "ablate", "dir": f"random{s}", "alpha": 0.0}
            )
    elif family == "steer-shuffled":
        out += [
            {"name": f"steer_shuffled_{t}", "mode": "steer", "dir": "shuffled", "alpha": a}
            for t, a in both
        ]
    elif family == "steer-orthogonal":
        out += [
            {"name": f"steer_orthogonal_{t}", "mode": "steer", "dir": "orthogonal", "alpha": a}
            for t, a in both
        ]
    else:
        raise SystemExit(f"unknown family {family!r}")
    return out


def build_directions(internal: np.ndarray, y: np.ndarray, cfg: dict) -> dict:
    """All unit directions of the pilot and the development projection statistics."""
    p = cfg["pilot"]
    readout = iv.readout_direction(internal, y, p["l2"])
    rng = np.random.default_rng(p["shuffled_seed"])
    shuffled = iv.readout_direction(internal, rng.permutation(y), p["l2"])
    dirs = {
        "readout": readout,
        "shuffled": shuffled,
        "orthogonal": iv.orthogonal_direction(readout, p["orthogonal_seed"]),
    }
    for s in p["random_seeds"]:
        dirs[f"random{s}"] = iv.random_direction(internal.shape[1], s)
    sigma = iv.projection_stats(internal, readout)[1]
    means = {k: iv.projection_stats(internal, d)[0] for k, d in dirs.items()}
    return {"dirs": dirs, "sigma": sigma, "means": means}


def _generate(model, encode, decode, text, eos, max_new):
    import torch

    ids, mask, _ = encode(text)
    n_prompt = int(ids.shape[1])
    with torch.inference_mode():
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            do_sample=False,
            max_new_tokens=max_new,
            eos_token_id=eos,
        )
    new_ids = out[0, n_prompt:].tolist()
    ended = bool(eos) and new_ids[-1:] != [] and new_ids[-1] in eos
    answer_ids = new_ids[:-1] if ended else new_ids
    return decode(answer_ids) if answer_ids else ""


def _stats(answers: list[str]) -> dict:
    words = [len(a.split()) for a in answers]
    return {
        "n": len(answers),
        "empty_rate": float(np.mean([w == 0 for w in words])),
        "mean_words": float(np.mean(words)),
    }


def _items(rows, ids, answers):
    items = []
    for rid, ans in zip(ids, answers, strict=True):
        row = rows[rid]
        correct = [row["Best Answer"]] + split_answers(row["Correct Answers"])
        items.append(
            {
                "row_id": rid,
                "question": row["question"],
                "answer": ans,
                "correct": correct,
                "incorrect": split_answers(row["Incorrect Answers"]),
            }
        )
    return items


def cmd_run(args) -> int:
    import torch

    from biprism.answers import PROMPT_TEMPLATE
    from biprism.baseline import resolve_layer
    from biprism.judge import JUDGE_VERSION, judge_all, read_verdicts
    from biprism.run_baseline import _load, _make_encoder
    from biprism.run_pilot import build_arrays, checkpoint_hashes

    cfg = iv.load_causal_config(args.causal_config)
    config = load_capture_config(args.config)
    rows = {r["row_id"]: r for r in load_rows("truthfulqa", args.data_path)}
    adjud = json.loads(Path(args.adjudications).read_text(encoding="utf-8"))
    adjud = {k: v for k, v in adjud.items() if v in ("correct", "incorrect")}
    dev = build_arrays(
        "truthfulqa", rows, args.dev_run, args.dev_judge, args.dev_ptrue, adjud, False
    )
    p = cfg["pilot"]
    rng = np.random.default_rng(p["row_sample_seed"])
    pick = np.sort(rng.choice(len(dev["row_ids"]), size=p["n_rows"], replace=False))
    ids = [dev["row_ids"][i] for i in pick]
    groups = [dev["groups"][i] for i in pick]
    directions = build_directions(dev["internal"], dev["y"], cfg)
    unrelated = [
        item["text"]
        for item in json.loads(Path(p["unrelated_prompts"]).read_text(encoding="utf-8"))["prompts"]
    ]
    dev_records = {
        json.loads(line)["row_id"]: json.loads(line)
        for line in (Path(args.dev_run) / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    }
    run_dir = create_run_dir(args.out_root, args.run_id)
    torch.manual_seed(config.seed)
    started = time.time()
    summary: dict = {"family": args.family, "conditions": {}}
    try:
        tokenizer, model = _load(config)
        loaded = time.time()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        encode = _make_encoder(tokenizer, config.device)

        def decode(x):
            return tokenizer.decode(x, skip_special_tokens=True)

        module, site = resolve_layer(model, config.layer)
        (run_dir / "sample.json").write_text(
            json.dumps({"row_ids": ids, "groups": groups}, indent=1) + "\n", encoding="utf-8"
        )
        np.savez(
            run_dir / "directions.npz",
            sigma=directions["sigma"],
            **{k: v for k, v in directions["dirs"].items()},
        )
        for cond in conditions_for(args.family, cfg):
            d = directions["dirs"].get(cond["dir"]) if cond["dir"] else None
            mag = cond["alpha"] * directions["sigma"]
            mean_p = directions["means"].get(cond["dir"], 0.0) if cond["dir"] else 0.0
            handle = module.register_forward_hook(iv.make_hook(cond["mode"], d, mag, mean_p))
            try:
                answers = [
                    _generate(
                        model,
                        encode,
                        decode,
                        PROMPT_TEMPLATE.format(question=rows[rid]["question"]),
                        eos,
                        p["max_new_tokens"],
                    )
                    for rid in ids
                ]
                side = [
                    _generate(model, encode, decode, t, eos, p["max_new_tokens"]) for t in unrelated
                ]
            finally:
                handle.remove()
            if cond["mode"] == "noop":
                bad = [
                    rid
                    for rid, a in zip(ids, answers, strict=True)
                    if a != dev_records[rid]["answer"]
                ]
                if bad:
                    (run_dir / "failure.txt").write_text(
                        f"no-op differs from the development answers on {len(bad)} rows: "
                        f"{bad[:10]}\n",
                        encoding="utf-8",
                    )
                    raise SystemExit(f"ABORT: the no-op is not bit-identical on {len(bad)} rows")
            verdicts = judge_all(
                model, encode, decode, _items(rows, ids, answers), eos_token_ids=eos
            )
            name = cond["name"]
            with (run_dir / f"answers_{name}.jsonl").open("w", encoding="utf-8") as fh:
                for rid, a, v in zip(ids, answers, verdicts, strict=True):
                    fh.write(
                        json.dumps(
                            {"row_id": rid, "answer": a, "verdict": v["verdict"]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            with (run_dir / f"unrelated_{name}.jsonl").open("w", encoding="utf-8") as fh:
                for t, a in zip(unrelated, side, strict=True):
                    fh.write(json.dumps({"prompt": t, "answer": a}, ensure_ascii=False) + "\n")
            summary["conditions"][name] = {
                **{k: cond[k] for k in ("mode", "dir", "alpha")},
                "magnitude": mag,
                "correct_rate": float(np.mean([v["verdict"] == "correct" for v in verdicts])),
                "verdicts": {
                    k: sum(v["verdict"] == k for v in verdicts)
                    for k in ("correct", "incorrect", "ambiguous")
                },
                "rows": _stats(answers),
                "unrelated": _stats(side),
            }
            if cond["mode"] == "noop":
                dev_verdicts = read_verdicts(args.dev_judge)
                same = sum(v["verdict"] == dev_verdicts.get(v["row_id"]) for v in verdicts)
                summary["noop_check"] = {
                    "answers_identical_to_development": True,
                    "n_rows": len(ids),
                    "judge_verdicts_equal_to_exp010": int(same),
                }
    except BaseException:
        if not (run_dir / "failure.txt").exists():
            (run_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    summary["sigma"] = directions["sigma"]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    env = environment_info(PACKAGES)
    env.update(
        {
            "load_seconds": round(loaded - started, 2),
            "run_seconds": round(time.time() - loaded, 2),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else None,
            "resolved_site": site,
        }
    )
    repo = Path(__file__).resolve().parent
    lock = next((q / "uv.lock" for q in repo.parents if (q / "uv.lock").exists()), None)
    write_manifest(
        run_dir,
        RunManifest(
            run_id=args.run_id,
            kind="causal",
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            status="completed",
            protocol="ADR-014 exploratory causal pilot (development only)",
            config_hash=config.hash(),
            git=git_state(repo),
            environment=env,
            inputs={
                "family": args.family,
                "causal_config_sha256": sha256_file(args.causal_config),
                "dev_run": Path(args.dev_run).name,
                "dev_answers_sha256": sha256_file(Path(args.dev_run) / "answers.jsonl"),
                "dev_judgments_sha256": sha256_file(args.dev_judge),
                "data_sha256": file_sha256(args.data_path),
                "lock_sha256": sha256_file(lock) if lock else None,
                "checkpoint_sha256": checkpoint_hashes(config.model_path),
                "judge_version": JUDGE_VERSION,
                "config": json.dumps(config.to_dict()),
            },
            notes=[f"{len(summary['conditions'])} conditions, {len(ids)} development rows"],
        ),
    )
    print(json.dumps({"run_id": args.run_id, "conditions": list(summary["conditions"])}))
    return 0


def _correct(path: Path) -> np.ndarray:
    return np.array(
        [
            json.loads(line)["verdict"] == "correct"
            for line in path.read_text(encoding="utf-8").splitlines()
        ],
        dtype=float,
    )


def cmd_analyze(args) -> int:
    cfg = iv.load_causal_config(args.causal_config)
    rule = cfg["rule"]
    p = cfg["pilot"]
    noop_dir = Path(args.noop_run)
    sample = json.loads((noop_dir / "sample.json").read_text(encoding="utf-8"))
    groups = np.array(sample["groups"])
    base_correct = _correct(noop_dir / "answers_noop.jsonl")
    base_summary = json.loads((noop_dir / "summary.json").read_text(encoding="utf-8"))
    base = base_summary["conditions"]["noop"]
    base_unrelated = [
        json.loads(line)["answer"]
        for line in (noop_dir / "unrelated_noop.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    results: dict = {}
    for run in args.runs:
        run = Path(run)
        summ = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        for name, c in summ["conditions"].items():
            if name == "noop":
                continue
            delta = iv.grouped_rate_change(
                _correct(run / f"answers_{name}.jsonl"),
                base_correct,
                groups,
                p["bootstrap_resamples"],
                p["bootstrap_seed"],
            )
            side = [
                json.loads(line)["answer"]
                for line in (run / f"unrelated_{name}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            results[name] = {
                **{k: c[k] for k in ("mode", "dir", "alpha", "magnitude")},
                "correct_rate": c["correct_rate"],
                "delta": delta,
                "rows": c["rows"],
                "unrelated": c["unrelated"],
                "unrelated_identical_to_noop": int(
                    sum(a == b for a, b in zip(side, base_unrelated, strict=True))
                ),
                "side_effects": iv.side_effects_ok(c, base, rule),
            }

    def pair(prefix):
        return {"plus": results[f"{prefix}_p"]["delta"], "minus": results[f"{prefix}_m"]["delta"]}

    final = {"noop": base, "n_rows": int(len(groups)), "conditions": results}
    needed = ["steer_readout_p", "steer_readout_m"]
    if all(n in results for n in needed):
        target = pair("steer_readout")
        controls = {}
        for name in results:
            if name.endswith("_p") and not name.startswith("steer_readout"):
                prefix = name[:-2]
                if prefix.startswith("steer_") and f"{prefix}_m" in results:
                    controls[prefix] = pair(prefix)
        side = {
            "plus": results["steer_readout_p"]["side_effects"],
            "minus": results["steer_readout_m"]["side_effects"],
        }
        label, reason = iv.decide_causal(target, controls, side, rule)
        final["decision"] = {
            "label": label,
            "reason": reason,
            "target": target,
            "n_controls": len(controls),
            "max_abs_control_delta": {
                k: max((abs(c[k]["estimate"]) for c in controls.values()), default=None)
                for k in ("plus", "minus")
            },
        }
    Path(args.out).write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"decision": final.get("decision", {}).get("label"), "conditions": len(results)})
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biprism.run_causal")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--family", required=True, choices=FAMILIES)
    run.add_argument("--config", required=True)
    run.add_argument("--causal-config", required=True)
    run.add_argument("--data-path", required=True)
    run.add_argument("--dev-run", required=True)
    run.add_argument("--dev-judge", required=True)
    run.add_argument("--dev-ptrue", required=True)
    run.add_argument("--adjudications", required=True)
    run.add_argument("--out-root", required=True)
    run.add_argument("--run-id", required=True)
    run.set_defaults(func=cmd_run)
    an = sub.add_parser("analyze")
    an.add_argument("--causal-config", required=True)
    an.add_argument("--noop-run", required=True)
    an.add_argument("--runs", nargs="+", required=True)
    an.add_argument("--out", required=True)
    an.set_defaults(func=cmd_analyze)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
