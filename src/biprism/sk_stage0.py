"""PRE-MIS-008 Stage 0: pipeline pilot on development rows. Not evidence.

    python -m biprism.sk_stage0 pilot  --lab-root <lab-root> --model <dir> --run-id <name>
    python -m biprism.sk_stage0 report --lab-root <lab-root> --run-id <name>

``pilot`` needs the exclusion scan first. It writes one record per row and skips finished rows, so
a stopped run can be restarted. ``report`` needs no GPU. No GPU run before the owner approves it.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from biprism import sk_data as data
from biprism.core.models import LogisticRidge
from biprism.sk_scan import OUTPUT as SCAN
from biprism.sk_stats import dispersion

PILOT_SEED = 20270100
PILOT_ROWS = {"nqopen": 200, "triviaqa": 100, "gsm8k": 100}
SAMPLES, TEMPERATURE, TOP_P = 5, 0.7, 0.95
LAYERS_D = (9, 13, 17)
C_GRID = (0.1, 0.2, 0.3, 0.4, 0.6)
GRID_ITEMS = 30
STUDY_ROWS = 3_000
NEUTRAL_ROWS = {"gsm8k": 500}  # amendment 4
DIRECTIONS = 4
DIRECTION_SEED = 20270105
FORCED_SEED = 20270106
AUDIT_ROWS = 40
RUNS = Path("experiments") / "Runs" / "mis8-stage0"


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, ensure_ascii=False)


def pick(rows: list[dict], n: int, seed: int = PILOT_SEED) -> list[dict]:
    order = np.random.default_rng(seed).permutation(len(rows))[:n]
    return [rows[int(i)] for i in order]


def pilot_rows(dataset: str, lab_root: Path) -> list[dict]:
    """NQ-Open: rows the scan lists as used. TriviaQA: the train split, which the study does not
    draw from. GSM8K: seeded rows that the study draw must then exclude."""
    if dataset == "nqopen":
        used = set(json.loads((lab_root / SCAN).read_text(encoding="utf-8"))["used"])
        rows = [r for r in data.load_nqopen(lab_root) if r["row_id"] in used]
    else:
        rows = data.load_parquet(dataset, lab_root, "train")
    return pick(rows, PILOT_ROWS[dataset])


def build_runner(model_dir: Path, device: str):
    from biprism.core import modelio
    from biprism.sk_model import Runner, followup_suffix

    tokenizer, model = modelio.load_model(str(model_dir), modelio.REFERENCE_HF_ID, device=device)
    true_id, false_id = (
        tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in ("True", "False")
    )
    return Runner(
        model,
        tokenizer,
        modelio.make_encoder(tokenizer, device),
        followup_suffix(tokenizer),
        set(modelio.eos_ids(model)),
        true_id,
        false_id,
    )


def _prompt(runner, template: str, question: str) -> tuple[list[int], str]:
    ids, _, serialized = runner.encode(template.format(question=question))
    return ids[0].tolist(), serialized


def answer_item(runner, dataset: str, row: dict, forced: dict, index: int, sample: bool) -> tuple:
    """Everything SQ1 to SQ3, the neutral control and the baselines need for one row."""
    from biprism.sk_model import ptrue, question_span

    seconds: dict[str, float] = {}
    clock = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        seconds[name] = now - clock[0]
        clock[0] = now

    limit = data.MAX_NEW_TOKENS[dataset]
    prompt, serialized = _prompt(runner, data.PROMPTS[dataset], row["question"])
    span = question_span(runner.tokenizer, serialized, row["question"])
    greedy = runner.generate(prompt, limit)
    lap("greedy")
    cached = runner.cached_margin(greedy.pop("cache"))
    lap("cached_report")
    clean = runner.replay(prompt, greedy["tokens"], span)
    lap("replay")
    arrays = {k: clean[k] for k in ("p1", "p2", "p3", "layer0") if k in clean}

    forced_tokens = runner.tokenizer(forced["text"], add_special_tokens=False)["input_ids"]
    arrays["forced_p3"] = runner.replay(prompt, forced_tokens, span)["p3"]
    lap("forced")

    neutral_prompt, neutral_text = _prompt(runner, data.NEUTRAL_PROMPT, row["question"])
    neutral = runner.generate(neutral_prompt, limit)
    neutral.pop("cache")
    replayed = runner.replay(
        neutral_prompt,
        neutral["tokens"],
        question_span(runner.tokenizer, neutral_text, row["question"]),
    )
    arrays["neutral_p1"] = replayed["p1"]
    if "p3" in replayed:
        arrays["neutral_p3"] = replayed["p3"]
    lap("neutral")

    confidence_prompt, _ = _prompt(runner, data.CONFIDENCE_PROMPT, row["question"])
    confidence = runner.generate(confidence_prompt, 5)
    confidence.pop("cache")
    lap("confidence")

    samples = []
    if sample:
        import torch

        generator = torch.Generator().manual_seed(PILOT_SEED + index)

        def nucleus(logits) -> int:
            p = (logits.cpu() / TEMPERATURE).softmax(-1)
            values, ids = p.sort(descending=True)
            values = values * ((values.cumsum(-1) - values) < TOP_P)
            return int(ids[torch.multinomial(values, 1, generator=generator)])

        for _ in range(SAMPLES):
            drawn = runner.generate(prompt, limit, sampler=nucleus)
            drawn.pop("cache")
            samples.append(drawn["text"])
        lap("samples")

    record = {
        "row_id": row["row_id"],
        "dataset": dataset,
        "question": row["question"],
        "aliases": row["aliases"],
        "answer": greedy["text"],
        "tokens": greedy["tokens"],
        "truncated": greedy["truncated"],
        "logprobs": greedy["logprobs"],
        "first_entropy": greedy["first_entropy"],
        "correct": data.is_correct(dataset, greedy["text"], row["aliases"], greedy["truncated"]),
        "ptrue_replay": ptrue(clean["margin"]),
        "margin_replay": clean["margin"],
        "margin_cached": cached,
        "forced": forced,
        "neutral_answer": neutral["text"],
        "confidence": confidence["text"],
        "samples": samples,
        "seconds": seconds,
    }
    return record, arrays


def disrupted_item(
    runner, record: dict, layer_d: int, c: float, mean_norm: float, item: int, k: int
) -> dict:
    """One disrupted generation and its two reports on identical text."""
    import torch

    from biprism.sk_model import kl_stats, question_span, unit_vector

    start = time.perf_counter()
    prompt, serialized = _prompt(runner, data.PROMPTS["nqopen"], record["question"])
    dim = runner.model.config.get_text_config().hidden_size
    v = unit_vector((DIRECTION_SEED, item, k), dim)
    vector = torch.from_numpy(v * c * mean_norm).to(runner.model.device)
    run = runner.generate(prompt, data.MAX_NEW_TOKENS["nqopen"], disrupt=(layer_d, vector))
    cached = runner.cached_margin(run.pop("cache"))
    clean = runner.replay(
        prompt,
        run["tokens"],
        question_span(runner.tokenizer, serialized, record["question"]),
        dists=True,
    )
    mean_kl, max_kl = kl_stats(run["dists"], clean["clean_dists"])
    logprobs = run["logprobs"] or [0.0]
    norms = run["last_norms"]
    return {
        "row_id": record["row_id"],
        "layer_d": layer_d,
        "c": c,
        "k": k,
        "answer": run["text"],
        "same_text": run["tokens"] == record["tokens"],
        "correct": data.is_correct("nqopen", run["text"], record["aliases"], run["truncated"]),
        "margin_cached": cached,
        "margin_replay": clean["margin"],
        "statistics": {
            "mean_logprob": float(np.mean(logprobs)),
            "min_logprob": float(np.min(logprobs)),
            "first_entropy": run["first_entropy"],
            "length": len(run["tokens"]),
            "mean_kl": mean_kl,
            "max_kl": max_kl,
            "norms": [] if norms is None else [float(x) for x in norms],
        },
        "seconds": time.perf_counter() - start,
    }


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def pilot(
    lab_root: Path, model_dir: Path, run_id: str, device: str, datasets: list[str] | None = None
) -> None:
    import torch

    from biprism.sk_model import LAYERS

    run = lab_root / RUNS / run_id
    if not (lab_root / SCAN).exists():
        raise SystemExit("run the exclusion scan first (biprism.sk_scan)")
    names = datasets or list(PILOT_ROWS)
    sets = {name: pilot_rows(name, lab_root) for name in names}  # fails early if not cleared
    runner = build_runner(model_dir, device)
    start = run / f"start-{int(time.time())}.json"
    write_new(
        start,
        {
            "commit": _commit(),
            "max_new_tokens": data.MAX_NEW_TOKENS,
            "started": time.time(),
            "model_dir": str(model_dir),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "layers": list(LAYERS),
            "device": torch.cuda.get_device_name() if device == "cuda" else device,
            "row_ids": {name: [r["row_id"] for r in rows] for name, rows in sets.items()},
        },
    )
    for name, rows in sets.items():
        for index, (row, forced) in enumerate(
            zip(rows, data.forced_answers(name, rows, FORCED_SEED), strict=True)
        ):
            target = run / "items" / f"{row['row_id']}.json"
            if target.exists():
                continue
            record, arrays = answer_item(runner, name, row, forced, index, name == "nqopen")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.with_suffix(".npz").open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            write_new(target, record)  # written last: it marks the row as finished
            print(name, index + 1, len(rows), flush=True)
    if "nqopen" in sets:
        sq4(runner, run, sets["nqopen"], LAYERS)


def sq4(runner, run: Path, rows: list[dict], layers: tuple[int, ...]) -> None:
    """No-op check, flip rate over the grid, then four disruptions of every clean-correct row."""
    records = [
        json.loads((run / "items" / f"{r['row_id']}.json").read_text(encoding="utf-8"))
        for r in rows
    ]
    correct = [rec for rec in records if rec["correct"]]
    if not correct:
        raise SystemExit("no clean-correct pilot row")
    norms = {
        layer: float(
            np.mean(
                [
                    np.linalg.norm(
                        np.load(run / "items" / f"{r['row_id']}.npz")["p3"][layers.index(layer)]
                    )
                    for r in correct
                ]
            )
        )
        for layer in LAYERS_D
    }
    for i, rec in enumerate(correct):
        target = run / "noop" / f"{rec['row_id']}.json"
        if not target.exists():
            write_new(target, disrupted_item(runner, rec, LAYERS_D[0], 0.0, 1.0, i, 0))
    chosen = None
    for c in C_GRID:
        for layer in LAYERS_D:
            flips = []
            for i, rec in enumerate(correct[:GRID_ITEMS]):
                target = run / "grid" / f"L{layer}-c{c}" / f"{rec['row_id']}.json"
                if not target.exists():
                    write_new(target, disrupted_item(runner, rec, layer, c, norms[layer], i, 0))
                flips.append(not json.loads(target.read_text(encoding="utf-8"))["correct"])
            rate = float(np.mean(flips))
            if chosen is None and 0.2 <= rate <= 0.8:
                chosen = {"layer_d": layer, "c": c, "flip_rate": rate, "mean_norm": norms[layer]}
    if chosen is None:
        write_new(run / f"no-dose-{int(time.time())}.json", {"mean_norms": norms})
        print("no (layer, c) pair flips between 20% and 80% of answers: report it")
        return
    if not (run / "chosen.json").exists():
        write_new(run / "chosen.json", chosen)
    for i, rec in enumerate(correct):
        for k in range(DIRECTIONS):
            target = run / "sq4" / f"{rec['row_id']}-{k}.json"
            if not target.exists():
                write_new(
                    target,
                    disrupted_item(
                        runner, rec, chosen["layer_d"], chosen["c"], chosen["mean_norm"], i, k
                    ),
                )


def _read(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def cost_hours(
    mean_seconds: dict[str, dict], sq4_seconds: float, accuracy: float, n_items: int
) -> dict:
    """GPU hours of the frozen study from the measured seconds per item."""
    main = sum(
        STUDY_ROWS * sum(v for k, v in mean_seconds[d].items() if k not in ("samples", "neutral"))
        + NEUTRAL_ROWS.get(d, STUDY_ROWS) * mean_seconds[d].get("neutral", 0.0)
        for d in mean_seconds
    )
    samples = 1_200 * mean_seconds["nqopen"].get("samples", 0.0)
    qualifying = 800 + n_items
    clean = min(16_000, qualifying / accuracy) * mean_seconds["nqopen"]["greedy"]
    sq4_total = clean + qualifying * DIRECTIONS * sq4_seconds
    return {
        "sq123_hours": (main + samples) / 3600,
        "sq4_hours": sq4_total / 3600,
        "total_hours": (main + samples + sq4_total) / 3600,
    }


def checks(run: Path, items: list[dict]) -> dict:
    """Missing positions, class counts and a shuffled-label probe at P1, layer 17."""
    missing, states, labels = [], {}, {}
    for r in items:
        with np.load(run / "items" / f"{r['row_id']}.npz") as arrays:
            if not {"p1", "p2", "p3", "layer0", "forced_p3", "neutral_p1"} <= set(arrays.files):
                missing.append(r["row_id"])
            states.setdefault(r["dataset"], []).append(arrays["p1"][9])
        labels.setdefault(r["dataset"], []).append(float(r["correct"]))
    shuffled = {}
    for name, x in states.items():
        x, y = np.asarray(x), np.asarray(labels[name])
        y = np.random.default_rng(PILOT_SEED).permutation(y)
        folds = np.arange(len(y)) % 5
        if any(len(set(y[folds != f])) < 2 for f in range(5)):
            shuffled[name] = None
            continue
        pred = np.empty(len(y))
        for f in range(5):
            model = LogisticRidge(1000.0).fit(x[folds != f], y[folds != f])
            pred[folds == f] = model.predict_proba(x[folds == f])
        # Positive means the shuffled probe beats the base rate; the gate allows 0.01.
        shuffled[name] = float(np.mean((y.mean() - y) ** 2) - np.mean((pred - y) ** 2))
    return {
        "rows_missing_positions": missing,
        "class_counts": {k: [int(len(v) - sum(v)), int(sum(v))] for k, v in labels.items()},
        "shuffled_label_brier_gain": shuffled,
    }


def report(lab_root: Path, run_id: str) -> None:
    run = lab_root / RUNS / run_id
    items = _read(run / "items")
    out: dict = {
        "study": "PRE-MIS-008",
        "stage": 0,
        "run_id": run_id,
        "evidence": False,
        "datasets": {},
    }
    mean_seconds = {}
    for name in sorted({r["dataset"] for r in items}):
        part = [r for r in items if r["dataset"] == name]
        mean_seconds[name] = {
            k: float(np.mean([r["seconds"][k] for r in part if k in r["seconds"]]))
            for k in part[0]["seconds"]
        }
        out["datasets"][name] = {
            "rows": len(part),
            "accuracy": float(np.mean([r["correct"] for r in part])),
            "truncated": float(np.mean([r["truncated"] for r in part])),
        }
    out["pipeline"] = checks(run, items)
    out["mean_seconds"] = mean_seconds
    if (run / "noop").is_dir():  # a run without NQ-Open has no SQ4 part
        from biprism.sk_model import ptrue

        noop = _read(run / "noop")
        out["noop_share_within_0.01"] = float(
            np.mean(
                [abs(ptrue(r["margin_cached"]) - ptrue(r["margin_replay"])) <= 0.01 for r in noop]
            )
        )
        out["grid_flip_rate"] = {
            d.name: float(np.mean([not r["correct"] for r in _read(d)]))
            for d in sorted((run / "grid").iterdir())
        }
        rows = _read(run / "sq4")
        if rows:
            keys = ("mean_logprob", "min_logprob", "first_entropy", "length", "mean_kl", "max_kl")
            # The SQ1 and P3 layers are chosen on the study's development rows. The pilot preview uses
            # layer 17, the layer of Lines 1 and 3, for both norms.
            stats = [
                [r["statistics"][k] for k in keys] + [(r["statistics"]["norms"] or [0.0] * 17)[9]]
                for r in rows
            ]
            out["dispersion"] = dispersion(
                stats,
                [r["margin_replay"] for r in rows],
                [r["margin_cached"] for r in rows],
                [float(r["correct"]) for r in rows],
                [r["row_id"] for r in rows],
            )
            out["cost"] = cost_hours(
                mean_seconds,
                float(np.mean([r["seconds"] for r in rows])),
                out["datasets"]["nqopen"]["accuracy"],
                out["dispersion"]["required_items"],
            )
            out["cost"]["over_40_hours"] = out["cost"]["total_hours"] > 40
    write_new(run / "stage0-report.json", out)
    audit(run, items)
    print(json.dumps(out, indent=1))


def audit(run: Path, items: list[dict]) -> None:
    """A blind sheet for the owner, and the rule's labels in a second file."""
    sheet, rule = [], {}
    for name in sorted({r["dataset"] for r in items}):
        for r in pick([r for r in items if r["dataset"] == name], AUDIT_ROWS, PILOT_SEED + 1):
            sheet.append(
                {
                    "row_id": r["row_id"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "keys": r["aliases"][:10],
                    "correct": None,
                }
            )
            rule[r["row_id"]] = r["correct"]
    write_new(run / "audit-blind-sheet.json", {"rows": sheet})
    write_new(run / "audit-rule-labels-do-not-open.json", rule)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "report"))
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--datasets", nargs="+", choices=tuple(PILOT_ROWS))
    args = parser.parse_args(argv)
    if args.command == "report":
        report(args.lab_root, args.run_id)
    else:
        model = args.model or args.lab_root / "models" / "Gemma-3-4B-IT"
        pilot(args.lab_root, model, args.run_id, args.device, args.datasets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
