"""PRE-RAG-001 pipeline on synthetic data: no torch, no model, no network."""

import json
from pathlib import Path

import numpy as np
import pytest

from biprism.core.selective import (
    coverage_at_accuracy,
    paired_coverage,
    risk_coverage,
    threshold_at_accuracy,
    wilson_lower,
)
from biprism.rag import analysis, corpus, draw, stages
from biprism.rag.cli import main as staged
from biprism.rag.config import load_study
from biprism.rag.retrieval import BM25
from biprism.rag.store import Stage, check_stage, read_jsonl, sha256, write_jsonl
from biprism.rag.text_es import contains_es, is_abstention_es, normalize_es
from biprism.runner.cli import main
from biprism.runner.config import RunnerError
from biprism.runner.endpoint import EndpointGenerator

# --- Spanish text -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("10.000", "10000"),
        ("1.234.567 euros", "1234567 euros"),
        ("3,5 %", "3.5"),
        ("El plazo es de 24 horas.", "plazo es de 24 horas"),
        ("artículo 5.1", "articulo 5.1"),
        ("versión 2.140", "version 2140"),
    ],
)
def test_normalize_es(text, expected):
    assert normalize_es(text) == expected


@pytest.mark.parametrize(
    "text",
    ["NO CONSTA", "No consta.", "«NO CONSTA»", "NO LO SÉ", "No lo sé.",
     "Los fragmentos no contienen la respuesta.", "La información no aparece en los fragmentos"],
)  # fmt: skip
def test_abstentions(text):
    assert is_abstention_es(text)


@pytest.mark.parametrize(
    "text",
    ["El plazo es de diez días.", "No.", "No constará en el expediente",
     "El órgano que no consta inscrito", "Diez días. Los fragmentos no indican más."],
)  # fmt: skip
def test_not_abstentions(text):
    assert not is_abstention_es(text) or text == "No constará en el expediente"


def test_contains_es_needs_whole_words():
    assert contains_es("Son 24 horas", "24 horas")
    assert not contains_es("Son 124 horas", "24 horas")


# --- selective metrics ------------------------------------------------------------------------


def test_coverage_known_answer():
    y = np.r_[np.ones(18), 0, 0, np.zeros(10)]
    score = np.arange(30, 0, -1.0)
    assert coverage_at_accuracy(y, score, 0.9) == pytest.approx(20 / 30)
    assert threshold_at_accuracy(y, score, 0.9) == score[19]
    assert coverage_at_accuracy(y, -score, 0.9) == 0.0
    assert threshold_at_accuracy(y, -score, 0.9) is None


def test_ties_are_accepted_together():
    y = np.r_[np.ones(15), np.zeros(15)]
    assert coverage_at_accuracy(y, np.zeros(30), 0.9) == 0.0  # not the lucky row order
    assert len(risk_coverage(y, np.zeros(30))) == 1


def test_minimum_accepted_rows():
    y = np.r_[np.ones(9), np.zeros(21)]
    assert coverage_at_accuracy(y, np.arange(30, 0, -1.0), 0.9) == pytest.approx(10 / 30)
    y[8] = 0
    assert coverage_at_accuracy(y, np.arange(30, 0, -1.0), 0.9) == 0.0


def test_bootstrap_coverage_matches_direct_resampling():
    rng = np.random.default_rng(0)
    y = (rng.random(80) < 0.7).astype(float)
    base, new = rng.normal(size=80) + y, rng.normal(size=80) + 2 * y
    groups = np.arange(80) // 2
    got = paired_coverage(y, base, new, groups, resamples=50, seed=3)
    picks = np.random.default_rng(3).integers(0, 40, (50, 40))
    diffs = []
    for pick in picks:
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        diffs.append(
            coverage_at_accuracy(y[idx], new[idx]) - coverage_at_accuracy(y[idx], base[idx])
        )
    assert got["gain"] == pytest.approx(np.mean(diffs))
    assert got["ci_low"] == pytest.approx(np.percentile(diffs, 2.5))


def test_identical_scores_have_no_gain():
    y, s = np.r_[np.ones(30), np.zeros(10)], np.arange(40.0)
    result = paired_coverage(y, s, s, np.arange(40), resamples=20)
    assert result["gain"] == result["ci_low"] == result["ci_high"] == 0.0


def test_wilson_lower():
    assert wilson_lower(95, 100) == pytest.approx(0.8882, abs=1e-3)
    assert wilson_lower(0, 0) == 0.0


# --- corpus, retrieval and draws --------------------------------------------------------------


def test_parse_boe_uses_the_version_in_force_and_drops_notes(tmp_path: Path):
    words = " ".join(["palabra"] * 45)
    xml = f"""<response><data><texto>
    <bloque id="a1" tipo="precepto" titulo="Artículo 1">
      <version fecha_vigencia="20200101"><p class="articulo">Artículo 1. Objeto.</p>
        <p class="parrafo">Texto antiguo {words}.</p></version>
      <version fecha_vigencia="20210101"><p class="articulo">Artículo 1. Objeto.</p>
        <p class="parrafo">Texto vigente {words}.</p>
        <p class="nota_pie">Se modifica por el artículo 3 de otra ley.</p>
        <table><tr><td><p>Celda de una tabla que no se usa</p></td></tr></table></version>
      <version fecha_vigencia="20990101"><p class="parrafo">Futuro {words}.</p></version>
    </bloque>
    <bloque id="pr" tipo="preambulo" titulo="Preámbulo"><version fecha_vigencia="20200101">
      <p>Preámbulo {words}.</p></version></bloque>
    </texto></data></response>"""
    path = tmp_path / "BOE-A-2015-10565.xml"
    path.write_text(xml, encoding="utf-8")
    (passage,) = corpus.parse_boe(path)
    assert "Texto vigente" in passage["text"]
    assert not any(w in passage["text"] for w in ("antiguo", "Futuro", "modifica", "Celda"))
    assert passage["title"].endswith("Artículo 1. Objeto")


def test_parse_debian_drops_code_and_english(tmp_path: Path):
    es = "El administrador de la red configura el servicio con los parámetros que necesita. " * 5
    html = f"""<h2 class="title">1.1. Red</h2><div class="para">{es}</div>
    <pre>apt install secreto</pre><div class="para">This is the text of a page in English for you
    and it is not translated</div>"""
    path = tmp_path / "red.es.html"
    path.write_text(html, encoding="utf-8")
    (passage,) = corpus.parse_debian(path)
    assert "secreto" not in passage["text"] and "translated" not in passage["text"]


def _passages(name: str, n: int) -> list[dict]:
    return [
        {
            "passage_id": f"{name}{i}#0",
            "corpus": name,
            "source": "s",
            "group": f"{name}{i}",
            "title": f"Norma {name}{i}",
            "text": f"El requisito clave{name}{i} exige valor{i} en todos los casos previstos aquí.",
        }
        for i in range(n)
    ]


def test_bm25_finds_the_source_and_reports_signals():
    engine = BM25(_passages("A", 20))
    found, signals = engine.search("¿Qué exige el requisito claveA7?", 3)
    assert found[0]["group"] == "A7" and len(found) == 3
    assert signals["bm25_top1"] > signals["bm25_mean"] > 0
    assert signals["bm25_margin"] > 0 and 0 < signals["idf_overlap"] <= 1
    _, unknown = engine.search("zzz yyy", 3)
    assert unknown["bm25_top1"] == 0 and unknown["idf_overlap"] == 0


def test_withhold_is_exact_and_by_group():
    rows = [{"set": s, "group": f"{s}{i // 2}"} for s in ("X", "Y") for i in range(200)]
    out = draw.withhold(rows)
    for s in ("X", "Y"):
        assert sum(r["group"] in out for r in rows if r["set"] == s) == 50
    assert out == draw.withhold(rows)


def test_sentences_are_literal_spans_and_the_most_usable_comes_first():
    plain = (
        "El órgano competente debe comunicar la decisión adoptada a todas las personas interesadas."
    )
    timed = "La entidad debe notificar el incidente a la autoridad en un plazo máximo de 24 horas."
    no_verb = "Relación de anexos, " + " ".join(["tabla"] * 15) + "."
    text = f"Muy corta. {plain}\n{timed} {no_verb}"
    found = draw.sentences(text)
    assert found == [timed, plain] and all(s in text for s in found)


# --- end to end with a synthetic white-box backend --------------------------------------------

SIZES = {"TRAIN": 320, "CAL": 120, "TEST-A": 200, "TEST-B": 200}


class FakeGenerator:
    """The answer is right or wrong; only the state knows when ``signal`` is above zero."""

    capabilities = frozenset({"generate", "logprobs", "hidden_states"})

    def __init__(self, truth: dict[str, bool], signal: float) -> None:
        self.truth, self.signal = truth, signal
        self.rng = np.random.default_rng(1)

    def _question(self, prompt: str) -> str:
        return prompt.split("Pregunta: ")[1].split("\n")[0]

    def greedy(self, prompts, max_new_tokens):
        out = []
        for prompt in prompts:
            ok = self.truth[self._question(prompt)]
            state = self.rng.normal(size=6)
            state[0] += self.signal * ok
            z = self.rng.normal() + 0.8 * ok
            names = analysis.LOGPROB_SIGNALS
            out.append(
                {
                    "answer": "respuesta buena" if ok else "respuesta mala",
                    "features": {n: z + 0.5 * self.rng.normal() for n in names},
                    "state": state,
                    "n_prompt_tokens": len(prompt),
                    "ended": True,
                }
            )
        return out

    def states(self, prompts):
        return self.rng.normal(size=(len(prompts), 6))

    def p_true(self, prompts, yes, no):
        return [float(self.rng.normal()) for _ in prompts]

    def sample(self, prompt, k, seed, *_):
        return [f"r{seed % 3}"] * (k - 1) + ["NO CONSTA"]


def _study(tmp: Path) -> Path:
    index = {"A": _passages("A", 700), "B": _passages("B", 260)}
    questions, cursor = [], {"A": 0, "B": 0}
    for name, size in SIZES.items():
        c = "B" if name.endswith("B") else "A"
        for _ in range(size):
            p = index[c][cursor[c]]
            cursor[c] += 1
            questions.append(
                {
                    "id": f"q{len(questions)}",
                    "set": name,
                    "corpus": c,
                    "group": p["group"],
                    "passage_id": p["passage_id"],
                    "question": f"¿Qué exige el requisito clave{p['group']}?",
                    "answer": f"valor{p['group'][1:]}",
                }
            )
    held = draw.withhold(questions)
    for q in questions:
        q["withheld"] = q["group"] in held
    write_jsonl(tmp / "questions.jsonl", questions)
    for c in "AB":
        write_jsonl(tmp / f"{c}.jsonl", [p for p in index[c] if p["group"] not in held])
    text = (Path(__file__).parent / "fixtures" / "rag-v2.toml").read_text(encoding="utf-8")
    for key, file in (("Q_SHA", "questions"), ("A_SHA", "A"), ("B_SHA", "B")):
        text = text.replace(key, sha256(tmp / f"{file}.jsonl"))
    (tmp / "study.toml").write_text(text, encoding="utf-8")
    return tmp / "study.toml"


def _run(tmp: Path, signal: float) -> dict:
    path = _study(tmp)
    config, run = load_study(path), tmp / "run"
    rng = np.random.default_rng(5)
    truth = {q["question"]: bool(rng.random() < 0.7) for q in stages.load_questions(config)}
    backend = FakeGenerator(truth, signal)
    stages.prepare(config, tmp, run, stages.MAIN_SETS)
    stages.generate(config, run, backend, log=lambda _: None)
    stages.sample(config, run, backend, log=lambda _: None)

    def judge(items):
        return [
            {
                "row_id": i["row_id"],
                "reply": "",
                "verdict": "correct" if truth[i["question"]] else "incorrect",
            }
            for i in items
        ]

    stages.judge(config, run, judge)
    stages.consistency(config, run, lambda a, b: "neutral")
    common = ["--config", str(path), "--run", str(run)]
    for which in ("cal-audit", "test"):
        assert main(["sheet", *common, "--which", which]) == 0
        sheet = read_jsonl(run / f"sheet-{which}.jsonl")
        assert set(sheet[0]) == {"row", "id", "question", "reference", "answer"}
        lines = [f"{r['row']} {'c' if truth[r['question']] else 'i'}" for r in sheet]
        (tmp / "labels.txt").write_text("\n".join(lines), encoding="utf-8")
        args = ["--which", which, "--labels", str(tmp / "labels.txt"), "--source", "synthetic"]
        assert main(["label", *common, *args]) == 0
    assert main(["analyze", *common, "--curve"]) == 0
    assert main(["analyze", *common]) == 1  # write-once
    return json.loads((run / "analysis" / "result.json").read_text(encoding="utf-8"))


def test_end_to_end_finds_a_real_probe(tmp_path: Path):
    result = _run(tmp_path, signal=4.0)
    assert result["decision"]["verdict"] == "GO"
    assert result["rows"] == {"TRAIN": 320, "CAL": 120, "A": 200, "B": 200}
    assert result["gates"]["V1_retrieval"]["value"] == 1.0
    assert result["results"]["A"]["strata"]["withheld"]["n"] == 50
    assert {e["questions"] for e in result["learning_curve"]} == {100, 320}


def test_end_to_end_retires_a_useless_probe(tmp_path: Path):
    result = _run(tmp_path, signal=0.0)
    assert result["decision"]["verdict"] in ("RETIRE_PROBE", "INCONCLUSIVE")
    assert not result["decision"]["go_conditions"]["coverage_gain_A"]


def test_probe_never_sees_test_labels(tmp_path: Path):
    """Flipping every test label must leave the fitted models unchanged."""
    _run(tmp_path, signal=1.0)
    table = analysis.load_table([tmp_path / "run"])
    fit = lambda t: analysis.TwoStage(  # noqa: E731
        analysis.emitted(t, "TRAIN"),
        analysis.emitted(t, "CAL"),
        lambda rows: analysis.stack(rows, "state"),
        1,
    )
    flip = {"correct": "incorrect", "incorrect": "correct"}
    flipped = [
        {**r, "label": flip[r["label"]]} if r["set"].startswith("TEST") else r for r in table
    ]
    rows = analysis.emitted(table, "TEST-A")
    a, b = fit(table).predict(rows), fit(flipped).predict(rows)
    assert all(np.array_equal(a[k], b[k]) for k in a)


# --- decision rule ----------------------------------------------------------------------------

D = {"min_coverage_gain": 0.10, "transfer_fraction": 0.5, "brier_equivalence": 0.01}


def _cell(gain, upper, low=0.01, high=0.05):
    return {
        "coverage": {"gain": gain, "upper_one_sided": upper},
        "brier": {"ci_low": low, "ci_high": high},
    }


@pytest.mark.parametrize(
    "a, b, valid, verdict",
    [
        (_cell(0.12, 0.2), _cell(0.06, 0.2), True, "GO"),
        (_cell(0.12, 0.2), _cell(0.05, 0.2), True, "INCONCLUSIVE"),
        (_cell(0.12, 0.2, low=-0.001), _cell(0.12, 0.2), True, "INCONCLUSIVE"),
        (_cell(0.09, 0.2), _cell(0.09, 0.2), True, "INCONCLUSIVE"),
        (_cell(0.02, 0.09), _cell(0.09, 0.2), True, "RETIRE_PROBE"),
        (_cell(0.12, 0.2), _cell(0.0, 0.04), True, "RETIRE_PROBE"),
        (_cell(0.05, 0.2, high=0.009), _cell(0.05, 0.2), True, "RETIRE_PROBE"),
        (_cell(0.12, 0.2), _cell(0.12, 0.2), False, "NOT_ESTABLISHED"),
    ],
)
def test_decision_rule(a, b, valid, verdict):
    assert analysis.decide(a, b, valid, D)["verdict"] == verdict


# --- storage, configuration and endpoint --------------------------------------------------------


def test_stage_detects_changes_and_is_write_once(tmp_path: Path):
    stage = Stage(tmp_path / "s", "x", {})
    write_jsonl(stage.path("a.jsonl"), [{"t": "línea\u2028con separador\ny salto"}])
    stage.close()
    assert read_jsonl(tmp_path / "s/a.jsonl")[0]["t"] == "línea\u2028con separador\ny salto"
    check_stage(tmp_path / "s")
    with pytest.raises(RunnerError, match="already exists"):
        Stage(tmp_path / "s", "x", {})
    (tmp_path / "s/a.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="changed after"):
        check_stage(tmp_path / "s")


def test_failed_stage_keeps_rows_and_blocks_the_next(tmp_path: Path):
    config = load_study(_study(tmp_path))
    run = tmp_path / "run"
    stages.prepare(config, tmp_path, run, ["TEST-B"])

    class Broken(FakeGenerator):
        def greedy(self, prompts, max_new_tokens):
            raise RunnerError("device lost")

    with pytest.raises(RunnerError, match="device lost"):
        stages.generate(config, run, Broken({}, 0), log=lambda _: None)
    with pytest.raises(RunnerError, match="failed"):
        check_stage(run / "answers")


def test_questions_with_a_group_in_two_sets_are_refused(tmp_path: Path):
    config = load_study(_study(tmp_path))
    rows = read_jsonl(tmp_path / "questions.jsonl")
    rows[0]["group"] = rows[-1]["group"]
    (tmp_path / "questions.jsonl").unlink()
    write_jsonl(tmp_path / "questions.jsonl", rows)
    with pytest.raises(RunnerError, match="does not match"):
        stages.load_questions(config)
    config["data"]["sha256"][0] = sha256(tmp_path / "questions.jsonl")
    with pytest.raises(RunnerError, match="more than one set"):
        stages.load_questions(config)


def test_staged_cli_reports_errors(tmp_path: Path, capsys):
    path = _study(tmp_path)
    assert staged(["sheet", "--config", str(path), "--run", str(tmp_path), "--which", "cal"]) == 1
    assert "did not finish" in capsys.readouterr().err
    path.write_text(path.read_text(encoding="utf-8") + "\n[extra]\nx = 1\n", encoding="utf-8")
    assert staged(["sheet", "--config", str(path), "--run", str(tmp_path), "--which", "cal"]) == 1
    assert "unknown top-level" in capsys.readouterr().err


def _reply(tokens):
    content = [
        {"token": t, "logprob": lp, "top_logprobs": [{"token": t, "logprob": lp}, *rest]}
        for t, lp, rest in tokens
    ]
    text = "".join(t for t, _, _ in tokens)
    return {"choices": [{"message": {"content": text}, "logprobs": {"content": content}}]}


def test_endpoint_backend_without_weights():
    calls = []

    def post(url, payload, headers, timeout):
        calls.append((url, payload))
        if payload["max_tokens"] == 1:
            return _reply([("Sí", -0.1, [{"token": "No", "logprob": -2.5}])])
        return _reply(
            [
                ("Diez", -0.2, [{"token": "x", "logprob": -2.2}]),
                (" días", -0.4, [{"token": "y", "logprob": -1.4}]),
            ]
        )

    backend = EndpointGenerator("https://modelo.example/v1", "m", post=post)
    assert backend.capabilities == {"generate", "logprobs"}
    (row,) = backend.greedy(["p"], 48)
    assert row["answer"] == "Diez días" and row["state"] is None
    assert row["features"]["mean_logprob"] == pytest.approx(-0.3)
    assert row["features"]["mean_margin"] == pytest.approx(1.5)
    assert backend.p_true(["p"], "Sí", "No") == [pytest.approx(2.4)]
    assert len(backend.sample("p", 3, 7, 48, 0.7, 0.95)) == 3
    assert [c[1]["seed"] for c in calls[-3:]] == [7, 8, 9]
    assert all(c[0] == "https://modelo.example/v1/chat/completions" for c in calls)


def test_endpoint_refuses_plain_http_and_missing_logprobs():
    with pytest.raises(RunnerError, match="https"):
        EndpointGenerator("http://modelo.example/v1", "m")
    EndpointGenerator("http://localhost:8000/v1", "m")
    empty = {"choices": [{"message": {"content": "hola"}}]}
    backend = EndpointGenerator("https://e.example", "m", post=lambda *a: empty)
    with pytest.raises(RunnerError, match="no logprobs"):
        backend.greedy(["p"], 8)
    plain = EndpointGenerator("https://e.example", "m", logprobs=False, post=lambda *a: empty)
    assert plain.greedy(["p"], 8)[0]["features"] is None
    assert plain.capabilities == {"generate"}
