"""Biprism Audit on synthetic records: no model, no network."""

import csv
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from biprism.audit import core
from biprism.audit.collect import collect
from biprism.rag.store import read_jsonl, write_jsonl
from biprism.runner.cli import main
from biprism.runner.config import RunnerError


def _records(n=400, strength=3.0, seed=0, accuracy=0.75):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        good = bool(rng.random() < accuracy)
        x = float(rng.normal() + strength * good)
        rows.append(
            {
                "id": f"r{i}",
                "group": f"g{i // 2}",
                "question": "¿Cuál es el plazo?",
                "reference": "un mes",
                "answer": "Un mes." if i % 10 else "NO CONSTA.",
                "label": ("correct" if good else "incorrect") if i % 10 else None,
                "signals": {"mean_logprob": x, "noise": float(rng.normal())} if i % 10 else {},
            }
        )
    return rows


def _load(tmp_path, rows, name="records.jsonl"):
    write_jsonl(tmp_path / name, rows)
    return core.load_records(tmp_path / name)


def test_a_strong_signal_gives_a_confirmed_policy(tmp_path):
    result = core.fit(_load(tmp_path, _records(1000, 5.0)), 0.9, 0.5, 1)
    e = result["evaluation"]
    assert result["status"] == "CONFIRMED"
    assert e["accuracy_low"] >= 0.9 and e["accuracy"] > e["accuracy_without_filter"]
    assert result["counts"]["abstained"] == 100
    assert result["single_signals"]["mean_logprob"]["auroc"] > 0.95


def test_noise_is_never_confirmed(tmp_path):
    for seed in range(5):
        rows = _load(tmp_path, _records(400, 0.0, seed), f"{seed}.jsonl")
        assert core.fit(rows, 0.9, 0.5, seed)["status"] != "CONFIRMED"


def test_labels_of_the_evaluation_part_do_not_change_the_policy(tmp_path):
    rows = _load(tmp_path, _records())
    first = core.fit(rows, 0.9, 0.5, 3)
    used = sorted({r["group"] for r in rows if not r["abstained"]})
    order = np.random.default_rng(3).permutation(len(used))
    held = {used[i] for i in order[: round(0.5 * len(used))]}
    flip = {"correct": "incorrect", "incorrect": "correct"}
    changed = [{**r, "label": flip[r["label"]]} if r["group"] in held and r["label"] else r
               for r in rows]  # fmt: skip
    second = core.fit(changed, 0.9, 0.5, 3)
    assert first["threshold"] == second["threshold"]
    assert first["policy"]["coef"] == second["policy"]["coef"]
    # Flipped answers miss the target, so that policy may not accept anything.
    assert second["status"] == "BELOW_TARGET" and second["policy"]["threshold"] is None


def test_fit_and_score_agree_and_outputs_are_write_once(tmp_path, capsys):
    path = tmp_path / "records.jsonl"
    write_jsonl(path, _records())
    out = tmp_path / "audit"
    assert main(["audit", "fit", "--records", str(path), "--out", str(out)]) == 0
    assert main(["audit", "fit", "--records", str(path), "--out", str(out)]) == 1
    assert "not replaced" in capsys.readouterr().err
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "http" not in page and "<svg" in page
    target = tmp_path / "decisions.jsonl"
    command = ["audit", "score", "--policy", str(out / "policy.json"), "--records", str(path)]
    assert main([*command, "--out", str(target)]) == 0
    decisions = {r["id"]: r for r in read_jsonl(target)}
    policy = json.loads((out / "policy.json").read_text(encoding="utf-8"))
    assert decisions["r0"] == {"id": "r0", "decision": "abstained", "score": None}
    for d in decisions.values():
        if d["score"] is not None:
            assert (d["decision"] == "accept") == (d["score"] >= policy["threshold"])


def test_without_a_threshold_everything_goes_to_review(tmp_path):
    rows = _load(tmp_path, _records(40))
    policy = {"signals": ["noise"], "mean": [0], "scale": [1], "coef": [9], "intercept": 9}
    decisions = core.apply({**policy, "threshold": None}, rows)
    assert {d["decision"] for d in decisions} == {"review", "abstained"}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"label": "yes"}, "label must be"),
        ({"signals": {"x": float("nan")}}, "not a finite number"),
        ({"signals": {"x": True}}, "not a finite number"),
        ({"answer": None}, "must be text"),
        ({"id": ""}, "non-empty string"),
    ],
)
def test_bad_records_are_refused(tmp_path, change, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({**_records(2)[1], **change}) + "\n", encoding="utf-8")
    with pytest.raises(RunnerError, match=message):
        core.load_records(path)


def test_small_or_unlabelled_samples_are_refused(tmp_path):
    with pytest.raises(RunnerError, match="needs at least"):
        core.fit(_load(tmp_path, _records(60)), 0.9, 0.5, 1)
    rows = _load(tmp_path, _records(), "b.jsonl")
    rows[1]["label"] = None
    with pytest.raises(RunnerError, match="no label"):
        core.fit(rows, 0.9, 0.5, 1)


def test_sheet_hides_signals_neutralises_formulas_and_round_trips(tmp_path):
    rows = _records(30)
    rows[1]["answer"] = "=HYPERLINK(1)"
    records = _load(tmp_path, rows)
    sheet = tmp_path / "sheet.csv"
    assert core.write_sheet(records, sheet, 1) == 27
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        cells = list(csv.reader(handle, delimiter=";"))
    assert "signal" not in " ".join(cells[0])
    assert any(row[3] == "'=HYPERLINK(1)" for row in cells)
    with pytest.raises(RunnerError, match="no valid label"):
        core.read_sheet(sheet)
    with (tmp_path / "done.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle, delimiter=";").writerows(
            [cells[0], *([*r[:-1], "C"] for r in cells[1:])]
        )
    core.merge_labels(records, core.read_sheet(tmp_path / "done.csv"))
    assert all(r["label"] == "correct" for r in records if not r["abstained"])
    with pytest.raises(RunnerError, match="not in the records"):
        core.merge_labels(records, {"zzz": "correct"})


def test_a_sheet_saved_by_excel_as_cp1252_is_read(tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_bytes("id;question;label\r\nq1;¿Qué año?;c\r\n'-2;¿Cuándo?;I\r\n".encode("cp1252"))
    assert core.read_sheet(path) == {"q1": "correct", "-2": "incorrect"}


class FakeBackend:
    def __init__(self, capabilities):
        self.capabilities = frozenset(capabilities)

    def greedy(self, prompts, limit):
        text = "NO CONSTA." if "nada" in prompts[0] else "Un mes."
        return [{"answer": text, "features": {"mean_logprob": -0.1}}]

    def sample(self, prompt, k, seed, limit, temperature, top_p):
        return ["Un mes.", "un mes"] + ["Dos meses."] * (k - 2)

    def p_true(self, prompts, yes, no):
        self.asked = [*getattr(self, "asked", []), *prompts]
        return [1.5] * len(prompts)


def test_collect_keeps_retriever_signals_and_skips_abstentions():
    questions = [
        {"id": "a", "prompt": "plazo", "signals": {"score": 3.0}, "reference": "un mes"},
        {"id": "b", "prompt": "nada"},
    ]
    a, b = collect(questions, FakeBackend({"generate", "logprobs"}), 4, 32, 1)
    assert a["signals"]["score"] == 3.0 and a["signals"]["self_consistency"] == 0.5
    assert a["reference"] == "un mes" and a["label"] is None
    assert b["abstained"] and b["signals"] == {}
    with pytest.raises(RunnerError, match="no signal"):
        collect(questions, FakeBackend({"generate"}), 0, 32, 1)


def test_collect_records_p_true_of_the_emitted_answers():
    backend = FakeBackend({"generate", "logprobs"})
    questions = [{"id": "a", "prompt": "plazo {x}"}, {"id": "b", "prompt": "nada"}]
    a, b = collect(questions, backend, 0, 32, 1)
    assert a["signals"] == {"mean_logprob": -0.1, "p_true": 1.5}
    assert b["signals"] == {}
    # One question, for the emitted answer only, with the original prompt and the answer in view.
    assert len(backend.asked) == 1
    assert "plazo {x}" in backend.asked[0] and "Un mes." in backend.asked[0]


def test_collect_leaves_p_true_out_when_it_is_off_or_there_are_no_logprobs():
    questions = [{"id": "a", "prompt": "plazo"}]
    for capabilities, p_true in (({"generate", "logprobs"}, False), ({"generate"}, True)):
        backend = FakeBackend(capabilities)
        (a,) = collect(questions, backend, 2, 32, 1, p_true=p_true)
        assert "p_true" not in a["signals"] and not hasattr(backend, "asked")


def test_a_server_that_refuses_p_true_gets_a_useful_error():
    class Refuses(FakeBackend):
        def p_true(self, prompts, yes, no):
            raise RunnerError("endpoint returned HTTP 400")

    with pytest.raises(RunnerError, match="HTTP 400.*--no-p-true"):
        collect([{"id": "a", "prompt": "plazo"}], Refuses({"generate", "logprobs"}), 0, 32, 1)


def test_a_failing_endpoint_keeps_the_records_already_collected(tmp_path, monkeypatch, capsys):
    class Flaky(FakeBackend):
        def __init__(self, *args, **kwargs):
            super().__init__({"generate", "logprobs"})

        def greedy(self, prompts, limit):
            if prompts[0] == self.broken:
                raise RunnerError("the endpoint did not answer")
            return super().greedy(prompts, limit)

    monkeypatch.setattr("biprism.runner.endpoint.EndpointGenerator", Flaky)
    questions = [{"id": "a", "prompt": "plazo"}, {"id": "b", "prompt": "otra"}]
    write_jsonl(tmp_path / "q", questions)
    command = ["audit", "collect", "--questions", str(tmp_path / "q"), "--endpoint", "http://x"]
    command += ["--model", "m", "--samples", "2", "--out"]
    Flaky.broken = "otra"
    assert main([*command, str(tmp_path / "partial")]) == 1
    assert [r["id"] for r in read_jsonl(tmp_path / "partial")] == ["a"]
    assert "collected so far" in capsys.readouterr().err
    Flaky.broken = "plazo"
    assert main([*command, str(tmp_path / "none")]) == 1
    assert not (tmp_path / "none").exists()


def test_the_whole_audit_against_a_local_http_endpoint(tmp_path, monkeypatch):
    """collect, sheet, fit and score over real HTTP on localhost, with a scripted assistant."""

    class Assistant(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = body["messages"][0]["content"]
            number = int(re.search(r"pregunta (\d+)", content)[1])
            wrong = number % 4 == 0
            text = "Dos meses." if wrong else "Un mes."
            if body.get("temperature") and wrong:
                text = f"{body['seed'] % 5} meses."
            # A few confident errors keep the two classes from being perfectly separable.
            low = -2.0 if wrong and number % 16 else -0.1 - (number % 7) / 50
            token = {"token": "x", "logprob": low, "top_logprobs": [{"token": "x", "logprob": low}]}
            if body.get("top_logprobs") == 20:  # P(True)
                sure = -0.7 - (number % 5) / 50
                top = [{"token": "Sí", "logprob": sure}, {"token": "No", "logprob": -0.7}]
                text, token = "Sí", {"token": "Sí", "logprob": sure, "top_logprobs": top}
            choice = {"message": {"content": text}, "finish_reason": "stop"}
            if body.get("logprobs"):
                choice["logprobs"] = {"content": [token]}
            data = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    monkeypatch.delenv("BIPRISM_API_KEY", raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Assistant)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    paths = {n: str(tmp_path / n) for n in ("q", "records", "sheet", "done", "audit", "decisions")}
    questions = [{"id": f"q{i}", "prompt": f"pregunta {i}"} for i in range(400)]
    write_jsonl(paths["q"], questions)
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        command = ["audit", "collect", "--questions", paths["q"], "--endpoint", url]
        command += ["--model", "m", "--samples", "3", "--out", paths["records"]]
        assert main(command) == 0
        assert main(command) == 1  # never replaced
        first = read_jsonl(paths["records"])[1]
        assert first["signals"]["p_true"] == pytest.approx(-0.02)
        off = [*command[:-1], str(tmp_path / "off"), "--no-p-true"]
        assert main(off) == 0
        assert "p_true" not in read_jsonl(tmp_path / "off")[1]["signals"]
    finally:
        server.shutdown()
        server.server_close()
    assert main(["audit", "sheet", "--records", paths["records"], "--out", paths["sheet"]]) == 0
    with open(paths["sheet"], encoding="utf-8-sig", newline="") as handle:
        head, *cells = csv.reader(handle, delimiter=";")
    filled = [[*r[:-1], "i" if int(r[0][1:]) % 4 == 0 else "c"] for r in cells]
    with open(paths["done"], "w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle, delimiter=";").writerows([head, *filled])
    fit = ["audit", "fit", "--records", paths["records"], "--labels", paths["done"]]
    assert main([*fit, "--out", paths["audit"]]) == 0
    policy = f"{paths['audit']}/policy.json"
    score = ["audit", "score", "--policy", policy, "--records", paths["records"]]
    assert main([*score, "--out", paths["decisions"]]) == 0
    taken = [r for r in read_jsonl(paths["decisions"]) if r["decision"] == "accept"]
    good = sum(int(r["id"][1:]) % 4 != 0 for r in taken)
    assert len(taken) > 250 and good / len(taken) >= 0.9


def test_report_states_the_split_seed(tmp_path):
    from biprism.audit.report import markdown

    result = core.fit(_load(tmp_path, _records()), 0.9, 0.5, 37)
    assert "| Semilla del reparto | 37 |" in markdown(result)
