"""PRE-REL-001 generation on a tiny random model. No download, no GPU."""

import csv

import numpy as np
import pytest

from biprism import rel1_run as r
from biprism.answers import output_features


class Tokenizer:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 40) for c in text]}

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(f"w{t}" for t in tokens)


@pytest.fixture(scope="module")
def loaded():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    model = transformers.Qwen3ForCausalLM(config).eval()
    tokenizer = Tokenizer()
    return tokenizer, model, model.model.layers[1], {1, 2, 7}, lambda t: tokenizer(t)["input_ids"]


def _rows(n):
    return [
        (
            i,
            {
                "row_id": f"q{i}",
                "group": f"g{i}",
                "question": "who is " + "x" * (i + 1),
                "possible_answers": '["w5"]',
            },
        )
        for i in range(n)
    ]


def test_batch_matches_single_rows_and_a_full_pass(loaded) -> None:
    import torch

    tokenizer, model, module, _, encode = loaded
    records, states, _ = r.answer_batch(loaded, _rows(4))
    for i, row in enumerate(_rows(4)):
        one, state, _ = r.answer_batch(loaded, [row])
        for key in ("answer", "samples", "correct", "truncated"):
            assert one[0][key] == records[i][key]
        assert one[0]["ptrue_logit"] == pytest.approx(records[i]["ptrue_logit"], abs=1e-4)
        assert np.allclose(state[0], states[i], atol=1e-4)
        tokens = [int(t[1:]) for t in records[i]["answer"].split()]
        if not tokens:
            assert records[i]["empty"]
            continue
        prompt = encode(r.PROMPT.format(question=row[1]["question"]))
        kept = []
        handle = module.register_forward_hook(
            lambda _m, _i, out, kept=kept: kept.append(out[0] if isinstance(out, tuple) else out)
        )
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([prompt + tokens])).logits[0]
        handle.remove()
        full = kept[0].reshape(-1, 16).numpy()
        assert np.allclose(full[len(prompt) - 1], states[i][0], atol=1e-4)
        assert np.allclose(full[-1], states[i][1], atol=1e-4)
        expected = output_features(
            logits[len(prompt) - 1 : len(prompt) - 1 + len(tokens)].numpy(), tokens
        )
        assert records[i]["features"] == pytest.approx(expected, abs=1e-3)


def test_nucleus_follows_the_probabilities_and_the_cut() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.log(torch.tensor([[0.6, 0.3, 0.06, 0.04]])).repeat(4000, 1)
    u = torch.from_numpy(np.random.default_rng(0).random(4000))
    token = r.nucleus(logits, u, temperature=1.0, top_p=0.85)
    share = torch.bincount(token, minlength=4) / 4000
    assert share[2] == 0 and share[3] == 0
    assert float(share[0]) == pytest.approx(2 / 3, abs=0.03)


def test_main_study_refuses_to_start_without_a_freeze(tmp_path) -> None:
    for command in ("draw", "shard"):
        with pytest.raises(SystemExit, match="not frozen"):
            r.main([command, "--lab-root", str(tmp_path), "--index", "0"])


def test_sheet_is_blind_and_audit_reads_it(tmp_path) -> None:
    records = [
        {"row_id": f"q{i}", "answer": f"a{i}", "correct": i % 2 == 0, "samples": []}
        for i in range(10)
    ]
    rows = {
        f"q{i}": {"question": f"question {i}", "possible_answers": '["x", "y"]'} for i in range(10)
    }
    r.write_sheet(records, rows, tmp_path / "s.csv", 5)
    with (tmp_path / "s.csv").open(encoding="utf-8-sig", newline="") as handle:
        sheet = list(csv.DictReader(handle))
    assert tuple(sheet[0]) == r.SHEET_COLUMNS and all(not s["etiqueta"] for s in sheet)
    with pytest.raises(SystemExit):
        r.audit(records, tmp_path / "s.csv", 5)
    for s in sheet:
        s["etiqueta"] = "c" if int(s["respuesta"][1:]) % 2 == 0 else "i"
    sheet[0]["etiqueta"] = "a"
    with (tmp_path / "t.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        out = csv.DictWriter(handle, r.SHEET_COLUMNS)
        out.writeheader()
        out.writerows(sheet)
    result = r.audit(records, tmp_path / "t.csv", 5)
    assert result["agreement"] == 1 and result["ambiguous"] == 1 and result["P2_pass"]


def test_question_types() -> None:
    assert r.question_type("who sang it") == "who"
    assert r.question_type("in how many states") == "how many"
    assert r.question_type("whose name") == "other"
    assert r.question_type("how many people who voted") == "how many"


@pytest.mark.parametrize(
    ("question", "answer", "gold", "expected"),
    [
        ("when was he appointed", "1775", ["June 15, 1775"], True),
        ("where is it attached", "the uterus", ["wall of the uterus"], True),
        ("who won", "It was Ada Lovelace.", ["Ada Lovelace"], True),
        ("who won", "Smith", ["Ada Smithson"], False),  # whole words only
        ("when did it end", "177", ["1775"], False),
        ("when did it end", "15", ["June 15, 1775"], False),  # loose digits
        ("when did it end", "June", ["June 15, 1775"], False),  # a month alone
        ("when did it end", "June 15", ["June 15, 1775"], False),
        ("who won", "the", ["the Beatles"], False),
        ("who won", "", ["the Beatles"], False),
        ("where is it", "in the north", ["in the north of Spain"], False),
        ("how many live there", "million", ["3 million"], False),
        ("how many live there", "2010", ["12 in 2010"], False),
        ("how many live there", "3 million people", ["3 million"], True),
        ("who won", "I do not know", ["I do not know him"], False),
    ],
)
def test_outcome_rule(question, answer, gold, expected) -> None:
    assert r.is_correct(question, answer, gold) is expected
