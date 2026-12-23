"""The claims register must agree with the result files, and the frozen files with their manifests."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTER = json.loads((ROOT / "docs" / "claims.json").read_text(encoding="utf-8"))


def resolve(document, pointer: str):
    for key in pointer.strip("/").split("/"):
        document = document[int(key)] if isinstance(document, list) else document[key]
    return document


@pytest.mark.parametrize("claim", REGISTER["claims"], ids=lambda c: c["id"])
def test_claim_rests_on_stored_values(claim: dict) -> None:
    assert (ROOT / claim["protocol"]).is_file()
    assert claim["freeze_evidence"] in REGISTER["freeze_evidence"]
    assert claim["limits"] and claim["evidence"]
    for item in claim["evidence"]:
        stored = resolve(
            json.loads((ROOT / item["file"]).read_text(encoding="utf-8")), item["pointer"]
        )
        assert round(stored, 4) == item["value"], item["name"]


def test_every_claim_is_in_the_narrative() -> None:
    text = (ROOT / "docs" / "research.md").read_text(encoding="utf-8")
    ids = [claim["id"] for claim in REGISTER["claims"]]
    assert len(ids) == len(set(ids))
    assert [i for i in ids if f"`{i}`" not in text] == []


def test_frozen_files_match_their_manifests() -> None:
    path = ROOT / "scripts" / "check_freezes.py"
    spec = importlib.util.spec_from_file_location("check_freezes", path)
    freezes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(freezes)
    problems, explained, matching, _ = freezes.check()
    assert problems == []
    assert len(explained) == 5, explained
    assert matching >= 40


def test_multiplicity_file_is_current() -> None:
    path = ROOT / "scripts" / "multiplicity.py"
    spec = importlib.util.spec_from_file_location("multiplicity", path)
    multiplicity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(multiplicity)
    stored = json.loads((ROOT / "docs/validation/multiplicity.json").read_text(encoding="utf-8"))
    fresh = multiplicity.result()
    assert {k: v for k, v in fresh.items() if k != "contrasts"} == {
        k: v for k, v in stored.items() if k != "contrasts"
    }
    for name, row in fresh["contrasts"].items():
        assert row == pytest.approx(stored["contrasts"][name], rel=1e-2)
    assert multiplicity.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
