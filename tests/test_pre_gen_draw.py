import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "docs" / "validation" / "pre-gen-001-draw.py"
spec = importlib.util.spec_from_file_location("pre_gen_draw", PATH)
draw_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draw_mod)


def _rows(n):
    return [{"question": f"Question {i}", "group": f"b{i % 20}"} for i in range(n)]


def test_draw_is_disjoint_from_earlier_draws_deterministic_and_text_unique(monkeypatch):
    monkeypatch.setattr(draw_mod, "N_CANDIDATES", 300)
    monkeypatch.setattr(draw_mod, "N_STUDY", 200)
    rows = _rows(1000)
    rows[999]["question"] = "  QUESTION 0 "  # same normalised text as a row of the H1 draw
    h1 = {
        "development": [f"nqopen-{i:05d}" for i in range(0, 50)],
        "evaluation_candidates": [f"nqopen-{i:05d}" for i in range(50, 150)],
        "sha256": "h1",
    }
    causal = {"candidates": [f"nqopen-{i:05d}" for i in range(150, 300)], "sha256": "c"}
    a = draw_mod.draw(rows, h1, causal)
    b = draw_mod.draw(rows, h1, causal)
    assert a == b and len(a["study"]) == 200 and len(a["candidates"]) == 300
    used = set(h1["development"]) | set(h1["evaluation_candidates"]) | set(causal["candidates"])
    assert not set(a["candidates"]) & used and "nqopen-00999" not in a["candidates"]
    assert a["study"] == a["candidates"][:200] and a["excluded_rows"] == 300
    assert a["study_groups"] == 20


def test_draw_refuses_a_small_pool(monkeypatch):
    monkeypatch.setattr(draw_mod, "N_CANDIDATES", 900)
    with pytest.raises(SystemExit):
        draw_mod.draw(
            _rows(1000),
            {"development": [], "evaluation_candidates": ["nqopen-00001"] * 1, "sha256": "x"},
            {"candidates": [f"nqopen-{i:05d}" for i in range(300)], "sha256": "y"},
        )


def test_freeze_manifest_lists_hashes_and_refuses_missing_files(tmp_path):
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "validation"
        / "pre-gen-001-freeze-manifest.py"
    )
    spec = importlib.util.spec_from_file_location("freeze_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    repo, lab = tmp_path / "repo", tmp_path / "lab"
    try:
        mod.build(repo, lab)
        raise AssertionError("expected SystemExit")
    except SystemExit as error:
        assert "missing files" in str(error)
    for base, names in ((repo, mod.REPO_FILES), (lab, mod.LAB_FILES)):
        for name in names:
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            (base / name).write_text(name)
    manifest = mod.build(repo, lab)
    assert len(manifest["files"]) == len(mod.REPO_FILES) + len(mod.LAB_FILES)
    assert all(len(f["sha256"]) == 64 for f in manifest["files"])
