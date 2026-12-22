"""Smoke and integrity checks for the frozen PRE-MIS-004 modules (``mis4_*``).

These checks run on CPU with synthetic data only. They do not load a model, a GPU or a dataset.

* ``selftest`` of ``mis4_stage1`` runs on synthetic arrays.
* The SHA-256 of the frozen modules is compared with the values recorded in ADR-021 and in the
  preregistration amendments. A mismatch means a frozen file changed and must be investigated.
* Every module under ``biprism`` is imported. A module that needs an optional dependency that is
  not installed is skipped; any other import failure fails the test. ``KNOWN_BROKEN_IMPORTS`` is
  empty since ADR-022 was resolved, and a strict xfail mechanism stays available for future gaps.
"""

from __future__ import annotations

import hashlib
import importlib
import pkgutil
from pathlib import Path

import pytest

import biprism
from biprism import mis4_stage1

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "biprism"

# Hashes recorded in ADR-021 (PRE-MIS-001 record, sections on the Stage 1 build) and in
# PRE-MIS-004-CAL-v3-AMENDMENT-2 for mis4_cal.py. Frozen files are never edited to satisfy a test.
FROZEN_MODULE_SHA256 = {
    "mis4_cal.py": "c451f40e53375d9a2b0bd201194f94c537e5316ca87a91039c6f7fe5553108ed",
    "mis4_stage0.py": "cd7b3927be439c0575c2bf44ccd7f81202fc4d12cb4cde3a9465b3151c637ff8",
    "mis4_stage1.py": "71a4cd50b7d4356356cc463f8a6aae09eba809da24de10543d66e35308fe6862",
    "mis4_stage1_driver.py": "09334e3ecbd6eba49b4e91e3f7f024ab35fe88790560d9e371ffa551e0c9ae0f",
    "mis4_stage1_keyprobe.py": "a88e76cfd25a677411c6cee144adaba9007eb77cee05a144503b5b8265017465",
}

# Empty since ADR-022 was resolved. Modules that need an optional dependency (torch, in the
# ``research`` extra) are skipped with a reason, not expected to fail.
KNOWN_BROKEN_IMPORTS: dict[str, str] = {}
OPTIONAL_MODULE_TOP_LEVEL = {"torch"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mis4_stage1_selftest_passes(capsys: pytest.CaptureFixture[str]) -> None:
    mis4_stage1.selftest()
    assert "all checks passed" in capsys.readouterr().out


@pytest.mark.parametrize("name, expected", sorted(FROZEN_MODULE_SHA256.items()))
def test_frozen_module_hash_matches_adr(name: str, expected: str) -> None:
    assert _sha256(SRC / name) == expected, f"{name} differs from the hash recorded in ADR-021"


def _module_names() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(biprism.__path__, "biprism."))


@pytest.mark.parametrize(
    "module",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(strict=True, reason=KNOWN_BROKEN_IMPORTS[name]),
        )
        if name in KNOWN_BROKEN_IMPORTS
        else name
        for name in _module_names()
    ],
)
def test_every_biprism_module_imports(module: str) -> None:
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name in OPTIONAL_MODULE_TOP_LEVEL:
            pytest.skip(
                f"{module} needs the optional dependency {error.name!r} (see pyproject extras)"
            )
        raise


def test_known_broken_list_matches_reality() -> None:
    # Guard: an entry must name a module that really exists in the package.
    assert set(KNOWN_BROKEN_IMPORTS) <= set(_module_names())
    assert "biprism.mis4_stage0" in _module_names()
