"""The reusable core lives in ``biprism.core``; old import paths must resolve to the same module objects."""

import importlib

import pytest

CORE_MODULES = [
    "models",
    "modelio",
    "capture",
    "sae",
    "metrics",
    "splits",
    "provenance",
    "text",
    "behaviour_baselines",
    "ptrue",
    "config",
    "data",
    "grading",
    "intervene",
    "analysis",
    "combine",
]


@pytest.mark.parametrize("name", CORE_MODULES)
def test_legacy_path_is_core_module(name: str) -> None:
    legacy = importlib.import_module(f"biprism.{name}")
    core = importlib.import_module(f"biprism.core.{name}")
    assert legacy is core


def test_frozen_modules_stay_outside_core() -> None:
    for name in ["mis4_cal", "mis4_stage1", "mis4_stage1_driver", "mis4_stage1_keyprobe", "judge"]:
        try:
            module = importlib.import_module(f"biprism.{name}")
        except ModuleNotFoundError as error:
            if error.name == "torch":
                continue  # optional ``research`` extra, as in test_mis4_stage1.py
            raise
        assert not module.__name__.startswith("biprism.core.")
