import json
from datetime import UTC, datetime

import pytest

from biprism.provenance import (
    ProvenanceError,
    RunManifest,
    create_run_dir,
    new_run_id,
    package_versions,
    read_manifest,
    sha256_file,
    write_manifest,
)


def test_sha256_of_known_content(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_run_id_format_and_uniqueness():
    moment = datetime(2026, 12, 7, 10, 15, 0, tzinfo=UTC)
    first = new_run_id("cap", moment)
    second = new_run_id("cap", moment)
    assert first.startswith("cap-20261207T101500Z-")
    assert first != second


def test_run_id_rejects_bad_prefix():
    with pytest.raises(ValueError):
        new_run_id("bad prefix!")


def test_run_directory_is_never_overwritten(tmp_path):
    create_run_dir(tmp_path, "run-1")
    with pytest.raises(ProvenanceError):
        create_run_dir(tmp_path, "run-1")


def test_manifest_round_trip_and_no_second_write(tmp_path):
    manifest = RunManifest(run_id="run-1", kind="capture", created_utc="2026-12-07T10:15:00Z")
    write_manifest(tmp_path, manifest)
    assert read_manifest(tmp_path)["run_id"] == "run-1"
    with pytest.raises(ProvenanceError):
        write_manifest(tmp_path, manifest)


def test_missing_manifest_is_an_explicit_error(tmp_path):
    with pytest.raises(ProvenanceError):
        read_manifest(tmp_path)


def test_package_versions_reports_missing_as_none():
    versions = package_versions(["pytest", "definitely-not-installed-xyz"])
    assert versions["pytest"]
    assert versions["definitely-not-installed-xyz"] is None


def test_manifest_file_is_valid_json(tmp_path):
    write_manifest(tmp_path, RunManifest(run_id="r", kind="k", created_utc="t"))
    json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
