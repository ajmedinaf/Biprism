import pytest

from biprism.config import CaptureConfig, ConfigError, load_capture_config


def write(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_a_valid_config(tmp_path):
    path = write(tmp_path, '[capture]\nseed = 42\nmodel_path = "m"\nlayer = 17\n')
    config = load_capture_config(path)
    assert config.layer == 17
    assert config.dtype == "bfloat16"


def test_missing_field_is_reported(tmp_path):
    path = write(tmp_path, "[capture]\nseed = 1\n")
    with pytest.raises(ConfigError, match="model_path"):
        load_capture_config(path)


def test_unknown_field_is_rejected(tmp_path):
    path = write(tmp_path, '[capture]\nseed = 1\nmodel_path = "m"\nlayer = 1\nlayr = 2\n')
    with pytest.raises(ConfigError, match="layr"):
        load_capture_config(path)


def test_invalid_values_are_rejected():
    with pytest.raises(ConfigError):
        CaptureConfig(seed=1, model_path="m", layer=-1)
    with pytest.raises(ConfigError):
        CaptureConfig(seed=1, model_path="m", layer=1, dtype="int4")


def test_hash_is_stable_and_sensitive():
    a = CaptureConfig(seed=1, model_path="m", layer=1)
    b = CaptureConfig(seed=2, model_path="m", layer=1)
    assert a.hash() == CaptureConfig(seed=1, model_path="m", layer=1).hash()
    assert a.hash() != b.hash()


def test_missing_file_and_bad_toml(tmp_path):
    with pytest.raises(ConfigError):
        load_capture_config(tmp_path / "nope.toml")
    with pytest.raises(ConfigError):
        load_capture_config(write(tmp_path, "not = [valid"))
