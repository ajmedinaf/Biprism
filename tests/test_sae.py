import numpy as np
import pytest

from biprism.sae import SaeError, from_arrays, load, reconstruction_metrics


def identity_sae(d=4, threshold=0.0):
    return from_arrays(
        {
            "w_enc": np.eye(d),
            "w_dec": np.eye(d),
            "b_enc": np.zeros(d),
            "b_dec": np.zeros(d),
            "threshold": np.full(d, threshold),
        }
    )


def test_identity_sae_reconstructs_positive_inputs_exactly():
    sae = identity_sae()
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    assert np.array_equal(sae.decode(sae.encode(x)), x)


def test_threshold_zeroes_small_activations_and_counts_l0():
    sae = identity_sae(threshold=1.5)
    z = sae.encode(np.array([[1.0, 2.0, 3.0, 1.5]], dtype=np.float32))
    assert z.tolist() == [[0.0, 2.0, 3.0, 0.0]]
    metrics = reconstruction_metrics(sae, np.array([[1.0, 2.0, 3.0, 1.5]], dtype=np.float32))
    assert metrics["l0_mean"] == 2.0


def test_metrics_for_perfect_and_imperfect_reconstruction():
    x = np.random.default_rng(0).uniform(1, 2, size=(8, 4)).astype(np.float32)
    perfect = reconstruction_metrics(identity_sae(), x)
    assert perfect["relative_l2"] == 0.0 and perfect["fvu"] == 0.0
    lossy = reconstruction_metrics(identity_sae(threshold=1.5), x)
    assert lossy["relative_l2"] > 0.0


def test_shape_and_missing_array_errors():
    with pytest.raises(SaeError, match="missing"):
        from_arrays({"w_enc": np.eye(2)})
    with pytest.raises(SaeError, match="w_dec"):
        from_arrays(
            {
                "w_enc": np.eye(2),
                "w_dec": np.eye(3),
                "b_enc": np.zeros(2),
                "b_dec": np.zeros(2),
                "threshold": np.zeros(2),
            }
        )
    with pytest.raises(SaeError, match="width"):
        identity_sae().encode(np.zeros((1, 5), dtype=np.float32))


def test_load_npz_round_trip_and_unsupported_type(tmp_path):
    path = tmp_path / "sae.npz"
    np.savez(
        path,
        w_enc=np.eye(3),
        w_dec=np.eye(3),
        b_enc=np.zeros(3),
        b_dec=np.zeros(3),
        threshold=np.zeros(3),
    )
    assert load(path).d_sae == 3
    with pytest.raises(SaeError):
        load(tmp_path / "x.bin")
    with pytest.raises(SaeError):
        load(tmp_path / "missing.npz")
