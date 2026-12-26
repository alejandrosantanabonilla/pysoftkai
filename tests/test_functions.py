from pathlib import Path
import numpy as np
import pytest

from pysoftkai.distrimin_dbscan import DistriMinDBSCAN, _bitwise_tanimoto_dist


@pytest.fixture
def test_data_path():
    """Locate test_data.smi whether it is in tests/ or the repository root."""
    candidates = [
        Path(__file__).parent / "test_data.smi",
        Path(__file__).parent.parent / "test_data.smi",
    ]
    for path in candidates:
        if path.exists():
            return path
    pytest.fail("Could not find test_data.smi in tests/ or repository root.")


def test_class_initialization():
    """Test valid initialization and band-divisibility validation."""
    model = DistriMinDBSCAN(
        fp_type="MORGAN", threshold=0.85, num_perm=128, num_bands=32, min_pts=10
    )
    assert model.fp_type == "MORGAN"
    assert model.threshold == 0.85
    assert model.num_perm == 128
    assert model.num_bands == 32
    assert model.min_pts == 10

    with pytest.raises(ValueError):
        DistriMinDBSCAN(num_perm=100, num_bands=32)


@pytest.mark.parametrize("fp_type,expected_words", [("MACCS", 3), ("MORGAN", 32)])
def test_smiles_to_features(fp_type, expected_words):
    """Test packed uint64 fingerprint and uint32 MinHash signature extraction."""
    model = DistriMinDBSCAN(fp_type=fp_type, fp_bits=2048, num_perm=128, num_bands=32)

    # Valid SMILES (Aspirin)
    res = model._smiles_to_features("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert res is not None, "Valid SMILES should return (packed_u64, minhash_sig)."
    packed_u64, minhash_sig = res

    assert packed_u64.dtype == np.uint64
    assert packed_u64.shape == (expected_words,)
    assert np.any(packed_u64 > 0), "Valid molecule should have active fingerprint bits."

    assert minhash_sig.dtype == np.uint32
    assert minhash_sig.shape == (128,)

    # Invalid SMILES
    assert model._smiles_to_features("INVALID_SMILES_STRING") is None


def test_bitwise_tanimoto_distance():
    """Test exact bitwise Tanimoto distance kernel."""
    model = DistriMinDBSCAN(fp_type="MORGAN", fp_bits=2048)
    fp_a, _ = model._smiles_to_features("CC(=O)OC1=CC=CC=C1C(=O)O")
    fp_b, _ = model._smiles_to_features("c1ccccc1")

    assert _bitwise_tanimoto_dist(fp_a, fp_a) == pytest.approx(0.0)
    dist_ab = _bitwise_tanimoto_dist(fp_a, fp_b)
    assert 0.0 < dist_ab <= 1.0


def test_fit_and_save_on_test_data(test_data_path, tmp_path):
    """End-to-end test of DistriMinDBSCAN.fit() and save_results() on test_data.smi."""
    model = DistriMinDBSCAN(
        fp_type="MORGAN",
        fp_radius=2,
        fp_bits=2048,
        threshold=0.5,
        num_perm=128,
        num_bands=32,
        min_pts=2,
        batch_size=32,
    )
    model.fit(str(test_data_path))

    assert model.smiles_list is not None
    assert len(model.smiles_list) > 0
    assert model.global_labels is not None
    assert len(model.global_labels) == len(model.smiles_list)
    assert np.all(model.global_labels >= -1), "No molecule should remain unvisited (-2)."
    assert isinstance(model.dbcv_score, float)
    assert -1.0 <= model.dbcv_score <= 1.0

    # Verify outputs write cleanly to a temporary directory
    out_json = tmp_path / "cluster_results.json"
    keep_smi = tmp_path / "diverse_dataset.smi"
    removed_smi = tmp_path / "removed_duplicates.smi"
    plot_img = tmp_path / "cluster_histogram.png"

    model.save_results(
        output_json=str(out_json),
        keep_smi=str(keep_smi),
        removed_smi=str(removed_smi),
        plot_image=str(plot_img),
    )
    assert out_json.exists()
    assert keep_smi.exists()
    assert removed_smi.exists()
