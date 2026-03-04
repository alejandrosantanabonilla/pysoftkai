import pytest
from distrimin_dbscan.distrimin_dbscan import DistriMinDBSCAN

def test_smiles_to_fp():
    """Test that SMILES strings are correctly converted to fingerprints."""
    model = DistriMinDBSCAN(fp_type='MACCS')
    
    # Valid SMILES (Aspirin)
    fp = model._smiles_to_fp("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert fp is not None, "Fingerprint should not be None for a valid SMILES."
    
    # Invalid SMILES
    fp_invalid = model._smiles_to_fp("INVALID_SMILES_STRING")
    assert fp_invalid is None, "Fingerprint should be None for invalid SMILES."

def test_fp_to_shingle_set():
    """Test that a fingerprint is correctly converted to a set of 'ON' bits."""
    model = DistriMinDBSCAN(fp_type='MACCS')
    fp = model._smiles_to_fp("CC(=O)OC1=CC=CC=C1C(=O)O")
    
    shingles = model._fp_to_shingle_set(fp)
    assert isinstance(shingles, set), "Output must be a Python set."
    assert len(shingles) > 0, "A valid molecule should have active bits."

def test_class_initialization():
    """Test that the class initializes with the correct parameters."""
    model = DistriMinDBSCAN(fp_type='MORGAN', threshold=0.85, min_pts=10)
    assert model.fp_type == 'MORGAN'
    assert model.threshold == 0.85
    assert model.min_pts == 10
