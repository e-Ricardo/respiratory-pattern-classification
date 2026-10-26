import numpy as np
import pytest

from respclf.data import audit, augment, load_dataset, per_sample_zscore
from respclf.evaluate import classification_metrics, cross_validate
from respclf.models import DEFAULT, build_model


def test_dataset_shape():
    X, y, classes = load_dataset()
    assert X.shape == (200, 600)
    assert classes == ["biot", "bradypnea", "eupnea", "kussmaul"]
    assert np.bincount(y).tolist() == [50, 50, 50, 50]


def test_zscore_and_augment_shapes():
    X = np.random.default_rng(0).normal(size=(8, 600)).astype(np.float32)
    Z = per_sample_zscore(X)
    assert np.allclose(Z.mean(axis=1), 0, atol=1e-5)
    Xa, ya = augment(Z[..., None], np.arange(8), 2, np.random.default_rng(0))
    assert Xa.shape == (24, 600, 1) and len(ya) == 24


def test_audit_finds_duplicates():
    X = np.random.default_rng(0).normal(size=(5, 600)).astype(np.float32)
    X[4] = X[0]
    report = audit(X, np.array([0, 1, 2, 3, 1]))
    assert report["exact_duplicate_rows"] == [0, 4]
    assert report["conflicting_label_duplicates"] == [0, 4]
    assert (0, 4, 1.0) in report["near_duplicate_pairs"]


@pytest.mark.parametrize("overrides", [
    {}, {"pool": "gap"}, {"pool": "flatten"}, {"n_conv": 3, "l2": 1e-4, "dropout": 0.3},
    {"model": "mlp", "dropout": 0.3},
])
def test_models_build(overrides):
    model = build_model({**DEFAULT, **overrides})
    assert model.output_shape == (None, 4)


def test_metrics():
    m = classification_metrics([0, 1, 2, 3], [0, 1, 2, 2])
    assert m["accuracy"] == 0.75 and m["confusion_matrix"].sum() == 4


def test_cross_validate_smoke():
    X, y, _ = load_dataset()
    X = per_sample_zscore(X)[..., None]
    res = cross_validate(X, y, n_splits=2, repeats=[0], epochs=1, early_stopping=True, patience=1)
    assert len(res["folds"]) == 2
    assert np.array(res["confusion_matrix"]).sum() == 200
