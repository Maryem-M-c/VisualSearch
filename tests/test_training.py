
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.training.transform import (
    load_model,
    transform_features,
    transform_blocks,
    fuse_blocks
)

from src.training.evaluate import evaluate_retrieval

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def features():
    with np.load(ROOT / "artifacts" / "features.npz") as data:
        return {
            "hsv": data["hsv"][:10],
            "lbp": data["lbp"][:10],
            "hog": data["hog"][:10]
        }


# Test 1 : existence du modele
def test_model_exists():
    assert (ROOT / "artifacts" / "model.joblib").exists()


# Test 2 : dimensions PCA
def test_pca_dimensions(model):
    assert model["pca_hog"].n_components_ == 128


# Test 3 : apprentissage sur Train uniquement
def test_training_samples(model):
    assert model["pca_hog"].n_samples_ == 700


# Test 4 : variance conservee
def test_explained_variance(model):
    assert 0 < model["explained_variance"] <= 1


# Test 5 : dimensions finales
def test_output_dimensions(model, features):
    result = transform_features(features, model)
    assert result.shape == (10, 266)


# Test 6 : absence de NaN et Inf
def test_finite_values(model, features):
    result = transform_features(features, model)
    assert np.isfinite(result).all()


# Test 7 : normalisation L2
def test_normalization(model, features):
    result = transform_features(features, model)
    norms = np.linalg.norm(result, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


# Test 8 : validite des poids
def test_weights(model):
    weights = list(model["weights"].values())
    assert all(w >= 0 for w in weights)
    assert np.isclose(sum(weights), 1.0)


# Test 9 : transformation d'une seule image
def test_single_image(model, features):
    single = {
        name: values[0]
        for name, values in features.items()
    }

    result = transform_features(single, model)

    assert result.shape == (1, 266)


# Test 10 : coherence individuel / batch
def test_batch_consistency(model, features):
    batch = transform_features(features, model)

    single = {
        name: values[0]
        for name, values in features.items()
    }

    result = transform_features(single, model)

    assert np.allclose(
        batch[0], result[0], atol=1e-5
    )


# Test 11 : rejet des poids invalides
def test_invalid_weights(model, features):
    blocks = transform_blocks(features, model)

    with pytest.raises(ValueError):
        fuse_blocks(blocks, {
            "hsv": -1,
            "lbp": 0,
            "hog": 1
        })


# Test 12 : rapport d'evaluation
def test_evaluation_report():
    path = ROOT / "reports" / "metrics.csv"

    assert path.exists()

    df = pd.read_csv(path)

    assert len(df) == 9

    for metric in ["precision", "recall", "map"]:
        assert df[metric].between(0, 1).all()


# Test 13 : verification des metriques
def test_retrieval_metrics():
    gallery = np.eye(10, dtype=np.float32)
    query = gallery[:1]

    gallery_labels = np.array(
        ["A"] + ["B"] * 9
    )

    query_labels = np.array(["A"])

    results = evaluate_retrieval(
        query,
        gallery,
        query_labels,
        gallery_labels
    )

    assert results[0]["precision"] == 1.0
    assert results[0]["recall"] == 1.0
    assert results[0]["map"] == 1.0
    assert np.isclose(results[1]["precision"], 0.2)


# Test 14 : optimisation sur Validation
def test_optimization(model):
    assert (
        model["validation_precision_at_5"]
        >= model["baseline_precision_at_5"]
    )
