
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.preprocess import preprocess_image
from src.features.hsv import extract_hsv
from src.features.lbp import extract_lbp
from src.features.hog import extract_hog
from src.features.extract import extract_features


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data" / "dataset"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
FEATURES_PATH = ROOT / "artifacts" / "features.npz"


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(MANIFEST_PATH)


@pytest.fixture(scope="module")
def sample_image(manifest):
    return DATASET_DIR / manifest.iloc[0]["relative_path"]


@pytest.fixture(scope="module")
def processed(sample_image):
    return preprocess_image(sample_image)


@pytest.fixture(scope="module")
def exported():
    with np.load(FEATURES_PATH, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


# TEST 1 : Pretraitement
def test_preprocessing(processed):

    assert processed["rgb"].shape == (128, 128, 3)
    assert processed["hsv"].shape == (128, 128, 3)
    assert processed["gray"].shape == (128, 128)

    assert processed["rgb"].dtype == np.uint8
    assert processed["gray"].dtype == np.uint8


# TEST 2 : HSV
def test_hsv(processed):

    features = extract_hsv(processed["hsv"])

    assert features.shape == (128,)
    assert features.dtype == np.float32
    assert np.isclose(features.sum(), 1.0)
    assert np.isfinite(features).all()
    assert (features >= 0).all()


# TEST 3 : LBP
def test_lbp(processed):

    features = extract_lbp(processed["gray"])

    assert features.shape == (10,)
    assert features.dtype == np.float32
    assert np.isclose(features.sum(), 1.0)
    assert np.isfinite(features).all()
    assert (features >= 0).all()


# TEST 4 : HOG
def test_hog(processed):

    features = extract_hog(processed["gray"])

    assert features.shape == (8100,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


# TEST 5 : Extraction complete
def test_extract_features(sample_image):

    features = extract_features(sample_image)

    assert features["combined"].shape == (8238,)
    assert features["combined"].dtype == np.float32

    expected = np.concatenate([
        features["hsv"],
        features["lbp"],
        features["hog"]
    ])

    np.testing.assert_allclose(
        features["combined"], expected
    )


# TEST 6 : Image inexistante
def test_missing_image():

    with pytest.raises(FileNotFoundError):
        extract_features("image_inexistante.jpg")


# TEST 7 : Dataset equilibre
def test_dataset(manifest):

    assert len(manifest) == 1000
    assert manifest["label"].nunique() == 25
    assert manifest["image_id"].is_unique
    assert manifest["relative_path"].is_unique

    counts = manifest["label"].value_counts()

    assert (counts == 40).all()

    for path in manifest["relative_path"]:
        assert (DATASET_DIR / path).is_file()


# TEST 8 : Repartition des donnees
def test_splits(manifest):

    counts = manifest["split"].value_counts()

    assert counts["train"] == 700
    assert counts["val"] == 150
    assert counts["test"] == 150

    per_class = pd.crosstab(
        manifest["label"], manifest["split"]
    )

    assert (per_class["train"] == 28).all()
    assert (per_class["val"] == 6).all()
    assert (per_class["test"] == 6).all()


# TEST 9 : Dimensions des matrices exportees
def test_export_dimensions(exported):

    expected_shapes = {
        "hsv": (1000, 128),
        "lbp": (1000, 10),
        "hog": (1000, 8100),
        "combined": (1000, 8238)
    }

    for key, shape in expected_shapes.items():

        assert exported[key].shape == shape
        assert exported[key].dtype == np.float32
        assert np.isfinite(exported[key]).all()


# TEST 10 : Alignement avec le manifeste
def test_manifest_alignment(exported, manifest):

    mapping = {
        "image_ids": "image_id",
        "labels": "label",
        "splits": "split",
        "relative_paths": "relative_path"
    }

    for key, column in mapping.items():

        assert np.array_equal(
            exported[key],
            manifest[column].to_numpy()
        )


# TEST 11 : Coherence de la concatenation
def test_export_consistency(exported):

    np.testing.assert_allclose(
        exported["combined"][:, :128],
        exported["hsv"]
    )

    np.testing.assert_allclose(
        exported["combined"][:, 128:138],
        exported["lbp"]
    )

    np.testing.assert_allclose(
        exported["combined"][:, 138:],
        exported["hog"]
    )


# TEST 12 : Coherence Offline / Online
def test_offline_online_consistency(
    exported, manifest
):

    for index in [0, 499, 999]:

        path = DATASET_DIR / manifest.iloc[index][
            "relative_path"
        ]

        features = extract_features(path)

        np.testing.assert_allclose(
            features["combined"],
            exported["combined"][index],
            rtol=1e-5,
            atol=1e-6
        )
