
from pathlib import Path

import numpy as np
import joblib

from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


def transform_blocks(features, model):

    # Transformer les vecteurs en matrices
    hsv = np.atleast_2d(features["hsv"])
    lbp = np.atleast_2d(features["lbp"])
    hog = np.atleast_2d(features["hog"])

    # Standardisation
    hsv = model["scaler_hsv"].transform(hsv)
    lbp = model["scaler_lbp"].transform(lbp)
    hog = model["scaler_hog"].transform(hog)

    # Reduction HOG avec PCA
    hog = model["pca_hog"].transform(hog)

    # Normalisation L2
    return {
        "hsv": normalize(hsv),
        "lbp": normalize(lbp),
        "hog": normalize(hog)
    }


def fuse_blocks(blocks, weights):

    # Verifier les poids
    w = np.array(
        [weights["hsv"], weights["lbp"], weights["hog"]],
        dtype=float
    )

    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Poids invalides")

    w = w / w.sum()

    # Fusion ponderee
    combined = np.concatenate([
        np.sqrt(w[0]) * blocks["hsv"],
        np.sqrt(w[1]) * blocks["lbp"],
        np.sqrt(w[2]) * blocks["hog"]
    ], axis=1)

    return normalize(combined).astype(np.float32)


def transform_features(features, model=None):

    if model is None:
        model = load_model()

    blocks = transform_blocks(features, model)

    return fuse_blocks(blocks, model["weights"])


if __name__ == "__main__":

    with np.load(ROOT / "artifacts" / "features.npz") as data:

        features = {
            "hsv": data["hsv"],
            "lbp": data["lbp"],
            "hog": data["hog"]
        }

    model = load_model()

    result = transform_features(features, model)

    print("Dimensions avant :", (1000, 8238))
    print("Dimensions apres :", result.shape)
    print("Valeurs valides :", np.isfinite(result).all())
    print("Norme du premier vecteur :", np.linalg.norm(result[0]))
    print("Transformation terminee")
