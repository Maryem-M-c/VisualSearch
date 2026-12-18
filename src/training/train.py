
from pathlib import Path

import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = ROOT / "artifacts" / "features.npz"
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

PCA_COMPONENTS = 128


def train():

    # 1. Charger les caractéristiques
    with np.load(FEATURES_PATH) as data:
        hsv = data["hsv"]
        lbp = data["lbp"]
        hog = data["hog"]
        splits = data["splits"]

    print("Dataset :", len(splits), "images")

    # 2. Sélectionner uniquement les données Train
    train_mask = splits == "train"

    hsv_train = hsv[train_mask]
    lbp_train = lbp[train_mask]
    hog_train = hog[train_mask]

    print("Images d'apprentissage :", train_mask.sum())

    # 3. Apprendre la normalisation
    scaler_hsv = StandardScaler()
    scaler_lbp = StandardScaler()
    scaler_hog = StandardScaler()

    scaler_hsv.fit(hsv_train)
    scaler_lbp.fit(lbp_train)

    hog_scaled = scaler_hog.fit_transform(hog_train)

    print("Normalisation terminee")

    # 4. Apprendre la PCA sur HOG
    pca_hog = PCA(
        n_components=PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=42
    )

    pca_hog.fit(hog_scaled)

    variance = pca_hog.explained_variance_ratio_.sum()

    print("HOG avant PCA :", hog_train.shape[1])
    print("HOG apres PCA :", pca_hog.n_components_)
    print(f"Variance conservee : {variance:.2%}")

    # 5. Préparer le modèle
    model = {
        "scaler_hsv": scaler_hsv,
        "scaler_lbp": scaler_lbp,
        "scaler_hog": scaler_hog,
        "pca_hog": pca_hog,
        "weights": {
            "hsv": 1 / 3,
            "lbp": 1 / 3,
            "hog": 1 / 3
        },
        "output_dim": 266,
        "explained_variance": float(variance)
    }

    # 6. Sauvegarder le modèle
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    print("Dimension finale : 266")
    print("Modele sauvegarde :", MODEL_PATH)


if __name__ == "__main__":
    train()
