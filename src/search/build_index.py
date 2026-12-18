
from pathlib import Path

import numpy as np

from src.training.transform import (
    load_model,
    transform_features
)

ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = ROOT / "artifacts" / "features.npz"
INDEX_PATH = ROOT / "artifacts" / "index.npz"


def build_index():

    # 1. Charger le modele optimise
    model = load_model()

    print("Modele charge")
    print("Poids :", model["weights"])

    # 2. Charger les caracteristiques
    with np.load(FEATURES_PATH) as data:

        features = {
            "hsv": data["hsv"],
            "lbp": data["lbp"],
            "hog": data["hog"]
        }

        image_ids = data["image_ids"]
        labels = data["labels"]
        splits = data["splits"]
        relative_paths = data["relative_paths"]

    # 3. Transformer les images
    vectors = transform_features(features, model)

    # 4. Verifier les vecteurs
    if not np.isfinite(vectors).all():
        raise ValueError("Vecteurs invalides")

    if vectors.shape != (len(image_ids), model["output_dim"]):
        raise ValueError("Dimensions incorrectes")

    if not (
        len(vectors)
        == len(labels)
        == len(splits)
        == len(relative_paths)
    ):
        raise ValueError("Metadonnees non alignees")

    # 5. Sauvegarder l'index
    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        INDEX_PATH,
        vectors=vectors,
        image_ids=image_ids,
        labels=labels,
        splits=splits,
        relative_paths=relative_paths
    )

    # 6. Afficher les informations
    size_mb = INDEX_PATH.stat().st_size / (1024 ** 2)

    print("\n--- INDEX ---")
    print("Nombre d'images :", len(image_ids))
    print("Dimensions :", vectors.shape)
    print("Categories :", len(np.unique(labels)))
    print("Valeurs valides :", np.isfinite(vectors).all())
    print(f"Taille de l'index : {size_mb:.2f} Mo")
    print("Index sauvegarde :", INDEX_PATH)


if __name__ == "__main__":
    build_index()
