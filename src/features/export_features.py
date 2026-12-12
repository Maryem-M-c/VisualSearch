
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.extract import extract_features, TOTAL_DIM
from src.features.hsv import HSV_DIM
from src.features.lbp import LBP_DIM
from src.features.hog import HOG_DIM


# 1. Configuration des chemins
ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "data" / "dataset"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
OUTPUT_PATH = ROOT / "artifacts" / "features.npz"


def export_features():

    start_time = time.perf_counter()

    # 2. Charger le manifeste
    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "image_id",
        "relative_path",
        "label",
        "split"
    }

    if not required_columns.issubset(manifest.columns):
        raise ValueError("Colonnes du manifeste manquantes")

    if manifest["image_id"].duplicated().any():
        raise ValueError("Identifiants dupliques")

    if manifest["relative_path"].duplicated().any():
        raise ValueError("Chemins dupliques")

    n_images = len(manifest)

    print("===== EXTRACTION DES FEATURES =====")
    print(f"Nombre d'images : {n_images}")

    # 3. Initialiser les matrices
    X_hsv = np.zeros(
        (n_images, HSV_DIM), dtype=np.float32
    )

    X_lbp = np.zeros(
        (n_images, LBP_DIM), dtype=np.float32
    )

    X_hog = np.zeros(
        (n_images, HOG_DIM), dtype=np.float32
    )

    X_combined = np.zeros(
        (n_images, TOTAL_DIM), dtype=np.float32
    )

    # 4. Parcourir toutes les images
    for i, row in enumerate(
        manifest.itertuples(index=False)
    ):

        image_path = DATASET_DIR / row.relative_path

        try:
            features = extract_features(image_path)

            X_hsv[i] = features["hsv"]
            X_lbp[i] = features["lbp"]
            X_hog[i] = features["hog"]
            X_combined[i] = features["combined"]

        except Exception as error:
            raise RuntimeError(
                f"Erreur sur {row.image_id} : "
                f"{image_path}"
            ) from error

        # Afficher la progression
        if (i + 1) % 50 == 0 or i + 1 == n_images:

            progress = (i + 1) / n_images * 100

            print(
                f"Images traitees : {i + 1}/{n_images}"
                f" ({progress:.1f} %)"
            )

    # 5. Verifier les valeurs numeriques
    for name, matrix in {
        "hsv": X_hsv,
        "lbp": X_lbp,
        "hog": X_hog,
        "combined": X_combined
    }.items():

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"Valeurs invalides dans {name}"
            )

    # 6. Creer le dossier artifacts
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 7. Enregistrer les matrices et metadonnees
    np.savez_compressed(
        OUTPUT_PATH,

        hsv=X_hsv,
        lbp=X_lbp,
        hog=X_hog,
        combined=X_combined,

        image_ids=manifest["image_id"].to_numpy(
            dtype=str
        ),

        labels=manifest["label"].to_numpy(
            dtype=str
        ),

        splits=manifest["split"].to_numpy(
            dtype=str
        ),

        relative_paths=manifest["relative_path"].to_numpy(
            dtype=str
        )
    )

    elapsed = time.perf_counter() - start_time

    size_mb = OUTPUT_PATH.stat().st_size / (1024 ** 2)

    # 8. Afficher les resultats
    print("\n===== EXPORT TERMINE =====")

    print("HSV :", X_hsv.shape)
    print("LBP :", X_lbp.shape)
    print("HOG :", X_hog.shape)
    print("Combined :", X_combined.shape)

    print(f"\nTemps total : {elapsed:.2f} secondes")
    print(f"Taille du fichier : {size_mb:.2f} Mo")
    print(f"Fichier genere : {OUTPUT_PATH}")


if __name__ == "__main__":
    export_features()
