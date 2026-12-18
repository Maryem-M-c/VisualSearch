
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from src.training.transform import (
    load_model,
    transform_blocks,
    fuse_blocks
)

ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = ROOT / "artifacts" / "features.npz"
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

REPORT_PATH = ROOT / "reports" / "weights_results.csv"

TOP_K = 5


def precision_at_k(query, gallery,
                   query_labels, gallery_labels, k=5):

    # Similarite cosinus : vecteurs normalises
    scores = query @ gallery.T

    # Trier les images par similarite
    indices = np.argsort(
        -scores, axis=1, kind="stable"
    )[:, :k]

    # Comparer les categories
    retrieved_labels = gallery_labels[indices]

    relevant = (
        retrieved_labels == query_labels[:, None]
    )

    return float(relevant.mean())


def optimize_weights():

    model = load_model()

    # 1. Charger les donnees
    with np.load(FEATURES_PATH) as data:
        features = {
            "hsv": data["hsv"],
            "lbp": data["lbp"],
            "hog": data["hog"]
        }

        labels = data["labels"]
        splits = data["splits"]

    train_mask = splits == "train"
    val_mask = splits == "val"

    # 2. Transformer uniquement Train et Validation
    train_features = {
        name: values[train_mask]
        for name, values in features.items()
    }

    val_features = {
        name: values[val_mask]
        for name, values in features.items()
    }

    train_blocks = transform_blocks(
        train_features, model
    )

    val_blocks = transform_blocks(
        val_features, model
    )

    train_labels = labels[train_mask]
    val_labels = labels[val_mask]

    print("Train :", len(train_labels))
    print("Validation :", len(val_labels))

    # 3. Evaluer les poids egaux
    baseline_weights = {
        "hsv": 1 / 3,
        "lbp": 1 / 3,
        "hog": 1 / 3
    }

    baseline = precision_at_k(
        fuse_blocks(val_blocks, baseline_weights),
        fuse_blocks(train_blocks, baseline_weights),
        val_labels,
        train_labels,
        TOP_K
    )

    print(f"Precision initiale@5 : {baseline:.2%}")

    best_score = baseline
    best_weights = baseline_weights.copy()

    results = [{
        **baseline_weights,
        "precision_at_5": baseline
    }]

    # 4. Grid Search
    for h in range(11):

        for l in range(11 - h):

            g = 10 - h - l

            weights = {
                "hsv": h / 10,
                "lbp": l / 10,
                "hog": g / 10
            }

            gallery = fuse_blocks(
                train_blocks, weights
            )

            query = fuse_blocks(
                val_blocks, weights
            )

            score = precision_at_k(
                query,
                gallery,
                val_labels,
                train_labels,
                TOP_K
            )

            results.append({
                **weights,
                "precision_at_5": score
            })

            if score > best_score:
                best_score = score
                best_weights = weights.copy()

    # 5. Sauvegarder les resultats
    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df = pd.DataFrame(results)

    df = df.sort_values(
        "precision_at_5", ascending=False
    )

    df.to_csv(REPORT_PATH, index=False)

    # 6. Mettre a jour le modele
    model["weights"] = best_weights
    model["baseline_precision_at_5"] = baseline
    model["validation_precision_at_5"] = best_score

    joblib.dump(model, MODEL_PATH)

    print("\n--- RESULTATS ---")
    print("Combinaisons testees :", len(results) - 1)
    print("Meilleurs poids :", best_weights)
    print(f"Precision initiale : {baseline:.2%}")
    print(f"Precision optimisee : {best_score:.2%}")
    print(f"Gain : {(best_score - baseline)*100:.2f} points")
    print("Modele mis a jour")
    print("Rapport :", REPORT_PATH)


if __name__ == "__main__":
    optimize_weights()
