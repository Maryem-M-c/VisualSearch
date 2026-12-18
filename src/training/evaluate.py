
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import normalize

from src.training.transform import (
    load_model,
    transform_blocks,
    fuse_blocks
)

ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = ROOT / "artifacts" / "features.npz"
REPORT_PATH = ROOT / "reports" / "metrics.csv"

K_VALUES = [1, 5, 10]


def evaluate_retrieval(query, gallery,
                       query_labels, gallery_labels):

    # Similarite cosinus
    scores = query @ gallery.T

    # Classement des images
    ranking = np.argsort(
        -scores, axis=1, kind="stable"
    )

    # Images pertinentes
    relevant = (
        gallery_labels[ranking]
        == query_labels[:, None]
    )

    total_relevant = relevant.sum(axis=1)

    results = []

    for k in K_VALUES:

        top_k = relevant[:, :k]

        # Precision@K
        precision = top_k.mean(axis=1)

        # Recall@K
        recall = (
            top_k.sum(axis=1)
            / np.maximum(total_relevant, 1)
        )

        # Average Precision@K
        cumulative = np.cumsum(top_k, axis=1)

        ranks = np.arange(1, k + 1)

        precision_at_ranks = cumulative / ranks

        ap = (
            (precision_at_ranks * top_k).sum(axis=1)
            / np.maximum(
                np.minimum(total_relevant, k), 1
            )
        )

        results.append({
            "k": k,
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "map": float(ap.mean())
        })

    return results


def evaluate():

    model = load_model()

    # 1. Charger les caracteristiques
    with np.load(FEATURES_PATH) as data:

        features = {
            "hsv": data["hsv"],
            "lbp": data["lbp"],
            "hog": data["hog"]
        }

        combined = data["combined"]
        labels = data["labels"]
        splits = data["splits"]

    # 2. Separer Train et Test
    train_mask = splits == "train"
    test_mask = splits == "test"

    train_labels = labels[train_mask]
    test_labels = labels[test_mask]

    print("Train :", len(train_labels))
    print("Test :", len(test_labels))

    train_features = {
        name: values[train_mask]
        for name, values in features.items()
    }

    test_features = {
        name: values[test_mask]
        for name, values in features.items()
    }

    # 3. Appliquer le modele
    train_blocks = transform_blocks(
        train_features, model
    )

    test_blocks = transform_blocks(
        test_features, model
    )

    equal_weights = {
        "hsv": 1 / 3,
        "lbp": 1 / 3,
        "hog": 1 / 3
    }

    # 4. Comparer trois methodes
    methods = {

        "Baseline brute": (
            normalize(combined[test_mask]),
            normalize(combined[train_mask])
        ),

        "PCA + poids egaux": (
            fuse_blocks(test_blocks, equal_weights),
            fuse_blocks(train_blocks, equal_weights)
        ),

        "PCA + poids optimises": (
            fuse_blocks(test_blocks, model["weights"]),
            fuse_blocks(train_blocks, model["weights"])
        )
    }

    all_results = []

    for method, (query, gallery) in methods.items():

        print(f"\n--- {method} ---")

        results = evaluate_retrieval(
            query,
            gallery,
            test_labels,
            train_labels
        )

        for result in results:

            print(
                f"Top-{result['k']} | "
                f"Precision : {result['precision']:.2%} | "
                f"Recall : {result['recall']:.2%} | "
                f"mAP : {result['map']:.2%}"
            )

            all_results.append({
                "method": method,
                **result
            })

    # 5. Sauvegarder le rapport
    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df = pd.DataFrame(all_results)

    df.to_csv(REPORT_PATH, index=False)

    print("\nEvaluation terminee")
    print("Rapport :", REPORT_PATH)


if __name__ == "__main__":
    evaluate()
