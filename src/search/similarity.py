
import numpy as np


def validate_vectors(query, gallery):

    query = np.asarray(
        query, dtype=np.float32
    ).reshape(-1)

    gallery = np.asarray(
        gallery, dtype=np.float32
    )

    if gallery.ndim != 2:
        raise ValueError("Index invalide")

    if query.shape[0] != gallery.shape[1]:
        raise ValueError("Dimensions incompatibles")

    if not np.isfinite(query).all():
        raise ValueError("Vecteur requete invalide")

    if not np.isfinite(gallery).all():
        raise ValueError("Vecteurs index invalides")

    return query, gallery


def cosine_similarity(query, gallery):

    query, gallery = validate_vectors(
        query, gallery
    )

    numerator = gallery @ query

    denominator = (
        np.linalg.norm(gallery, axis=1)
        * np.linalg.norm(query)
    )

    scores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0
    )

    return np.clip(scores, -1.0, 1.0)


def euclidean_distance(query, gallery):

    query, gallery = validate_vectors(
        query, gallery
    )

    distances = np.linalg.norm(
        gallery - query,
        axis=1
    )

    return distances


def rank_images(query, gallery,
                metric="cosine", top_k=5):

    if not 1 <= top_k <= len(gallery):
        raise ValueError("Top-K invalide")

    if metric == "cosine":

        scores = cosine_similarity(
            query, gallery
        )

        indices = np.argsort(
            -scores, kind="stable"
        )[:top_k]

    elif metric == "euclidean":

        scores = euclidean_distance(
            query, gallery
        )

        indices = np.argsort(
            scores, kind="stable"
        )[:top_k]

    else:
        raise ValueError(
            f"Metrique inconnue : {metric}"
        )

    return indices, scores[indices]


if __name__ == "__main__":

    query = np.array([1.0, 0.0])

    gallery = np.array([
        [1.0, 0.0],
        [0.8, 0.6],
        [0.0, 1.0],
        [-1.0, 0.0]
    ])

    print("--- COSINUS ---")

    indices, scores = rank_images(
        query, gallery,
        metric="cosine",
        top_k=4
    )

    print("Indices :", indices)
    print("Scores :", scores)

    print("\n--- EUCLIDIENNE ---")

    indices, distances = rank_images(
        query, gallery,
        metric="euclidean",
        top_k=4
    )

    print("Indices :", indices)
    print("Distances :", distances)
