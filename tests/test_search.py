
from pathlib import Path

import numpy as np
import pytest

from src.search.similarity import (
    cosine_similarity,
    euclidean_distance,
    rank_images
)

from src.search.search import ImageSearchEngine

ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = ROOT / "artifacts" / "index.npz"

QUERY_PATH = (
    ROOT / "data" / "dataset"
    / "Leopards" / "image_0188.jpg"
)


@pytest.fixture(scope="module")
def engine():
    return ImageSearchEngine()


@pytest.fixture(scope="module")
def response(engine):
    return engine.search(
        QUERY_PATH,
        top_k=5,
        metric="cosine"
    )


# Test 1 : existence de l'index
def test_index_exists():
    assert INDEX_PATH.exists()


# Test 2 : dimensions de l'index
def test_index_dimensions(engine):
    assert engine.vectors.shape == (1000, 266)


# Test 3 : valeurs valides
def test_index_finite(engine):
    assert np.isfinite(engine.vectors).all()


# Test 4 : normalisation des vecteurs
def test_index_normalization(engine):
    norms = np.linalg.norm(
        engine.vectors, axis=1
    )

    assert np.allclose(norms, 1.0, atol=1e-6)


# Test 5 : alignement des metadonnees
def test_metadata_alignment(engine):
    assert (
        len(engine.vectors)
        == len(engine.image_ids)
        == len(engine.labels)
        == len(engine.splits)
        == len(engine.relative_paths)
        == 1000
    )


# Test 6 : similarite cosinus
def test_cosine_similarity():
    query = np.array([1, 0])

    gallery = np.array([
        [1, 0],
        [0, 1],
        [-1, 0]
    ])

    scores = cosine_similarity(query, gallery)

    assert np.allclose(scores, [1, 0, -1])


# Test 7 : distance euclidienne
def test_euclidean_distance():
    query = np.array([1, 0])

    gallery = np.array([
        [1, 0],
        [0, 1],
        [-1, 0]
    ])

    distances = euclidean_distance(query, gallery)

    assert np.allclose(
        distances, [0, np.sqrt(2), 2]
    )


# Test 8 : classement des images
def test_ranking():
    query = np.array([1, 0])

    gallery = np.array([
        [0, 1],
        [-1, 0],
        [1, 0]
    ])

    indices, scores = rank_images(
        query, gallery,
        metric="cosine",
        top_k=3
    )

    assert indices.tolist() == [2, 0, 1]


# Test 9 : nombre de resultats
def test_top_k(response):
    assert len(response["results"]) == 5


# Test 10 : exclusion de la requete
def test_self_exclusion(engine, response):
    query_hash = engine.file_hash(QUERY_PATH)

    assert response["candidates"] == 999

    for item in response["results"]:
        assert engine.file_hash(
            item["image_path"]
        ) != query_hash


# Test 11 : ordre des scores
def test_scores_order(response):
    scores = [
        item["score"]
        for item in response["results"]
    ]

    assert scores == sorted(
        scores, reverse=True
    )


# Test 12 : existence des images retournees
def test_result_paths(response):
    for item in response["results"]:
        assert Path(item["image_path"]).is_file()


# Test 13 : recherche euclidienne
def test_euclidean_search(engine):
    result = engine.search(
        QUERY_PATH,
        top_k=5,
        metric="euclidean"
    )

    distances = [
        item["score"]
        for item in result["results"]
    ]

    assert len(distances) == 5
    assert distances == sorted(distances)


# Test 14 : filtre Train
def test_split_filter(engine):
    result = engine.search(
        QUERY_PATH,
        top_k=5,
        split="train"
    )

    assert len(result["results"]) == 5

    assert all(
        item["split"] == "train"
        for item in result["results"]
    )


# Test 15 : image inexistante
def test_missing_image(engine):
    with pytest.raises(FileNotFoundError):
        engine.search("missing_image.jpg")


# Test 16 : metrique invalide
def test_invalid_metric(engine):
    with pytest.raises(ValueError):
        engine.search(
            QUERY_PATH,
            metric="unknown"
        )


# Test 17 : Top-K invalide
def test_invalid_top_k(engine):
    with pytest.raises(ValueError):
        engine.search(
            QUERY_PATH,
            top_k=0
        )


# Test 18 : temps de recherche
def test_search_time(response):
    assert response["search_time_ms"] > 0
