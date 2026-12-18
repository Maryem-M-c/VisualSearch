
from pathlib import Path
import hashlib
import time

import numpy as np

from src.features.extract import extract_features

from src.training.transform import (
    load_model,
    transform_features
)

from src.search.similarity import rank_images


ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = ROOT / "artifacts" / "index.npz"
DATASET_PATH = ROOT / "data" / "dataset"


class ImageSearchEngine:

    def __init__(self):

        # 1. Charger le modele
        self.model = load_model()

        # 2. Charger l'index
        with np.load(INDEX_PATH) as data:

            self.vectors = data["vectors"]
            self.image_ids = data["image_ids"]
            self.labels = data["labels"]
            self.splits = data["splits"]
            self.relative_paths = data["relative_paths"]

        if self.vectors.shape[1] != self.model["output_dim"]:
            raise ValueError("Index incompatible avec le modele")

        # Empreintes des images pour exclure la requete
        self.hashes = {}

        for i, relative_path in enumerate(self.relative_paths):

            path = DATASET_PATH / str(relative_path)

            if not path.is_file():
                raise FileNotFoundError(path)

            self.hashes[i] = self.file_hash(path)

    @staticmethod
    def file_hash(path):

        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    def search(self, image_path, top_k=5,
               metric="cosine", split=None):

        start = time.perf_counter()

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if top_k < 1:
            raise ValueError("Top-K invalide")

        # 3. Extraire les caracteristiques
        features = extract_features(image_path)

        # 4. Appliquer le modele
        query = transform_features(
            features, self.model
        )[0]

        # 5. Selectionner les images candidates
        mask = np.ones(
            len(self.vectors), dtype=bool
        )

        # Filtre facultatif Train / Val / Test
        if split is not None:

            if split not in ["train", "val", "test"]:
                raise ValueError("Split invalide")

            mask &= self.splits == split

        # 6. Exclure l'image requete elle-meme
        query_hash = self.file_hash(image_path)

        for i, image_hash in self.hashes.items():

            if image_hash == query_hash:
                mask[i] = False

        candidates = np.flatnonzero(mask)

        if len(candidates) == 0:
            raise ValueError("Aucune image candidate")

        k = min(top_k, len(candidates))

        # 7. Calculer la similarite
        indices, scores = rank_images(
            query,
            self.vectors[candidates],
            metric=metric,
            top_k=k
        )

        # Retrouver les indices originaux
        indices = candidates[indices]

        # 8. Construire les resultats
        results = []

        for rank, (idx, score) in enumerate(
            zip(indices, scores), start=1
        ):

            results.append({
                "rank": rank,
                "image_id": str(self.image_ids[idx]),
                "label": str(self.labels[idx]),
                "split": str(self.splits[idx]),
                "relative_path": str(
                    self.relative_paths[idx]
                ),
                "image_path": str(
                    DATASET_PATH
                    / str(self.relative_paths[idx])
                ),
                "score": float(score),
                "metric": metric
            })

        elapsed = time.perf_counter() - start

        return {
            "results": results,
            "query_path": str(image_path),
            "metric": metric,
            "top_k": k,
            "candidates": len(candidates),
            "search_time_ms": elapsed * 1000
        }


if __name__ == "__main__":

    engine = ImageSearchEngine()

    query_path = (
        DATASET_PATH / "Leopards" / "image_0188.jpg"
    )

    response = engine.search(
        query_path,
        top_k=5,
        metric="cosine"
    )

    print("\n--- RECHERCHE VISUELLE ---")
    print("Image requete :", response["query_path"])
    print("Images candidates :", response["candidates"])
    print("Metrique :", response["metric"])

    for item in response["results"]:

        print(
            f"Top {item['rank']} | "
            f"{item['label']} | "
            f"Score : {item['score']:.4f} | "
            f"{item['relative_path']}"
        )

    print(
        f"\nTemps de recherche : "
        f"{response['search_time_ms']:.2f} ms"
    )
