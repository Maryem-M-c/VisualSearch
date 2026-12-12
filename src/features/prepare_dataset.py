
import random
import shutil
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image


# 1. Configuration
ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw" / "caltech-101"
DATASET_DIR = ROOT / "data" / "dataset"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"

NUM_CLASSES = 25
IMAGES_PER_CLASS = 40
SEED = 42 #Reproduire la même sélection

EXTENSIONS = {".jpg", ".jpeg", ".png"}


# 2. Vérifier si une image est valide
def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


# 3. Calculer une signature pour détecter les doublons
def image_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 4. Préparer le dataset
def prepare_dataset():

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset introuvable : {RAW_DIR}"
        )

    rng = random.Random(SEED)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # Récupérer les catégories
    categories = sorted([
        folder for folder in RAW_DIR.iterdir()
        if folder.is_dir()
        and folder.name.lower() != "background_google"
    ])

    print(f"Categories disponibles : {len(categories)}")

    # Mélanger les catégories
    rng.shuffle(categories)

    selected = {}
    seen_hashes = set()

    for category in categories:

        images = sorted([
            path for path in category.iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ])

        rng.shuffle(images)

        valid_images = []
        local_hashes = set()

        for image in images:

            if not is_valid_image(image):
                continue

            signature = image_hash(image)

            if signature in seen_hashes:
                continue

            if signature in local_hashes:
                continue

            valid_images.append(image)
            local_hashes.add(signature)

            if len(valid_images) == IMAGES_PER_CLASS:
                break

        # Garder uniquement les catégories suffisantes
        if len(valid_images) == IMAGES_PER_CLASS:
            selected[category.name] = valid_images
            seen_hashes.update(local_hashes)

        if len(selected) == NUM_CLASSES:
            break

    if len(selected) < NUM_CLASSES:
        raise ValueError(
            "Nombre de categories valides insuffisant."
        )

    records = []
    image_number = 1

    # 5. Division Train / Validation / Test
    for label, images in sorted(selected.items()):

        destination = DATASET_DIR / label
        destination.mkdir(parents=True, exist_ok=True)

        for i, source in enumerate(images):

            if i < 28:
                split = "train"
            elif i < 34:
                split = "val"
            else:
                split = "test"

            target = destination / source.name

            # Copier sans modifier l'image originale
            shutil.copy2(source, target)

            records.append({
                "image_id": f"IMG_{image_number:04d}",
                "relative_path": target.relative_to(
                    DATASET_DIR
                ).as_posix(),
                "label": label,
                "split": split
            })

            image_number += 1

        print(f"{label} : {len(images)} images")

    # 6. Générer le manifeste CSV
    manifest = pd.DataFrame(records)

    manifest.to_csv(MANIFEST_PATH, index=False)

    # 7. Afficher les statistiques
    print("\n===== DATASET PREPARE =====")
    print(f"Categories : {manifest['label'].nunique()}")
    print(f"Total images : {len(manifest)}")

    print("\nRepartition :")
    print(manifest["split"].value_counts())

    print("\nManifest :", MANIFEST_PATH)

    return manifest


if __name__ == "__main__":
    prepare_dataset()
