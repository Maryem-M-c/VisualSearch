
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


# Configuration
IMAGE_SIZE = (128, 128)


# 1. Charger une image en RGB
def load_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image introuvable : {image_path}"
        )

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        return np.array(image)


# 2. Redimensionner une image
def resize_image(image, size=IMAGE_SIZE):

    return cv2.resize(
        image,
        size,
        interpolation=cv2.INTER_AREA
    )


# 3. Convertir RGB vers HSV
def convert_to_hsv(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )


# 4. Convertir RGB vers GRAY
def convert_to_gray(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )


# 5. Pipeline complet de pretraitement
def preprocess_image(image_path):

    # Charger
    rgb = load_image(image_path)

    # Redimensionner
    rgb = resize_image(rgb)

    # Convertir
    hsv = convert_to_hsv(rgb)
    gray = convert_to_gray(rgb)

    return {
        "rgb": rgb,
        "hsv": hsv,
        "gray": gray
    }
