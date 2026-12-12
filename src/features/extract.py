
import numpy as np

from src.features.preprocess import preprocess_image
from src.features.hsv import extract_hsv, HSV_DIM
from src.features.lbp import extract_lbp, LBP_DIM
from src.features.hog import extract_hog, HOG_DIM


# Dimension totale
TOTAL_DIM = HSV_DIM + LBP_DIM + HOG_DIM


def extract_features(image_path):

    # 1. Pretraitement de l'image
    processed = preprocess_image(image_path)

    # 2. Extraction de la couleur
    hsv_features = extract_hsv(processed["hsv"])

    # 3. Extraction de la texture
    lbp_features = extract_lbp(processed["gray"])

    # 4. Extraction de la forme
    hog_features = extract_hog(processed["gray"])

    # 5. Concatenation des trois vecteurs
    combined = np.concatenate([
        hsv_features,
        lbp_features,
        hog_features
    ]).astype(np.float32)

    # 6. Verification de la dimension
    if combined.shape != (TOTAL_DIM,):
        raise ValueError(
            f"Dimension incorrecte : {combined.shape}"
        )

    # 7. Verification des valeurs numeriques
    if not np.isfinite(combined).all():
        raise ValueError(
            "Le vecteur contient des valeurs invalides"
        )

    # 8. Retourner les descripteurs
    return {
        "hsv": hsv_features,
        "lbp": lbp_features,
        "hog": hog_features,
        "combined": combined
    }
