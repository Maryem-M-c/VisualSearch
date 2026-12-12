
import numpy as np
from skimage.feature import local_binary_pattern


# Configuration LBP
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_METHOD = "uniform"
LBP_DIM = LBP_POINTS + 2


def extract_lbp(gray_image):

    # 1. Calculer les motifs LBP
    lbp_image = local_binary_pattern(
        gray_image,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method=LBP_METHOD
    )

    # 2. Calculer l'histogramme
    histogram, _ = np.histogram(
        lbp_image.ravel(),
        bins=LBP_DIM,
        range=(0, LBP_DIM)
    )

    # 3. Convertir en float32
    histogram = histogram.astype(np.float32)

    # 4. Normalisation L1
    total = histogram.sum()

    if total > 0:
        histogram = histogram / total

    # 5. Verifier la dimension
    if histogram.shape != (LBP_DIM,):
        raise ValueError(
            "Dimension LBP incorrecte"
        )

    return histogram
