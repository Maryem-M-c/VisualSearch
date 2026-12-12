
import cv2
import numpy as np


# Configuration de l'histogramme HSV
HSV_BINS = (8, 4, 4)
HSV_DIM = 128


def extract_hsv(hsv_image):

    # 1. Calculer l'histogramme HSV
    histogram = cv2.calcHist(
        [hsv_image],
        [0, 1, 2],
        None,
        HSV_BINS,
        [0, 180, 0, 256, 0, 256]
    )

    # 2. Transformer en vecteur
    histogram = histogram.flatten()

    # 3. Convertir en float32
    histogram = histogram.astype(np.float32)

    # 4. Normalisation L1
    total = histogram.sum()

    if total > 0:
        histogram = histogram / total

    # 5. Verifier la dimension
    if histogram.shape != (HSV_DIM,):
        raise ValueError(
            "Dimension HSV incorrecte"
        )

    return histogram
