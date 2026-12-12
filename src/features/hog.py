
import numpy as np
from skimage.feature import hog


# Configuration HOG
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_DIM = 8100


def extract_hog(gray_image):

    # 1. Calculer les caracteristiques HOG
    features = hog(
        gray_image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        visualize=False,
        feature_vector=True
    )

    # 2. Convertir en float32
    features = features.astype(np.float32)

    # 3. Verifier la dimension
    if features.shape != (HOG_DIM,):
        raise ValueError(
            "Dimension HOG incorrecte"
        )

    return features
