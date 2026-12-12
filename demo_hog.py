
import matplotlib.pyplot as plt

from skimage.feature import hog
from skimage import exposure

from src.features.preprocess import preprocess_image


path = "data/dataset/Leopards/image_0014.jpg"

result = preprocess_image(path)

gray = result["gray"]


# Extraction et visualisation HOG
features, hog_image = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    visualize=True,
    feature_vector=True
)


# Ameliorer le contraste pour l'affichage
hog_image = exposure.rescale_intensity(
    hog_image,
    out_range=(0, 1)
)


# Image RGB
plt.figure(figsize=(5, 4))
plt.imshow(result["rgb"])
plt.title("Image originale - Leopard")
plt.axis("off")


# Image GRAY
plt.figure(figsize=(5, 4))
plt.imshow(gray, cmap="gray")
plt.title("Image en niveaux de gris")
plt.axis("off")


# Visualisation HOG
plt.figure(figsize=(5, 4))
plt.imshow(hog_image, cmap="gray")
plt.title("Caracteristiques HOG")
plt.axis("off")


# Vecteur HOG
plt.figure(figsize=(12, 4))
plt.plot(features)
plt.title("Vecteur HOG - 8100 caracteristiques")
plt.xlabel("Indice de caracteristique")
plt.ylabel("Valeur")
plt.tight_layout()

plt.show()
