
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern

from src.features.preprocess import preprocess_image
from src.features.lbp import extract_lbp


path = "data/dataset/Leopards/image_0014.jpg"

result = preprocess_image(path)

gray = result["gray"]

lbp_image = local_binary_pattern(
    gray,
    P=8,
    R=1,
    method="uniform"
)

features = extract_lbp(gray)


# Image RGB
plt.figure(figsize=(5, 4))
plt.imshow(result["rgb"])
plt.title("Image Leopard")
plt.axis("off")


# Image en niveaux de gris
plt.figure(figsize=(5, 4))
plt.imshow(gray, cmap="gray")
plt.title("Image GRAY")
plt.axis("off")


# Image LBP
plt.figure(figsize=(5, 4))
plt.imshow(lbp_image, cmap="gray")
plt.title("Motifs de texture LBP")
plt.axis("off")


# Histogramme LBP
plt.figure(figsize=(8, 4))
plt.bar(range(10), features)
plt.title("Histogramme LBP")
plt.xlabel("Motifs de texture")
plt.ylabel("Frequence normalisee")
plt.xticks(range(10))
plt.tight_layout()

plt.show()
