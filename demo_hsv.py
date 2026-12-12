
import matplotlib.pyplot as plt

from src.features.preprocess import preprocess_image
from src.features.hsv import extract_hsv


path = "data/dataset/Leopards/image_0014.jpg"

result = preprocess_image(path)

features = extract_hsv(result["hsv"])


# Afficher l'image
plt.figure(figsize=(5, 4))
plt.imshow(result["rgb"])
plt.title("Image originale - Leopard")
plt.axis("off")


# Afficher l'histogramme
plt.figure(figsize=(12, 4))
plt.bar(range(128), features)
plt.title("Histogramme HSV - 128 caracteristiques")
plt.xlabel("Indice de caracteristique")
plt.ylabel("Frequence normalisee")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.show()
