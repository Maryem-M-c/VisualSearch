
import matplotlib.pyplot as plt

from src.features.preprocess import (
    load_image,
    preprocess_image
)


path = "data/dataset/Leopards/image_0014.jpg"

original = load_image(path)
result = preprocess_image(path)


plt.figure(figsize=(5, 4))
plt.imshow(original)
plt.title("Image originale")
plt.axis("off")


plt.figure(figsize=(5, 4))
plt.imshow(result["rgb"])
plt.title("RGB - 128 x 128")
plt.axis("off")


plt.figure(figsize=(5, 4))
plt.imshow(result["hsv"][:, :, 0], cmap="hsv")
plt.title("HSV - Canal Hue")
plt.axis("off")


plt.figure(figsize=(5, 4))
plt.imshow(result["gray"], cmap="gray")
plt.title("Image en niveaux de gris")
plt.axis("off")

plt.show()
