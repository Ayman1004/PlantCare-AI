
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 1. Chemin vers une image de tomate
TRAIN_PATH = Path(
    "dataset/raw/NewPlantDiseases/"
    "New Plant Diseases Dataset(Augmented)/"
    "New Plant Diseases Dataset(Augmented)/train"
)

IMAGE_PATH = TRAIN_PATH / "Tomato___Early_blight"

# 2. Récupérer une image
image_files = list(IMAGE_PATH.glob("*.JPG"))
image_files += list(IMAGE_PATH.glob("*.jpg"))
image_files += list(IMAGE_PATH.glob("*.png"))

if not image_files:
    raise FileNotFoundError("Aucune image trouvée !")

# 3. Ouvrir l'image originale
image = Image.open(image_files[0]).convert("RGB")

print("Image originale :", image.size)

# 4. Redimensionner l'image
image_resized = image.resize((160, 160))

print("Image redimensionnée :", image_resized.size)

# 5. Transformer l'image en matrice NumPy
image_array = np.array(image_resized)

print("Forme de la matrice :", image_array.shape)

# 6. Normaliser les pixels
image_normalized = image_array / 255.0

print("Valeur minimale :", image_normalized.min())
print("Valeur maximale :", image_normalized.max())

# 7. Afficher les deux images
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image)
axes[0].set_title("Image originale")
axes[0].axis("off")

axes[1].imshow(image_normalized)
axes[1].set_title("Image redimensionnee et normalisee")
axes[1].axis("off")

plt.tight_layout()
plt.show()
