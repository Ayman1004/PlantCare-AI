
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 1. Chemin du dataset
TRAIN_PATH = Path(
    "dataset/raw/NewPlantDiseases/"
    "New Plant Diseases Dataset(Augmented)/"
    "New Plant Diseases Dataset(Augmented)/train"
)

# 2. Les trois classes que nous voulons explorer
classes = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight"
]

# 3. Préparer la fenêtre d'affichage
fig, axes = plt.subplots(3, 3, figsize=(12, 10))

# Garder une image pour notre expérience
first_image = None

# 4. Parcourir les classes
for row, class_name in enumerate(classes):

    class_path = TRAIN_PATH / class_name

    # Récupérer les images
    images = [
        p for p in class_path.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    # Sélectionner trois images aléatoires
    selected_images = random.sample(images, 3)

    for col, image_path in enumerate(selected_images):

        # Ouvrir l'image
        image = Image.open(image_path).convert("RGB")

        if first_image is None:
            first_image = image.copy()

        # Afficher l'image
        axes[row, col].imshow(image)
        axes[row, col].set_title(class_name)
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()

# 5. Étudier les caractéristiques de l'image
image_array = np.array(first_image)

print("\n===== ANALYSE DE L'IMAGE =====")
print("Dimensions :", first_image.size)
print("Mode :", first_image.mode)
print("Forme de la matrice :", image_array.shape)
print("Valeur minimale :", image_array.min())
print("Valeur maximale :", image_array.max())
