import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from gradcam import generate_gradcam


# ==========================================
# 1. CONFIGURATION
# ==========================================

VALID_PATH = Path(
    "dataset/raw/NewPlantDiseases/"
    "New Plant Diseases Dataset(Augmented)/"
    "New Plant Diseases Dataset(Augmented)/valid"
)

CLASS_NAME = "Tomato___Early_blight"
CLASS_PATH = VALID_PATH / CLASS_NAME

OUTPUT_PATH = Path("gradcam_result.png")


# ==========================================
# 2. RECUPERER UNIQUEMENT LES 10 CLASSES TOMATES
# ==========================================

class_names = sorted([
    folder.name
    for folder in VALID_PATH.iterdir()
    if folder.is_dir()
    and folder.name.startswith("Tomato___")
])

if len(class_names) != 10:
    raise ValueError(
        f"10 classes attendues, {len(class_names)} trouvées."
    )

print("\n========== LES 10 CLASSES DU MODELE ==========")

for index, name in enumerate(class_names):
    print(index, ":", name)


# ==========================================
# 3. RECHERCHER UNE IMAGE
# ==========================================

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Dossier introuvable : {CLASS_PATH}"
    )

image_files = []

for extension in ["*.jpg", "*.JPG", "*.jpeg", "*.png"]:
    image_files.extend(CLASS_PATH.glob(extension))

if not image_files:
    raise FileNotFoundError(
        "Aucune image trouvée dans le dossier."
    )

IMAGE_PATH = image_files[0]

print("\nImage sélectionnée :", IMAGE_PATH.name)


# ==========================================
# 4. PREPARER L'IMAGE
# ==========================================

image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((160, 160))

image_array = np.array(
    image,
    dtype=np.float32
)


# ==========================================
# 5. GENERER GRAD-CAM
# ==========================================

print("\nGénération de Grad-CAM...")

heatmap, predicted_class, confidence = generate_gradcam(
    image_array
)

if predicted_class >= len(class_names):
    raise ValueError("Indice de classe invalide.")

predicted_label = class_names[predicted_class]


# ==========================================
# 6. REDIMENSIONNER LA HEATMAP
# ==========================================

heatmap_resized = tf.image.resize(
    heatmap[..., np.newaxis],
    (160, 160),
    method="bilinear"
).numpy().squeeze()

heatmap_resized = np.clip(
    heatmap_resized,
    0,
    1
)


# ==========================================
# 7. AMELIORER LA SUPERPOSITION
# ==========================================

original = np.array(image, dtype=np.float32)

# Appliquer la palette de couleurs
colormap = plt.colormaps["jet"]

heatmap_color = colormap(
    heatmap_resized
)[..., :3] * 255

# Transparence variable selon l'activation
alpha = heatmap_resized[..., np.newaxis] * 0.55

# Superposer la Heatmap sur l'image
overlay = (
    original * (1 - alpha)
    + heatmap_color * alpha
)

overlay = np.clip(
    overlay,
    0,
    255
).astype(np.uint8)


# ==========================================
# 8. AFFICHER LES TROIS RESULTATS
# ==========================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 6)
)

# Image originale
axes[0].imshow(image)
axes[0].set_title("Image originale")
axes[0].axis("off")

# Heatmap
axes[1].imshow(
    heatmap_resized,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[1].set_title("Heatmap Grad-CAM")
axes[1].axis("off")

# Superposition
axes[2].imshow(overlay)
axes[2].set_title("Image + Grad-CAM")
axes[2].axis("off")

# Informations de prédiction
fig.suptitle(
    f"Maladie prédite : {predicted_label}\n"
    f"Confiance : {confidence:.2%}",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()


# ==========================================
# 9. SAUVEGARDER LE RESULTAT
# ==========================================

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 10. AFFICHER LES INFORMATIONS
# ==========================================

print("\n========== RESULTATS GRAD-CAM ==========")

print("Image utilisée :", IMAGE_PATH.name)

print("Classe réelle :", CLASS_NAME)

print("Classe prédite :", predicted_label)

print("Indice de classe :", predicted_class)

print("Confiance :", f"{confidence:.2%}")

print("Heatmap sauvegardée :", OUTPUT_PATH)

print("\nTest Grad-CAM terminé avec succès !")