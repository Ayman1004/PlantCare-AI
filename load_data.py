
import tensorflow as tf
from pathlib import Path

# 1. Chemins des données
BASE_PATH = Path(
    "dataset/raw/NewPlantDiseases/"
    "New Plant Diseases Dataset(Augmented)/"
    "New Plant Diseases Dataset(Augmented)"
)

TRAIN_PATH = BASE_PATH / "train"
VALID_PATH = BASE_PATH / "valid"

# 2. Les 10 classes de tomates
CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# 3. Paramètres
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
SEED = 42

# 4. Chargement des images d'entraînement
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

# 5. Chargement des images de validation
valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_PATH,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# 6. Normalisation des images
def normalize_images(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels

train_dataset = train_dataset.map(normalize_images)
valid_dataset = valid_dataset.map(normalize_images)

# 7. Vérification des données
for images, labels in train_dataset.take(1):
    print("Forme des images :", images.shape)
    print("Forme des labels :", labels.shape)
    print("Pixel minimum :", tf.reduce_min(images).numpy())
    print("Pixel maximum :", tf.reduce_max(images).numpy())

print("Chargement terminé !")
