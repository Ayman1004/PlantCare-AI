
import tensorflow as tf
from pathlib import Path

# 1. Chemins du dataset
BASE_PATH = Path(
    "dataset/raw/NewPlantDiseases/"
    "New Plant Diseases Dataset(Augmented)/"
    "New Plant Diseases Dataset(Augmented)"
)

TRAIN_PATH = BASE_PATH / "train"
VALID_PATH = BASE_PATH / "valid"

# 2. Les 10 classes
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

# 4. Chargement des images
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_PATH,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# 5. Optimisation mémoire
train_dataset = train_dataset.prefetch(1)
valid_dataset = valid_dataset.prefetch(1)

# 6. Vérification
for images, labels in train_dataset.take(1):
    print("Forme des images :", images.shape)
    print("Minimum :", tf.reduce_min(images).numpy())
    print("Maximum :", tf.reduce_max(images).numpy())

print("Données MobileNetV2 chargées !")
