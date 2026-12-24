
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Paramètres du modèle
IMAGE_SIZE = (160, 160)
NUM_CLASSES = 10

# 2. Construction du modèle CNN
model = models.Sequential([

    # Image d'entrée
    layers.Input(shape=(160, 160, 3)),

    # Première couche de convolution
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Deuxième couche de convolution
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Troisième couche de convolution
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Transformation en vecteur
    layers.Flatten(),

    # Couche entièrement connectée
    layers.Dense(128, activation="relu"),

    # Réduction du surapprentissage
    layers.Dropout(0.5),

    # Couche de sortie : 10 classes
    layers.Dense(NUM_CLASSES, activation="softmax")
])

# 3. Configuration du modèle
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 4. Affichage de l'architecture
model.summary()

print("Modèle CNN créé avec succès !")
