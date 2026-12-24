import tensorflow as tf
from tensorflow.keras import layers, Model

# 1. Paramètres
IMAGE_SIZE = (160, 160)
NUM_CLASSES = 10

# 2. Charger MobileNetV2 pré-entraîné
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# 3. Bloquer les couches pré-entraînées
base_model.trainable = False

# 4. Construire notre classificateur
inputs = layers.Input(shape=(160, 160, 3))

# --- MODIFICATION ICI ---
# Transformation des pixels de [0, 255] vers [-1, 1]
x = layers.Rescaling(
    scale=1./127.5,
    offset=-1
)(inputs)

# Extraction des caractéristiques
x = base_model(x, training=False)
# ------------------------

# Réduire les dimensions
x = layers.GlobalAveragePooling2D()(x)

# Réduire le surapprentissage
x = layers.Dropout(0.2)(x)

# Classification des 10 classes
outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

# 5. Construire le modèle final
model = Model(inputs, outputs)

# 6. Compiler le modèle
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 7. Afficher l'architecture
model.summary()

print("MobileNetV2 créé avec succès !")
print("Nombre de classes :", NUM_CLASSES)
print("Couches pré-entraînées gelées :", not base_model.trainable)