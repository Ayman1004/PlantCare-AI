
import tensorflow as tf

# Charger le modèle déjà entraîné
model = tf.keras.models.load_model(
    "best_mobilenet_model.keras"
)

print("\n========== MODELE PRINCIPAL ==========")

for layer in model.layers:
    print(layer.name, ":", layer.__class__.__name__)

# Identifier le modèle MobileNetV2 interne
base_model = None

for layer in model.layers:
    if isinstance(layer, tf.keras.Model):
        base_model = layer
        break

if base_model is None:
    raise ValueError("MobileNetV2 interne introuvable.")

print("\n========== COUCHES CONVOLUTIONNELLES ==========")

conv_layers = [
    layer for layer in base_model.layers
    if isinstance(layer, tf.keras.layers.Conv2D)
]

for layer in conv_layers[-10:]:
    print(layer.name, ":", layer.output.shape)

print("\n========== DERNIERE COUCHE CONVOLUTIONNELLE ==========")

print("Nom :", conv_layers[-1].name)
print("Forme :", conv_layers[-1].output.shape)
