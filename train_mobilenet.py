
import tensorflow as tf
import matplotlib.pyplot as plt
import json

from load_data_mobilenet import train_dataset, valid_dataset
from mobilenet_model import model

# Early Stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Sauvegarder le meilleur modèle
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "best_mobilenet_model.keras",
    monitor="val_accuracy",
    save_best_only=True
)

# Entraînement
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=5,
    callbacks=[early_stopping, checkpoint]
)

# Sauvegarder le modèle final
model.save("mobilenet_plant_disease_model.keras")

# Sauvegarder l'historique
with open("training_history.json", "w") as f:
    json.dump(history.history, f)

# Courbe Accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("MobileNetV2 - Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("accuracy_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# Courbe Loss
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("MobileNetV2 - Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("loss_curve.png", dpi=300, bbox_inches="tight")
plt.close()

print("Entraînement terminé !")
print("Historique sauvegardé.")
print("Courbes Accuracy et Loss générées.")
