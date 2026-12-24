
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from load_data import valid_dataset, CLASS_NAMES

# 1. Charger le meilleur modèle
model = tf.keras.models.load_model("best_model.keras")

print("Modèle chargé avec succès !")

# 2. Évaluer le modèle
loss, accuracy = model.evaluate(valid_dataset)

print("\n===== RESULTATS GLOBAUX =====")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Loss :", round(loss, 4))

# 3. Effectuer les prédictions
y_true = []
y_pred = []

for images, labels in valid_dataset:
    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

# 4. Rapport de classification
print("\n===== RAPPORT DE CLASSIFICATION =====")

print(classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
))

# 5. Matrice de confusion
cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(14, 12))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=False
)

plt.title("Matrice de confusion - Detection des maladies")
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=150)

plt.show()

print("\nEvaluation terminee !")
