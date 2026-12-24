
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report
from load_data_mobilenet import valid_dataset, CLASS_NAMES

# 1. Charger le modèle entraîné
model = tf.keras.models.load_model("best_mobilenet_model.keras")

# 2. Récupérer les vraies classes
y_true = np.concatenate([
    labels.numpy() for images, labels in valid_dataset
])

# 3. Effectuer les prédictions
predictions = model.predict(valid_dataset)
y_pred = np.argmax(predictions, axis=1)

# 4. Utiliser les noms des 10 classes
class_names = CLASS_NAMES

# 5. Générer le rapport
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

# 6. Extraire les résultats
precision = [report[c]["precision"] for c in class_names]
recall = [report[c]["recall"] for c in class_names]
f1 = [report[c]["f1-score"] for c in class_names]

# 7. Créer le graphique
x = np.arange(len(class_names))
width = 0.25

plt.figure(figsize=(15, 8))

plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1, width, label="F1-score")

plt.xlabel("Plant Diseases")
plt.ylabel("Score")
plt.title("Classification Report - MobileNetV2")

plt.xticks(x, class_names, rotation=45, ha="right")
plt.ylim(0, 1.1)

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# 8. Sauvegarder le graphique
plt.savefig(
    "classification_report.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 9. Afficher le rapport détaillé
print("\n===== CLASSIFICATION REPORT =====\n")

print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

print("\nClassification Report généré avec succès !")
