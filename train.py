
import tensorflow as tf

# 1. Importer les données
from load_data import train_dataset, valid_dataset

# 2. Importer notre modèle CNN
from model import model

# 3. Optimisation du chargement des données
train_dataset = train_dataset.prefetch(1)
valid_dataset = valid_dataset.prefetch(1)

# 4. Préparation des callbacks
callbacks = [

    # Arrêter si le modèle ne progresse plus
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    # Sauvegarder le meilleur modèle
    tf.keras.callbacks.ModelCheckpoint(
        "best_model.keras",
        monitor="val_accuracy",
        save_best_only=True
    )
]

# 5. Nombre d'époques
EPOCHS = 5

# 6. Entraînement
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 7. Sauvegarde du modèle final
model.save("plant_disease_model.keras")

print("Entraînement terminé !")
print("Modèle sauvegardé avec succès !")
