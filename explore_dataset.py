
import os

# 1. Définir le chemin du dataset
dataset_path = "dataset/raw/NewPlantDiseases/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"

# 2. Vérifier que le dossier existe
if not os.path.exists(dataset_path):
    print("Erreur : dossier dataset introuvable !")
else:
    print("Dataset trouvé avec succès !")

    # 3. Extensions des images acceptées
    extensions = (".jpg", ".jpeg", ".png", ".bmp")

    total_images = 0
    classes = {}

    # 4. Parcourir les dossiers
    for root, dirs, files in os.walk(dataset_path):

        # Garder uniquement les images
        images = [
            file for file in files
            if file.lower().endswith(extensions)
        ]

        # Si le dossier contient des images
        if images:
            class_name = os.path.relpath(root, dataset_path)

            classes[class_name] = len(images)
            total_images += len(images)

    # 5. Afficher les résultats
    print("\n========== RESULTATS ==========")

    print("Nombre de classes :", len(classes))
    print("Nombre total d'images :", total_images)

    print("\nDétail des classes :")

    for class_name, count in sorted(classes.items()):
        print(class_name, ":", count, "images")
