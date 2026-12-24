
from pathlib import Path

# Chemin principal du dataset
BASE_PATH = Path(
    "dataset/raw/NewPlantDiseases/"
    "New Plant Diseases Dataset(Augmented)/"
    "New Plant Diseases Dataset(Augmented)"
)

TRAIN_PATH = BASE_PATH / "train"
VALID_PATH = BASE_PATH / "valid"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def analyze_folder(folder_path):

    total_images = 0
    classes = {}

    if not folder_path.exists():
        print("Dossier introuvable :", folder_path)
        return classes, total_images

    for class_folder in folder_path.iterdir():

        if class_folder.is_dir():

            images = [
                file for file in class_folder.iterdir()
                if file.is_file()
                and file.suffix.lower() in EXTENSIONS
            ]

            count = len(images)

            classes[class_folder.name] = count
            total_images += count

    return classes, total_images


# Analyse de TRAIN
print("\n========== TRAIN ==========")

train_classes, train_total = analyze_folder(TRAIN_PATH)

print("Nombre de classes :", len(train_classes))
print("Nombre total d'images :", train_total)

for name, count in sorted(train_classes.items()):
    print(f"{name}: {count} images")


# Analyse de VALIDATION
print("\n========== VALIDATION ==========")

valid_classes, valid_total = analyze_folder(VALID_PATH)

print("Nombre de classes :", len(valid_classes))
print("Nombre total d'images :", valid_total)

# Vérification des plantes
print("\n========== PLANTES DISPONIBLES ==========")

plants = ["Tomato", "Potato", "Grape"]

for plant in plants:

    found = [
        name for name in train_classes
        if name.startswith(plant + "___")
    ]

    print(f"{plant} : {len(found)} classes")
