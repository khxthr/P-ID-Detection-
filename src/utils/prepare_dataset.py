from pathlib import Path
import shutil

# ---------- CHANGE THESE PATHS IF NEEDED ----------
# By default, we point to dataset/raw_images, but change this path if your source images are elsewhere.
SOURCE_IMAGES = Path("dataset/raw_images")

TRAIN_LABELS = Path("dataset/labels/train")
VAL_LABELS = Path("dataset/labels/val")

TRAIN_IMAGES = Path("dataset/images/train")
VAL_IMAGES = Path("dataset/images/val")
# --------------------------------------------------


def copy_images(label_folder, destination):
    destination.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = 0

    for label in label_folder.glob("*.txt"):
        image_name = label.stem + ".jpg"

        source_image = SOURCE_IMAGES / image_name

        if source_image.exists():
            shutil.copy2(source_image, destination / image_name)
            copied += 1
        else:
            print(f"Missing image: {image_name}")
            missing += 1

    return copied, missing


print("Preparing training images...")
train_copied, train_missing = copy_images(TRAIN_LABELS, TRAIN_IMAGES)

print("Preparing validation images...")
val_copied, val_missing = copy_images(VAL_LABELS, VAL_IMAGES)

print("\nDone!")
print(f"Train Images : {train_copied}")
print(f"Validation Images : {val_copied}")
print(f"Missing Images : {train_missing + val_missing}")