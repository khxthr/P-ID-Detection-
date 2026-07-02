# pyrefly: ignore [missing-import]
from PIL import Image
from pathlib import Path

for folder in ["train", "val"]:
    for img in Path(f"dataset/images/{folder}").glob("*.*"):
        try:
            Image.open(img).verify()
        except Exception as e:
            print(img, e)

print("Done")