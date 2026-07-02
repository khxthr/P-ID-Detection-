# pyrefly: ignore [missing-import]
import easyocr
# pyrefly: ignore [missing-import]
import cv2
import os

IMAGE_PATH = "test_images/image copy 2.png"

# Initialize OCR
reader = easyocr.Reader(['en'])

# Read image
image = cv2.imread(IMAGE_PATH)

# Run OCR
results = reader.readtext(IMAGE_PATH)

print("\nDetected Text\n")

for (bbox, text, confidence) in results:

    print(f"{text} ({confidence:.3f})")

    # Convert coordinates to integers
    pts = [(int(x), int(y)) for x, y in bbox]

    # Draw rectangle manually
    for i in range(4):
        cv2.line(
            image,
            pts[i],
            pts[(i + 1) % 4],
            (0, 255, 0),
            2
        )

    # Draw text
    cv2.putText(
        image,
        text,
        (pts[0][0], pts[0][1] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1
    )

os.makedirs("outputs/ocr", exist_ok=True)

output_path = "outputs/ocr/ocr_result.png"

cv2.imwrite(output_path, image)

print(f"\nSaved to {output_path}")