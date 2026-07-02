# pyrefly: ignore [missing-import]
from src.config.settings import settings
from src.services.inference_service import inference_service

# Initialize model through central InferenceService
inference_service.initialize()

results = inference_service.predict(
    source="test_images/27.jpg",
    conf=settings.CONF_THRESHOLD,
    imgsz=settings.YOLO_IMGSZ,
    # pyrefly: ignore [parse-error]
    save=True
)

CLASS_NAMES = {
    0: "Ball_Valve",
    1: "Globe_Valve",
    2: "Reducer"
}

# Access thresholds directly from settings config
THRESHOLDS = settings.CLASS_THRESHOLDS

print("\nFiltered Predictions\n")

for r in results:
    for box in r.boxes:
        cls = int(box.cls.item())
        conf = float(box.conf.item())

        print(f"{CLASS_NAMES.get(cls, f'Class_{cls}')}  {conf:.3f}")

        if conf >= THRESHOLDS.get(cls, 0.25):
            print("   ✓ Kept")
        else:
            print("   ✗ Removed")