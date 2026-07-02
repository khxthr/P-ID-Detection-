# pyrefly: ignore [missing-import]
from ultralytics import YOLO

model = YOLO("yolo11s.pt")  # Automatically downloads the pretrained model

model.train(
    data="dataset/data.yaml",
    epochs=200,
    imgsz=1024,
    batch=4,
    device="mps",
    workers=0,
    cache=True,
    project="outputs",
    name="ball_valve_detection_4",
)