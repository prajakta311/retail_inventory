from ultralytics import YOLO, settings
import sys

model = YOLO("models/sku_best.pt")
result = model.predict(
    sys.argv[1],
    conf=0.25,
    max_det=1000,
    save=True,
    project="runs/detect",
    name="predict",
    exist_ok=True,
)[0]
