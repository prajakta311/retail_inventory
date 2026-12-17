import os
import shutil
from pathlib import Path
from ultralytics import YOLO, settings

os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "retail-inventory-v1"
settings.update({"mlflow": True, "wandb": False})

model = YOLO("yolov8n.pt")
results = model.train(
    data="data/processed/coco128.yaml",
    epochs=5,
    imgsz=640,
    batch=8,
    project=str(Path("runs/detect").resolve()),
    name="retail_v1",
    exist_ok=True,
)

best = Path(model.trainer.best)
Path("models").mkdir(exist_ok=True)
shutil.copy(best, "models/best.pt")

print(f"mAP50: {results.results_dict['metrics/mAP50(B)']:.3f}")
print("Model saved: models/best.pt")
