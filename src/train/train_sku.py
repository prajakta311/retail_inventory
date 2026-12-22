import os
import shutil
import sys
from pathlib import Path
from ultralytics import YOLO, settings

os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "retail-inventory-sku"
settings.update({"mlflow": True, "wandb": False})

run = Path("runs/detect/sku_v1").resolve()

if __name__ == "__main__":
    if "--resume" in sys.argv:
        model = YOLO(str(run / "weights/last.pt"))
        model.train(resume=True)
    else:
        model = YOLO("yolov8n.pt")
        model.train(
            data="SKU-110K.yaml",
            epochs=5,
            imgsz=640,
            batch=4,
            fraction=0.05,   # about 400 training images
            project=str(run.parent),
            name=run.name,
        )
    Path("models").mkdir(exist_ok=True)
    shutil.copy(model.trainer.best, "models/sku_best.pt")
