import json
from pathlib import Path
from ultralytics import YOLO

MODEL = "models/sku_best.pt"
DATASET = Path.home() / "Documents" / "datasets" / "SKU-110K"
N_COUNT_IMAGES = 50

if __name__ == "__main__":
    model = YOLO(MODEL)

    # 1. Standard detection metrics on the test split
    m = model.val(
        data="SKU-110K.yaml",
        split="test",
        imgsz=640,
        batch=8,
        max_det=1000,
        project=str(Path("runs/eval").resolve()),
        name="test",
        exist_ok=True,
    )

    # 2. Count check: predicted vs labelled products per image
    names = [Path(l).name for l in (DATASET / "test.txt").read_text().split()][:N_COUNT_IMAGES]
    errors = []
    for name in names:
        label = DATASET / "labels" / (Path(name).stem + ".txt")
        true_count = len(label.read_text().strip().splitlines())
        pred = model.predict(str(DATASET / "images" / name), conf=0.25, max_det=1000, verbose=False)[0]
        errors.append(abs(len(pred.boxes) - true_count) / max(true_count, 1))

    metrics = {
        "split": "test",
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50-95": round(float(m.box.map), 4),
        "count_images_checked": len(errors),
        "mean_count_error_pct": round(100 * sum(errors) / len(errors), 2),
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
