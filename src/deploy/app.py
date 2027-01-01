import io
from functools import lru_cache
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="Retail Inventory API")


@lru_cache(maxsize=1)
def get_model():
    return YOLO("models/sku_best.pt")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/count")
async def count(file: UploadFile = File(...), conf: float = 0.25):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the file as an image")

    try:
        model = get_model()
    except Exception:
        raise HTTPException(status_code=503, detail="Model not available")

    result = model.predict(image, conf=conf, max_det=1000, verbose=False)[0]
    boxes = result.boxes.xyxy.tolist()
    return {"product_count": len(boxes), "boxes": boxes}
