FROM python:3.11-slim

# Libraries OpenCV needs on a slim image
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default build
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

COPY src/deploy src/deploy
COPY models/sku_best.pt models/sku_best.pt

EXPOSE 8000
CMD ["uvicorn", "src.deploy.app:app", "--host", "0.0.0.0", "--port", "8000"]
