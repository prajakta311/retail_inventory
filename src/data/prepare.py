#!/usr/bin/env python3
"""
MLOps Stage 2: Prepare COCO128 for YOLO Training
Creates proper train/val/test splits + dataset.yaml
"""
import os
import shutil
from pathlib import Path

print("🚀 [MLOPS] Processing COCO128 dataset...")

# Create processed structure
os.makedirs("data/processed/images/train", exist_ok=True)
os.makedirs("data/processed/images/val", exist_ok=True)
os.makedirs("data/processed/labels/train", exist_ok=True)
os.makedirs("data/processed/labels/val", exist_ok=True)

raw_path = Path("data/raw/coco128/coco128")
source_images = raw_path / "images/train2017"
source_labels = raw_path / "labels/train2017"

# Copy 80% to train, 20% to val (simple split)
images = list(source_images.glob("*.jpg"))
labels = list(source_labels.glob("*.txt"))

train_images = images[:int(0.8*len(images))]
val_images = images[int(0.8*len(images)):]

for img in train_images:
    shutil.copy(img, "data/processed/images/train/")
    label = source_labels / img.with_suffix(".txt").name
    if label.exists():
        shutil.copy(label, "data/processed/labels/train/")

for img in val_images:
    shutil.copy(img, "data/processed/images/val/")
    label = source_labels / img.with_suffix(".txt").name
    if label.exists():
        shutil.copy(label, "data/processed/labels/val/")

# Copy dataset config
shutil.copy("data/coco128.yaml", "data/processed/coco128.yaml")

print(f"✅ Processed dataset ready!")
print(f"   Train: {len(train_images)} images")
print(f"   Val:   {len(val_images)} images")
