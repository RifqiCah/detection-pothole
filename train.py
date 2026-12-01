
from ultralytics import YOLO
import torch
from pathlib import Path

# Konfigurasi
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "dataset" / "original" / "data.yaml"

assert DATA_YAML.exists(), "File data.yaml tidak ditemukan!"
assert torch.cuda.is_available(), "GPU CUDA tidak tersedia!"

print("GPU:", torch.cuda.get_device_name(0))
print("Dataset:", DATA_YAML)

# Load YOLO11 Nano pretrained COCO
model = YOLO("yolo11n.pt")

# Transfer Learning / Fine-tuning
results = model.train(
    data=str(DATA_YAML),
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    workers=2,
    optimizer="AdamW",
    lr0=0.001,
    patience=20,
    seed=42,
    plots=True,
    project="runs",
    name="yolo11n_pothole"
)

print("Training selesai!")
print("Best model:", model.trainer.best)
