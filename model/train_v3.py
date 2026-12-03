from pathlib import Path
from ultralytics import YOLO

root = Path.cwd()

model = YOLO(str(root / "yolo11n.pt"))

model.train(
    data=str(root / "data/processed/roi_v2/data.yaml"),
    epochs=30,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    optimizer="AdamW",
    lr0=0.001,
    warmup_bias_lr=0.001,
    patience=15,
    seed=42,
    deterministic=True,
    pretrained=True,
    degrees=10.0,
    translate=0.05,
    scale=0.1,
    fliplr=0.5,
    flipud=0.0,
    hsv_h=0.01,
    hsv_s=0.2,
    hsv_v=0.2,
    mosaic=0.0,
    mixup=0.0,
    plots=True,
    save=True,
    project=str(root / "runs/pc12"),
    name="yolo11n_v3_roi",
    exist_ok=False
)
