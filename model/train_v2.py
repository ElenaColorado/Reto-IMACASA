from pathlib import Path
from ultralytics import YOLO

root = Path.cwd()

model = YOLO(str(root / "yolo11n.pt"))

model.train(
    data=str(root / "data/pc12.yaml"),
    epochs=50,
    imgsz=960,
    batch=4,
    device=0,
    workers=0,
    optimizer="AdamW",
    lr0=0.0003,
    lrf=0.1,
    warmup_bias_lr=0.0003,
    patience=20,
    seed=42,
    deterministic=True,
    pretrained=True,
    cos_lr=True,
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
    close_mosaic=0,
    plots=True,
    save=True,
    project=str(root / "runs/pc12"),
    name="yolo11n_v2_960",
    exist_ok=False
)
