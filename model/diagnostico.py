from pathlib import Path
from ultralytics import YOLO

root = Path.cwd()
weights = root / "runs/pc12/yolo11n_30ep/weights/best.pt"
data = root / "data/pc12.yaml"

model = YOLO(str(weights))

for split in ["train", "val"]:
    print(f"\nDIAGNOSTICO: {split.upper()}")

    metrics = model.val(
        data=str(data),
        split=split,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        plots=True,
        project=str(root / "runs/pc12/diagnostico"),
        name=split,
        exist_ok=True
    )

    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)

