from pathlib import Path
from ultralytics import YOLO

root = Path.cwd()
images = root / "data/processed/images/val"
labels = root / "data/processed/labels/val"

models = {
    "V1_640": ("yolo11n_30ep", 640),
    "V2_960": ("yolo11n_v2_960", 960),
}

thresholds = [0.001, 0.005, 0.01, 0.05, 0.10, 0.25, 0.50]

for name, (folder, size) in models.items():
    model = YOLO(str(
        root / "runs/pc12" / folder / "weights/best.pt"
    ))

    results = model.predict(
        source=str(images),
        imgsz=size,
        device=0,
        conf=0.001,
        rect=False,
        verbose=False,
        stream=True
    )

    samples = []

    for r in results:
        label = labels / (Path(r.path).stem + ".txt")
        actual = bool(label.read_text().strip())

        scores = r.boxes.conf
        score = float(scores.max()) if len(scores) else 0.0

        samples.append((actual, score))

    print(f"\nMODELO: {name}")
    print("Umbral      TP   FP   TN   FN   Recall   Precision")

    for t in thresholds:
        tp = sum(a and s >= t for a, s in samples)
        fp = sum(not a and s >= t for a, s in samples)
        tn = sum(not a and s < t for a, s in samples)
        fn = sum(a and s < t for a, s in samples)

        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)

        print(
            f"{t:7.3f} {tp:7} {fp:4} {tn:4} {fn:4}"
            f" {recall:8.2%} {precision:10.2%}"
        )
