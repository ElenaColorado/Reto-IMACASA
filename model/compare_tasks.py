from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

root = Path.cwd()
src = root / "data/processed/roi_v2"
dst = root / "data/processed/classification_v2"
runs = root / "runs/pc12"

def evaluate(samples, thresholds, name):
    print(f"\nMODELO: {name}")
    print("Umbral    TP  FP  TN  FN  Recall  Precision  F1    Bal.Acc")
    rows = []

    for t in thresholds:
        tp = sum(a and p >= t for a, p in samples)
        fp = sum(not a and p >= t for a, p in samples)
        tn = sum(not a and p < t for a, p in samples)
        fn = sum(a and p < t for a, p in samples)

        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        specificity = tn / max(tn + fp, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        balanced = (recall + specificity) / 2

        rows.append((balanced, recall, t))

        print(
            f"{t:7.3f} {tp:5} {fp:3} {tn:3} {fn:3}"
            f" {recall:7.1%} {precision:10.1%}"
            f" {f1:6.1%} {balanced:8.1%}"
        )

    best = max(rows)
    print("MEJOR UMBRAL EXPLORATORIO:", best[2])
    print("BALANCED ACCURACY:", round(best[0], 4))

# 1. Evaluar detector V3
detector = YOLO(str(
    runs / "yolo11n_v3_roi/weights/best.pt"
))

samples = []

for r in detector.predict(
    source=str(src / "images/val"),
    imgsz=640,
    conf=0.001,
    rect=False,
    device=0,
    stream=True,
    verbose=False
):
    label = src / "labels/val" / (
        Path(r.path).stem + ".txt"
    )
    actual = bool(label.read_text().strip())
    score = float(r.boxes.conf.max()) if len(r.boxes) else 0.0
    samples.append((actual, score))

assert len(samples) == 54

evaluate(
    samples,
    [0.001, 0.005, 0.01, 0.02, 0.03,
     0.05, 0.10, 0.15, 0.25, 0.50],
    "YOLO11n V3 DETECTOR"
)

# 2. Preparar dataset de clasificacion
assert not dst.exists(), "El dataset de clasificacion ya existe"

for split in ["train", "val"]:
    counts = {"ok": 0, "defecto": 0}

    for category in counts:
        (dst / split / category).mkdir(
            parents=True, exist_ok=True
        )

    for p in sorted((src / "images" / split).glob("*")):
        if p.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label = src / "labels" / split / (p.stem + ".txt")
        category = "defecto" if label.read_text().strip() else "ok"

        with Image.open(p) as im:
            square = ImageOps.pad(
                im.convert("RGB"),
                (384, 384),
                method=Image.Resampling.LANCZOS,
                color=(114, 114, 114)
            )

            square.save(
                dst / split / category / (p.stem + ".jpg"),
                quality=95
            )

        counts[category] += 1

    print("CLASIFICACION", split, counts)
    assert sum(counts.values()) == (
        155 if split == "train" else 54
    )

# 3. Entrenar clasificador
classifier = YOLO("yolo11n-cls.pt")

classifier.train(
    data=str(dst),
    epochs=30,
    imgsz=384,
    batch=16,
    device=0,
    workers=0,
    optimizer="AdamW",
    lr0=0.0003,
    warmup_bias_lr=0.0003,
    patience=10,
    seed=42,
    deterministic=True,
    pretrained=True,
    scale=0.0,
    fliplr=0.5,
    flipud=0.0,
    erasing=0.0,
    auto_augment=None,
    plots=True,
    project=str(runs),
    name="yolo11n_cls_roi",
    exist_ok=False
)

# 4. Evaluar clasificador en validacion
best = YOLO(str(classifier.trainer.best))
samples = []

for category in ["ok", "defecto"]:
    for r in best.predict(
        source=str(dst / "val" / category),
        imgsz=384,
        device=0,
        verbose=False,
        stream=True
    ):
        idx = next(
            i for i, n in r.names.items()
            if n == "defecto"
        )

        score = float(r.probs.data[idx])
        samples.append((category == "defecto", score))

assert len(samples) == 54

evaluate(
    samples,
    [0.10, 0.20, 0.30, 0.40, 0.50,
     0.60, 0.70, 0.80, 0.90],
    "YOLO11n CLASIFICADOR"
)

print("\nCOMPARACION FINALIZADA")
print("El conjunto de test sigue reservado.")
