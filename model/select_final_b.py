import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

root = Path.cwd()
runs = root / "runs/pc12"
data = root / "data/processed/roi_v2"
cls_data = root / "data/processed/classification_v2"
out = runs / "seleccion_final_b"
out.mkdir(parents=True, exist_ok=True)

det = YOLO(str(runs / "yolo11n_v3_roi/weights/best.pt"))
cls = YOLO(str(runs / "yolo11n_cls_roi/weights/best.pt"))

idx = next(i for i, n in cls.names.items() if n == "defecto")
cls_scores = {}

for folder in ["ok", "defecto"]:
    for r in cls.predict(
        source=str(cls_data / "val" / folder),
        imgsz=384, device=0, stream=True, verbose=False
    ):
        cls_scores[Path(r.path).stem] = float(r.probs.data[idx])

assert len(cls_scores) == 54

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    return inter / max(area_a + area_b - inter, 1e-9)

def match(boxes, gt):
    used = set()
    hits = 0

    for box, score in boxes:
        candidates = [
            (iou(box, b), i)
            for i, b in enumerate(gt)
            if i not in used
        ]

        if candidates:
            overlap, j = max(candidates)
            if overlap >= 0.5:
                hits += 1
                used.add(j)

    return hits

preds = {}

for nms in [0.30, 0.50, 0.70]:
    samples = []

    for r in det.predict(
        source=str(data / "images/val"),
        imgsz=640,
        conf=0.001,
        iou=nms,
        max_det=300,
        rect=False,
        device=0,
        stream=True,
        verbose=False
    ):
        p = Path(r.path)
        h, w = r.orig_shape
        label = data / "labels/val" / (p.stem + ".txt")
        gt = []

        for line in label.read_text().strip().splitlines():
            c, x, y, bw, bh = map(float, line.split())
            gt.append([
                (x-bw/2)*w, (y-bh/2)*h,
                (x+bw/2)*w, (y+bh/2)*h
            ])

        boxes = sorted(
            zip(
                r.boxes.xyxy.cpu().tolist(),
                r.boxes.conf.cpu().tolist()
            ),
            key=lambda x: x[1],
            reverse=True
        )

        samples.append({
            "image": p.name,
            "gt": gt,
            "boxes": boxes,
            "cls_score": cls_scores[p.stem]
        })

    assert len(samples) == 54
    preds[nms] = samples

def select(s, threshold, k, gated):
    if gated and s["cls_score"] < 0.40:
        return []

    return [
        (b, score) for b, score in s["boxes"]
        if score >= threshold
    ][:k]

rows = []

for nms, samples in preds.items():
    for threshold in [0.001, 0.002, 0.003, 0.005, 0.01]:
        for k in [1, 2, 3, 5]:
            for gated in [False, True]:
                tp = fp = tn = fn = 0
                btp = bfp = bfn = 0

                for s in samples:
                    boxes = select(s, threshold, k, gated)
                    actual = bool(s["gt"])
                    predicted = bool(boxes)

                    tp += actual and predicted
                    fp += not actual and predicted
                    tn += not actual and not predicted
                    fn += actual and not predicted

                    hits = match(boxes, s["gt"])
                    btp += hits
                    bfp += len(boxes) - hits
                    bfn += len(s["gt"]) - hits

                rows.append({
                    "gated": gated,
                    "threshold": threshold,
                    "nms": nms,
                    "top_k": k,
                    "TP": tp, "FP": fp,
                    "TN": tn, "FN": fn,
                    "image_recall": tp / max(tp+fn, 1),
                    "image_precision": tp / max(tp+fp, 1),
                    "image_f1": 2*tp / max(2*tp+fp+fn, 1),
                    "box_TP50": btp,
                    "box_FP50": bfp,
                    "box_FN50": bfn,
                    "box_recall50": btp / max(btp+bfn, 1),
                    "box_precision50": btp / max(btp+bfp, 1),
                    "box_f1_50": 2*btp / max(2*btp+bfp+bfn, 1)
                })

rows.sort(
    key=lambda r: (
        r["box_f1_50"],
        r["box_TP50"],
        r["image_f1"]
    ),
    reverse=True
)

with (out / "comparacion.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

best = rows[0]

(out / "config_final.json").write_text(
    json.dumps(best, indent=2)
)

print("\n===== MEJORES CONFIGURACIONES =====")

for row in rows[:5]:
    print(json.dumps(row, indent=2))

print("\n===== EJEMPLOS DE LOCALIZACION =====")

for s in preds[best["nms"]]:
    boxes = select(
        s, best["threshold"],
        best["top_k"], best["gated"]
    )

    hits = match(boxes, s["gt"])

    with Image.open(data / "images/val" / s["image"]) as im:
        im = im.convert("RGB")
        draw = ImageDraw.Draw(im)

        width = max(3, round(max(im.size)/300))

        # Verde: anotacion de referencia
        for b in s["gt"]:
            draw.rectangle(b, outline="lime", width=width)

        # Rojo: prediccion real del detector
        for b, score in boxes:
            draw.rectangle(b, outline="red", width=width)
            draw.text(
                (b[0], max(0,b[1]-20)),
                f"{score:.4f}", fill="red"
            )

        im.thumbnail((1200,1200))

        folder = (
            "localizaciones_correctas" if hits else
            "fallos" if s["gt"] or boxes else "ok"
        )

        dest = out / folder
        dest.mkdir(exist_ok=True)
        im.save(dest / s["image"])

    if hits:
        print("LOCALIZACION CORRECTA:", s["image"])

print("\nRESULTADO FINAL:")
print(json.dumps(best, indent=2))
print("ARCHIVOS:", out)
print("TEST NO UTILIZADO.")
