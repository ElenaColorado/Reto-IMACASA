from pathlib import Path
import csv

from PIL import Image, ImageDraw, ImageOps

root = Path.cwd()
data = root / "data/processed/roi_v2"
out = root / "runs/pc12/revision_visual"
out.mkdir(parents=True, exist_ok=True)

with (data / "splits.csv").open(encoding="utf-8-sig") as f:
    groups = {
        r["imagen"]: r["grupo_fisico"]
        for r in csv.DictReader(f)
        if r["split"] == "val"
    }

positives = []
negatives = {}

for p in sorted((data / "images/val").glob("*.jpg")):
    label = data / "labels/val" / (p.stem + ".txt")
    lines = label.read_text().strip().splitlines()
    group = groups.get(p.name, "desconocido")

    if lines:
        positives.append((p, lines, group))
    else:
        negatives.setdefault(group, (p, [], group))

assert len(positives) == 22

def paste_fit(canvas, img, x, y, width, height):
    img = ImageOps.contain(img, (width, height))
    canvas.paste(
        img,
        (x + (width-img.width)//2,
         y + (height-img.height)//2)
    )

def create_sheets(items, prefix):
    for start in range(0, len(items), 6):
        batch = items[start:start+6]
        sheet = Image.new("RGB", (1440, 1260), "white")
        draw = ImageDraw.Draw(sheet)

        for i, (p, lines, group) in enumerate(batch):
            x = (i % 2) * 720
            y = (i // 2) * 420

            with Image.open(p) as source:
                im = source.convert("RGB")

            w, h = im.size

            draw.rectangle(
                (x+4, y+4, x+715, y+415),
                outline="gray", width=2
            )

            draw.text(
                (x+15, y+12),
                f"{p.name} | Grupo {group}",
                fill="black"
            )

            paste_fit(sheet, im, x+10, y+45, 340, 360)

            if lines:
                boxes = []

                for line in lines:
                    _, cx, cy, bw, bh = map(float, line.split())
                    boxes.append((
                        (cx-bw/2)*w, (cy-bh/2)*h,
                        (cx+bw/2)*w, (cy+bh/2)*h
                    ))

                x1 = min(b[0] for b in boxes)
                y1 = min(b[1] for b in boxes)
                x2 = max(b[2] for b in boxes)
                y2 = max(b[3] for b in boxes)

                margin = max(x2-x1, y2-y1, 60)

                zoom = im.crop((
                    max(0, int(x1-margin)),
                    max(0, int(y1-margin)),
                    min(w, int(x2+margin)),
                    min(h, int(y2+margin))
                ))

                draw.text(
                    (x+375, y+30),
                    "Zona anotada - sin cajas",
                    fill="black"
                )

                paste_fit(
                    sheet, zoom, x+365, y+45, 340, 360
                )

        name = f"{prefix}_{start//6+1:02d}.jpg"
        sheet.save(out / name, quality=95)
        print("GENERADO:", name)

create_sheets(positives, "defectuosas")
create_sheets(list(negatives.values()), "referencia_ok")

print("\nPositivas:", len(positives))
print("Grupos positivos:", sorted({r[2] for r in positives}))
print("Referencias buenas:", len(negatives))
print("TEST NO UTILIZADO")
print("REVISION VISUAL:", out)
