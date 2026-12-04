import csv
import hashlib
import re
import shutil
import sys
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np
import yaml
from PIL import Image

root = Path.cwd()
src = Path(sys.argv[1]).resolve()
dst = root / "data/processed/roi_v2"

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

rows = read_csv(src / "splits_v2.csv")
inventory = read_csv(src / "inventario_v2.csv")

assert len(rows) == 270, "Cantidad inesperada en splits V2"

# Reservar el grupo con anotaciones ambiguas
excluded = [r for r in rows if r["grupo_fisico"] == "M051"]
assert len(excluded) == 19
assert all(r["split"] == "train" for r in excluded)

selected = [r for r in rows if r["grupo_fisico"] != "M051"]

# Verificar grupos y nombres
groups = defaultdict(set)
names = set()

for r in selected:
    groups[r["grupo_fisico"]].add(r["split"])
    assert r["imagen"].lower() not in names
    names.add(r["imagen"].lower())

assert all(len(s) == 1 for s in groups.values()), "Fuga de grupos"

# Preservar el test original
old_test = {
    p.name.lower()
    for p in (root / "data/processed/images/test").glob("*")
    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
}

new_test = {
    r["imagen"].lower()
    for r in selected if r["split"] == "test"
}

assert len(old_test) == 42
assert old_test == new_test, "El test fue modificado"

old_rows = read_csv(root / "data/splits.csv")
old_test_groups = set()

for r in old_rows:
    if r.get("split", "").lower() == "test":
        candidates = [
            v for v in r.values()
            if v and re.fullmatch(r"M\d+", v)
        ]
        assert candidates, "No se reconoce el ID fisico original"
        old_test_groups.add(candidates[0])

assert old_test_groups == {
    r["grupo_fisico"] for r in selected if r["split"] == "test"
}, "Grupos de test diferentes"

# Auditoria de imagenes y etiquetas
counts = Counter()
exact = {}
perceptual = []

for r in selected:
    s = r["split"]
    name = r["imagen"]
    img = src / "images" / s / name
    lab = src / "labels" / s / (img.stem + ".txt")

    assert img.is_file(), img
    assert lab.is_file(), lab

    with Image.open(img) as im:
        assert im.getexif().get(274, 1) == 1
        rgb = im.convert("RGB")

        # Hash del contenido de pixeles
        digest = hashlib.sha256(
            str(rgb.size).encode() + rgb.tobytes()
        ).hexdigest()

        if digest in exact and exact[digest][0] != s:
            raise RuntimeError(
                f"Duplicado exacto entre splits: {name}, {exact[digest]}"
            )

        exact[digest] = (s, name)

        # Hash perceptual para identificar candidatos similares
        gray = np.asarray(rgb.convert("L").resize((32, 32)))
        dct = cv2.dct(gray.astype(np.float32))[:8, :8].ravel()[1:]
        phash = dct > np.median(dct)
        perceptual.append((s, name, phash))

    lines = lab.read_text().strip().splitlines()

    for line in lines:
        c, x, y, w, h = map(float, line.split())
        assert c == 0
        assert min(w, h) > 0
        assert x - w/2 >= -0.001
        assert y - h/2 >= -0.001
        assert x + w/2 <= 1.001
        assert y + h/2 <= 1.001

    if s == "test":
        old_lab = root / "data/processed/labels/test" / lab.name
        assert bool(lines) == bool(old_lab.read_text().strip())

    counts[(s, bool(lines))] += 1

# Similitudes perceptuales entre conjuntos
near = []

for i, (s1, n1, h1) in enumerate(perceptual):
    for s2, n2, h2 in perceptual[i+1:]:
        if s1 != s2:
            distance = int(np.count_nonzero(h1 != h2))
            if distance <= 4:
                near.append((s1, n1, s2, n2, distance))

print("Pares perceptualmente similares:", len(near))

for pair in near[:15]:
    print(pair)

if near:
    print("Revisar similitudes: no prueban duplicados por si solas")

# Crear copia independiente
assert not dst.exists(), f"El destino ya existe: {dst}"

for r in selected:
    s = r["split"]
    name = r["imagen"]

    for folder in ("images", "labels"):
        (dst / folder / s).mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        src / "images" / s / name,
        dst / "images" / s / name
    )

    label = Path(name).stem + ".txt"

    shutil.copy2(
        src / "labels" / s / label,
        dst / "labels" / s / label
    )

with (dst / "splits.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(selected)

with (dst / "inventario.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(inventory[0]))
    writer.writeheader()
    writer.writerows(
        r for r in inventory
        if r["imagen"].lower() in names
    )

with (dst / "similitudes.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["split1", "imagen1", "split2", "imagen2", "distancia"])
    writer.writerows(near)

shutil.copytree(src / "meta", dst / "meta")

config = {
    "path": dst.as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {0: "defecto"}
}

(dst / "data.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False),
    encoding="utf-8"
)

print("\nDATASET V2 PREPARADO")
print("Excluidas M051:", len(excluded))

for s in ("train", "val", "test"):
    print(
        s,
        "positivas:", counts[(s, True)],
        "negativas:", counts[(s, False)]
    )

print("TOTAL:", len(selected))
print("AUDITORIA ESENCIAL: OK")
