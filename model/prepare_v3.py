import csv
import hashlib
import shutil
import sys
from pathlib import Path
from collections import Counter, defaultdict

import yaml
from PIL import Image

root = Path.cwd()
src = Path(sys.argv[1]).resolve()
old = root / "data/processed/roi_v2"
dst = root / "data/processed/roi_v3"

assert src.is_dir(), f"No existe: {src}"
assert not dst.exists(), f"Destino existente: {dst}"

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

rows = read_csv(src / "splits_v3.csv")
inventory = read_csv(src / "inventario_v3.csv")
old_rows = read_csv(old / "splits.csv")

assert len(rows) == 360, "Inventario V3 inesperado"

# Excluir remaches pendientes de confirmar como PC12
excluded_groups = {"M008", "M032"}

excluded = [
    r for r in rows
    if r["split"] == "train"
    and r["grupo_fisico"] in excluded_groups
]

selected = [r for r in rows if r not in excluded]

groups = defaultdict(set)
counts = Counter()
hashes = {}
names = set()

# Verificar que val y test sean identicos al V2
for split in ("val", "test"):
    previous = {
        (r["imagen"], r["grupo_fisico"])
        for r in old_rows if r["split"] == split
    }

    current = {
        (r["imagen"], r["grupo_fisico"])
        for r in selected if r["split"] == split
    }

    assert previous == current, f"Split modificado: {split}"

    for name, group in current:
        label = Path(name).stem + ".txt"

        for folder, filename in [
            ("images", name), ("labels", label)
        ]:
            p1 = old / folder / split / filename
            p2 = src / folder / split / filename

            assert sha(p1) == sha(p2), (
                f"Archivo modificado: {split}/{filename}"
            )

print("VAL Y TEST IDENTICOS AL V2: OK")

# Auditoria de grupos, archivos y etiquetas
for r in selected:
    s = r["split"]
    name = r["imagen"]
    group = r["grupo_fisico"]

    assert s in ("train", "val", "test")
    assert group
    assert name.lower() not in names
    names.add(name.lower())
    groups[group].add(s)

    img = src / "images" / s / name
    lab = src / "labels" / s / (img.stem + ".txt")

    assert img.is_file(), img
    assert lab.is_file(), lab

    with Image.open(img) as im:
        assert im.getexif().get(274, 1) == 1
        rgb = im.convert("RGB")
        digest = hashlib.sha256(
            str(rgb.size).encode() + rgb.tobytes()
        ).hexdigest()

    if digest in hashes:
        assert hashes[digest][0] == s, (
            f"Duplicado entre splits: {name}, {hashes[digest]}"
        )

    hashes[digest] = (s, name)

    lines = lab.read_text().strip().splitlines()

    for line in lines:
        c, x, y, w, h = map(float, line.split())

        assert c == 0
        assert min(w, h) > 0
        assert x - w/2 >= -0.001
        assert y - h/2 >= -0.001
        assert x + w/2 <= 1.001
        assert y + h/2 <= 1.001

    counts[(s, bool(lines))] += 1

assert all(len(s) == 1 for s in groups.values()), (
    "Fuga de grupos fisicos"
)

assert counts[("val", True)] == 22
assert counts[("val", False)] == 32
assert counts[("test", True)] == 5
assert counts[("test", False)] == 37

# Copia independiente para entrenamiento
for r in selected:
    s = r["split"]
    name = r["imagen"]
    label = Path(name).stem + ".txt"

    for folder, filename in [
        ("images", name), ("labels", label)
    ]:
        target = dst / folder / s / filename
        target.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            src / folder / s / filename,
            target
        )

def write_csv(path, records, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

write_csv(dst / "splits.csv", selected, list(rows[0]))

write_csv(
    dst / "exclusiones.csv",
    excluded,
    list(rows[0])
)

write_csv(
    dst / "inventario.csv",
    [r for r in inventory if r["imagen"].lower() in names],
    list(inventory[0])
)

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

print("\n===== DATASET V3 PREPARADO =====")
print("Excluidas por remaches:", len(excluded))

for s in ("train", "val", "test"):
    n_groups = sum(s in splits for splits in groups.values())
    print(
        s,
        "positivas:", counts[(s, True)],
        "negativas:", counts[(s, False)],
        "grupos:", n_groups
    )

print("TOTAL:", len(selected))
print("AUDITORIA ESENCIAL: OK")
print("TEST RESERVADO PARA EVALUACION FINAL")
