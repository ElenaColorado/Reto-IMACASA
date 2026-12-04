"""Build and train PC12 B from human-approved annotations, keeping test frozen."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
import pillow_heif
import yaml

pillow_heif.register_heif_opener()
ROOT = Path.cwd()
REVIEW = ROOT / 'data/processed/revision_humana_pc12'
DEST = ROOT / 'data/processed/pc12_human_v1'
STAGE = DEST.with_name(DEST.name + '_building')
SIZE = 960


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def stem(name):
    return Path(name).stem.casefold()


def build():
    state_path = REVIEW / 'sesion.json'
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    state = json.loads(state_path.read_text(encoding='utf-8'))
    inv = json.loads((REVIEW / 'inventario_revision.json').read_text(encoding='utf-8'))
    rows = {r['nombre_original']: r for r in inv['rows']}
    if len(rows) != len(inv['rows']) or set(state) != set(rows):
        raise ValueError(f'Revision incompleta o inconsistente: {len(state)}/{len(rows)}')
    frozen = read_csv(ROOT / 'data/processed/roi_v2/splits.csv')
    locks = {}
    val_names, test_names = set(), set()
    for row in frozen:
        g, s = row['grupo_fisico'], row['split']
        if g in locks and locks[g] != s:
            raise ValueError('Split anterior inconsistente')
        locks[g] = s
        if s == 'val': val_names.add(stem(row['imagen']))
        if s == 'test': test_names.add(stem(row['imagen']))
    if len(test_names) != 42 or len(val_names) != 54:
        raise ValueError('No se reconoce el split congelado V2')
    groups = defaultdict(set)
    accepted = []
    statuses = Counter()
    for name, s in state.items():
        row = rows[name]
        g, split, status = s['grupo'], s['split'], s['estado']
        if not g or g != row['id_machete_provisional'] or split != row['split']:
            raise ValueError(f'Grupo/split cambiado: {name}')
        if split not in ('train', 'val') or locks.get(g) == 'test' or stem(name) in test_names:
            raise ValueError(f'Entrada reservada o split invalido: {name}')
        if locks.get(g, split) != split or (split == 'val') != (stem(name) in val_names):
            raise ValueError(f'Violacion del split: {name}')
        groups[g].add(split)
        statuses[status] += 1
        if status not in ('OK', 'DEFECTO', 'DUDOSO', 'EXCLUIDO'):
            raise ValueError(f'Estado desconocido: {name}')
        if status in ('OK', 'DEFECTO'):
            boxes = s['cajas']
            if bool(boxes) != (status == 'DEFECTO'):
                raise ValueError(f'Estado/cajas incompatibles: {name}')
            if any(len(b) != 4 or not all(math.isfinite(x) for x in b) or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1) for b in boxes):
                raise ValueError(f'Caja invalida: {name}')
            if Path(s['fuente']) != Path(row['path']):
                raise ValueError(f'Fuente cambiada: {name}')
            accepted.append((name, s))
    if any(len(v) > 1 for v in groups.values()):
        raise ValueError('Fuga de grupos entre train y val')
    print('REVISION COMPLETA:', len(state), dict(statuses), flush=True)
    if DEST.exists():
        report = json.loads((DEST / 'audit.json').read_text(encoding='utf-8'))
        if report['session_sha256'] != state_hash:
            raise ValueError(f'La sesion cambio; conserva {DEST} con otro nombre antes de reconstruir')
        print('Dataset ya preparado; se reutiliza:', DEST, flush=True)
        return report
    if STAGE.exists():
        raise ValueError(f'Construccion anterior incompleta: revisa y elimina solo {STAGE} antes de reintentar')
    for split in ('train', 'val'):
        for folder in ('images', 'labels'):
            (STAGE / folder / split).mkdir(parents=True)
    output = []
    excluded = []
    seen = {}
    stats = Counter()
    tiny = Counter()
    used_names = set()
    # Validation wins in exact duplicates, so a duplicate cannot enter training.
    for i, (name, s) in enumerate(sorted(accepted, key=lambda x: (x[1]['split'] != 'val', x[0]))):
        source = Path(s['fuente'])
        split, status, boxes = s['split'], s['estado'], s['cajas']
        with Image.open(source) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
        if list(im.size) != s['dimensiones']:
            raise ValueError(f'Dimensiones distintas de la revision: {name}')
        w, h = im.size
        dig = hashlib.sha256(f'{w}x{h}:'.encode() + im.tobytes()).hexdigest()
        if dig in seen:
            old_name, old_split, old_status = seen[dig]
            if split == old_split and status != old_status:
                raise ValueError(f'Duplicados con estados contradictorios: {name} / {old_name}')
            excluded.append({'archivo': name, 'motivo': 'pixel_duplicate', 'referencia': old_name, 'split': split, 'estado': status, 'referencia_estado': old_status})
            continue
        seen[dig] = (name, split, status)
        base = Path(name).stem
        if base.casefold() in used_names:
            raise ValueError(f'Nombre YOLO ambiguo: {name}')
        used_names.add(base.casefold())
        # Uniform resize preserves the full image and normalized boxes.
        im.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        im.save(STAGE / 'images' / split / f'{base}.jpg', quality=95, subsampling=0)
        labels = []
        r = SIZE / max(w, h)
        for x1, y1, x2, y2 in boxes:
            labels.append(f'0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}')
            if min((x2-x1)*w*r, (y2-y1)*h*r) < 8:
                tiny[split] += 1
        (STAGE / 'labels' / split / f'{base}.txt').write_text('\n'.join(labels) + ('\n' if labels else ''), encoding='utf-8')
        stats[(split, status)] += 1
        stats[(split, 'cajas')] += len(labels)
        output.append({'imagen': f'{base}.jpg', 'archivo_original': name, 'grupo_fisico': s['grupo'], 'split': split, 'estado': status, 'n_cajas': len(labels), 'sha256_pixeles': dig})
        if (i+1) % 25 == 0: print(f'Preparadas {i+1}/{len(accepted)}', flush=True)
    for split in ('train', 'val'):
        if not stats[(split,'DEFECTO')] or not stats[(split,'OK')]:
            raise ValueError(f'Faltan ejemplos OK o DEFECTO en {split}')
    with (STAGE/'splits.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    config = {'path': DEST.as_posix(), 'train': 'images/train', 'val': 'images/val', 'names': {0:'defecto'}}
    (STAGE/'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    report = {'session_sha256':state_hash, 'reviewed': len(state), 'states':dict(statuses), 'accepted':len(output), 'duplicates_excluded':excluded, 'splits':{s:{k:stats[(s,k)] for k in ('OK','DEFECTO','cajas')} for s in ('train','val')}, 'groups':{s:len({r['grupo_fisico'] for r in output if r['split']==s}) for s in ('train','val')}, 'boxes_short_side_under_8px_at_960':dict(tiny), 'test_reserved':42, 'preprocessing':'EXIF RGB, full image, longest side <=1920; normalized boxes'}
    (STAGE/'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    STAGE.rename(DEST)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    report = build()
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print('TEST NO LEIDO NI UTILIZADO', flush=True)
    if args.prepare_only: return
    from ultralytics import YOLO
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible. Revisar GPU antes de entrenar.')
    model = YOLO(str(ROOT/'yolo11n.pt'))
    model.train(data=str(DEST/'data.yaml'), imgsz=SIZE, epochs=40, batch=4,
                device=0, workers=0, optimizer='AdamW', lr0=0.001,
                warmup_bias_lr=0.001, patience=15, seed=42, deterministic=True,
                degrees=5.0, translate=0.03, scale=0.1, fliplr=0.5,
                hsv_h=0.01, hsv_s=0.15, hsv_v=0.15, mosaic=0.0, mixup=0.0,
                plots=True, project=str(ROOT/'runs/pc12'), name='yolo11n_human_v1')
    print('MEJORES PESOS:', model.trainer.best, flush=True)
    print('TEST NO UTILIZADO', flush=True)

if __name__ == '__main__':
    main()
