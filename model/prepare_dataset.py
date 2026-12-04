"""PC12: importacion conservadora y split reproducible por grupo provisional.
Ejecutar desde raiz del repo: python -m model.prepare_dataset RUTA [--apply]
Sin --apply solo audita y muestra el plan. No cambia los archivos fuente.
"""
import argparse
import csv
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'val', 'test')
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
# Grupos reservados tras la revision de mosaicos; no son etiquetas corregidas.
HOLD = {
    'M010': 'abolladura no confirmada', 'M011': 'irregularidad de pomo/remache no confirmada',
    'M014': 'abolladura no confirmada', 'M016': 'desfase no confirmado',
    'M020': 'desfase no confirmado', 'M038': 'geometria del pomo no confirmada',
    'M039': 'geometria del pomo no confirmada', 'M051': 'grieta junto a agujero no confirmada',
    'M052': 'grieta junto a agujero no confirmada',
}
TARGET = (0.70, 0.15, 0.15)


def key(name):
    return Path(name).stem.casefold()


def boxes(path):
    result = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        t = line.split()
        if len(t) != 5 or t[0] != '0':
            raise ValueError(f'Etiqueta invalida: {path}')
        x, y, w, h = map(float, t[1:])
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x,y,w,h)) or w <= 0 or h <= 0:
            raise ValueError(f'Coordenadas invalidas: {path}')
        if min(x-w/2,y-h/2) < -1e-7 or max(x+w/2,y+h/2) > 1+1e-7:
            raise ValueError(f'Caja fuera de imagen: {path}')
        result.append((x,y,w,h))
    return result


def read_csv(base):
    with (base/'clasificacion_IMACASA_PC12.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def select(rows):
    kept, excluded = [], []
    for r in rows:
        if r['uso_sugerido'] not in ('entrenar_positivo','entrenar_negativo'):
            continue
        group = r['id_machete_provisional']
        if not group:
            raise ValueError('Registro sin grupo provisional')
        reason = ('alcance PC12 no confirmado' if r['categoria_sugerida']=='OTRO_DEFECTO' else HOLD.get(group))
        if reason:
            excluded.append((r,reason))
        else:
            kept.append(r)
    return kept, excluded


def split_groups(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['id_machete_provisional']].append(r)
    stats = {g:Counter(r['categoria_sugerida'] for r in items) for g,items in grouped.items()}
    neg = sorted(g for g,c in stats.items() if set(c)=={'BUENO'})
    pos = sorted(set(stats)-set(neg))
    # Mantener la categoria de un solo grupo en train: no permite medir generalizacion por defecto.
    cat_groups = Counter(c for cnt in stats.values() for c in cnt)
    forced = {g for g,cnt in stats.items() if any(cat_groups[c]<3 and c!='BUENO' for c in cnt)}
    pos = [g for g in pos if g not in forced]
    if len(neg)<3 or len(pos)<5:
        raise ValueError('Grupos insuficientes para el split previsto; revisar manualmente')
    cats = sorted({r['categoria_sugerida'] for r in rows})
    totals = Counter(r['categoria_sugerida'] for r in rows)
    rng = random.Random(42)
    best = None
    for _ in range(10000):
        a,b = neg[:],pos[:]
        rng.shuffle(a); rng.shuffle(b)
        n = max(1,round(len(a)*0.15))
        # Dos grupos positivos por val/test para permitir cubrir dos tipos de defecto.
        p = max(2,round(len(b)*0.15))
        if len(b)<=2*p:
            raise ValueError('No hay suficientes grupos positivos independientes')
        parts = (a[2*n:]+b[2*p:]+sorted(forced), a[:n]+b[:p], a[n:2*n]+b[p:2*p])
        counts = [sum((stats[g] for g in part),Counter()) for part in parts]
        required = [c for c in cats if cat_groups[c]>=3]
        if any(not cnt[c] for cnt in counts for c in required):
            continue
        score = sum((sum(cnt.values())/len(rows)-t)**2 for cnt,t in zip(counts,TARGET))
        score += sum((cnt[c]/totals[c]-t)**2 for c in required for cnt,t in zip(counts,TARGET))
        if best is None or score<best[0]:
            best = score,parts
    if best is None:
        raise RuntimeError('No se encontro un split con cobertura suficiente; revisar grupos')
    return {g:split for split,part in zip(SPLITS,best[1]) for g in part}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset',type=Path)
    ap.add_argument('--apply',action='store_true',help='Copiar archivos al repositorio sin sobrescribir existentes')
    args=ap.parse_args()
    base=args.dataset.resolve()
    rows=read_csv(base)
    kept,excluded=select(rows)
    all_selected=kept+[r for r,_ in excluded]
    lookup={key(r['nombre_original']):r for r in all_selected}
    if len(lookup)!=len(all_selected):
        raise ValueError('Nombres seleccionados duplicados en CSV')
    source={}
    for split in ('train','val'):
        idir=base/'yolo'/'images'/split
        ldir=base/'yolo'/'labels'/split
        if not idir.is_dir() or not ldir.is_dir():
            raise FileNotFoundError(f'Carpetas fuente ausentes: {split}')
        for img in sorted(idir.iterdir()):
            if not img.is_file() or img.suffix.lower() not in EXT:
                continue
            k=key(img.name)
            if k in source or k not in lookup:
                raise ValueError(f'Imagen repetida o sin registro: {img}')
            label=ldir/(img.stem+'.txt')
            r=lookup[k]
            if r['split_sugerido']!=split:
                raise ValueError(f'Split de origen no coincide: {img}')
            bb=boxes(label)
            if len(bb)!=int(r['num_cajas']) or bool(bb)!=(r['uso_sugerido']=='entrenar_positivo'):
                raise ValueError(f'Etiqueta no coincide con CSV: {img}')
            with Image.open(img) as im:
                if im.getexif().get(274,1)!=1:
                    raise ValueError(f'Orientacion EXIF no normalizada: {img}')
                im.verify()
            source[k]=(img,label)
    if set(source)!=set(lookup):
        raise ValueError('No coinciden las imagenes de origen y la seleccion del CSV')
    assignment=split_groups(kept)
    print(f'CSV: {len(rows)} registros; candidatos originales: {len(all_selected)}')
    print(f'Reservados de la seleccion: {len(excluded)}; conservados: {len(kept)}')
    print('Etiquetas asistidas por IA: preliminares, sin certificacion QA.')
    plan=[]
    for split in SPLITS:
        items=[r for r in kept if assignment[r['id_machete_provisional']]==split]
        c=Counter(r['categoria_sugerida'] for r in items)
        print(f'{split}: {len(items)} imagenes, {len({r["id_machete_provisional"] for r in items})} grupos, {c["BUENO"]} negativas, {len(items)-c["BUENO"]} positivas')
        print('  categorias:',dict(sorted(c.items())))
        for r in items:
            img,label=source[key(r['nombre_original'])]
            plan.append((split,r,img,label))
    if not args.apply:
        print('Solo auditoria: no se ha copiado ni modificado ningun archivo.')
        return
    data=ROOT/'data'; dest=data/'processed'; manifest=data/'splits.csv'; hold=data/'exclusiones_pc12.csv'
    if manifest.exists() or hold.exists() or (dest.exists() and any(p.is_file() for p in dest.rglob('*'))):
        raise FileExistsError('Destino contiene datos. No se sobrescribe; revisar antes de volver a ejecutar.')
    for split in SPLITS:
        for sub in ('images','labels'):
            (dest/sub/split).mkdir(parents=True,exist_ok=True)
    for split,r,img,label in plan:
        shutil.copy2(img,dest/'images'/split/img.name)
        shutil.copy2(label,dest/'labels'/split/label.name)
    with manifest.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['imagen','machete_id','defecto','split','certeza','origen_etiqueta'])
        for split,r,img,label in plan:
            w.writerow([img.name,r['id_machete_provisional'],r['categoria_sugerida'],split,r['certeza'],'IA_provisional'])
    with hold.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['imagen','machete_id','categoria','motivo'])
        for r,reason in excluded:
            w.writerow([r['nombre_original'],r['id_machete_provisional'],r['categoria_sugerida'],reason])
    print('Importacion terminada:',dest)
    print('Manifiestos:',manifest,hold)


if __name__=='__main__':
    main()
