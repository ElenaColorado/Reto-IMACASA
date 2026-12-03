"""Export and validate the frozen PC12 candidate. No test access."""
import argparse
import csv
import importlib.metadata as md
import json
import shutil
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
from model.predictor_human import HumanPredictor, prepare, SIZE, THRESHOLD, NMS_IOU

ROOT=Path.cwd()
DATA=ROOT/'data/processed/pc12_human_v1'
RUN=ROOT/'runs/pc12/yolo11n_human_v1'
OUT=ROOT/'runs/pc12/final_human_b'
EVAL=ROOT/'runs/pc12/revision_final_b'


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); inter=x*y
    return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def compare(dets, reference, sx=1.,sy=1.):
    if len(dets)!=len(reference): return False
    remaining=list(reference)
    for d in dets:
        x,y,w,h=d['bbox']; a=[x/sx,y/sy,(x+w)/sx,(y+h)/sy]
        candidates=[(iou(a,b),j) for j,(b,s) in enumerate(remaining)]
        overlap,j=max(candidates,default=(0,-1))
        if overlap<.97 or abs(d['score']-remaining[j][1])>.005: return False
        remaining.pop(j)
    return True


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--apply',action='store_true'); args=ap.parse_args()
    from ultralytics import YOLO
    import pillow_heif
    pillow_heif.register_heif_opener()
    OUT.mkdir(parents=True,exist_ok=True)
    onnx=OUT/'model.onnx'
    # Export fresh from exact selected checkpoint.
    model=YOLO(str(RUN/'weights/best.pt'))
    path=Path(model.export(format='onnx',imgsz=SIZE,batch=1,dynamic=False,simplify=True,opset=17,nms=False,half=False,device='cpu'))
    shutil.copy2(path,onnx)
    pred=HumanPredictor(onnx)
    records=json.loads((EVAL/'predicciones_val.json').read_text(encoding='utf-8'))
    with (DATA/'splits.csv').open(encoding='utf-8-sig',newline='') as f:
        rows={r['imagen']:r for r in csv.DictReader(f) if r['split']=='val'}
    state=json.loads((ROOT/'data/processed/revision_humana_pc12/sesion.json').read_text(encoding='utf-8'))
    assert len(rows)==len(records)==49
    report=[]
    for r in records:
        name=Path(r['path']).name; row=rows[name]
        ref=[x for x in r['pred'] if x[1]>=THRESHOLD]
        with Image.open(DATA/'images/val'/name) as im: prepared=im.convert('RGB')
        with Image.open(state[row['archivo_original']]['fuente']) as im: raw=ImageOps.exif_transpose(im).convert('RGB')
        rebuilt=prepare(raw)
        same_pixels=rebuilt.size==prepared.size and np.array_equal(np.asarray(rebuilt),np.asarray(prepared))
        a=pred.predict_prepared(prepared); b=pred.predict(raw)
        expected='DEFECTO' if ref else 'OK'
        ok_a=a['verdict']==expected and compare(a['detections'],ref)
        ok_b=b['verdict']==expected and compare(b['detections'],ref,raw.width/prepared.width,raw.height/prepared.height)
        report.append(dict(imagen=name,prepared_pixels_equal=bool(same_pixels),onnx_prepared=bool(ok_a),onnx_original=bool(ok_b),expected=expected,verdict=b['verdict'],n_boxes=len(b['detections'])))
        if not (same_pixels and ok_a and ok_b): print('DIFERENCIA',report[-1],flush=True)
    counts={k:sum(r[k] for r in report) for k in ('prepared_pixels_equal','onnx_prepared','onnx_original')}
    (OUT/'paridad.json').write_text(json.dumps(dict(threshold=THRESHOLD,counts=counts,rows=report),indent=2),encoding='utf-8')
    print('PARIDAD DE 49:',counts,flush=True)
    print('ONNX MB:',round(onnx.stat().st_size/1e6,2),flush=True)
    print('TEST NO UTILIZADO',flush=True)
    if any(v!=49 for v in counts.values()):
        raise SystemExit('Paridad estricta no superada. No se modifico la API; revisar paridad.json.')
    if not args.apply: return
    # Apply only after successful parity; preserve unrelated changes and backup originals.
    loader=ROOT/'model/loader.py'; app=ROOT/'service/app.py'; req=ROOT/'requirements.txt'; card=ROOT/'model/model_card.json'; weight=ROOT/'model/weights/model.onnx'
    l=loader.read_text(encoding='utf-8'); a=app.read_text(encoding='utf-8'); requirements=req.read_text(encoding='utf-8'); c=json.loads(card.read_text(encoding='utf-8'))
    if 'from model.predictor import RealPredictor' not in l or 'return RealPredictor(' not in l:
        raise SystemExit('loader.py distinto del esperado; ONNX verificado, no se modifica API.')
    l=l.replace('from model.predictor import RealPredictor','from model.predictor_human import HumanPredictor').replace('return RealPredictor(', 'return HumanPredictor(')
    if 'from PIL import Image, UnidentifiedImageError' in a:
        a=a.replace('from PIL import Image, UnidentifiedImageError','from PIL import Image, ImageOps, UnidentifiedImageError')
    elif 'ImageOps' not in a:
        raise SystemExit('Import PIL distinto del esperado; no se modifica API.')
    if 'Image.open(io.BytesIO(raw)).convert("RGB")' in a:
        a=a.replace('Image.open(io.BytesIO(raw)).convert("RGB")','ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")')
    elif 'ImageOps.exif_transpose' not in a:
        raise SystemExit('Lectura de imagen distinta del esperado; no se modifica API.')
    version=None
    for pkg in ('opencv-python','opencv-python-headless'):
        try: version=md.version(pkg); break
        except md.PackageNotFoundError: pass
    if not version: raise SystemExit('No se encontro distribucion OpenCV instalada')
    if not any(line.lower().startswith('opencv-python') for line in requirements.splitlines()):
        requirements=requirements.rstrip()+f'\nopencv-python-headless=={version}\n'
    audit=json.loads((DATA/'audit.json').read_text(encoding='utf-8'))
    c.update(mode='b',model_name='YOLO11n-PC12-human',model_version='human-v1',data_version='session-sha256:'+audit['session_sha256'],classes=['OK','DEFECTO'],threshold=THRESHOLD,review_band=[.20,.45],imgsz=SIZE,nms_iou=NMS_IOU)
    c['metrics']={'recall_defecto':None,'precision_defecto':None,'n_test_machetes':0,'validation':{'images':49,'positive_images':9,'boxes':15,'TP':9,'FP':2,'TN':38,'FN':0,'box_TP':10,'box_FP':9,'box_FN':5,'map50':.552,'map50_95':.223,'threshold':THRESHOLD}}
    backup=OUT/'backup_before_apply'; backup.mkdir(exist_ok=False)
    for p in (loader,app,req,card,weight):
        if p.exists():
            dest=backup/p.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    weight.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(onnx,weight)
    loader.write_text(l,encoding='utf-8'); app.write_text(a,encoding='utf-8'); req.write_text(requirements,encoding='utf-8'); card.write_text(json.dumps(c,indent=2)+'\n',encoding='utf-8')
    print('INTEGRACION LOCAL COMPLETA: predictor_human, model.onnx, loader, app, requirements, model_card',flush=True)
    print('Backup:',backup,flush=True)
    print('Falta probar API/Docker y test reservado.',flush=True)

if __name__=='__main__': main()
