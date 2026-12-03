"""PC12: exploratory validation-only comparison of B localization methods."""
import csv
import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from ultralytics import YOLO

ROOT = Path.cwd()
DATA = ROOT / 'data/processed/roi_v2'
CLS_DATA = ROOT / 'data/processed/classification_v2/val'
RUNS = ROOT / 'runs/pc12'
OUT = RUNS / 'localizacion_b_gradcam'
SIZE = 384
CLS_T = .40
DET_TS = [.001, .005, .01, .02, .03, .05, .10, .15, .25]
CAM_TS = [.30, .45, .60, .75, .85]
DEVICE = 0 if torch.cuda.is_available() else 'cpu'


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1-x0)*max(0, y1-y0)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def match(preds, gts, threshold):
    # One-to-one matches, descending prediction score; no GT reuse.
    used = set()
    tp = 0
    for box, score in sorted(preds, key=lambda p: p[1], reverse=True):
        possible = [(iou(box, gt), j) for j, gt in enumerate(gts) if j not in used]
        if possible:
            overlap, j = max(possible)
            if overlap >= threshold:
                used.add(j)
                tp += 1
    return tp, len(preds)-tp, len(gts)-tp


def ratio(a, b):
    return a/b if b else 0.


def read_boxes(p, w, h):
    lines = (DATA/'labels/val'/(p.stem+'.txt')).read_text().splitlines()
    out = []
    for line in lines:
        if not line.strip():
            continue
        c, x, y, bw, bh = map(float, line.split())
        assert c == 0
        out.append([max(0., (x-bw/2)*w), max(0., (y-bh/2)*h),
                    min(float(w), (x+bw/2)*w), min(float(h), (y+bh/2)*h)])
    return out


def cam_regions(cam, w, h, level):
    # Undo the same square padding used for classification training.
    contained = ImageOps.contain(Image.new('L', (w, h)), (SIZE, SIZE))
    cw, ch = contained.size
    left, top = (SIZE-cw)//2, (SIZE-ch)//2
    cam = cv2.resize(cam, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    inside = cam[top:top+ch, left:left+cw]
    peak = float(inside.max())
    if peak <= 1e-12:
        return []
    inside = inside / peak
    mask = (inside >= level).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for x, y, bw, bh, area in stats[1:]:
        if area < 4:
            continue
        box = [float(x*w/cw), float(y*h/ch), float((x+bw)*w/cw), float((y+bh)*h/ch)]
        score = float(inside[y:y+bh, x:x+bw].mean())
        boxes.append((box, score))
    return sorted(boxes, key=lambda p: p[1], reverse=True)[:3]


def evaluate(samples, predictions, family, threshold):
    img = Counter()
    box50 = np.zeros(3, dtype=int)
    box30 = np.zeros(3, dtype=int)
    localized = 0
    best_overlaps = []
    for s, boxes in zip(samples, predictions):
        actual, predicted = bool(s['gt']), bool(boxes)
        img['TP' if actual and predicted else 'FN' if actual else 'FP' if predicted else 'TN'] += 1
        m50 = match(boxes, s['gt'], .50)
        box50 += m50
        box30 += match(boxes, s['gt'], .30)
        if actual:
            localized += int(m50[0] > 0)
            best_overlaps.append(max((iou(b, g) for b, _ in boxes for g in s['gt']), default=0.))
    tp, fp, tn, fn = (img[k] for k in ('TP','FP','TN','FN'))
    bt, bf, bn = (int(v) for v in box50)
    rec, prec = ratio(tp,tp+fn), ratio(tp,tp+fp)
    br, bp = ratio(bt,bt+bn), ratio(bt,bt+bf)
    return dict(method=family, threshold=threshold, TP=tp, FP=fp, TN=tn, FN=fn,
                image_recall=rec, image_precision=prec, image_f1=ratio(2*tp,2*tp+fp+fn),
                balanced_accuracy=(rec+ratio(tn,tn+fp))/2,
                box_TP50=bt, box_FP50=bf, box_FN50=bn, box_recall50=br, box_precision50=bp,
                box_f1_50=ratio(2*bt,2*bt+bf+bn), box_recall30=ratio(int(box30[0]),int(box30[0]+box30[2])),
                localized_images=localized, mean_best_iou=float(np.mean(best_overlaps)),
                classifier_positive_no_box=sum(s['p']>=CLS_T and not b for s,b in zip(samples,predictions)),
                passes=bool(rec>=.8 and br>=.5 and bp>=.5))


def main():
    paths = sorted(p for p in (DATA/'images/val').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    assert len(paths) == 54, len(paths)
    detector = YOLO(str(RUNS/'yolo11n_v3_roi/weights/best.pt'))
    classifier = YOLO(str(RUNS/'yolo11n_cls_roi/weights/best.pt'))
    idx = next(i for i,n in classifier.names.items() if n == 'defecto')
    samples = []
    print('VALIDACION EXCLUSIVAMENTE: 54 imagenes; no se abre test.')
    for r in detector.predict(source=[str(p) for p in paths], imgsz=640, conf=.001,
                              rect=False, device=DEVICE, stream=True, verbose=False):
        p = Path(r.path)
        h,w = r.orig_shape
        gt = read_boxes(p,w,h)
        category = 'defecto' if gt else 'ok'
        square = CLS_DATA/category/(p.stem+'.jpg')
        assert square.is_file(), square
        samples.append(dict(path=p, w=w, h=h, gt=gt, square=square,
                            det=[(b.tolist(),float(c)) for b,c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]))
    assert len(samples)==54 and sum(bool(s['gt']) for s in samples)==22
    # Scores from the exact validation files previously used.
    scores = {}
    for r in classifier.predict(source=[str(s['square']) for s in samples], imgsz=SIZE,
                                 device=DEVICE, stream=True, verbose=False):
        scores[Path(r.path).stem] = float(r.probs.data[idx])
    for s in samples:
        s['p'] = scores[s['path'].stem]
    print('CLASIFICADOR CONTROL:', Counter('TP' if s['gt'] and s['p']>=CLS_T else 'FN' if s['gt'] else 'FP' if s['p']>=CLS_T else 'TN' for s in samples))
    # Detector and gated detector: B verdict is positive ONLY when a box exists.
    candidates = []
    for t in DET_TS:
        preds = [[(b,p) for b,p in s['det'] if p>=t] for s in samples]
        candidates.append((evaluate(samples,preds,'detector',t), preds))
        gated = [b if s['p']>=CLS_T else [] for s,b in zip(samples,preds)]
        candidates.append((evaluate(samples,gated,'hibrido',t), gated))
    # Optional Grad-CAM. Use the classification head's spatial conv features.
    # If local Ultralytics internals differ, preserve detector results.
    try:
        net = YOLO(str(RUNS/'yolo11n_cls_roi/weights/best.pt')).model.float().to('cuda:0' if torch.cuda.is_available() else 'cpu').eval()
        layer = net.model[-1].conv
        activation = {}
        def hook(module, inputs, output):
            activation['map'] = output
        handle = layer.register_forward_hook(hook)
        cam_predictions = {t: [] for t in CAM_TS}
        try:
            for s in samples:
                if s['p'] < CLS_T:
                    for t in CAM_TS:
                        cam_predictions[t].append([])
                    continue
                # Use the exact Ultralytics preprocessing, not a guessed normalization.
                bgr = cv2.imread(str(s['square']))
                assert bgr is not None and bgr.shape[:2] == (SIZE,SIZE)
                tensor = classifier.predictor.preprocess([bgr]).detach().clone().float()
                tensor = tensor.to(next(net.parameters()).device).detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    result = net(tensor)
                    if not isinstance(result, (tuple,list)) or len(result)<2:
                        raise RuntimeError('Expected classifier probabilities and logits')
                    probs, logits = result[:2]
                    direct_score = float(probs[0,idx].detach().cpu())
                    if abs(direct_score-s['p']) > .002:
                        raise RuntimeError(f'Classifier preprocessing mismatch: {direct_score} vs {s["p"]}')
                    a = activation['map']
                    g = torch.autograd.grad(logits[0,idx], a)[0]
                    cam = (g.mean(dim=(2,3),keepdim=True)*a).sum(dim=1).relu()[0].detach().cpu().numpy()
                for t in CAM_TS:
                    cam_predictions[t].append(cam_regions(cam,s['w'],s['h'],t))
        finally:
            handle.remove()
        for t,preds in cam_predictions.items():
            candidates.append((evaluate(samples,preds,'gradcam',t),preds))
    except Exception as e:
        print('GRADCAM NO EVALUADO:', type(e).__name__, str(e))
    # Passing configurations first; then rank on box F1, not image scores alone.
    candidates.sort(key=lambda c: (c[0]['passes'],c[0]['box_f1_50'],c[0]['image_f1']),reverse=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'comparacion_b.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(candidates[0][0]))
        writer.writeheader(); writer.writerows(m for m,_ in candidates)
    print('\nMetodo      Umbral  Rec.img  Prec.img  Rec.caja50  Prec.caja50  F1.caja50  Rec.caja30  Pasa')
    for m,_ in candidates:
        print(f"{m['method']:11} {m['threshold']:6.3f} {m['image_recall']:8.1%} {m['image_precision']:9.1%} {m['box_recall50']:11.1%} {m['box_precision50']:12.1%} {m['box_f1_50']:10.1%} {m['box_recall30']:11.1%} {m['passes']}")
    best,preds = candidates[0]
    (OUT/'mejor_b.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
    detail=[]
    preview=OUT/'cajas_mejor_b'; preview.mkdir(exist_ok=True)
    for s,boxes in zip(samples,preds):
        detail.append(dict(image=s['path'].name, score_cls=s['p'], gt=s['gt'], predictions=boxes,
                           matched50=match(boxes,s['gt'],.5)[0]))
        with Image.open(s['path']) as im:
            im=im.convert('RGB'); im.thumbnail((700,700)); d=ImageDraw.Draw(im)
            sx,sy=im.width/s['w'],im.height/s['h']
            for b in s['gt']:
                d.rectangle([b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy],outline='#00db52',width=3)
            for b,_ in boxes:
                d.rectangle([b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy],outline='#ff9800',width=2)
            im.save(preview/s['path'].name,quality=90)
    (OUT/'predicciones_mejor_b.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
    # Contact sheet of positive images only, plus false positives in separate sheet.
    for name,items in [('positivas',[s for s in samples if s['gt']]),('falsos_positivos',[s for s,b in zip(samples,preds) if not s['gt'] and b])]:
        if not items: continue
        cols=4; tw=220; th=250
        sheet=Image.new('RGB',(cols*tw,((len(items)+cols-1)//cols)*th),'white'); draw=ImageDraw.Draw(sheet)
        for i,s in enumerate(items):
            with Image.open(preview/s['path'].name) as im:
                im.thumbnail((tw-8,th-24)); x=(i%cols)*tw; y=(i//cols)*th
                sheet.paste(im,(x+(tw-im.width)//2,y)); draw.text((x+5,y+th-20),s['path'].name,fill='black')
        sheet.save(OUT/(name+'.jpg'),quality=90)
    print('\nMEJOR CONFIGURACION B:',json.dumps(best,indent=2))
    print('DECISION PRELIMINAR:', 'B CANDIDATA: revisar visualmente y comprobar despliegue' if best['passes'] else 'A RECOMENDADA: ninguna configuracion B alcanzo los criterios')
    print('ARCHIVOS:',OUT)
    print('TEST NO UTILIZADO. Resultados contra etiquetas preliminares.')

if __name__=='__main__':
    main()
