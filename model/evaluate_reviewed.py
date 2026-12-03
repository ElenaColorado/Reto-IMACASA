"""PC12 B: threshold selection on validation only; visual evidence and metrics."""
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path.cwd()
DATA = ROOT / 'data/processed/pc12_human_v1'
RUN = ROOT / 'runs/pc12/yolo11n_human_v1'
OUT = ROOT / 'runs/pc12/revision_final_b'
THRESHOLDS = [.01,.025,.05,.075,.10,.15,.20,.25,.30,.40,.50,.60,.70,.80]
NMS = .45
SIZE = 960


def ratio(a,b):
    return a/b if b else 0.0


def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=w*h
    return ratio(inter,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def match(pred,gt):
    used=set(); matched=[]
    for box,score in sorted(pred,key=lambda x:-x[1]):
        candidates=[(iou(box,g),i) for i,g in enumerate(gt) if i not in used]
        best=max(candidates,default=(0,-1))
        if best[0]>=.5:
            used.add(best[1]); matched.append((box,score,best[1]))
    return matched


def metrics(records,threshold):
    tp=fp=tn=fn=btp=bfp=bfn=0
    for r in records:
        p=[x for x in r['pred'] if x[1]>=threshold]; g=r['gt']
        tp+=bool(p) and bool(g); fp+=bool(p) and not g
        tn+=not p and not g; fn+=not p and bool(g)
        n=len(match(p,g)); btp+=n; bfp+=len(p)-n; bfn+=len(g)-n
    return dict(threshold=threshold,TP=tp,FP=fp,TN=tn,FN=fn,
                image_precision=ratio(tp,tp+fp),image_recall=ratio(tp,tp+fn),
                image_F2=ratio(5*tp,5*tp+4*fn+fp),
                box_TP=btp,box_FP=bfp,box_FN=bfn,
                box_precision=ratio(btp,btp+bfp),box_recall=ratio(btp,btp+bfn),
                box_F1=ratio(2*btp,2*btp+bfp+bfn),box_F2=ratio(5*btp,5*btp+4*bfn+bfp))


def annotated(r, threshold):
    with Image.open(r['path']) as src:
        im=src.convert('RGB')
    draw=ImageDraw.Draw(im)
    width=max(3,round(max(im.size)/400))
    for b in r['gt']:
        draw.rectangle(b,outline='#00e84d',width=width)
    for b,s in r['pred']:
        if s>=threshold:
            draw.rectangle(b,outline='#ff3535',width=width)
            draw.text((b[0],max(0,b[1]-15)),f'{s:.2f}',fill='white',stroke_width=2,stroke_fill='black')
    return im


def sheets(records,threshold,prefix):
    for start in range(0,len(records),4):
        sheet=Image.new('RGB',(1600,1500),'white'); d=ImageDraw.Draw(sheet)
        for i,r in enumerate(records[start:start+4]):
            x=(i%2)*800; y=(i//2)*750
            im=annotated(r,threshold)
            preds=[b for b,s in r['pred'] if s>=threshold]
            d.text((x+12,y+8),f'{Path(r["path"]).name} | {r["group"]} | GT:{len(r["gt"])} Pred:{len(preds)}',fill='black')
            d.text((x+12,y+28),'VERDE: anotacion | ROJO: prediccion',fill='black')
            whole=ImageOps.contain(im,(385,690)); sheet.paste(whole,(x+(400-whole.width)//2,y+45))
            # zoom around reference boxes for positives, highest confidence prediction otherwise
            region=r['gt'] or preds[:1]
            if region:
                a,b=min(t[0] for t in region),min(t[1] for t in region)
                c,e=max(t[2] for t in region),max(t[3] for t in region)
                pad=max(35,(c-a)*.5,(e-b)*.5)
                crop=im.crop((max(0,int(a-pad)),max(0,int(b-pad)),min(im.width,int(c+pad)),min(im.height,int(e+pad))))
                crop=ImageOps.contain(crop,(385,690)); sheet.paste(crop,(x+400+(390-crop.width)//2,y+45))
            d.rectangle((x+2,y+2,x+797,y+747),outline='gray',width=2)
        sheet.save(OUT/f'{prefix}_{start//4+1:02d}.jpg',quality=94)


def main():
    from ultralytics import YOLO
    assert (RUN/'weights/best.pt').is_file(), RUN
    with (DATA/'splits.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='val']
    assert len(rows)==49 and sum(r['estado']=='DEFECTO' for r in rows)==9
    model=YOLO(str(RUN/'weights/best.pt'))
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for r in rows:
        p=DATA/'images/val'/r['imagen']
        with Image.open(p) as im: w,h=im.size
        gt=[]
        for line in (DATA/'labels/val'/f'{p.stem}.txt').read_text().splitlines():
            if not line.strip(): continue
            cls,cx,cy,bw,bh=map(float,line.split())
            assert cls==0
            gt.append([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
        assert bool(gt)==(r['estado']=='DEFECTO')
        result=model.predict(str(p),imgsz=SIZE,rect=False,conf=.001,iou=NMS,max_det=300,device=0,verbose=False)[0]
        pred=list(zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()))
        records.append(dict(path=str(p),group=r['grupo_fisico'],gt=gt,pred=pred))
    assert sum(len(r['gt']) for r in records)==15
    table=[metrics(records,t) for t in THRESHOLDS]
    # Prioritize localization recall with F2, breaking ties by image F2 and precision.
    best=max(table,key=lambda m:(m['box_F2'],m['image_F2'],m['box_precision'],m['threshold']))
    with (OUT/'umbrales.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    print('UMBRAL | IMG TP FP TN FN | BOX TP FP FN | BOX F2')
    for m in table:
        print(f'{m["threshold"]:.3f} | {m["TP"]:2} {m["FP"]:2} {m["TN"]:2} {m["FN"]:2} | {m["box_TP"]:2} {m["box_FP"]:3} {m["box_FN"]:2} | {m["box_F2"]:.3f}')
    print('CANDIDATO (VALIDACION, NO TEST):')
    print(json.dumps(best,indent=2))
    (OUT/'candidato.json').write_text(json.dumps(dict(imgsz=SIZE,nms_iou=NMS,rect=False,selection='box_F2 then image_F2',metrics=best),indent=2),encoding='utf-8')
    (OUT/'predicciones_val.json').write_text(json.dumps(records),encoding='utf-8')
    t=best['threshold']; positives=[r for r in records if r['gt']]
    false_positives=[r for r in records if not r['gt'] and any(s>=t for _,s in r['pred'])]
    good=[r for r in records if not r['gt'] and not any(s>=t for _,s in r['pred'])]
    sheets(positives,t,'defectos'); sheets(false_positives,t,'falsos_positivos'); sheets(good[:4],t,'ok')
    print('MOSAICOS:',OUT)
    print('TEST NO LEIDO NI UTILIZADO')

if __name__=='__main__':
    main()
