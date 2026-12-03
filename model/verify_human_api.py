"""Check the frozen PC12 B API and evaluate reserved JPEG test once."""
import csv
import hashlib
import io
import json
import os
import secrets
from collections import Counter
from pathlib import Path
from statistics import median

from PIL import Image, ImageOps, ImageDraw
from model.evaluate_reviewed import metrics

ROOT = Path.cwd()
DATA = ROOT / 'data/processed/pc12_human_v1'
OUT = ROOT / 'runs/pc12/final_human_b'
TEST_OUT = OUT / 'test_result.json'
THRESHOLD = .20


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require_response(r, size):
    assert r.status_code == 200, (r.status_code, r.text)
    a = r.json()
    assert a['mode'] == 'b' and a['verdict'] in ('OK', 'DEFECTO'), a
    assert a['image_size'] == list(size) and 0 <= a['confidence'] <= 1 and a['inference_ms'] >= 0, a
    assert isinstance(a['detections'], list) and bool(a['detections']) == (a['verdict'] == 'DEFECTO'), a
    w, h = size
    for d in a['detections']:
        assert 'label' not in d and 0 <= d['score'] <= 1, d
        x, y, bw, bh = d['bbox']
        assert x >= 0 and y >= 0 and bw > 0 and bh > 0 and x+bw <= w+.01 and y+bh <= h+.01, d
    return a


def main():
    assert not TEST_OUT.exists(), 'Test ya evaluado. Consulte test_result.json; no repetir para ajustar el umbral.'
    card = json.loads((ROOT/'model/model_card.json').read_text(encoding='utf-8'))
    assert card['mode'] == 'b' and card['model_version'] == 'human-v1' and card['threshold'] == THRESHOLD
    parity = json.loads((OUT/'paridad.json').read_text(encoding='utf-8'))
    assert all(x == 49 for x in parity['counts'].values())
    weight = ROOT/'model/weights/model.onnx'
    assert weight.read_bytes() == (OUT/'model.onnx').read_bytes(), 'Pesos diferentes de los verificados'
    val = rows(DATA/'splits.csv')
    frozen = [r for r in rows(ROOT/'data/processed/roi_v2/splits.csv') if r['split']=='test']
    test = [r for r in rows(ROOT/'data/splits.csv') if r['split']=='test']
    assert len(test) == len(frozen) == 42
    key = lambda n: Path(n).stem.casefold()
    assert {(key(r['imagen']),r['machete_id']) for r in test} == {(key(r['imagen']),r['grupo_fisico']) for r in frozen}
    assert not ({r['machete_id'] for r in test} & {r['grupo_fisico'] for r in val}), 'Fuga de grupos'
    assert not ({key(r['imagen']) for r in test} & {key(r['imagen']) for r in val}), 'Fuga de nombres'
    # Existing full-image JPG copies and original provisional labels, never ROI crops.
    pending = []
    for r in test:
        p = ROOT/'data/processed/images/test'/r['imagen']
        label = ROOT/'data/processed/labels/test'/(p.stem+'.txt')
        with Image.open(p) as im:
            assert im.getexif().get(274,1)==1
            w,h=im.size
        gt=[]
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip(): continue
            c,x,y,bw,bh=map(float,line.split())
            assert c==0 and bw>0 and bh>0
            gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        assert bool(gt)==(r['defecto']!='BUENO'), r
        pending.append((r,p,(w,h),gt))
    assert sum(bool(x[3]) for x in pending)==5
    # Local in-process HTTP contract tests, temporary process-only credentials.
    user, pwd='pc12-local-check',secrets.token_urlsafe(24)
    os.environ.update(PREDICTOR='real', MODEL_PATH=str(weight), API_USER=user, API_PASS=pwd, LOG_PATH=str(OUT/'api_verification.jsonl'))
    from fastapi.testclient import TestClient
    from service.app import app
    auth=(user,pwd)
    records=[]
    with TestClient(app) as client:
        assert client.get('/health').status_code==200
        assert client.get('/info').status_code==401
        assert client.post('/predict',files={'file':('bad.jpg',b'invalid','image/jpeg')}).status_code==401
        assert client.get('/info',auth=(user,'wrong')).status_code==401
        info=client.get('/info',auth=auth)
        assert info.status_code==200 and info.json()['mode']=='b' and info.json()['predictor']=='real', info.text
        assert client.post('/predict',auth=auth,files={'file':('bad.jpg',b'invalid','image/jpeg')}).status_code==400
        assert client.post('/predict',auth=auth).status_code==422
        print('API: 7 comprobaciones de contrato OK', flush=True)
        # Demonstration on original validation sources, encoded losslessly for HTTP.
        import pillow_heif
        pillow_heif.register_heif_opener()
        state=json.loads((ROOT/'data/processed/revision_humana_pc12/sesion.json').read_text(encoding='utf-8'))
        for name,expected in [('IMG_2813','DEFECTO'),('IMG_2176','OK')]:
            row=next(r for r in val if r['split']=='val' and key(r['imagen'])==name.casefold())
            with Image.open(state[row['archivo_original']]['fuente']) as raw:
                im=ImageOps.exif_transpose(raw).convert('RGB')
            buf=io.BytesIO(); im.save(buf,format='PNG')
            answer=require_response(client.post('/predict',auth=auth,files={'file':(name+'.png',buf.getvalue(),'image/png')}),im.size)
            assert answer['verdict']==expected, (name,answer)
            print('DEMO',name,json.dumps(answer),flush=True)
        # Once frozen, run each reserved test image through actual API.
        for r,p,size,gt in pending:
            answer=require_response(client.post('/predict',auth=auth,files={'file':(p.name,p.read_bytes(),'image/jpeg')}),size)
            pred=[]
            for d in answer['detections']:
                x,y,w,h=d['bbox']; pred.append(([x,y,x+w,y+h],d['score']))
            records.append({'path':str(p),'group':r['machete_id'],'gt':gt,'pred':pred,'response':answer,'reference':'IA_provisional'})
    m=metrics(records,THRESHOLD)
    m['accuracy']=(m['TP']+m['TN'])/len(records)
    result={'model_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'reference':'Etiquetas preliminares V1 asistidas por IA, no revisadas por humano ni certificadas QA. JPEG de imagen completa, no ROI. Grupos fisicos provisionales.','n_images':len(records),'n_groups':len({r['group'] for r in records}),'median_api_inference_ms':median(r['response']['inference_ms'] for r in records),'metrics':m,'records':records}
    TEST_OUT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('TEST RESERVADO (REFERENCIA PROVISIONAL):',json.dumps({k:v for k,v in result.items() if k!='records'},indent=2,ensure_ascii=False),flush=True)
    print('Guardado:',TEST_OUT,flush=True)


if __name__=='__main__':
    main()
