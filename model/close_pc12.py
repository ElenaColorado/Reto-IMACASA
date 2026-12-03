"""Finalize frozen PC12 human-v1; never train or run reserved test again."""
import argparse
import csv
import hashlib
import json
import secrets
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

ROOT=Path.cwd()
OUT=ROOT/'runs/pc12/final_human_b'
DATA=ROOT/'data/processed/pc12_human_v1'
VAL=ROOT/'runs/pc12/revision_final_b'
TRAIN=ROOT/'runs/pc12/yolo11n_human_v1'
WEIGHT=ROOT/'model/weights/model.onnx'
EVID=ROOT/'docs/evidencia_pc12'

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,o): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def run(*args,**kw): return subprocess.run(args,check=True,**kw)
def capture(*args): return subprocess.check_output(args,text=True).strip()
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def pct(x): return f'{100*x:.2f}%'

def finalize():
    test=load(OUT/'test_result.json'); audit=load(DATA/'audit.json'); parity=load(OUT/'paridad.json'); card=load(ROOT/'model/model_card.json'); m=test['metrics']
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==test['model_sha256'], 'Modelo diferente al evaluado'
    assert card['mode']=='b' and card['model_version']=='human-v1' and card['threshold']==m['threshold']==.2
    assert test['n_images']==42 and test['n_groups']==5 and all(v==49 for v in parity['counts'].values())
    assert (m['TP'],m['FP'],m['TN'],m['FN'],m['box_TP'],m['box_FP'],m['box_FN'])==(5,19,18,0,0,31,5)
    assert audit['accepted']==501
    v=next(r for r in csvrows(VAL/'umbrales.csv') if float(r['threshold'])==.2)
    assert tuple(int(v[k]) for k in ('TP','FP','TN','FN','box_TP','box_FP','box_FN'))==(9,2,38,0,10,9,5)
    EVID.mkdir(parents=True,exist_ok=True)
    backup=OUT/'backup_before_close'; backup.mkdir(exist_ok=True)
    for rel in ('model/model_card.json','docs/modelo_vision.md','docs/estimacion_datos.md','README.md','.dockerignore'):
        p=ROOT/rel; dest=backup/rel
        if p.exists() and not dest.exists(): dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    card['metrics'].update(recall_defecto=m['image_recall'],precision_defecto=m['image_precision'],n_test_machetes=test['n_groups'],test={k:v for k,v in test.items() if k!='records'})
    card['limitations']=['Prototipo academico, no apto para rechazo/aceptacion automatica de produccion.', 'Validacion: solo un grupo positivo M040. Test: etiquetas IA preliminares, cinco grupos provisionales, cero coincidencias IoU>=0.5.', 'Confianza no calibrada; toda decision requiere supervision humana.']
    save(ROOT/'model/model_card.json',card)
    save(EVID/'test_result.json',{k:v for k,v in test.items() if k!='records'})
    save(EVID/'audit.json',audit)
    save(EVID/'paridad.json',{'threshold':parity['threshold'],'counts':parity['counts']})
    shutil.copy2(VAL/'umbrales.csv',EVID/'umbrales.csv')
    shutil.copy2(TRAIN/'results.csv',EVID/'entrenamiento.csv')
    # Sanitized split manifest: no local absolute source paths.
    shutil.copy2(DATA/'splits.csv',EVID/'splits_human_v1.csv')
    # Save exact annotation revision without absolute local file paths; DVC remains separate.
    state=load(ROOT/'data/processed/revision_humana_pc12/sesion.json')
    save(EVID/'anotaciones_revision.json',{k:{a:b for a,b in s.items() if a!='fuente'} for k,s in state.items()})
    doc='''# PC12 Inyectado — Modelo de visión (modalidad B)

**Estado:** prototipo académico funcional local; no apto para automatizar la aceptación de piezas. Modelo congelado `human-v1`.

## Alcance y datos
Una clase de objeto (`defecto`), veredicto OK/DEFECTO por presencia de cajas. No identifica subtipos ni mide tolerancias. Inventario de partida: 573 registros; revisión humana de 506 habilitados, 359 DEFECTO, 142 OK, 5 dudosos. Se aceptaron 501; 452 train (350 positivos, 102 negativos, 447 cajas, 49 grupos), 49 val (9 positivos, 40 negativos, 15 cajas, 6 grupos). Test previo reservado: 42 fotos (5 positivas, 37 negativas), 5 grupos provisionales. Las restantes fotos no se incorporaron por las reservas de grupos/selección anterior. Los grupos son provisionales, no identificadores físicos certificados. Auditoría de duplicados exactos de píxeles y separación de grupos en train/val; no demuestra ausencia de similitudes entre grupos.

La revisión humana corrigió las propuestas de IA y reclasificó imágenes. Los positivos de validación corresponden al grupo M040. No hay validación industrial de QA de las etiquetas; el test mantiene las etiquetas preliminares V1 asistidas por IA. Las referencias alrededor de remaches y uniones requieren confirmación.

## Experimentos y elección
| Experimento | mAP50 de su validación |
|---|---:|
| YOLOv8n inicial | 0.371% |
| YOLO11n inicial | 0.617% |
| YOLO11s inicial | 0.236% |
| YOLO11n ROI V2 | 0.7% |
| YOLO11n ROI V3 | 2.22% |
| YOLO11n ROI V4 | 0.0135% |
| YOLO11n revisión humana | 55.2% |

Comparación exploratoria: cambian fotos/anotaciones, por tanto no aísla el efecto de arquitectura, resolución ni revisión. Se probó también clasificación binaria y detector híbrido, sin localización suficiente. Se eligió YOLO11n por sus resultados de localización en la revisión humana, tamaño reducido y exportación portable. No se afirma superioridad universal. Entrenamiento 40 épocas, 960 px, batch 4, AdamW lr0 0.001, seed 42, pretrained, GPU RTX 4070 Laptop, Ultralytics 8.4.226, PyTorch 2.7.1+cu126. Duración 0.258 h. `best.pt` mAP50 55.2%, mAP50-95 22.3%. Inference GPU en validación 7.2 ms (no incluye API). Reproducir con `model/train_reviewed.py` (fuentes y sesión de revisión autorizadas necesarias).

## Pipeline
Imagen original -> EXIF, RGB -> lado máximo 1920, Lanczos, JPEG calidad 95 sin submuestreo -> letterbox 960 x 960 con relleno 114 -> tensor NCHW float32 /255 -> YOLO11n ONNX CPU -> NMS IoU 0.45, umbral 0.20 -> deshacer escalado y padding -> cajas xywh en píxeles de imagen orientada -> API. Si hay cajas, DEFECTO y score máximo; si no, OK y 1 menos el mayor score válido. Confianzas no calibradas. Modelo ONNX de ~10.87 MB, opset 17, entrada [1,3,960,960], salida [1,5,18900]. Paridad validada 49/49 en imagen preparada y original (IoU >=0.97 y diferencia de score <=0.005 por caja).

## Resultados congelados
| Métrica | Validación (49) | Test provisional (42) |
|---|---:|---:|
| TP / FP / TN / FN por imagen | 9 / 2 / 38 / 0 | 5 / 19 / 18 / 0 |
| Accuracy | 95.92% | 54.76% |
| Recall por imagen | 100% | 100% |
| Precisión por imagen | 81.82% | 20.83% |
| TP / FP / FN cajas (IoU >=0.5) | 10 / 9 / 5 | 0 / 31 / 5 |
| Precisión cajas | 52.63% | 0% |
| Recall cajas | 66.67% | 0% |
| F1 cajas | 58.82% | 0% |

Se exploraron 14 umbrales solo en validación. 0.30 maximizó F2 de cajas; se congeló 0.20 antes de test para priorizar recall por imagen. No se ajustó después del test. No confundir recall de imagen con localización: cero coincidencias de cajas en test. El test evidencia mala generalización respecto a su referencia, con incertidumbre adicional por etiquetas no certificadas; no justifica liberar el modelo a producción. 100% de recall en cinco vistas no demuestra sensibilidad industrial. Mediana de inferencia CPU API en test 344.75 ms, sin latencia de red ni captura. El baseline de marcar todo OK lograría 88.10% de accuracy en ese test desbalanceado y recall cero; accuracy sola no basta.

## Demo y errores
Validación, no test: IMG_2813 DEFECTO (dos cajas, score máximo 0.706); IMG_2176 OK (sin cajas, confianza 0.9995). IMG_2766 mostró una falsa alarma sobre el borde de la empuñadura al umbral 0.30 y también supera 0.20. Los ejemplos no son prueba independiente. Las cajas sobre remaches pueden corresponder a características normales. La inspección humana permanece obligatoria.

## Despliegue y reproducibilidad
`PREDICTOR=real`, `MODEL_PATH=model/weights/model.onnx`; API Basic Auth mediante variables de entorno. /health sin auth, /info y /predict con auth, multipart `file`. Cajas sin `label` en modo B. Siete comprobaciones locales de contrato pasaron; Docker se verifica por separado. No publicar credenciales ni fotografías sin autorización. Los hashes, conteos, métricas y manifiestos se guardan en `docs/evidencia_pc12/`. Pesos, sesión completa, fuentes y dataset requieren versionamiento DVC y acceso autorizado; no confundir manifiesto Git con datos descargables. Ver estado de Docker en el informe generado localmente. El túnel y la CI/CD se coordinan con responsables del equipo; no se declaran completados por esta prueba local.

## Próxima iteración y producción
Confirmar catálogo de defectos con QA, revisar test mediante un protocolo independiente (sin usarlo para ajustar este modelo), recolectar nuevas piezas con fondo uniforme e iluminación controlada y balancear por variedad física. Crear un nuevo test externo por lote. En modo sombra medir falsas alarmas, escapes, localización, latencia y revisión. Disparadores propuestos: cambio de modelo/color/lote/cámara, aumento de falsas alarmas o escapes confirmados, degradación de métricas acordadas. Challenger se entrena con datos nuevos revisados y se compara contra champion en una validación independiente con criterios definidos por QA antes de probar; no liberar si empeora seguridad o localización. Versionar datos/pesos/umbral, conservar champion y rollback mediante artefacto anterior. Estimación de captura: [estimacion_datos.md](estimacion_datos.md).
'''
    (ROOT/'docs/modelo_vision.md').write_text(doc,encoding='utf-8')
    est=ROOT/'docs/estimacion_datos.md'; old=est.read_text(encoding='utf-8-sig')
    a=old.index('## 2. Situación actual'); b=old.index('## 3.',a)
    old=old[:a]+'''## 2. Situación actual (human-v1)

| Split | OK | DEFECTO | Fotos | Grupos provisionales |
|---|---:|---:|---:|---:|
| Train | 102 | 350 | 452 | 49 |
| Validación | 40 | 9 | 49 | 6 |
| Test provisional | 37 | 5 | 42 | 5 |

Se revisaron 506 fotos, se aceptaron 501 y se excluyeron cinco dudosas. El detector tiene una sola clase, sin conteo final fiable por subtipo: no se extrapolan los conteos iniciales a esta versión. Los nueve positivos de validación pertenecen a M040. Test: 19 falsas alarmas, 0 coincidencias de cajas respecto de etiquetas IA preliminares. Esto exige ampliar diversidad por pieza y validar las etiquetas con QA, no solo aumentar vistas repetidas. Las cuotas siguientes son propuestas de planificación y no un requisito contractual ni garantía estadística.

'''+old[b:]
    old=old.replace('los subtipos se conservan como metadatos para muestreo y evaluación, aunque no sean etiquetas de salida','los subtipos deben conservarse como metadatos verificados por QA en la campaña futura; human-v1 no dispone de un recuento final fiable por subtipo')
    est.write_text(old,encoding='utf-8')
    readme=ROOT/'README.md'; text=readme.read_text(encoding='utf-8-sig') if readme.exists() else '# Reto IMACASA\n'
    marker='<!-- PC12-MODEL-START -->'; end='<!-- PC12-MODEL-END -->'
    block=marker+'''\n## Modelo PC12: modalidad B (human-v1)

- [Modelo, experimentos, métricas y limitaciones](docs/modelo_vision.md)
- [Estimación de datos para producción](docs/estimacion_datos.md)
- [Evidencias de evaluación](docs/evidencia_pc12/)
- YOLO11n ONNX, 960 px, umbral 0.20. Demo local verificada, **no apto para producción**: test provisional 54.76% accuracy, 20.83% precisión de imagen y 0% recall de cajas.
- Requiere `model/weights/model.onnx` por DVC o transferencia autorizada y `PREDICTOR=real`. No incluir secretos en Git. Estado del túnel, DVC y CI/CD: verificar con responsables del equipo.
'''+end
    if marker in text: text=text[:text.index(marker)]+block+text[text.index(end)+len(end):]
    else: text=text.rstrip()+'\n\n'+block+'\n'
    readme.write_text(text,encoding='utf-8')
    ignore=ROOT/'.dockerignore'; existing=ignore.read_text(encoding='utf-8') if ignore.exists() else ''
    additions=['runs','mlruns','*.pt','**/*.pt','tools/revision_pc12','.env.*','**/__pycache__']
    ignore.write_text(existing.rstrip()+'\n'+'\n'.join(x for x in additions if x not in existing.splitlines())+'\n',encoding='utf-8')
    # Create local-only demo images; never include them in Git automatically.
    import pillow_heif
    pillow_heif.register_heif_opener()
    demo=OUT/'demo'; demo.mkdir(exist_ok=True)
    for name in ('IMG_2813','IMG_2176','IMG_2766'):
        row=next(r for r in csvrows(DATA/'splits.csv') if r['split']=='val' and Path(r['imagen']).stem==name)
        with Image.open(state[row['archivo_original']]['fuente']) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB'); im.save(demo/(name+'.png'))
    print('DOCUMENTACION Y MODEL CARD LISTOS',flush=True)
    return demo,test

def docker_check(demo):
    import httpx
    tag='imacasa-pc12:human-v1-check'; name='pc12-check-'+secrets.token_hex(4); user='pc12-check'; pwd=secrets.token_urlsafe(24)
    run('docker','info',stdout=subprocess.DEVNULL)
    run('docker','build','-t',tag,'.')
    cid=capture('docker','run','-d','--name',name,'-p','127.0.0.1::8000','-e','PREDICTOR=real','-e','API_USER='+user,'-e','API_PASS='+pwd,'-e','MODEL_PATH=model/weights/model.onnx',tag)
    try:
        port=capture('docker','port',cid,'8000/tcp').splitlines()[0].rsplit(':',1)[-1]; base='http://127.0.0.1:'+port
        with httpx.Client(timeout=60,trust_env=False) as c:
            for _ in range(60):
                try:
                    if c.get(base+'/health',timeout=2).status_code==200: break
                except httpx.HTTPError: pass
                time.sleep(1)
            else: raise RuntimeError('Docker health no disponible')
            assert c.get(base+'/info').status_code==401
            auth=(user,pwd); info=c.get(base+'/info',auth=auth); info.raise_for_status(); assert info.json()['mode']=='b' and info.json()['predictor']=='real'
            assert c.post(base+'/predict',auth=auth,files={'file':('bad.jpg',b'bad','image/jpeg')}).status_code==400
            assert c.post(base+'/predict',auth=auth).status_code==422
            report={'status':'passed','image':tag,'demo':{}}
            for name,expected in [('IMG_2813','DEFECTO'),('IMG_2176','OK'),('IMG_2766','DEFECTO')]:
                p=demo/(name+'.png')
                with p.open('rb') as f: res=c.post(base+'/predict',auth=auth,files={'file':(p.name,f,'image/png')})
                res.raise_for_status(); a=res.json(); assert a['mode']=='b' and a['verdict']==expected and bool(a['detections'])==(expected=='DEFECTO')
                with Image.open(p) as src: im=src.convert('RGB')
                assert a['image_size']==list(im.size) and 0<=a['confidence']<=1
                d=ImageDraw.Draw(im)
                for box in a['detections']:
                    x,y,w,h=box['bbox']; assert 'label' not in box and 0<=box['score']<=1 and x>=0 and y>=0 and w>0 and h>0 and x+w<=im.width+.01 and y+h<=im.height+.01
                    d.rectangle((x,y,x+w,y+h),outline='red',width=12); d.text((x,max(0,y-24)),f"{box['score']:.2f}",fill='red',stroke_width=2,stroke_fill='white')
                im.thumbnail((1400,1400)); im.save(demo/(name+'_pred.jpg'),quality=94)
                report['demo'][name]=a
            print('DOCKER: HEALTH, AUTH, INFO, PREDICT Y 3 DEMOS OK',flush=True)
            return report
    except Exception:
        subprocess.run(['docker','logs','--tail','50',cid],check=False); raise
    finally: subprocess.run(['docker','rm','-f',cid],check=False,stdout=subprocess.DEVNULL)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--skip-docker',action='store_true'); args=ap.parse_args()
    demo,test=finalize()
    report={'status':'not_run'}
    if not args.skip_docker:
        try: report=docker_check(demo)
        except Exception as e: report={'status':'failed','error':type(e).__name__}; print('DOCKER PENDIENTE:',type(e).__name__,flush=True)
    save(EVID/'docker_check.json',report)
    handoff=OUT/'entrega_equipo'; handoff.mkdir(exist_ok=True)
    (handoff/'RESUMEN.md').write_text('''# Cierre PC12 B — equipo\nModelo YOLO11n human-v1, 960 px, umbral 0.20. 501 fotos revisadas aceptadas, 452 train/49 val. Test provisional 42 fotos: 5 TP, 19 FP, 18 TN, 0 FN por imagen; 0/5 cajas coincidentes. No apto para producción. Demo: IMG_2813 DEFECTO, IMG_2176 OK, IMG_2766 falsa alarma según referencia.\n\nJuan Pablo: obtener peso ONNX autorizado, verificar SHA256 con evidencia, usar PREDICTOR=real, reconstruir Docker y verificar /health, /info y /predict por túnel. David: coordinar DVC de pesos y dataset, permisos, remote y CI; no enviar secretos. Emilio: incluir resultados/limitaciones, fondo uniforme e iluminación, campaña 8200 fotos (2050 piezas, supuesto cuatro vistas), plan de piloto con QA.\nDocker local: '''+report['status']+'\n',encoding='utf-8')
    # Transfer artifact local only; no photos or credentials in ZIP.
    with zipfile.ZipFile(handoff/'PC12_peso_y_resultados.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(WEIGHT,'model/weights/model.onnx'); z.write(ROOT/'model/model_card.json','model/model_card.json'); z.write(handoff/'RESUMEN.md','RESUMEN.md')
        for name in ('modelo_vision.md','estimacion_datos.md'): z.write(ROOT/'docs'/name,'docs/'+name)
        for name in ('test_result.json','paridad.json','docker_check.json','audit.json','umbrales.csv'): z.write(EVID/name,'docs/evidencia_pc12/'+name)
    print('PAQUETE LOCAL:',handoff/'PC12_peso_y_resultados.zip',flush=True)
    print('DEMOS LOCALES:',demo,flush=True)
    print('GIT: revisar cambios antes de agregar. DVC/tunel/CI requieren coordinacion.',flush=True)
    run('git','status','--short')
    if report['status']=='failed': raise SystemExit(2)

if __name__=='__main__': main()
