# PC12 Inyectado — Modelo de visión

**Estado al 3 de diciembre de 2026:** prototipo de inferencia verificado localmente y en Docker; calidad de detección insuficiente; dataset revisado y evaluación final pendientes. Este documento registra resultados preliminares, no una certificación industrial.

## 1. Alcance y elección de arquitectura

Se implementa la modalidad B: veredicto por fotografía OK/DEFECTO y localización mediante cajas delimitadoras. El detector tiene una sola clase (`defecto`, ID 0); una imagen buena no contiene objetos anotados. No identifica automáticamente el subtipo. La inspección visual se centra en defectos visibles de inyección y desbarbado de la cacha; el desfase requiere visibilidad de la unión y criterio de calidad. Las dimensiones fuera de especificación requieren metrología y tolerancias, no se consideran resueltas por este detector. La abolladura queda exploratoria.

Se compararon YOLOv8n, YOLO11n y YOLO11s mediante transferencia de aprendizaje desde pesos preentrenados. Las versiones nano permiten evaluar un compromiso entre latencia y capacidad; la versión small evalúa si mayor capacidad aporta valor. YOLO11-seg (máscara), PatchCore y EfficientAD (anomalías) y un clasificador MobileNetV3 (modalidad A) son alternativas conceptuales, no experimentos ejecutados en este registro. La modalidad B se eligió por la necesidad de localizar defectos; si no se consigue localización útil, deberá reconsiderarse el alcance con el equipo y declararse cualquier cambio.

## 2. Datos y trazabilidad

Preparación inicial: 573 registros de inventario local, 382 candidatos y 102 reservados de esa selección; 280 imágenes incorporadas. Las etiquetas se generaron con asistencia de IA y revisión preliminar, no validación de QA. Los 31 grupos de machetes son identificadores provisionales, sujetos a verificación; la separación evita compartir IDs entre conjuntos, pero no garantiza identidad física correcta.

| Conjunto | Imágenes | Sin caja | Con caja | Grupos provisionales |
|---|---:|---:|---:|---:|
| Train | 197 | 152 | 45 | 21 |
| Val | 41 | 29 | 12 | 5 |
| Test | 42 | 37 | 5 | 5 |
| Total | 280 | 218 | 62 | 31 |

| Etiqueta de origen | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| Bueno | 152 | 29 | 37 | 218 |
| Mal desbarbado | 36 | 10 | 4 | 50 |
| Mal inyectado | 8 | 2 | 1 | 11 |
| Abolladura | 1 | 0 | 0 | 1 |
| Desfase | 0 | 0 | 0 | 0 |

No existe evaluación válida por subtipo de desfase o abolladura. Las fotos tienen variabilidad de orientación, fondo, tamaño aparente y diseño; no se dispone de mediciones sistemáticas de iluminación/distancia. El test inicial se reserva sin utilizarlo para seleccionar modelos o umbrales. Clasificar todas las imágenes de test como OK daría 37/42 = 88.10% de exactitud y recall de defectos de 0%, lo que evidencia la insuficiencia de accuracy como único indicador.

Archivos: `model/prepare_dataset.py`, `data/pc12.yaml`, `data/splits.csv`, `data/exclusiones_pc12.csv`. Imágenes y pesos se gestionarán con DVC (estado de publicación pendiente de confirmar con el responsable MLOps).

## 3. Experimentos de entrenamiento

Entorno observado: Windows, Python 3.12.10, Ultralytics 8.4.226, PyTorch 2.7.1+cu126, RTX 4070 Laptop (8188 MiB). Tres candidatos: 30 épocas, 640 px, batch 8, AdamW, lr0 0.001, seed 42, augmentación moderada, sin mosaic ni mixup. Experimento V2: YOLO11n desde pesos preentrenados, 960 px, batch 4, lr0 y warmup_bias_lr 0.0003, coseno, lrf 0.1, paciencia 20 y máximo 50 épocas; se detuvo en época 33, mejor época 13.

| Experimento | Precision | Recall | mAP50 | mAP50–95 | Inferencia GPU (ms/img) | Pesos PT (MB) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.153% | 50.0% | 0.371% | 0.0813% | 6.8 | 6.5 |
| YOLO11n V1 | 0.128% | 91.7% | 0.617% | 0.147% | 6.1 | 5.5 |
| YOLO11s | 0.565% | 33.3% | 0.236% | 0.0495% | 7.6 | 19.2 |
| YOLO11n V2 | 0.0325% | 33.3% | 0.700% | 0.0712% | 8.5 | 5.5 |

Fuente: salidas de validación de `best.pt` al finalizar los respectivos entrenamientos. Son métricas de detección de cajas, no de veredicto por pieza; el punto de operación puede diferir entre modelos. Los tiempos GPU no equivalen a la latencia HTTP. YOLO11n V1 fue el candidato provisional por mAP50–95 y tamaño, no un modelo aprobado. No existe detector fiable en estos experimentos.

Diagnóstico independiente V1: train mAP50 12.68%, mAP50–95 3.65%; val mAP50 0.466%, mAP50–95 0.123%. La reevaluación usa un procedimiento distinto del cierre del entrenamiento, por lo que no se mezclan ambas cifras. Las bajas métricas también en train sugieren aprendizaje insuficiente; no identifican por sí solas la causa.

## 4. Diagnóstico del veredicto por fotografía

Se evaluó el máximo score de las detecciones con distintos umbrales en las 41 fotos de validación. Las etiquetas son preliminares. No se exige coincidencia espacial para esta tabla.

| Modelo | Umbral | TP | FP | TN | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 0.001 | 12 | 29 | 0 | 0 | 100% | 29.27% |
| V1 | 0.005 | 11 | 24 | 5 | 1 | 91.67% | 31.43% |
| V1 | 0.010 | 2 | 9 | 20 | 10 | 16.67% | 18.18% |
| V2 | 0.005 | 0 | 3 | 26 | 12 | 0% | 0% |
| V1/V2 (cada uno) | >=0.05 (probados) | 0 | 0 | 29 | 12 | 0% | 0% |

En V1 a 0.005, la tasa de falsos positivos es 24/29 = 82.76%. No se selecciona este umbral para producción. Hipótesis: etiquetas imprecisas, defectos pequeños, variación entre diseños, escasos grupos positivos, desbalance y posibles inconsistencias de orientación/transformación. La revisión de datos debe comprobarlas; no son causas demostradas.

## 5. Integración de inferencia verificada

Pipeline preliminar: fotografía RGB -> letterbox (640 x 640), tensor NCHW float normalizado -> ONNX Runtime CPU -> decodificación, umbral y NMS -> transformación inversa de cajas al tamaño original -> JSON. En modalidad B, las cajas usan `[x, y, ancho, alto]` en píxeles y score, sin label. La confianza es un score derivado del modelo, no probabilidad calibrada de conformidad. El ROI está pendiente y no debe anunciarse como implementado.

El exportador generó `runs/pc12/smoke.onnx` de aproximadamente 10.1 MB, opset 17, entrada `[1,3,640,640]`, salida `[1,5,8400]`. Se verificó CPUExecutionProvider. En dos fotos, PyTorch y ONNX coincidieron en veredicto y número de cajas; diferencias máximas de coordenadas de 0.001709 y 0.003479 px en la entrada y scores de 1.22e-7 y 1.09e-7. No demuestra equivalencia sobre todas las entradas.

Se construyó `imacasa-pc12:smoke` con Python 3.12-slim, NumPy 2.5.4, ONNX Runtime 1.32.0 y FastAPI 0.165.0. Prueba local mediante TestClient y prueba HTTP real dentro de Docker: health 200, info sin credenciales 401, info autenticado 200, predict 200 y archivo inválido 400. Se comprobó el registro local y la geometría de cajas; la prueba Docker usó pesos y metadatos provisionales montados en solo lectura, no el empaquetado final ni el túnel.

| Foto de validación | Etiqueta preliminar | Veredicto | Cajas | Score | Local (ms) | Docker (ms) |
|---|---|---|---:|---:|---:|---:|
| IMG_2266.jpg | DEFECTO | DEFECTO | 5 | 0.0149 | 105.3 | 104.8 |
| IMG_2760.jpg | OK | DEFECTO | 3 | 0.0151 | 110.0 | 100.4 |

Promedio local 107.65 ms; Docker 102.60 ms (n=2, no incluye transferencia HTTP ni decodificación previa al temporizador). La primera foto es un acierto de veredicto, no prueba de caja correcta. La segunda es una falla real por falso positivo. Falta evidencia de una pieza OK correctamente predicha y verificación visual de localización con el modelo final.

## 6. Siguiente iteración y criterios de evaluación

Auditar correspondencia imagen/etiqueta, EXIF, cajas, recuperar positivos confirmables y evaluar ROI reproducible sin usar anotaciones de defecto para recortar. Mantener grupos test intactos, aplicar la misma transformación en inferencia y registrar su inversión. Revisar la calidad con QA. Entrenar y seleccionar exclusivamente mediante train/val; si se modifica el split de val, informar que la comparación no es estrictamente directa. Congelar modelo, umbral, código y datos antes de test. Reportar métricas de cajas y por imagen, matriz de confusión, número de grupos, latencia y ejemplos OK/DEFECTO/falla, sin ocultar resultados desfavorables. Para veredicto por machete, definir agregación de vistas y medir sobre piezas identificadas.

Pendiente: inventario V2 auditado, entrenamiento y test finales, pesos DVC, model card, ejemplos anotados, configuración real por defecto, revisión manual con política coherente de scores, verificación del contenedor final y túnel, validación industrial. Si modalidad B no resulta defendible, evaluar alternativa A con autorización del equipo; no presentar cajas ficticias.

## 7. Reproducción preliminar

```powershell
python -m model.train --model yolo11n --epochs 30 --batch 8 --imgsz 640
python -m model.train --model yolov8n --epochs 30 --batch 8 --imgsz 640
python -m model.train --model yolo11s --epochs 30 --batch 8 --imgsz 640
python -m model.train_v2
python -m model.diagnostico
python -m model.check_thresholds
python -m model.export_model --weights runs/pc12/yolo11n_30ep/weights/best.pt --output runs/pc12/smoke.onnx --imgsz 640
python -m model.smoke_onnx --onnx runs/pc12/smoke.onnx --threshold 0.005
python -m model.smoke_api
python -m model.check_parity
docker build -t imacasa-pc12:smoke .
```

Comandos históricos, no es necesario repetirlos. Requieren el dataset inicial y pesos disponibles. `smoke_api` requiere httpx local; la producción no necesita PyTorch ni Ultralytics. No publicar credenciales ni imágenes originales sin autorización. Verificar licencia de Ultralytics para uso comercial antes de una instalación industrial.

## Referencias

- Ultralytics, [YOLO11](https://docs.ultralytics.com/models/yolo11).
- Ultralytics, [Preprocessing annotated data](https://docs.ultralytics.com/guides/preprocessing-annotated-data).
- Evidencia primaria: registros de terminal de entrenamientos, diagnóstico, exportación, paridad y pruebas HTTP del equipo (3 dic. 2026). Incorporar los CSV y evidencias reales al repositorio cuando se consoliden.
