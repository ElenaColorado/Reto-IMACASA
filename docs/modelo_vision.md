# PC12 Inyectado — Modelo de visión (modalidad B)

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
