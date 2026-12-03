# PC12 Inyectado — Estimación de datos para producción

**Estado:** propuesta de planificación, no requisito estadístico universal ni presupuesto aprobado por IMACASA. Basada en la experiencia del prototipo, literatura y supuestos explícitos de captura. Debe validarse con Calidad.

## 1. Viabilidad de los defectos

| Condición | Viabilidad | Evidencia visual / alternativa |
|---|---|---|
| Desfase de cacha | Condicional | Unión y contorno visibles; vistas laterales y referencia de diseño. Si el criterio es dimensional, utilizar medición calibrada. |
| Mal inyectado | Visual, condicionado a visibilidad | Falta o exceso de material y deformaciones confirmadas por QA; controlar luz y ángulo. |
| Mal desbarbado | Visual, condicionado a resolución | Rebabas o material residual en bordes; capturar detalles de la unión y contorno. |
| Dimensiones fuera de especificación | Metrología | Cámara calibrada y patrón de escala para dimensiones visibles, o calibre/galga para otras medidas; usar tolerancias oficiales. No se resuelve con YOLO por sí solo. |
| Abolladura (categoría observada) | Por confirmar | Verificar si pertenece a PC12 y si la iluminación permite distinguirla. No se incluye en la cuota base. |

La clase del detector B es `defecto`; los subtipos deben conservarse como metadatos verificados por QA en la campaña futura; human-v1 no dispone de un recuento final fiable por subtipo. Piezas OK se comparten entre los subtipos dentro de cada conjunto.

## 2. Situación actual (human-v1)

| Split | OK | DEFECTO | Fotos | Grupos provisionales |
|---|---:|---:|---:|---:|
| Train | 102 | 350 | 452 | 49 |
| Validación | 40 | 9 | 49 | 6 |
| Test provisional | 37 | 5 | 42 | 5 |

Se revisaron 506 fotos, se aceptaron 501 y se excluyeron cinco dudosas. El detector tiene una sola clase, sin conteo final fiable por subtipo: no se extrapolan los conteos iniciales a esta versión. Los nueve positivos de validación pertenecen a M040. Test: 19 falsas alarmas, 0 coincidencias de cajas respecto de etiquetas IA preliminares. Esto exige ampliar diversidad por pieza y validar las etiquetas con QA, no solo aumentar vistas repetidas. Las cuotas siguientes son propuestas de planificación y no un requisito contractual ni garantía estadística.

## 3. Fundamento de la estimación

La documentación de Ultralytics propone como orientación para detección supervisada unas 1,500 imágenes y 10,000 instancias anotadas por clase, con diversidad y cajas ajustadas [1,2]. No es una garantía ni un mínimo normativo. En modalidad B existe una clase de objeto; los negativos sin caja no cuentan como instancias de esa clase. La cobertura de subtipos sigue siendo indispensable.

MVTec AD [3], benchmark de anomalías industriales, contiene 5,354 imágenes de alta resolución en 15 categorías de objetos/texturas. Ilustra la relevancia de datos específicos del dominio y anotaciones de anomalías; no establece un mínimo aplicable a machetes ni sustituye la validación de PC12.

## 4. Cuotas propuestas para una primera campaña de producción

Supuesto de planificación: cuatro vistas por pieza física (dos caras, dos vistas laterales/oblicuas que cubran los bordes y unión). La selección final de vistas debe resultar de un piloto. Capturar a resolución suficiente para el defecto más pequeño admisible, conservar originales y registrar calibración. Las cuotas son imágenes capturadas de piezas con la condición indicada, no cuatro defectos visibles garantizados por pieza.

| Condición | Imágenes OK de referencia compartidas | Imágenes de piezas defectuosas | Piezas defectuosas (4 vistas) | Argumento |
|---|---:|---:|---:|---|
| Desfase de cacha | 1,600 | 1,800 | 450 | Cubrir lados, modelos de unión, severidades y casos cercanos a tolerancia. |
| Mal inyectado | 1,600 | 2,400 | 600 | Diversidad de forma, color, textura, ubicación y severidad. |
| Mal desbarbado | 1,600 | 2,400 | 600 | Defectos pequeños y localizados en distintos bordes, con reflejos y oclusiones. |
| Dimensiones fuera de especificación | No aplica al detector | No aplica al detector | No aplica | Campaña metrológica separada; piloto propuesto de 50–100 piezas con mediciones de referencia y repetidas, no estimación validada. |

Total base sin doble conteo de OK: **8,200 fotografías de 2,050 piezas** = 1,600 fotos de 400 piezas OK + 6,600 fotos de 1,650 piezas con defecto. Se asumen grupos de defecto principal mutuamente excluyentes para planificar; una pieza con múltiples defectos se captura una sola vez y se registra en todos los subtipos aplicables. Si se aprueba abolladura, considerar una campaña adicional inicial de 200 piezas / 800 fotos antes de ampliar según resultados.

La cuota base no alcanza por sí sola 10,000 instancias defectuosas anotadas. Con una caja por foto positiva serían como máximo 6,600 si las cuatro vistas mostraran defecto. Si solo dos vistas de cada pieza lo muestran, habría 3,300 instancias. Por tanto, medir la visibilidad real y ampliar con nuevas piezas: para 10,000 instancias a razón de dos por pieza se requieren 5,000 piezas defectuosas (20,000 capturas a cuatro vistas), descontando las piezas ya válidas. No duplicar ni fabricar cajas para alcanzar la cifra. Una foto de una pieza defectuosa en la que no se ve el defecto no constituye un positivo de localización.

## 5. División propuesta por pieza

| Condición | Piezas train 70% | Piezas val 15% | Piezas test 15% | Total |
|---|---:|---:|---:|---:|
| OK | 280 | 60 | 60 | 400 |
| Desfase | 315 | 67 | 68 | 450 |
| Mal inyectado | 420 | 90 | 90 | 600 |
| Mal desbarbado | 420 | 90 | 90 | 600 |
| Total | 1,435 | 307 | 308 | 2,050 |
| Fotografías (4 por pieza) | 5,740 | 1,228 | 1,232 | 8,200 |

Cuotas orientativas de grupos, no división ya ejecutada. Agrupar vistas, recortes y derivados por identificador físico; estratificar por condición, variante y lote. Reservar lotes/turnos de producción no vistos para una prueba externa. No usar test para decidir ROI, modelos ni umbrales. La augmentación se limita a train. Separar además un muestreo representativo de la prevalencia real para medir falsos rechazos, carga de revisión y rendimiento operativo: el test balanceado/enriquecido no refleja prevalencia de planta.

## 6. Protocolo de captura y calidad de etiquetas

1. QA define catálogo de defectos, tolerancias, ejemplos frontera y regiones inspeccionables. Asignar identificador único por pieza, modelo/color, lote, turno, cámara, operador y condición confirmada.
2. Usar soporte repetible, escala de referencia, luz difusa y, si ayuda con rebabas, luz rasante controlada. Fijar exposición y distancia; realizar variaciones controladas representativas del despliegue.
3. Capturar las cuatro vistas propuestas; conservar coordenadas, orientación EXIF y originales. Validar si resolución y encuadre permiten ver defectos mínimos.
4. Anotar todas las regiones defectuosas visibles con cajas ajustadas. No etiquetar agujeros, remaches o uniones normales. Marcar vistas ambiguas para revisión; no convertirlas en OK automáticamente.
5. Segunda revisión de cajas y piezas ambiguas por QA. Auditar orientación, correspondencia imagen/etiqueta, duplicados, distribución de tamaño de caja, grupos y cobertura por diseño.
6. Versionar datos, split, protocolo, transformaciones y pesos. Registrar correcciones, causas de exclusión y trazabilidad.

## 7. Captura incremental y criterio de aceptación

Propuesta de coordinación con el plan semestral: mes 1, especificación de defectos y piloto de captura; meses 2–3, campaña de piezas y anotación; meses 3–4, curvas de aprendizaje y auditoría de errores; meses 4–5, piloto en modo sombra con inspección humana; mes 6, validación externa y decisión de liberación. Las fases pueden solaparse. Recoger especialmente errores reales y casos frontera, sin cambiar el test congelado.

Medir recall por subtipo y pieza, falsos rechazos de buenas, mAP de localización, rendimiento y tasa de revisión. QA debe acordar los límites en función del costo de escapes y retrabajo; no se fijan como requisitos de IMACASA valores que no han sido aprobados. Como ejemplo estadístico, con 300 piezas defectuosas independientes y cero escapes, el límite superior unilateral exacto del 95% para la tasa de omisión es 1 - 0.05^(1/300) ≈ 0.994%. Con solo 5 fotos defectuosas de test, incluso cero omisiones darían un límite cercano al 45.1% bajo independencia; además las fotos pueden corresponder a las mismas piezas. Para demostrar una tasa de omisión menor al 1% por subtipo se requeriría un test independiente cercano a 300 piezas defectuosas de cada subtipo sin omisiones, más muestras si hay fallos; las cuotas iniciales de test no son suficientes para esa afirmación. No automatizar la aceptación/rechazo sin criterios validados y supervisión de QA.

## Referencias

[1] Ultralytics, *Tips for Best YOLOv5 Training Results*, apartado Dataset. https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results

[2] Ultralytics, *Image Preprocessing for YOLO Training*. https://docs.ultralytics.com/guides/preprocessing-annotated-data

[3] P. Bergmann, M. Fauser, D. Sattlegger y C. Steger, “MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR, 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html
