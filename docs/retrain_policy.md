# Política de reentrenamiento, promoción y monitoreo (PC12)

> **Estado:** propuesta del equipo MLOps. Todos los umbrales de este documento son **propuestas** que IMACASA QA debe aprobar o cambiar antes de usarse para una decisión real. Los datos de las demostraciones son **simulados o hipotéticos** y se indican como tales.

![Ciclo de reentrenamiento](figs/fig_ciclo_reentrenamiento.png)

## 1. Objetivo y estado actual

Definir cuándo se reentrena el modelo, cómo se decide si el modelo nuevo (*challenger*) reemplaza al actual (*champion*) y cómo se vuelve atrás si algo sale mal.

El champion actual es `human-v1` (YOLO11n, modo b, umbral 0.20). Su autora lo declara **prototipo académico, no apto para producción**. Con la compuerta propuesta (sección 5) se confirma, usando el test de su `model_card.json` (42 imágenes: TP 5, FP 19, TN 18, FN 0):

| Métrica (test) | Valor | Límite propuesto | Resultado |
|---|---|---|---|
| Recall DEFECTO | 1.00 | ≥ 0.95 | OK |
| Tasa de falsas alarmas (FPR) | 19/37 ≈ 0.51 | ≤ 0.10 | **FALLA** |
| Precisión DEFECTO | 0.21 | ≥ 0.50 | **FALLA** |
| mAP@0.5 | no medido en test | ≥ 0.50 | **FALLA** (falta el dato) |
| Latencia mediana | 345 ms | ≤ 1000 ms | OK |

Es decir: detecta los 5 defectos del test, pero marca como defecto a más de la mitad de las piezas buenas. Además el test usa etiquetas preliminares asistidas por IA, no revisadas por QA. Salida completa en `evidencia_mlops/promote_demo.txt`.

## 2. Señales y disparadores

**Señales automáticas** (las calcula `mlops/monitor.py` cada día, sección 9):

| Señal | Umbral propuesto | Nivel |
|---|---|---|
| PSI de la confianza vs. referencia | 0.1 a 0.2 | Aviso |
| PSI de la confianza vs. referencia | > 0.2 | Alerta |
| % de veredictos DEFECTO | > 2× baseline | Alerta |
| % enviados a revisión (`needs_review`) | > 2× baseline | Alerta |
| Latencia p95 | > 1.5× baseline | Alerta |

El *baseline* son los primeros días del log (por defecto 7), con el modelo y las condiciones de referencia.

**Eventos que disparan una revisión aunque no haya alerta:** cambio de modelo de machete, color, lote de material, cámara o iluminación; escapes (defecto que pasó como OK) o falsas alarmas **confirmados por QA**; y una revisión mensual programada.

Una alerta aislada de un día no reentrena nada: primero se investiga (¿cambió la luz? ¿llegó otro lote?). Se propone abrir un reentrenamiento si la alerta se sostiene 3 días seguidos o si QA confirma un escape.

## 3. Datos para reentrenar

- Solo etiquetas **revisadas por QA** (las preliminares asistidas por IA no sirven para decidir).
- El split se hace **por pieza física** (grupo), nunca por foto: fotos de la misma pieza no pueden estar en train y en test.
- Quitar duplicados con `image_sha256` (viene en cada registro del log).
- El **golden set** (test externo congelado) no se usa para entrenar, ni para ajustar umbrales, ni para elegir entre experimentos. Solo sirve para la compuerta.
- Aumentación de datos **solo en train**.
- Datos y splits versionados con DVC; la `data_version` del modelo debe apuntar a esa versión.
- Cuotas y protocolo de captura: ver [estimacion_datos.md](estimacion_datos.md) (campaña de Elena).

## 4. Entrenamiento del challenger

Misma receta que el champion salvo lo que se quiera probar, con semilla fija. Cada corrida se registra en MLflow (parámetros, métricas, versión de datos, hash de pesos) y el modelo se registra como nueva versión de `pc12-detector`. El challenger **no** recibe el alias `champion` por entrenar bien: debe pasar las secciones 5 y 6.

## 5. Compuerta offline

`mlops/promote.py` compara las métricas del test del challenger (calculadas sobre el golden set) con `mlops/criterios_promocion.json`. Hay dos pruebas y deben pasar ambas:

| Prueba | Criterio propuesto |
|---|---|
| Compuerta absoluta | recall DEFECTO ≥ 0.95; FPR ≤ 0.10; precisión ≥ 0.50; mAP@0.5 ≥ 0.50; latencia ≤ 1000 ms |
| No regresión vs. champion | recall ≥ champion; FPR ≤ champion + 0.02; mAP@0.5 ≥ champion − 0.02 |

Si falta una métrica, la decisión es **RECHAZAR** (criterio conservador). Si el champion no tiene un dato para comparar, esa fila se marca N/A y la compuerta absoluta protege igual.

Aviso estadístico: con pocas fotos defectuosas, un recall de 1.0 no demuestra casi nada (ver sección 7 de [estimacion_datos.md](estimacion_datos.md)). Los límites de recall deben leerse junto con el tamaño del golden set.

```
python -m mlops.promote --challenger model_card_nuevo.json
```

Códigos de salida: 0 promover, 1 rechazar, 2 error. En `evidencia_mlops/promote_demo.txt` hay tres demostraciones: human-v1 rechazado, un challenger **hipotético** mejor (promueve) y uno **hipotético** peor (rechazado por perder recall). Los números de los hipotéticos están inventados solo para mostrar el flujo.

## 6. Modo sombra

Si pasa la compuerta, el challenger corre en PC12 junto al champion: **ambos predicen, solo el champion decide**. Se registran los dos veredictos y se comparan los desacuerdos. QA revisa una muestra de los desacuerdos (y todos los casos donde el challenger dice DEFECTO y el champion OK). Duración propuesta: al menos 2 semanas y un número de piezas acordado con QA (con tasa de defecto baja, hacen falta muchos días para ver suficientes defectos). Coincide con el piloto en sombra del plan (meses 4–5).

## 7. Promoción

1. `python -m mlops.promote --challenger ... --mlflow --modelo pc12-detector --version-challenger N --aplicar`: si la decisión es PROMOVER, el alias `previous` pasa a la versión que era champion y `champion` pasa a la versión N. Si es RECHAZAR no se mueve nada.
2. Desplegar con blue/green ([blue_green.md](blue_green.md)): levantar green, esperar `healthy`, correr el smoke test y cambiar el proxy.
3. Actualizar `model/model_card.json` (versión, métricas, umbral, banda de revisión).
4. Etiquetar en git: `git tag model-<version>`.

## 8. Rollback

**Cuándo** (durante una ventana de observación propuesta de 24 h tras el cambio, mientras blue sigue encendida): salto de alertas del monitor, un escape confirmado por QA, errores del servicio o latencia fuera de límite.

**Cómo:** (a) `python -m mlops.promote --mlflow --modelo pc12-detector --rollback` deja `champion` en la versión `previous`; (b) apuntar el proxy otra vez a blue. No se reconstruye nada. Tiempo objetivo propuesto: menos de 15 minutos desde la decisión.

## 9. Monitoreo y humano en el bucle

`mlops/monitor.py` lee el log de producción (`logs/predictions.jsonl`, contrato C5) y calcula por día: n, % DEFECTO, confianza media, % revisión, latencia p50/p95 y PSI.

PSI = Σ (actual − ref) · ln(actual / ref), sobre bins que son cuantiles de la ventana de referencia. Se usan 4 bins porque con ~45 piezas al día más bins dan un PSI muy ruidoso.

![Monitoreo sobre logs simulados](figs/fig_monitoreo.png)

*Figura generada con logs **simulados** (`mlops/fake_logs.py`): 14 días, cambio de iluminación desde el día 8. Sin alertas en los días 1–7; alertas de PSI, % DEFECTO y % revisión desde el día 8. La latencia sube ~10% pero no cruza su umbral.* Resumen: `evidencia_mlops/monitor_resumen.md`.

**Banda de revisión.** Hoy `needs_review` es verdadero si la confianza está en [0.20, 0.45]. Pero la confianza de un veredicto OK es `1 − (mayor puntaje de candidato)`, siempre mayor que 0.80. Consecuencia: **ningún OK va nunca a revisión**, ni los que estuvieron cerca del umbral (posibles escapes). **Recomendación (a aprobar por QA):** añadir una banda del lado OK, por ejemplo OK con confianza < 0.90, que también se envíe a revisión. Hay que medir cuántas piezas serían (carga del humano) antes de fijarla. Mientras el modelo sea un prototipo, toda decisión requiere supervisión humana.

## 10. Roles

| Rol | Responsabilidad |
|---|---|
| IMACASA QA | Aprueba umbrales y criterios; etiqueta y revisa; confirma escapes; decide la liberación |
| Visión (Elena) | Datos, entrenamiento y evaluación del challenger; model card |
| MLOps (David) | `promote.py`, `monitor.py`, MLflow, DVC, alertas |
| Despliegue (JP) | Blue/green, smoke test, rollback por proxy |

## 11. Alineación con el plan de 6 meses y la campaña de datos

Según la propuesta de captura de [estimacion_datos.md](estimacion_datos.md) (sección 7):

- Mes 1: especificación de defectos con QA y piloto de captura; QA aprueba los umbrales de esta política.
- Meses 2–3: campaña de piezas y anotación; se entrena un challenger y se evalúa con la compuerta en el golden set.
- Meses 4–5: piloto en modo sombra con monitoreo activo (secciones 6 y 9); reentrenamiento con los casos reales revisados.
- Mes 6: validación externa y decisión de liberación por QA/IMACASA. Si se libera, sigue con supervisión humana y este ciclo de monitoreo.

## Apéndice: comandos

```
# Logs simulados + monitoreo (datos SIMULADOS)
python -m mlops.fake_logs --dias 14 --por-dia 45 --semilla 42 --deriva-desde 8 --salida docs/evidencia_mlops/logs_simulados.jsonl
python -m mlops.monitor --log docs/evidencia_mlops/logs_simulados.jsonl --ref-dias 7 --figura docs/figs/fig_monitoreo.png --resumen docs/evidencia_mlops/monitor_resumen.md --titulo "Monitoreo diario de la estación PC12 (datos SIMULADOS)"
# Monitoreo del log real
python -m mlops.monitor --log logs/predictions.jsonl

# Compuerta
python -m mlops.promote --challenger X.json --solo-compuerta
python -m mlops.promote --challenger X.json --champion model/model_card.json
# Alias en MLflow (usa MLFLOW_TRACKING_URI o --tracking-uri)
python -m mlops.promote --challenger X.json --mlflow --modelo pc12-detector --version-challenger N --aplicar
python -m mlops.promote --mlflow --modelo pc12-detector --rollback

# Regenerar el diagrama del ciclo
python -m mlops.diagrama_ciclo
```

Requisitos opcionales: `matplotlib` (figuras) y `mlflow` (alias); el resto funciona solo con `requirements.txt`.
