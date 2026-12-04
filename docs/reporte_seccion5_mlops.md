# 5. MLOps: CI/CD, versionado, reentrenamiento y monitoreo

Esta sección describe cómo se mantiene y se mejora el servicio de inspección de la estación PC12 una vez que existe un modelo. En cada apartado se distingue lo **implementado y verificado** de lo que es **propuesta o plan**. Todos los umbrales de promoción y monitoreo son propuestas que IMACASA QA debe aprobar o cambiar.

## 5.1 Integración continua (CI)

Cada `push` a `main` y cada Pull Request ejecutan en GitHub Actions el flujo de `.github/workflows/ci.yml` (Figura 1), con dos trabajos encadenados:

1. **Lint y pruebas** (Python 3.12, la misma versión que el `Dockerfile`, con `PREDICTOR=dummy`): `ruff check .` y `pytest -q`.
2. **Build Docker y smoke test**, que solo corre si el primero pasó: construye la imagen, levanta el contenedor con credenciales desechables, espera a `/health`, ejecuta `scripts/smoke_test.sh`, comprueba que una clave incorrecta devuelve 401 y que un archivo que no es imagen devuelve 400, y verifica que el `HEALTHCHECK` de Docker llegue a `healthy`.

![Figura 1. Pipeline del CI de GitHub Actions.](figs/fig_ci.png)

*Figura 1. Pipeline del CI (generada con `mlops/diagrama_ci.py` a partir de `ci.yml`).*

[Captura 1: checks del CI en verde en el Pull Request]

**Ruff relajado solo en reglas de estilo de scripts de investigación.** Ruff revisa reglas de errores reales (sintaxis, nombres sin definir, imports sin usar) y de estilo. Los scripts de entrenamiento de `model/` y `tools/` usan un estilo compacto (varias sentencias por línea, reglas E701/E702) que funciona; reescribirlos solo por estilo no aporta y es riesgoso a poca distancia de la entrega. Por eso `pyproject.toml` ignora solo esas reglas, archivo por archivo. En `service/`, `tests/`, `mlops/`, `model/loader.py` y `model/dummy.py` no se ignora nada, y las reglas de errores reales (sintaxis y nombres sin definir) siguen activas en todo el repositorio.

**Pruebas.** Cubren el contrato de la API (autenticación, códigos 200/400/401/422, forma de la respuesta y escritura de la línea de log del contrato C5), los JSON de ejemplo, la `model_card.json` y, además, las herramientas de MLOps (`promote`, `monitor`, `trazar`). Hay una prueba de regresión con el modelo real que se **omite** en CI porque el `.onnx` no está en git; se ejecuta en local. Consecuencia honesta: el CI garantiza que el servicio y el contrato no se rompan, pero no valida la calidad del modelo.

**Lo que no se implementó:** despliegue continuo (CD) ni publicación de la imagen en un registro (GHCR). El despliegue se hace a mano (ver 5.6).

## 5.2 Versionado: DVC y MLflow

| Qué | Dónde | Herramienta |
|---|---|---|
| Código, documentación y el puntero `model/weights/model.onnx.dvc` | Git | git |
| `model.onnx` (10,9 MB) | Carpeta compartida de OneDrive institucional | DVC |
| Corridas, métricas y registro de modelos con alias `champion` | MLflow local | MLflow |

Git no guarda el archivo pesado, sino un puntero de texto con su hash MD5 (`9d31a3c3...`); DVC usa ese hash para traer el archivo correcto. El modelo tiene además un SHA256 (`d50b9db3...cf557`) calculado por quien lo exportó y anotado en la model card: si el archivo descargado tiene ese SHA256, es el correcto. Cada versión de modelo se etiqueta en git con `model-<model_version>`; la etiqueta de la versión actual es `model-human-v1`.

MLflow contiene el experimento `pc12-deteccion-defectos` con **7 corridas**: la de `human-v1` (parámetros de entrenamiento, curvas por época, métricas de validación y de test, model card y pesos como artefactos) y 6 corridas exploratorias registradas retroactivamente a partir de la tabla de experimentos de `docs/modelo_vision.md` (YOLOv8n, YOLO11n, YOLO11s y tres variantes con recorte de zona de interés). El modelo está registrado como `pc12-detector` versión 1 con el alias `champion`. La corrida guarda como etiquetas `model_version`, `data_version`, `model_sha256`, `dvc_md5` y el commit de git; la versión registrada guarda `model_sha256`, `data_version` y su estado (prototipo).

[Captura 2: MLflow – experimento pc12-deteccion-defectos con las 7 corridas]

[Captura 3: MLflow – modelo pc12-detector con alias champion]

**Limitaciones y consecuencias.** El plan original era DagsHub (remoto DVC y servidor MLflow en la nube), pero el registro estaba cerrado. Se usó una carpeta de OneDrive institucional compartida como remoto DVC y MLflow local (sqlite). Esto implica: (a) el registro de MLflow existe solo en la máquina de quien lo ejecutó, por lo que el repositorio guarda una copia de evidencia (`docs/evidencia_mlops/mlflow_registro.json`); (b) la carpeta de OneDrive no tiene control de accesos fino ni historial de quién subió qué, y no es apta para datos confidenciales sin autorización; (c) el flujo de `dvc pull` desde el acceso directo de OneDrive no ha sido probado por otros integrantes del equipo; (d) las 6 corridas exploratorias usaron fotos y etiquetas distintas entre sí, por lo que no son una comparación limpia.

## 5.3 Trazabilidad de un veredicto

Dado un veredicto se puede recorrer la cadena: línea del log, `model_version` y `data_version`, model card, corrida y versión en MLflow, etiqueta de git con el puntero DVC, `dvc pull` y reproducción con la misma imagen. La herramienta `python -m mlops.trazar` imprime esa cadena para una línea del log.

Ejemplo real (`docs/evidencia_mlops/linea_log_ejemplo.jsonl`), generado con el código de producción y el modelo real en la máquina del autor, enviando `samples/defecto_01.jpg`: `request_id` 409dbed3-09ee-468f-8d1b-e9cdd0c99a7c, `model_version` `human-v1`, veredicto DEFECTO con confianza 0.7101 y 2 detecciones. La herramienta confirma que el SHA256 de los pesos locales coincide con la model card, que el MD5 del puntero DVC es `9d31a3c3...`, que la corrida de MLflow es `human-v1` (`4e3dc36c...`) con registro `pc12-detector` v1 y alias `champion`, y que `image_sha256` corresponde a `samples/defecto_01.jpg`. Reproducir el veredicto exige `git checkout model-human-v1`, `dvc pull`, levantar la API con `PREDICTOR=real` y enviar la misma imagen. Detalle en `docs/trazabilidad.md`.

La cadena también se recorrió con un registro **del servidor de producción** de Juan Pablo: la línea `92bb3645-...` de su `logs/predictions.jsonl`, escrita durante la prueba por el túnel (5.6), es la falsa alarma de `falla_01.jpg` (DEFECTO 0.3606, `needs_review: true`) y `mlops.trazar` la lleva al mismo modelo, puntero DVC y foto (`docs/evidencia_mlops/trazabilidad_produccion.txt`).

**Lo que aún no es trazable:** las fotos originales están en la máquina de Elena y no están en DVC; `data_version` es un hash de sesión de la herramienta de revisión, no una versión de datos en DVC; MLflow es local; y el log guarda el hash de la imagen, no la imagen.

## 5.4 Política de reentrenamiento

El ciclo completo se muestra en la Figura 2 y está detallado en `docs/retrain_policy.md`.

![Figura 2. Ciclo de reentrenamiento y promoción.](figs/fig_ciclo_reentrenamiento.png)

*Figura 2. Ciclo de reentrenamiento y promoción (límites propuestos, pendientes de aprobación de QA).*

**Disparadores.** Señales automáticas del monitoreo (5.5) y eventos: cambio de modelo de machete, color, lote de material, cámara o iluminación; escapes (defecto aprobado como OK) o falsas alarmas confirmados por QA; y revisión mensual. Una alerta aislada no reentrena: se propone abrir el reentrenamiento si se sostiene 3 días seguidos o si QA confirma un escape.

**Datos sin fuga de información.** Solo se usan etiquetas revisadas por QA; el *split* se hace por **pieza física**, nunca por foto, para que fotos de la misma pieza no queden en entrenamiento y prueba; se eliminan duplicados con `image_sha256`; la aumentación se aplica solo a entrenamiento; y existe un **golden set** congelado que no se usa para entrenar, ajustar umbrales ni elegir entre experimentos.

**Champion/challenger.** El modelo nuevo (*challenger*) se entrena con la misma receta y semilla fija, se registra en MLflow y debe pasar dos pruebas en `mlops/promote.py`:

| Prueba | Criterio propuesto |
|---|---|
| Compuerta absoluta (golden set) | recall DEFECTO ≥ 0.95; tasa de falsas alarmas ≤ 0.10; precisión ≥ 0.50; mAP@0.5 ≥ 0.50; latencia ≤ 1000 ms |
| No regresión frente al champion | recall ≥ champion; falsas alarmas ≤ champion + 0.02; mAP@0.5 ≥ champion − 0.02 |

Si falta una métrica, la decisión es rechazar. Aprobada la compuerta offline, el challenger corre en **modo sombra** en PC12 (ambos predicen, solo el champion decide) durante al menos 2 semanas, y QA revisa los desacuerdos. Entonces `promote.py --mlflow --aplicar` mueve el alias `champion` (el anterior pasa a `previous`), se despliega con blue/green y se etiqueta en git.

**Rollback.** Durante una ventana de observación propuesta de 24 h, con la versión anterior (*blue*) aún encendida: `promote.py --rollback` devuelve el alias `champion` a `previous` y el proxy vuelve a apuntar a blue, sin reconstruir nada (objetivo propuesto: menos de 15 minutos). El procedimiento blue/green, documentado por Juan Pablo en `docs/blue_green.md` (levantar *green* en paralelo, esperar `healthy`, smoke test y cambiar el proxy), todavía se ejecuta a mano.

**Demostración de la compuerta.** Aplicada al modelo actual con los datos de su model card (test de 42 imágenes: TP 5, FP 19, TN 18, FN 0), la compuerta **rechaza** `human-v1`: recall 1.00 (cumple), pero tasa de falsas alarmas 19/37 ≈ 0.51 (límite 0.10) y precisión 0.21 (límite 0.50), y falta el mAP@0.5 de test. Es el resultado esperado: su autora lo declara un prototipo. Los dos challengers de demostración (uno mejor que se promueve, uno peor que se rechaza por perder recall) tienen cifras **hipotéticas**, inventadas solo para mostrar el flujo (`docs/evidencia_mlops/promote_demo.txt`).

## 5.5 Monitoreo

`mlops/monitor.py` lee el log de producción (contrato C5) y calcula por día: número de peticiones, % de DEFECTO, confianza media, % enviado a revisión (`needs_review`), latencia p50 y p95 y el **PSI** (índice de estabilidad de la población) de la confianza frente a una ventana de referencia (los primeros 7 días): PSI = Σ (actual − ref) · ln(actual / ref), con 4 bins por cuantiles de la referencia (con ~45 piezas al día, más bins vuelven el PSI muy ruidoso). Alertas propuestas: PSI > 0.2 (aviso entre 0.1 y 0.2); % DEFECTO o % revisión > 2× la línea base; latencia p95 > 1.5× la línea base.

Como aún no hay tráfico real, se validó con **logs simulados** (`mlops/fake_logs.py`: 14 días, 45 piezas diarias, cambio de iluminación desde el día 8). La Figura 3 y `docs/evidencia_mlops/monitor_resumen.md` muestran que no hay alertas en los días 1–7 y que desde el día 8 saltan alertas de PSI (2.29 el primer día), % DEFECTO (de 11.1 % base a 28.9 %) y % revisión (de 6.0 % base a 13.3 %); la latencia sube cerca de 10 % pero no cruza su umbral. Esto demuestra que la herramienta detecta una deriva, no que el modelo real se comporte así.

![Figura 3. Monitoreo sobre logs simulados.](figs/fig_monitoreo.png)

*Figura 3. Monitoreo diario con datos **simulados** (deriva por iluminación desde el día 8).*

**Hallazgo sobre la banda de revisión.** Hoy `needs_review` es verdadero si la confianza está en [0.20, 0.45]. Pero la confianza de un veredicto OK es 1 − (mayor puntaje de candidato), siempre mayor que 0.80, así que **ningún OK llega a revisión humana**, ni siquiera los que estuvieron cerca del umbral (posibles escapes). Recomendación, a aprobar por QA: añadir una banda del lado OK (por ejemplo, OK con confianza < 0.90) y medir antes cuántas piezas serían, para dimensionar la carga del revisor. Mientras el modelo sea un prototipo, toda decisión requiere supervisión humana.

## 5.6 Verificación extremo a extremo

El 2026-12-03 (~22:47) se probó el servicio desplegado por Juan Pablo (Docker y túnel ngrok con dominio fijo) desde una red distinta, la red doméstica del autor, con el modelo real (`docs/evidencia_mlops/prueba_extremo_a_extremo.md`):

| Petición | Resultado |
|---|---|
| `GET /health` | 200 |
| `GET /info` sin / con credenciales | 401 / 200 (`predictor: real`, `model_version: human-v1`) |
| `POST /predict` `ok_01.jpg` | OK, 0.9996, sin cajas; 9968 ms (arranque en frío) |
| `POST /predict` `defecto_01.jpg` | DEFECTO, 0.7101, 2 cajas; 421 ms |
| `POST /predict` `falla_01.jpg` | DEFECTO, 0.3606, 1 caja; 448 ms (falsa alarma conocida, cae en banda de revisión) |

Los veredictos y confianzas son idénticos a los de una ejecución local en otra máquina, lo que respalda la reproducibilidad, y el servidor registró las tres predicciones en su log con el formato C5 (`docs/evidencia_mlops/logs_produccion_jp.jsonl`). Recomendación operativa: enviar una petición de calentamiento antes de cualquier evaluación, por el arranque en frío de casi 10 s.

## 5.7 Limitaciones

- `human-v1` es un **prototipo, no apto para producción**: la compuerta propuesta lo rechaza (falsas alarmas ≈ 0.51 en un test con etiquetas preliminares asistidas por IA, no revisadas por QA).
- Los logs del monitoreo son **simulados**; no hay aún tráfico real que establezca una línea base.
- Todos los umbrales (compuerta, alertas, banda de revisión, ventanas de observación) son **propuestas pendientes de aprobación de QA**.
- MLflow es local y el remoto DVC es una carpeta de OneDrive; el flujo de `dvc pull` con acceso directo de OneDrive no ha sido probado por otros compañeros.
- Las fotos originales no están versionadas y `data_version` es un hash de sesión.
- No se implementó CD ni publicación en GHCR; el cambio de proxy blue/green es manual. El servicio corre en una sola computadora.
