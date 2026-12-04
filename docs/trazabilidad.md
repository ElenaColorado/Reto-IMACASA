# Trazabilidad de un veredicto

Objetivo: dado un veredicto de la API, saber **qué modelo lo produjo, con qué datos se hizo ese modelo, dónde está el archivo** y poder **reproducir el mismo resultado**.

## Ejemplo real

La línea `docs/evidencia_mlops/linea_log_ejemplo.jsonl` se generó con el **código de producción** (`service/app.py`, ejecutado en proceso con `TestClient`) y el **modelo real** `human-v1` (`PREDICTOR=real`), en la máquina de David, enviando `samples/defecto_01.jpg`. No es un log simulado. Credenciales desechables; no se usó el `.env`.

```json
{"request_id": "409dbed3-09ee-468f-8d1b-e9cdd0c99a7c", "model_version": "human-v1",
 "data_version": "session-sha256:7cf2f18e...74d4fb", "verdict": "DEFECTO", "confidence": 0.7101,
 "n_detections": 2, "image_sha256": "ef46c992...12d3", "needs_review": false, ...}
```

La herramienta `python -m mlops.trazar --log <log.jsonl> [--request-id ID | --ultima]` recorre la cadena y su salida para este ejemplo está en `docs/evidencia_mlops/trazabilidad_ejemplo.txt`.

### Ejemplo con el log del servidor de producción

El servidor de Juan Pablo registró en su `logs/predictions.jsonl` las tres peticiones de la prueba por el túnel ([evidencia_mlops/logs_produccion_jp.jsonl](evidencia_mlops/logs_produccion_jp.jsonl)). La línea `request_id` 92bb3645-7d95-4cc3-8f01-784544701d95 es la **falsa alarma**: DEFECTO con confianza 0.3606 y `needs_review: true`. `mlops.trazar` la lleva hasta el mismo modelo (`human-v1`, MLflow `pc12-detector` v1 `champion`, puntero DVC `9d31a3c3...`) y encuentra que su `image_sha256` es el de `samples/falla_01.jpg` ([evidencia_mlops/trazabilidad_produccion.txt](evidencia_mlops/trazabilidad_produccion.txt)). Es decir: un veredicto real de producción, en otra máquina, se rastrea hasta el archivo exacto de pesos y la foto que lo produjo.

## La cadena, eslabón por eslabón

| # | Eslabón | Qué dice en el ejemplo | De dónde sale |
|---|---|---|---|
| 1 | Línea del log (C5) | `request_id` 409dbed3-..., DEFECTO, 0.7101 | `logs/predictions.jsonl` |
| 2 | `model_version` y `data_version` | `human-v1`; hash de sesión `7cf2f18e...` | campos de la línea, copiados de la model card al responder |
| 3 | Model card | SHA256 `d50b9db3...cf557`, umbral 0.20, banda de revisión [0.20, 0.45] | `model/model_card.json` |
| 4 | MLflow | corrida `human-v1` (`4e3dc36c...`), registro `pc12-detector` v1, alias `champion` | MLflow local; copia en `evidencia_mlops/mlflow_registro.json` |
| 5 | Git + DVC | etiqueta `model-human-v1` y puntero `model/weights/model.onnx.dvc` (md5 `9d31a3c3...`) | git |
| 6 | Pesos | `dvc pull` trae `model.onnx`; su SHA256 debe ser el de la model card | carpeta compartida de OneDrive (ver [versionado.md](versionado.md)) |
| 7 | Misma imagen | `image_sha256` coincide con `samples/defecto_01.jpg` | el log guarda el hash de la foto, no la foto |
| 8 | Mismo veredicto | misma imagen + mismo modelo = DEFECTO 0.7101 | `curl` a la API |

Para reproducir:

```
git checkout model-human-v1
dvc pull
# levantar la API con PREDICTOR=real (README: "Reproducir desde cero")
curl -u USUARIO:CLAVE -F "file=@samples/defecto_01.jpg" http://127.0.0.1:8000/predict
```

La reproducibilidad entre máquinas se comprobó: los veredictos y confianzas del modelo real a través del túnel público coinciden con los de una ejecución local (ver [evidencia_mlops/prueba_extremo_a_extremo.md](evidencia_mlops/prueba_extremo_a_extremo.md)).

## Qué NO es trazable todavía

- **Las fotos originales** están en la máquina de Elena y no están en DVC (pueden ser confidenciales; falta autorización). Se puede rastrear el modelo, pero no se puede reconstruir el conjunto de entrenamiento desde el repo.
- **`data_version` es un hash de sesión** que genera la herramienta de revisión de Elena: identifica una sesión de etiquetado, no una versión de datos en DVC. Cuando los datos estén en DVC, `data_version` debe apuntar al commit/etiqueta de esos datos.
- **MLflow es local** (sqlite en la máquina de David): no hay servidor compartido; por eso el repo guarda una copia de evidencia. Las 6 corridas exploratorias son un registro retroactivo con datos distintos entre sí.
- **La foto de una petición real no se guarda**: solo su SHA256. Para reproducir un veredicto real hay que pedir la foto a quien la envió.
- La etiqueta `model-human-v1` y el flujo de OneDrive para `dvc pull` aún no han sido probados por otros compañeros.
