# Contratos del proyecto (C2 a C6)

Estos contratos no se cambian sin avisar al equipo.

## C2 · Interfaz del predictor (frontera API ↔ modelo)

```python
class Predictor:
    def predict(self, img: PIL.Image.Image) -> dict:
        """img viene en RGB. Devuelve:
        {
          "verdict": "OK" | "DEFECTO",
          "confidence": float,   # 0-1, confianza DEL VEREDICTO devuelto
          "detections": [ {"bbox": [x, y, w, h], "score": float, "label": str} ]
        }
        - bbox en píxeles de la imagen ORIGINAL (esquina sup-izq, ancho, alto)
        - modo a: detections = []
        - modo b: label puede ir; la API lo quita
        """
```

La API agrega `mode`, `image_size` e `inference_ms`. La variable de entorno `PREDICTOR=dummy|real` decide cuál se carga.

## C3 · Respuesta de `/predict`

```json
{ "verdict": "DEFECTO", "confidence": 0.87, "mode": "b",
  "detections": [ { "bbox": [412, 130, 96, 54], "score": 0.87 } ],
  "image_size": [1280, 720], "inference_ms": 34.6 }
```

- `detections` aparece solo en modos b y c.
- `label` aparece solo en modo c.
- En modo a, la clave `detections` no se incluye.

## C4 · `model/model_card.json` (de aquí sale `/info`)

```json
{ "team": "PC12-Inyectado", "station": "PC12", "service_version": "1.0.0",
  "mode": "a", "model_name": "mobilenetv3-pc12", "model_version": "v1",
  "data_version": "<md5 de data/raw.dvc o tag git>", "classes": ["OK", "DEFECTO"],
  "threshold": 0.5, "review_band": [0.4, 0.6],
  "metrics": { "recall_defecto": 0.0, "precision_defecto": 0.0, "n_test_machetes": 0 } }
```

## C5 · Log de predicciones (`logs/predictions.jsonl`, una línea por request)

```json
{"timestamp":"2026-12-03T15:04:05Z","request_id":"9f1c…","station":"PC12",
 "model_version":"v1","data_version":"a1b2c3","verdict":"DEFECTO","confidence":0.87,
 "n_detections":1,"inference_ms":34.6,"image_sha256":"e3b0…","needs_review":false}
```

`needs_review` es `true` cuando la confianza cae dentro de `review_band`: el caso dudoso va a revisión manual de QA.

## C6 · Datos y split

- Fotos: `data/raw/ok/*.jpg` y `data/raw/defecto/*.jpg`.
- Nombre de archivo: `M<machete>_<vista>_<n>.jpg`, por ejemplo `M007_caraA_01.jpg`.
- `data/splits.csv` tiene las columnas `imagen, machete_id, defecto, split`.
- El split se hace por machete físico, no por foto.
- Si se elige modo b, las etiquetas van en formato YOLO en `data/labels/`.

## Integración de las 3 estaciones

Cada request y cada línea de log lleva `station` (PC08, PC10 o PC12). Hay un contenedor de inferencia por estación, cada uno con su modelo, todos con el mismo contrato de API y el mismo esquema de log hacia un almacenamiento central. Se implementa PC12; PC08 y PC10 son réplicas del mismo patrón.