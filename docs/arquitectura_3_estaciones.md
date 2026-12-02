# Arquitectura de 3 estaciones (PC08, PC10, PC12)

## Estaciones
| Estación | Proceso | Estado |
|---|---|---|
| PC08 | Enderezado | Diseñada (misma arquitectura), no implementada |
| PC10 | Montaje | Diseñada (misma arquitectura), no implementada |
| PC12 | Inyectado | Implementada y desplegada (esta entrega) |

## Principio
Una estación = un contenedor de inferencia propio. Las tres usan **el mismo contrato de API** (`GET /health`, `GET /info`, `POST /predict`) y el mismo formato de respuesta, de modo que la interfaz, las pruebas y el monitoreo no cambian de una estación a otra. Lo único que cambia por estación es el modelo, sus datos y su umbral.

## Qué es igual en las tres
- Contrato de API (C3) y formato de `model_card.json` (C4), que alimenta `/info`.
- Interfaz del predictor (C2): `predict(img) -> {verdict, confidence, detections}`.
- Formato del registro de predicciones (C5), con el campo `station` en cada línea (PC08, PC10 o PC12).
- Autenticación HTTP Basic en `/info` y `/predict`, y `/health` sin autenticación.
- Imagen Docker base y `docker-compose`: una entrada de servicio por estación.

## Qué es distinto por estación
- Modelo y versión (`model_name`, `model_version`), versión de datos (`data_version`) y umbral (`threshold`, `review_band`).
- Defectos que detecta, propios del proceso (enderezado, montaje o inyectado).
- Puerto interno y nombre del servicio en el compose.

## Servicios compartidos (diseño)
- **Almacenamiento central de registros:** los registros JSONL de las tres estaciones se envían a un mismo lugar y se distinguen por el campo `station`.
- **Registro de modelos (MLflow):** un modelo registrado por estación, con su versión y métricas; el servicio carga la versión marcada como activa.
- **Monitoreo:** tablero único con latencia, tasa de DEFECTO y casos en revisión, filtrable por estación.
- **Despliegue blue/green:** el mismo procedimiento para cada estación (ver `docs/blue_green.md`).

## Alcance de esta entrega
Solo **PC12 (Inyectado)** está implementada: API, contenedor, túnel público y pruebas de humo. PC08 y PC10 se describen como diseño: reutilizan la misma imagen y el mismo contrato, y añadir una estación consiste en agregar su modelo, su `model_card.json` y una entrada de servicio en el compose.