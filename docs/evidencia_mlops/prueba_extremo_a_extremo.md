# Prueba extremo a extremo por el túnel público

Verificación de que el servicio desplegado por Juan Pablo (Docker + ngrok con dominio fijo) responde con el **modelo real** desde fuera de la red donde corre.

- **Fecha y hora:** 2026-12-03, aprox. 22:47 (hora local).
- **Desde dónde:** red doméstica de David, distinta de la red donde corre el servicio.
- **Contra qué:** la URL pública del túnel de ngrok (dominio fijo) del servicio de JP, con `predictor: real` y `model_version: human-v1`.
- Las credenciales no se incluyen aquí.

| Petición | Resultado | Detalle |
|---|---|---|
| `GET /health` | **200** | `{"status":"ok"}` |
| `GET /info` sin credenciales | **401** | autenticación activa |
| `GET /info` con credenciales | **200** | `predictor: real`, `model_version: human-v1` |
| `POST /predict` con `samples/ok_01.jpg` | OK, confianza **0.9996**, 0 cajas | 9968 ms (primera petición: arranque en frío) |
| `POST /predict` con `samples/defecto_01.jpg` | DEFECTO, confianza **0.7101**, 2 cajas | 421 ms |
| `POST /predict` con `samples/falla_01.jpg` | DEFECTO, confianza **0.3606**, 1 caja | 448 ms; falsa alarma conocida de un machete bueno; cae en la banda de revisión, así que `needs_review` es verdadero |

## Registro en el servidor

El servidor de Juan Pablo escribió una línea C5 por cada predicción ([logs_produccion_jp.jsonl](logs_produccion_jp.jsonl)): mismos veredictos, confianzas y tiempos, y `image_sha256` idénticos a los de `samples/ok_01.jpg`, `defecto_01.jpg` y `falla_01.jpg`. Solo la falsa alarma (0.3606) quedó con `needs_review: true`.

## Qué demuestra

- El servicio es accesible desde otra red con autenticación (401 sin credenciales, 200 con ellas).
- Los veredictos y confianzas son **idénticos a los de una ejecución local** en la máquina de David: el resultado es reproducible entre máquinas.
- El caso `falla_01.jpg` muestra el comportamiento honesto del prototipo: se equivoca (falsa alarma) pero queda marcado para revisión humana.

## Recomendación: calentar antes de evaluar

La primera petición tardó casi 10 s (carga del modelo y primera inferencia). Antes de una demostración o evaluación, enviar una petición de calentamiento (por ejemplo `POST /predict` con `samples/ok_01.jpg`); las siguientes tardan cerca de 0,4 s.
