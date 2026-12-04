## Servicio de inferencia PC12 (Entrega 2)

[![CI](https://github.com/ElenaColorado/Reto-IMACASA/actions/workflows/ci.yml/badge.svg)](https://github.com/ElenaColorado/Reto-IMACASA/actions/workflows/ci.yml)

API de inspección de machetes (estación PC12 Inyectado). Contratos en `docs/contratos.md`.

| Endpoint | Auth | Entrada | Salida |
|---|---|---|---|
| `GET /health` | No | — | `200 {"status":"ok"}` |
| `GET /info` | HTTP Basic | — | `200` con equipo, estación, versión, modo, modelo y hora; `401` sin credenciales |
| `POST /predict` | HTTP Basic | multipart, campo `file` (imagen) | `200` con `verdict`, `confidence`, `mode`, `image_size`, `inference_ms` (y `detections` en modos b y c); `400` si no es imagen; `401` sin credenciales |

### Cómo levantarlo

1. Copiar `.env.example` a `.env` y llenar `API_USER`, `API_PASS`, `NGROK_AUTHTOKEN` y `NGROK_DOMAIN`. El `.env` nunca se sube a git.
2. Con Docker Desktop abierto: `docker compose up --build api`.
3. Probar: `.\scripts\smoke_test.ps1` (local) o `.\scripts\smoke_test.ps1 -BaseUrl https://<dominio>` (túnel).

Para desarrollo sin Docker: `uvicorn service.app:app --env-file .env --port 8001`.

`PREDICTOR=dummy` usa un predictor falso (decide por brillo); `PREDICTOR=real` carga el modelo entregado por el equipo de modelo.

### Interfaz (UI)

- Con Docker: abre `http://localhost:8501`.
- El inicio de sesión usa las credenciales `API_USER` y `API_PASS` configuradas en `.env`.
- Desarrollo local:

```powershell
cd ui
npm install
npm run dev
```

La interfaz de desarrollo se abre en `http://localhost:5173` y redirige `/api` a `http://localhost:8000`.

<!-- PC12-MODEL-START -->
## Modelo PC12: modalidad B (human-v1)

- [Modelo, experimentos, métricas y limitaciones](docs/modelo_vision.md)
- [Estimación de datos para producción](docs/estimacion_datos.md)
- [Evidencias de evaluación](docs/evidencia_pc12/)
- YOLO11n ONNX, 960 px, umbral 0.20. Demo local verificada, **no apto para producción**: test provisional 54.76% accuracy, 20.83% precisión de imagen y 0% recall de cajas.
- Requiere `model/weights/model.onnx` por DVC o transferencia autorizada y `PREDICTOR=real`. No incluir secretos en Git. Estado del túnel, DVC y CI/CD: verificar con responsables del equipo.
<!-- PC12-MODEL-END -->

### Pruebas y CI

Cada `push` a `main` y cada Pull Request corre el CI de GitHub Actions: lint con `ruff`, pruebas con `pytest` (predictor dummy) y build de Docker con smoke test. Detalles en [docs/ci.md](docs/ci.md).

```powershell
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest -q
```

### Reproducir desde cero

1. Clonar el repositorio y entrar a la carpeta.
2. Copiar `.env.example` a `.env` y llenar los valores (`API_USER`, `API_PASS`, `PREDICTOR=real`, y los de ngrok si se usa el túnel). El `.env` no se sube a git.
3. Obtener el modelo `model/weights/model.onnx` (no está en git):
   - **Con DVC:** `pip install -r mlops/requirements.txt`, configurar el remoto compartido en tu máquina como indica [docs/versionado.md](docs/versionado.md) (`dvc remote add --local -d pc12 "<ruta a PC12-DVC-remote>"`) y correr `dvc pull`.
   - **O** pedir el archivo al equipo por transferencia autorizada. En ambos casos su SHA256 debe coincidir con `model/model_card.json`.
4. Levantar el servicio: `docker compose up --build -d`.
5. Probar: `.\scripts\smoke_test.ps1` (PowerShell) o `bash scripts/smoke_test.sh http://127.0.0.1:8000 usuario:clave`.

La primera petición tarda unos 10 s (carga del modelo); las siguientes, cerca de 0,4 s. Conviene enviar una petición de calentamiento antes de una demostración.

### MLOps

- [CI (GitHub Actions)](docs/ci.md) · [Versionado con DVC y MLflow](docs/versionado.md) · [Política de reentrenamiento, promoción y monitoreo](docs/retrain_policy.md) · [Trazabilidad de un veredicto](docs/trazabilidad.md) · [Evidencias](docs/evidencia_mlops/)

```powershell
pip install -r requirements.txt -r requirements-dev.txt -r mlops/requirements.txt
python -m mlops.promote --challenger model/model_card.json --solo-compuerta      # compuerta de promoción
python -m mlops.monitor --log logs/predictions.jsonl                              # monitoreo del log
python -m mlops.trazar --log logs/predictions.jsonl --ultima                      # trazabilidad
```

Los umbrales de promoción y monitoreo son propuestas pendientes de aprobación de QA.

*Herramientas de apoyo: se utilizó Claude Code para revisar errores, corregir código y estructurar archivos.*
