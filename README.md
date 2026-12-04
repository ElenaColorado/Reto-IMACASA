## Servicio de inferencia PC12 (Entrega 2)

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
