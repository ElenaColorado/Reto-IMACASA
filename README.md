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

