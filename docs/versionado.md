# Versionado del modelo (DVC + MLflow)

Guía corta para el equipo PC12. Objetivo: saber siempre **qué modelo es, con qué datos se hizo y dónde está el archivo**.

## 1. Qué se versiona y dónde

| Qué | Dónde | Herramienta |
|---|---|---|
| Código, documentación y el puntero `model/weights/model.onnx.dvc` | Git (GitHub) | git |
| El archivo `model.onnx` (10,9 MB) | Carpeta compartida de OneDrive (`PC12-DVC-remote`) | DVC |
| Corridas (parámetros, métricas por época, artefactos) y el registro de modelos con el alias `champion` | MLflow **local** de quien lo ejecute | MLflow |

Idea clave: git no guarda archivos pesados. Guarda un archivito de texto (`.dvc`) con el hash del modelo; DVC usa ese hash para traer el archivo correcto desde la carpeta compartida.

## 2. Por qué no DagsHub (limitación)

El plan original era DagsHub (remoto DVC + MLflow en la nube), pero el registro en DagsHub está cerrado. Decisión del equipo:

- El remoto de DVC es una carpeta de OneDrive institucional compartida con el equipo.
- MLflow corre en la máquina local; no hay servidor compartido.

Limitaciones honestas: el registro de MLflow vive solo en la PC de quien lo ejecutó (por eso el repo guarda una copia de evidencia en `docs/evidencia_mlops/mlflow_registro.json`), la carpeta de OneDrive no tiene control de accesos fino ni historial de quién subió qué, y no es apta para datos confidenciales sin autorización.

## 3. Cómo obtener el modelo (compañeros)

1. Pedir acceso a la carpeta `PC12-DVC-remote` (la comparte David). En OneDrive web → **Compartido** → la carpeta → **"Agregar acceso directo a Mis archivos"**. Luego, en el Explorador, clic derecho sobre la carpeta → **"Mantener siempre en este dispositivo"**.
2. Copiar la ruta de esa carpeta: ábrela en el Explorador y copia la barra de direcciones (algo como `C:\Users\<tu usuario>\OneDrive - KEY INSTITUTE\PC12-DVC-remote`).
3. Instalar solo DVC (no hace falta MLflow): `pip install dvc==3.67.1`.
4. Desde la carpeta del repo, configurar el remoto **solo en tu máquina** (`--local` no se sube a git) y traer el modelo:
   ```
   python -m dvc remote add --local -d pc12 "<la ruta que copiaste>"
   python -m dvc pull
   ```
   El modelo queda en `model/weights/model.onnx`.
5. Comprobar: `Get-FileHash model/weights/model.onnx` debe dar el SHA256 de `model/model_card.json` (empieza con `D50B9DB3`).
6. Correrlo: copiar `.env.example` a `.env` con `PREDICTOR=real`, luego `docker compose up --build -d api` (solo la API, sin túnel) y `.\scripts\smoke_test.ps1`.

Recomendado: guardar la caché de DVC fuera de OneDrive con `dvc cache dir --local "<carpeta fuera de OneDrive>"`.

## 4. Cómo versionar un modelo nuevo

```
dvc add model/weights/model.onnx          # actualiza el .dvc con el nuevo hash
git add model/weights/model.onnx.dvc model/model_card.json
git commit -m "model: human-v2"
dvc push                                   # sube el archivo a la carpeta compartida
git tag model-human-v2                     # la etiqueta usa la model_version
git push --tags
```

Después, registrar la corrida en MLflow (ver `mlops/register_model.py`, que sirve de ejemplo) y mover el alias `champion` **solo** si el modelo cumple los criterios de promoción.

## 5. Abrir la interfaz de MLflow

Desde PowerShell, en la raíz del repo:

```powershell
C:\Users\da888\.venvs\pc12-mlops\Scripts\mlflow.exe ui --backend-store-uri "sqlite:///C:/Users/da888/.mlflow-pc12/mlflow.db" --port 5000
```

Luego abrir <http://127.0.0.1:5000>. En el experimento `pc12-deteccion-defectos` está la corrida `human-v1` y, en *Models*, `pc12-detector` con el alias `champion`. (En otra máquina cambia `da888` por tu usuario; el almacén vive fuera de OneDrive a propósito, porque sqlite no debe estar en una carpeta sincronizada.)

El registro retroactivo se hizo con `python mlops/register_model.py` (idempotente: si el modelo ya está registrado, solo lo informa).

## 6. Fotos originales (más adelante)

Las fotos están en la máquina de Elena y pueden ser confidenciales. **No** se versionan sin autorización. Si se autoriza: `dvc add data/raw`, commit del `.dvc` y `dvc push` a un remoto aprobado. Hasta entonces, `data_version` en la model card (un hash de la sesión) es la referencia de los datos.

## 7. Los dos hashes

| Hash | De dónde sale | Para qué sirve |
|---|---|---|
| **SHA256** (`d50b9db3...cf557`) | `model/model_card.json` | Identidad del modelo: la API y la evidencia lo citan. Lo calculó Elena al exportar. |
| **MD5** (`9d31a3c3d252180a85a0d4eb53b42ec3`) | `model/weights/model.onnx.dvc` | Dirección interna de DVC para encontrar el archivo en la caché y el remoto. |

Son dos huellas del **mismo archivo**: si el SHA256 coincide con la model card, el archivo es el correcto. MLflow guarda ambos como tags (`model_sha256`, `dvc_md5`).
