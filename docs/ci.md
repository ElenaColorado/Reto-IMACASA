# Integración continua (CI)

## Qué es
CI es un robot de GitHub (GitHub Actions) que, cada vez que alguien hace `push` a `main` o abre un Pull Request, corre automáticamente las revisiones del proyecto. Si algo se rompe, lo vemos antes de mezclar el código. La receta está en `.github/workflows/ci.yml`.

## Qué revisa

**Job `lint-test`** (Python 3.12, igual que el Dockerfile, con `PREDICTOR=dummy`):

| Paso | Qué revisa | Por qué |
|---|---|---|
| `ruff check .` | Errores de sintaxis, imports mal puestos, variables o imports sin usar, nombres sin definir | Atrapa bugs tontos sin ejecutar nada |
| `pytest -q` | Contrato de la API (auth, 200/400/401/422, forma de la respuesta, línea de log), los JSON de ejemplo y la `model_card.json` | Si alguien rompe el contrato, el CI se pone rojo |

La prueba `tests/test_predictor_real.py` usa el modelo real; como el `.onnx` no está en el repo, en CI se **omite** (aparece como `skipped`).

### ¿Por qué el CI usa el predictor falso (`dummy`)?

El predictor falso **solo se usa en el CI** (y para desarrollo sin modelo). El servicio real, el que atiende la URL pública, corre con `PREDICTOR=real` y el modelo de Elena. Razones:

1. **El modelo no está en GitHub.** Se versiona con DVC en una carpeta compartida del equipo; las máquinas de GitHub no tienen acceso a ella, y dárselo exigiría guardar credenciales como secretos.
2. **El CI revisa el contrato, no la calidad del modelo.** Autenticación, códigos 400/401/422, formato del JSON y línea del log son iguales con cualquier predictor, porque los define `service/app.py`.
3. **Rápido y predecible:** sin cargar el modelo, el CI termina en menos de 2 minutos.

El modelo real se verifica aparte: `tests/test_predictor_real.py` en local (OK, DEFECTO y la falsa alarma conocida) y la prueba por el túnel desde otra red (`docs/evidencia_mlops/prueba_extremo_a_extremo.md`).

**Job `docker`** (solo corre si `lint-test` pasó): construye la imagen, levanta el contenedor con credenciales desechables (no son secretos), espera a `/health`, corre `scripts/smoke_test.sh`, comprueba que una clave mala da 401 y un archivo que no es imagen da 400, y verifica que el `HEALTHCHECK` de Docker llegue a `healthy`. Si falla, imprime `docker logs`; al final siempre borra el contenedor.

## Por qué ruff está relajado solo en scripts de investigación
Ruff tiene reglas de **bugs** (errores reales) y de **estilo** (cómo se ve el código). Los scripts de entrenamiento de `model/` y `tools/` usan un estilo compacto (varias sentencias en una línea: E701/E702) que funciona bien; reescribirlos solo por estilo no aporta y es riesgoso. Por eso en `pyproject.toml` ignoramos **solo esas reglas de estilo** (más unos pocos imports sin usar) **archivo por archivo**. En `service/`, `tests/`, `mlops/`, `model/loader.py` y `model/dummy.py` no se ignora nada. Si agregas un script nuevo con ese estilo y el CI falla, formatéalo o añade su línea en `pyproject.toml` con un comentario.

## Cómo correrlo en local (PowerShell, desde la raíz del repo)
```powershell
python -m venv .venv            # solo la primera vez (la carpeta .venv no se sube a git)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

ruff check .                    # lint
pytest -q                       # pruebas (el modelo real se omite)

# Con el modelo real (opcional):
$env:MODEL_PATH = "C:\ruta\a\model.onnx"
pytest -q tests/test_predictor_real.py
```
Smoke test contra un servidor local (Git Bash): levanta `uvicorn service.app:app --port 8000` con `API_USER` y `API_PASS` definidos y corre `bash scripts/smoke_test.sh http://127.0.0.1:8000 usuario:clave`.

## Cómo leer una X roja
1. En GitHub abre la pestaña **Actions** (o la X roja junto al commit/PR) y entra a la ejecución fallida.
2. Mira qué job falló (`Lint y pruebas` o `Build Docker y smoke test`) y abre el paso marcado en rojo.
3. Lee las últimas líneas del paso: ruff indica `archivo:línea:columna` y el código de la regla; pytest muestra el test que falló y el `assert`.
4. Reproduce el mismo comando en local, corrige, haz `push` otra vez: el CI vuelve a correr solo.
