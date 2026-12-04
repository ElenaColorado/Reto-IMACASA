"""Contrato de la API: auth, respuestas, errores y línea de log (C5)."""
import hashlib
import json
import pathlib

import pytest
from PIL import Image, ImageOps

from service.schemas import PredictResponse

RAIZ = pathlib.Path(__file__).resolve().parent.parent
MUESTRAS = sorted((RAIZ / "samples").glob("*.jpg"))
CLAVES_LOG = {
    "timestamp", "request_id", "station", "model_version", "data_version",
    "verdict", "confidence", "n_detections", "inference_ms", "image_sha256",
    "needs_review",
}


def subir(client, auth, ruta):
    with open(ruta, "rb") as f:
        return client.post("/predict", auth=auth, files={"file": (ruta.name, f, "image/jpeg")})


def test_hay_muestras():
    # Los 3 casos de demostración: OK, DEFECTO y falsa alarma del modelo.
    nombres = {p.name for p in MUESTRAS}
    assert {"ok_01.jpg", "defecto_01.jpg", "falla_01.jpg"} <= nombres


# ---------- /health e /info ----------

def test_health_sin_auth(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_sin_auth_401(client):
    r = client.get("/info")
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Basic"


def test_info_clave_incorrecta_401(client, auth):
    r = client.get("/info", auth=(auth[0], "otra_clave"))
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Basic"


def test_info_ok(client, auth, card):
    r = client.get("/info", auth=auth)
    assert r.status_code == 200
    d = r.json()
    assert set(d) == {"team", "station", "version", "mode", "model", "model_version",
                      "data_version", "predictor", "timestamp"}
    assert d["team"] == card["team"]
    assert d["station"] == card["station"]
    assert d["version"] == card["service_version"]
    assert d["mode"] == card["mode"]
    assert d["model"] == card["model_name"]
    assert d["model_version"] == card["model_version"]
    assert d["data_version"] == card["data_version"]
    assert d["predictor"] == "dummy"


def test_sin_credenciales_configuradas_rechaza_todo(client, monkeypatch):
    """Fail-closed: si el servidor no tiene API_USER/API_PASS, nadie entra (ni con vacío)."""
    monkeypatch.setenv("API_USER", "")
    monkeypatch.setenv("API_PASS", "")
    assert client.get("/info", auth=("", "")).status_code == 401
    assert client.get("/info", auth=("test_user", "test_pass")).status_code == 401


# ---------- /predict ----------

def test_predict_sin_auth_401(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"abc", "image/jpeg")})
    assert r.status_code == 401


@pytest.mark.parametrize("ruta", MUESTRAS, ids=lambda p: p.name)
def test_predict_muestras(client, auth, card, ruta):
    r = subir(client, auth, ruta)
    assert r.status_code == 200
    cuerpo = r.json()
    resp = PredictResponse.model_validate(cuerpo)  # valida tipos y rangos

    with Image.open(ruta) as im:
        tam = list(ImageOps.exif_transpose(im).size)
    assert resp.image_size == tam
    assert resp.mode == card["mode"]

    if card["mode"] == "b":
        assert resp.detections is not None
        assert all("label" not in d for d in cuerpo["detections"])  # modo b sin label
    # DEFECTO <=> al menos una detección
    assert (resp.verdict == "DEFECTO") == bool(resp.detections)


def test_predict_no_imagen_400(client, auth):
    r = client.post("/predict", auth=auth, files={"file": ("a.txt", b"no soy imagen", "text/plain")})
    assert r.status_code == 400


def test_predict_sin_archivo_422(client, auth):
    assert client.post("/predict", auth=auth).status_code == 422


# ---------- Log C5 ----------

def test_linea_de_log(client, auth, card, log_path):
    ruta = MUESTRAS[0]
    antes = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.exists() else 0
    r = subir(client, auth, ruta)
    assert r.status_code == 200
    lineas = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == antes + 1  # una línea por predicción

    reg = json.loads(lineas[-1])
    assert set(reg) == CLAVES_LOG
    assert reg["image_sha256"] == hashlib.sha256(ruta.read_bytes()).hexdigest()
    assert reg["model_version"] == card["model_version"]
    assert reg["data_version"] == card["data_version"]
    assert reg["station"] == card["station"]
    assert reg["verdict"] == r.json()["verdict"]
    assert reg["n_detections"] == len(r.json()["detections"])
    lo, hi = card["review_band"]
    assert reg["needs_review"] == (lo <= reg["confidence"] <= hi)
