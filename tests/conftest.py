"""Configuración común de las pruebas.

Las variables de entorno se fijan ANTES de importar service.app, porque la app
lee PREDICTOR y LOG_PATH en el momento del import.
"""
import json
import os
import pathlib
import tempfile

# Predictor falso, credenciales desechables y log en una carpeta temporal (no ensucia logs/).
os.environ["PREDICTOR"] = "dummy"
os.environ["API_USER"] = "test_user"
os.environ["API_PASS"] = "test_pass"
_LOG = pathlib.Path(tempfile.mkdtemp(prefix="pc12_tests_")) / "predictions.jsonl"
os.environ["LOG_PATH"] = str(_LOG)

import pytest  # noqa: E402  (debe ir después de fijar las variables)
from fastapi.testclient import TestClient  # noqa: E402

from service.app import app  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture(scope="session")
def auth():
    return (os.environ["API_USER"], os.environ["API_PASS"])


@pytest.fixture(scope="session")
def log_path():
    return _LOG


@pytest.fixture(scope="session")
def card():
    return json.loads((RAIZ / "model" / "model_card.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def samples():
    """Imágenes de demostración del repo (samples/*.jpg)."""
    return sorted((RAIZ / "samples").glob("*.jpg"))
