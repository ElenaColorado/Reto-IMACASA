"""Regresión del modelo real sobre las imágenes de demostración.

El modelo (.onnx) no está en el repo, así que en CI esta prueba se omite.
Para correrla en local:  $env:MODEL_PATH = "ruta\\a\\model.onnx"; pytest tests/test_predictor_real.py
"""
import os
import pathlib

import pytest
from PIL import Image

RAIZ = pathlib.Path(__file__).resolve().parent.parent
MODELO = pathlib.Path(os.getenv("MODEL_PATH", RAIZ / "model" / "weights" / "model.onnx"))

pytestmark = pytest.mark.skipif(
    not MODELO.exists(),
    reason=f"No existe el modelo real en {MODELO}; define MODEL_PATH para correr esta prueba.",
)


@pytest.fixture(scope="module")
def predictor():
    from model.predictor_human import HumanPredictor

    return HumanPredictor(str(MODELO))


def predecir(predictor, nombre):
    with Image.open(RAIZ / "samples" / nombre) as im:
        return predictor.predict(im.convert("RGB"))


def test_ok_01(predictor):
    assert predecir(predictor, "ok_01.jpg")["verdict"] == "OK"


def test_defecto_01(predictor):
    out = predecir(predictor, "defecto_01.jpg")
    assert out["verdict"] == "DEFECTO"
    assert len(out["detections"]) >= 1


def test_falla_01(predictor):
    # falla_01 es un machete bueno que human-v1 marca como DEFECTO (falsa alarma conocida).
    # Debe caer en la banda de revisión (confianza <= 0.45) para que lo revise una persona.
    out = predecir(predictor, "falla_01.jpg")
    assert out["verdict"] == "DEFECTO"
    assert out["confidence"] <= 0.45
