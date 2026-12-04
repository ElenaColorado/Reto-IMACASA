"""Revisión básica de model/model_card.json."""
import re

CLAVES = {"team", "station", "service_version", "mode", "model_name", "model_version",
          "data_version", "classes", "threshold", "review_band", "metrics", "limitations"}


def test_claves_requeridas(card):
    assert CLAVES <= set(card)


def test_modo_valido(card):
    assert card["mode"] in ("a", "b", "c")


def test_umbral_entre_0_y_1(card):
    assert 0 <= card["threshold"] <= 1


def test_banda_de_revision(card):
    lo, hi = card["review_band"]
    assert 0 <= lo <= hi <= 1


def test_clases(card):
    assert card["classes"] == ["OK", "DEFECTO"]


def test_sha256_validos(card):
    """Cualquier hash declarado debe tener 64 caracteres hexadecimales."""
    hashes = [card["metrics"]["test"]["model_sha256"], card["data_version"].split("session-sha256:")[-1]]
    for h in hashes:
        assert re.fullmatch(r"[0-9a-f]{64}", h), f"hash inválido: {h}"
