"""Pruebas de mlops/monitor.py y mlops/fake_logs.py (datos SIMULADOS)."""

import json
import random

import pytest

from mlops import fake_logs, monitor

C5 = {
    "timestamp", "request_id", "station", "model_version", "data_version",
    "verdict", "confidence", "n_detections", "inference_ms", "image_sha256",
    "needs_review",
}


def test_psi_cero_con_datos_identicos():
    rng = random.Random(1)
    x = [rng.random() for _ in range(500)]
    assert monitor.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_grande_con_datos_desplazados():
    rng = random.Random(1)
    ref = [rng.uniform(0.8, 1.0) for _ in range(500)]
    act = [rng.uniform(0.2, 0.8) for _ in range(500)]
    assert monitor.psi(ref, act) > 0.2


def test_fake_logs_deterministas_y_con_claves_c5():
    a = fake_logs.generar(dias=3, por_dia=10, semilla=7)
    b = fake_logs.generar(dias=3, por_dia=10, semilla=7)
    c = fake_logs.generar(dias=3, por_dia=10, semilla=8)
    assert a == b
    assert a != c
    assert len(a) == 30
    for r in a:
        assert set(r) == C5
        json.dumps(r)  # serializable


def test_fake_logs_needs_review_sigue_la_banda():
    lo, hi = fake_logs.json.loads(fake_logs.CARD.read_text(encoding="utf-8"))["review_band"]
    for r in fake_logs.generar(dias=2, por_dia=30):
        assert r["needs_review"] == (lo <= r["confidence"] <= hi)


@pytest.fixture(scope="module")
def log_simulado():
    return fake_logs.generar(dias=14, por_dia=45, semilla=42, deriva_desde=8)


def test_agregacion_por_dia_cuenta_bien(log_simulado):
    filas, _, _ = monitor.analizar(log_simulado, ref_dias=7)
    assert len(filas) == 14
    assert all(f["n"] == 45 for f in filas)
    assert sum(f["n"] for f in filas) == len(log_simulado)


def test_sin_alertas_en_referencia_y_con_alertas_tras_la_deriva(log_simulado):
    _, _, alertas = monitor.analizar(log_simulado, ref_dias=7)
    assert [a for a in alertas if a["idx"] <= 7] == []
    assert any(a["idx"] == 8 and a["nivel"] == "ALERTA" for a in alertas)
    assert {a["idx"] for a in alertas if a["nivel"] == "ALERTA"} >= set(range(8, 15))


def test_cli_sin_figura_funciona(tmp_path, log_simulado):
    ruta = tmp_path / "log.jsonl"
    ruta.write_text("\n".join(json.dumps(r) for r in log_simulado), encoding="utf-8")
    assert monitor.main(["--log", str(ruta), "--resumen", str(tmp_path / "r.md")]) == 0
    assert (tmp_path / "r.md").exists()
    assert monitor.main(["--log", str(tmp_path / "no_existe.jsonl")]) == 2


def test_cli_dibuja_figura(tmp_path, log_simulado):
    pytest.importorskip("matplotlib")
    ruta = tmp_path / "log.jsonl"
    ruta.write_text("\n".join(json.dumps(r) for r in log_simulado), encoding="utf-8")
    fig = tmp_path / "fig.png"
    assert monitor.main(["--log", str(ruta), "--figura", str(fig)]) == 0
    assert fig.stat().st_size > 10_000
