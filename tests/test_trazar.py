"""Pruebas de mlops/trazar.py (sin MLflow, con archivos temporales)."""

import hashlib
import json

import pytest

from mlops import trazar


def _linea(i, sha="0" * 64):
    return {"request_id": f"id-{i}", "model_version": "human-v1", "data_version": "d",
            "verdict": "DEFECTO", "confidence": 0.71, "image_sha256": sha}


def _escribir(ruta, lineas):
    ruta.write_text("\n".join(json.dumps(x) for x in lineas) + "\n\n", encoding="utf-8")


def test_elegir_ultima_y_por_id(tmp_path):
    log = tmp_path / "log.jsonl"
    _escribir(log, [_linea(1), _linea(2), _linea(3)])
    lineas = trazar.leer_lineas(log)
    assert len(lineas) == 3
    assert trazar.elegir_linea(lineas)["request_id"] == "id-3"
    assert trazar.elegir_linea(lineas, "id-2")["request_id"] == "id-2"


def test_id_inexistente_y_log_vacio():
    with pytest.raises(ValueError):
        trazar.elegir_linea([_linea(1)], "no-existe")
    with pytest.raises(ValueError):
        trazar.elegir_linea([])


def test_json_invalido(tmp_path):
    log = tmp_path / "mal.jsonl"
    log.write_text("{no es json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        trazar.leer_lineas(log)


def test_md5_del_puntero(tmp_path):
    p = tmp_path / "m.dvc"
    p.write_text("outs:\n- md5: 9d31a3c3d252180a85a0d4eb53b42ec3\n  size: 1\n", encoding="utf-8")
    assert trazar.leer_md5_dvc(p) == "9d31a3c3d252180a85a0d4eb53b42ec3"
    assert trazar.leer_md5_dvc(tmp_path / "no.dvc") is None


def test_verificar_pesos(tmp_path):
    f = tmp_path / "model.onnx"
    f.write_bytes(b"pesos de prueba")
    sha = hashlib.sha256(b"pesos de prueba").hexdigest()
    assert trazar.verificar_pesos(f, sha) == ("coincide", sha)
    assert trazar.verificar_pesos(f, "x")[0] == "NO coincide"
    assert trazar.verificar_pesos(tmp_path / "no.onnx", sha) == ("ausente", None)


def test_buscar_muestra(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"AAA")
    (tmp_path / "b.jpg").write_bytes(b"BBB")
    assert trazar.buscar_muestra(hashlib.sha256(b"BBB").hexdigest(), tmp_path) == "b.jpg"
    assert trazar.buscar_muestra("0" * 64, tmp_path) is None
    assert trazar.buscar_muestra("0" * 64, tmp_path / "nada") is None


def test_comandos_mencionan_etiqueta_y_foto():
    cmds = "\n".join(trazar.comandos_reproduccion("human-v1", _linea(1), "defecto_01.jpg"))
    assert "git checkout model-human-v1" in cmds
    assert "dvc pull" in cmds
    assert "PREDICTOR=real" in cmds
    assert "samples/defecto_01.jpg" in cmds


def test_informe_sin_mlflow_ni_pesos():
    tarjeta = {"model_version": "human-v1", "model_name": "N", "threshold": 0.2,
               "review_band": [0.2, 0.45], "data_version": "d",
               "metrics": {"test": {"model_sha256": "abc"}}}
    texto = trazar.construir_informe(_linea(1), tarjeta, "m" * 32, "ausente", None,
                                     None, None, "mlflow no está instalado")
    assert "abc" in texto and "ausente" in texto
    assert "omitido: mlflow no está instalado" in texto
    assert "no coincide con ningún archivo" in texto


def test_main_con_log_falso(tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    _escribir(log, [_linea(1)])
    codigo = trazar.main(["--log", str(log), "--tracking-uri",
                          "sqlite:///" + (tmp_path / "no.db").as_posix()])
    assert codigo == 0
    assert "id-1" in capsys.readouterr().out
    assert trazar.main(["--log", str(log), "--request-id", "zzz"]) == 2
