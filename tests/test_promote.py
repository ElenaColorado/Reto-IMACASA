"""Pruebas de mlops/promote.py (compuerta de promoción y alias MLflow)."""

import copy
import json
from pathlib import Path

import pytest

from mlops import promote

RAIZ = Path(__file__).resolve().parent.parent
CARD = json.loads((RAIZ / "model" / "model_card.json").read_text(encoding="utf-8"))
CRIT = json.loads((RAIZ / "mlops" / "criterios_promocion.json").read_text(encoding="utf-8"))
EJ = RAIZ / "mlops" / "ejemplos"


def _m(nombre):
    return promote.metricas_de_card(json.loads((EJ / nombre).read_text(encoding="utf-8")))


def test_metricas_se_derivan_de_conteos():
    m = promote.metricas_de_card(CARD)
    assert m["recall_defecto"] == pytest.approx(1.0)  # 5/(5+0)
    assert m["precision_defecto"] == pytest.approx(5 / 24)
    assert m["fpr"] == pytest.approx(19 / 37)
    assert m["latencia_ms"] == pytest.approx(344.75)
    assert m["map50"] is None  # el card solo trae map50 de validación


def test_card_sin_conteos_da_none():
    m = promote.metricas_de_card({"metrics": {}})
    assert all(v is None for v in m.values())


def test_compuerta_rechaza_human_v1():
    d = promote.decidir(promote.metricas_de_card(CARD), None, CRIT)
    assert not d.promover
    assert any("fpr" in r for r in d.razones)


def test_challenger_mejor_promueve():
    d = promote.decidir(_m("challenger_hipotetico_mejor.json"), promote.metricas_de_card(CARD), CRIT)
    assert d.promover, d.razones


def test_challenger_peor_rechaza_por_recall():
    d = promote.decidir(_m("challenger_hipotetico_peor.json"), promote.metricas_de_card(CARD), CRIT)
    assert not d.promover
    assert any("recall_defecto" in r for r in d.razones)


def test_metrica_faltante_rechaza():
    ch = _m("challenger_hipotetico_mejor.json")
    ch["map50"] = None
    d = promote.decidir(ch, None, CRIT)
    assert not d.promover
    assert any("Falta" in r for r in d.razones)


def test_cli_codigos_de_salida(capsys):
    mejor = str(EJ / "challenger_hipotetico_mejor.json")
    peor = str(EJ / "challenger_hipotetico_peor.json")
    assert promote.main(["--challenger", mejor]) == 0
    assert promote.main(["--challenger", peor]) == 1
    assert promote.main(["--challenger", "no_existe.json"]) == 2
    assert "DECISION: PROMOVER" in capsys.readouterr().out


def test_mlflow_alias_promocion_y_rollback(tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model("pc12-test")
    for _ in range(2):  # dos versiones sin artefacto real (solo metadatos)
        client.create_model_version("pc12-test", source="file:///tmp/modelo-falso")
    client.set_registered_model_alias("pc12-test", "champion", "1")

    previa, nueva = promote.aplicar_promocion(client, "pc12-test", 2)
    assert (previa, nueva) == (1, 2)
    assert int(client.get_model_version_by_alias("pc12-test", "champion").version) == 2
    assert int(client.get_model_version_by_alias("pc12-test", "previous").version) == 1

    era, ahora = promote.hacer_rollback(client, "pc12-test")
    assert (era, ahora) == (2, 1)
    assert int(client.get_model_version_by_alias("pc12-test", "champion").version) == 1


def test_rollback_sin_previous_falla(tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    uri = "sqlite:///" + (tmp_path / "m.db").as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model("x")
    with pytest.raises(RuntimeError):
        promote.hacer_rollback(client, "x")


def test_decidir_no_modifica_entradas():
    ch = promote.metricas_de_card(CARD)
    antes = copy.deepcopy(ch)
    promote.decidir(ch, ch, CRIT)
    assert ch == antes
