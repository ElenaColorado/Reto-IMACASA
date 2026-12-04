"""Los JSON de ejemplo (tests/fixtures) deben cumplir el contrato PredictResponse."""
import json
import pathlib

import pytest

from service.schemas import PredictResponse

FIXTURES = sorted((pathlib.Path(__file__).parent / "fixtures").glob("*.json"))


def test_hay_fixtures():
    assert len(FIXTURES) >= 2


@pytest.mark.parametrize("ruta", FIXTURES, ids=lambda p: p.name)
def test_fixture_valida(ruta):
    PredictResponse.model_validate(json.loads(ruta.read_text(encoding="utf-8")))
