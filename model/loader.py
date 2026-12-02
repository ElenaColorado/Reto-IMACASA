import json
import os
import pathlib


def get_predictor():
    """PREDICTOR=dummy|real decide cuál se carga."""
    if os.getenv("PREDICTOR", "dummy") == "real":
        from model.predictor import RealPredictor  # lo entrega Elena

        return RealPredictor(os.getenv("MODEL_PATH", "model/weights/model.onnx"))
    from model.dummy import DummyPredictor

    return DummyPredictor()


def load_model_card():
    path = pathlib.Path(__file__).parent / "model_card.json"
    return json.loads(path.read_text(encoding="utf-8"))