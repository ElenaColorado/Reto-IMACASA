import os
import tempfile
from pathlib import Path

os.environ["PREDICTOR"] = "dummy"
os.environ["API_USER"] = "smoke_test"
os.environ["API_PASS"] = "smoke_test_local"

from fastapi.testclient import TestClient
import service.app as api
from model.predictor import RealPredictor

api.PREDICTOR = RealPredictor(
    "runs/pc12/smoke.onnx",
    threshold=0.005
)

api.CARD = {
    **api.CARD,
    "mode": "b",
    "model_name": "YOLO11n-ONNX",
    "model_version": "smoke-v1",
    "data_version": "preliminar-v1",
    "threshold": 0.005
}

auth = ("smoke_test", "smoke_test_local")

with tempfile.TemporaryDirectory() as tmp:
    api.LOG = str(Path(tmp) / "predictions.jsonl")
    os.environ["PREDICTOR"] = "real"

    with TestClient(api.app) as client:

        r = client.get("/health")
        print("HEALTH:", r.status_code, r.json())
        assert r.status_code == 200

        r = client.get("/info")
        print("SIN AUTENTICACION:", r.status_code)
        assert r.status_code == 401

        r = client.get("/info", auth=auth)
        print("INFO:", r.status_code, r.json())
        assert r.status_code == 200
        assert r.json()["mode"] == "b"

        for name in ["IMG_2266.jpg", "IMG_2760.jpg"]:
            path = Path("data/processed/images/val") / name

            with path.open("rb") as f:
                r = client.post(
                    "/predict",
                    auth=auth,
                    files={"file": (name, f, "image/jpeg")}
                )

            print("\nIMAGEN:", name)
            print("STATUS:", r.status_code)

            assert r.status_code == 200
            out = r.json()

            print("VEREDICTO:", out["verdict"])
            print("CONFIANZA:", out["confidence"])
            print("CAJAS:", len(out["detections"]))
            print("INFERENCIA:", out["inference_ms"], "ms")

            assert out["mode"] == "b"
            assert 0 <= out["confidence"] <= 1
            assert all("label" not in d for d in out["detections"])

        r = client.post(
            "/predict",
            auth=auth,
            files={"file": ("invalid.txt", b"not an image", "text/plain")}
        )
        assert r.status_code == 400

    assert Path(api.LOG).exists()

print("\nAPI SMOKE TEST: OK")
