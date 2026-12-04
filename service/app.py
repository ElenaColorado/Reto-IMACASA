import hashlib
import io
import json
import os
import secrets
import time
import uuid
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, ImageOps, UnidentifiedImageError

from model.loader import get_predictor, load_model_card

app = FastAPI(title="IMACASA · Inspección PC12", version="1.0.0")
security = HTTPBasic()  # sin credenciales -> 401 automático
PREDICTOR, CARD = get_predictor(), load_model_card()
LOG = os.getenv("LOG_PATH", "logs/predictions.jsonl")


def auth(c: HTTPBasicCredentials = Depends(security)):
    user = os.environ.get("API_USER", "")
    pwd = os.environ.get("API_PASS", "")
    ok_user = secrets.compare_digest(c.username.encode(), user.encode())
    ok_pass = secrets.compare_digest(c.password.encode(), pwd.encode())
    if not (user and pwd and ok_user and ok_pass):
        raise HTTPException(
            401, "Credenciales inválidas", headers={"WWW-Authenticate": "Basic"}
        )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info", dependencies=[Depends(auth)])
def info():
    return {
        "team": CARD["team"],
        "station": CARD["station"],
        "version": CARD["service_version"],
        "mode": CARD["mode"],
        "model": CARD["model_name"],
        "model_version": CARD["model_version"],
        "data_version": CARD["data_version"],
        "predictor": os.getenv("PREDICTOR", "dummy"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict", dependencies=[Depends(auth)])
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "El archivo no es una imagen válida")

    t0 = time.perf_counter()
    out = PREDICTOR.predict(img)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    mode = CARD["mode"]
    resp = {
        "verdict": out["verdict"],
        "confidence": round(float(out["confidence"]), 4),
        "mode": mode,
        "image_size": list(img.size),
        "inference_ms": ms,
    }
    if mode in ("b", "c"):
        dets = out.get("detections", [])
        if mode == "b":  # en modo b la API quita el label
            dets = [{k: v for k, v in d.items() if k != "label"} for d in dets]
        resp["detections"] = dets

    lo, hi = CARD.get("review_band", [0.4, 0.6])
    os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "request_id": str(uuid.uuid4()),
                    "station": CARD["station"],
                    "model_version": CARD["model_version"],
                    "data_version": CARD["data_version"],
                    "verdict": resp["verdict"],
                    "confidence": resp["confidence"],
                    "n_detections": len(out.get("detections", [])),
                    "inference_ms": ms,
                    "image_sha256": hashlib.sha256(raw).hexdigest(),
                    "needs_review": lo <= resp["confidence"] <= hi,
                }
            )
            + "\n"
        )
    return resp