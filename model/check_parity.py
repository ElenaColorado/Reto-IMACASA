from pathlib import Path
from importlib.metadata import version, metadata

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from model.predictor import RealPredictor, letterbox, decode

pt = YOLO("runs/pc12/yolo11n_30ep/weights/best.pt")
pt_model = pt.model.cpu().float().eval()

onnx = RealPredictor(
    "runs/pc12/smoke.onnx",
    threshold=0.005
)

for name in ["IMG_2266.jpg", "IMG_2760.jpg"]:
    path = Path("data/processed/images/val") / name

    with Image.open(path) as img:
        tensor, geom = letterbox(img, 640)

    with torch.inference_mode():
        raw_pt = pt_model(torch.from_numpy(tensor))

    if isinstance(raw_pt, (tuple, list)):
        raw_pt = raw_pt[0]

    raw_pt = raw_pt.detach().cpu().numpy()

    raw_onnx = onnx.session.run(
        None, {onnx.input_name: tensor}
    )[0]

    assert raw_pt.shape == raw_onnx.shape

    out_pt = decode(raw_pt, geom, 0.005)
    out_onnx = decode(raw_onnx, geom, 0.005)

    print(f"\nIMAGEN: {name}")
    print("Forma PT:", raw_pt.shape)
    print("Forma ONNX:", raw_onnx.shape)
    print("Diferencia maxima coordenadas:",
          np.abs(raw_pt[:, :4] - raw_onnx[:, :4]).max())
    print("Diferencia maxima scores:",
          np.abs(raw_pt[:, 4] - raw_onnx[:, 4]).max())
    print("Veredicto PT:", out_pt["verdict"])
    print("Veredicto ONNX:", out_onnx["verdict"])
    print("Cajas PT:", len(out_pt["detections"]))
    print("Cajas ONNX:", len(out_onnx["detections"]))

print("\nDEPENDENCIAS INSTALADAS")

for pkg in ["numpy", "onnxruntime", "pillow", "fastapi",
            "uvicorn", "pydantic", "ultralytics", "torch"]:
    print(pkg, version(pkg),
          "| Python:", metadata(pkg).get("Requires-Python"))

