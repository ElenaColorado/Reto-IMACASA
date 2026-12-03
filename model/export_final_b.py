import shutil
from pathlib import Path

import onnxruntime as ort
from ultralytics import YOLO

root = Path.cwd()
runs = root / "runs/pc12"
out = runs / "final_b"
out.mkdir(parents=True, exist_ok=True)

models = [
    (
        "detector",
        runs / "yolo11n_v3_roi/weights/best.pt",
        640
    ),
    (
        "classifier",
        runs / "yolo11n_cls_roi/weights/best.pt",
        384
    )
]

for name, weights, size in models:
    assert weights.is_file(), weights

    model = YOLO(str(weights))

    exported = model.export(
        format="onnx",
        imgsz=size,
        opset=17,
        dynamic=False,
        simplify=False,
        device="cpu"
    )

    target = out / f"{name}.onnx"
    shutil.copy2(exported, target)

    session = ort.InferenceSession(
        str(target),
        providers=["CPUExecutionProvider"]
    )

    print(f"\n===== {name.upper()} =====")
    print("Archivo:", target)
    print("Clases:", model.names)
    print("Entrada:", session.get_inputs()[0].shape)
    print("Salida:", session.get_outputs()[0].shape)
    print("Tamano MB:", round(target.stat().st_size / 1e6, 2))
    print("ONNX RUNTIME: OK")

print("\nEXPORTACION DE AMBOS MODELOS: OK")
