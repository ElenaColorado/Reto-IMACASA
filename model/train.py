
"""Entrenamiento de detectores de defectos IMACASA PC12."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from ultralytics import YOLO


# Rutas del proyecto
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "pc12.yaml"
RUNS = ROOT / "runs" / "pc12"

# Modelos candidatos
MODELS = {
    "yolov8n": "yolov8n.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
}


def train_model(model_name, epochs=30, batch=8, imgsz=640):
    """Entrena un modelo con el dataset de IMACASA."""

    if not DATASET.exists():
        raise FileNotFoundError("No se encontro data/pc12.yaml")

    device = 0 if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 60)
    print("IMACASA - PC12 INYECTADO")
    print("=" * 60)
    print(f"Modelo: {model_name}")
    print(f"Dataset: {DATASET}")
    print(f"Epocas: {epochs}")
    print(f"Batch size: {batch}")
    print(f"Resolucion: {imgsz}")
    print(f"Dispositivo: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Verificar que existan imagenes antes de entrenar
    for split in ("train", "val"):
        folder = ROOT / "data" / "processed" / "images" / split

        images = [
            p for p in folder.glob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]

        if not images:
            raise RuntimeError(
                f"No hay imagenes disponibles en {folder}"
            )

        print(f"Imagenes {split}: {len(images)}")

    # Cargar pesos preentrenados
    weights = ROOT / MODELS[model_name]
    model = YOLO(str(weights))

    start = perf_counter()

    # Entrenamiento
    results = model.train(
        data=str(DATASET),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        seed=42,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        patience=epochs,
        pretrained=True,
        project=str(RUNS),
        name=f"{model_name}_{epochs}ep",
        exist_ok=False,
        plots=True,
        save=True,
        verbose=True,

        # Aumentacion de datos
        degrees=10.0,
        translate=0.05,
        scale=0.1,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.01,
        hsv_s=0.2,
        hsv_v=0.2,
        mosaic=0.0,
        mixup=0.0,
    )

    elapsed = perf_counter() - start

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO FINALIZADO")
    print("=" * 60)
    print(f"Modelo: {model_name}")
    print(f"Tiempo: {elapsed / 60:.2f} minutos")
    print(f"Resultados: {model.trainer.save_dir}")
    print(f"Mejores pesos: {model.trainer.best}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Entrenamiento IMACASA PC12"
    )

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="yolo11n",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)

    args = parser.parse_args()

    train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()
