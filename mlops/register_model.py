"""Registra retroactivamente el modelo human-v1 en MLflow (local).

Elena entrenó el modelo; aquí solo anotamos lo que ya está en las evidencias
del repo. No se vuelve a entrenar nada.

Uso (desde la raíz del repo, con el venv de MLOps):
    python mlops/register_model.py
    python mlops/register_model.py --tracking-uri sqlite:///otra.db

Es idempotente: si ya existe una versión con el mismo model_sha256, solo la
reporta y no crea nada nuevo.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
EXPERIMENTO = "pc12-deteccion-defectos"
MODELO = "pc12-detector"
ALIAS = "champion"
ESTADO = "prototipo – no apto para producción"
NOTA_RETRO = (
    "Registro retroactivo: cada experimento usó fotos/etiquetas distintas, "
    "por eso no es una comparación limpia."
)

# Tabla de docs/modelo_vision.md (mAP50 de su propia validación, en %).
EXPLORATORIOS = [
    ("YOLOv8n inicial", 0.371),
    ("YOLO11n inicial", 0.617),
    ("YOLO11s inicial", 0.236),
    ("YOLO11n ROI V2", 0.7),
    ("YOLO11n ROI V3", 2.22),
    ("YOLO11n ROI V4", 0.0135),
]

# Parámetros de entrenamiento descritos en docs/modelo_vision.md.
PARAMS_ENTRENAMIENTO = {
    "arquitectura": "yolo11n",
    "epochs": 40,
    "imgsz": 960,
    "batch": 4,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "seed": 42,
    "pretrained": True,
    "gpu": "RTX 4070 Laptop",
    "ultralytics": "8.4.226",
    "pytorch": "2.7.1+cu126",
}


def uri_por_defecto():
    """Store local fuera de OneDrive (sqlite no debe vivir en carpeta sincronizada)."""
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    base = Path.home() / ".mlflow-pc12"
    base.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + (base / "mlflow.db").as_posix()


def carpeta_artefactos():
    base = Path.home() / ".mlflow-pc12" / "artifacts"
    base.mkdir(parents=True, exist_ok=True)
    return base.as_uri()


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def leer_md5_dvc(ruta_dvc):
    m = re.search(r"md5:\s*([0-9a-f]{32})", ruta_dvc.read_text(encoding="utf-8"))
    return m.group(1) if m else "desconocido"


def limpiar(nombre):
    """metrics/mAP50(B) -> val_map50 ; train/box_loss -> train_box_loss."""
    fijos = {
        "metrics/precision(B)": "val_precision",
        "metrics/recall(B)": "val_recall",
        "metrics/mAP50(B)": "val_map50",
        "metrics/mAP50-95(B)": "val_map50_95",
    }
    if nombre in fijos:
        return fijos[nombre]
    return re.sub(r"[^0-9a-zA-Z_]+", "_", nombre).strip("_")


def leer_csv(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def buscar_version(client, sha):
    for v in client.search_model_versions(f"name='{MODELO}'"):
        if v.tags.get("model_sha256") == sha:
            return v
    return None


def registrar_exploratorios(client, exp_id):
    existentes = {
        r.data.tags.get("mlflow.runName")
        for r in client.search_runs([exp_id], "tags.retroactivo = 'true'", max_results=500)
    }
    ids = {}
    for nombre, pct in EXPLORATORIOS:
        if nombre in existentes:
            continue
        with mlflow.start_run(experiment_id=exp_id, run_name=nombre) as run:
            mlflow.log_metric("val_map50", pct / 100)  # fracción, no porcentaje
            mlflow.set_tags({"retroactivo": "true", "tipo": "exploratorio", "nota": NOTA_RETRO})
            ids[nombre] = run.info.run_id
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracking-uri", default=None, help="por defecto: sqlite en ~/.mlflow-pc12")
    ap.add_argument("--model-path", default=str(RAIZ / "model" / "weights" / "model.onnx"))
    args = ap.parse_args()

    tarjeta_ruta = RAIZ / "model" / "model_card.json"
    tarjeta = json.loads(tarjeta_ruta.read_text(encoding="utf-8"))
    sha_esperado = tarjeta["metrics"]["test"]["model_sha256"]
    modelo = Path(args.model_path)
    dvc_file = RAIZ / "model" / "weights" / "model.onnx.dvc"
    if not modelo.exists():
        sys.exit(f"No existe {modelo}. Ejecuta 'dvc pull' primero.")
    sha = sha256(modelo)
    if sha != sha_esperado:
        sys.exit(f"SHA256 del modelo ({sha}) no coincide con la model card ({sha_esperado}).")

    uri = args.tracking_uri or uri_por_defecto()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    existente = buscar_version(client, sha)
    if existente is not None:
        print(f"Ya registrado: {MODELO} versión {existente.version} (sha256 {sha[:12]}...). Nada que hacer.")
        return

    exp = client.get_experiment_by_name(EXPERIMENTO)
    if exp is None:
        exp_id = client.create_experiment(EXPERIMENTO, artifact_location=carpeta_artefactos())
    else:
        exp_id = exp.experiment_id

    ids_explor = registrar_exploratorios(client, exp_id)

    val = tarjeta["metrics"]["validation"]
    test = tarjeta["metrics"]["test"]["metrics"]
    md5 = leer_md5_dvc(dvc_file) if dvc_file.exists() else "desconocido"
    tags = {
        "model_version": tarjeta["model_version"],
        "data_version": tarjeta["data_version"],
        "model_sha256": sha,
        "dvc_md5": md5,
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "retroactivo": "true",
        "estado": ESTADO,
        "nota": NOTA_RETRO,
    }
    params = dict(PARAMS_ENTRENAMIENTO)
    params.update(
        {
            "threshold": tarjeta["threshold"],
            "nms_iou": tarjeta["nms_iou"],
            "review_band": json.dumps(tarjeta["review_band"]),
            "modo": tarjeta["mode"],
            "service_version": tarjeta["service_version"],
        }
    )

    with mlflow.start_run(experiment_id=exp_id, run_name=tarjeta["model_version"]) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)

        # Curvas por época (entrenamiento.csv)
        filas = leer_csv(RAIZ / "docs" / "evidencia_pc12" / "entrenamiento.csv")
        for fila in filas:
            paso = int(float(fila["epoch"]))
            for col, valor in fila.items():
                if col == "epoch" or valor in (None, ""):
                    continue
                mlflow.log_metric(limpiar(col), float(valor), step=paso)

        # Métricas finales: validación y test (model card)
        mlflow.log_metric("final_val_map50", val["map50"])
        mlflow.log_metric("final_val_map50_95", val["map50_95"])
        for k in ("TP", "FP", "TN", "FN"):
            mlflow.log_metric(f"val_{k}", val[k])
            mlflow.log_metric(f"test_{k}", test[k])
        mlflow.log_metric("test_image_precision", test["image_precision"])
        mlflow.log_metric("test_image_recall", test["image_recall"])
        mlflow.log_metric("test_image_F2", test["image_F2"])
        mlflow.log_metric("test_accuracy", test["accuracy"])
        mlflow.log_metric("test_fpr", test["FP"] / (test["FP"] + test["TN"]))
        mlflow.log_metric("test_median_api_inference_ms", tarjeta["metrics"]["test"]["median_api_inference_ms"])

        # Artefactos de evidencia
        mlflow.log_artifact(str(tarjeta_ruta), "evidencia")
        if dvc_file.exists():
            mlflow.log_artifact(str(dvc_file), "evidencia")
        for nombre in ("umbrales.csv", "entrenamiento.csv"):
            mlflow.log_artifact(str(RAIZ / "docs" / "evidencia_pc12" / nombre), "evidencia")
        mlflow.log_artifact(str(modelo), "modelo")
        run_id = run.info.run_id

    # Registry: el .onnx ya está como artefacto del run (MLflow 3 exige crear
    # la versión a mano cuando el modelo no se guardó con log_model).
    try:
        client.create_registered_model(MODELO)
    except mlflow.exceptions.MlflowException:
        pass  # ya existía
    fuente = f"{client.get_run(run_id).info.artifact_uri}/modelo/{modelo.name}"
    version = client.create_model_version(MODELO, fuente, run_id=run_id)
    client.set_registered_model_alias(MODELO, ALIAS, version.version)
    for k, v in (("model_sha256", sha), ("data_version", tarjeta["data_version"]), ("estado", ESTADO)):
        client.set_model_version_tag(MODELO, version.version, k, v)

    evidencia = {
        "nota": "Copia de evidencia: MLflow corre local, así que el repo guarda este resumen.",
        "tracking_uri": "local (sqlite en ~/.mlflow-pc12)",
        "experiment_name": EXPERIMENTO,
        "experiment_id": exp_id,
        "run_id_human_v1": run_id,
        "run_ids_exploratorios": ids_explor,
        "registered_model": MODELO,
        "model_version": version.version,
        "alias": {ALIAS: version.version},
        "tags": tags,
        "metricas_clave": {
            "val_map50": val["map50"],
            "val_map50_95": val["map50_95"],
            "test_image_recall": test["image_recall"],
            "test_image_precision": test["image_precision"],
            "test_fpr": test["FP"] / (test["FP"] + test["TN"]),
        },
    }
    salida = RAIZ / "docs" / "evidencia_mlops" / "mlflow_registro.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(evidencia, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Registrado {MODELO} v{version.version} alias '{ALIAS}' (run {run_id}).")
    print(f"Evidencia: {salida}")


if __name__ == "__main__":
    main()
