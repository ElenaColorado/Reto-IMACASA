"""Trazabilidad de un veredicto: de una línea del log a modelo, datos y comandos.

Dada una línea del log de producción (contrato C5) imprime la cadena:
línea -> model_version / data_version -> model card -> puntero DVC y SHA256 del
.onnx local -> corrida y versión registrada en MLflow -> foto de samples/ (si
la hay) -> comandos para reproducir el veredicto.

Uso (desde la raíz del repo):
    python -m mlops.trazar --log logs/predictions.jsonl --ultima
    python -m mlops.trazar --log logs/predictions.jsonl --request-id <ID>
    python -m mlops.trazar --log X.jsonl --ultima --tracking-uri sqlite:///otra.db

MLflow es opcional: si no está instalado o no existe el almacén, se omite ese
paso con un aviso y el resto de la cadena se imprime igual.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
TARJETA = RAIZ / "model" / "model_card.json"
PUNTERO_DVC = RAIZ / "model" / "weights" / "model.onnx.dvc"
PESOS = RAIZ / "model" / "weights" / "model.onnx"
MUESTRAS = RAIZ / "samples"
EXPERIMENTO = "pc12-deteccion-defectos"
MODELO_REGISTRADO = "pc12-detector"


def leer_lineas(ruta):
    """Lee el JSONL; ignora líneas vacías."""
    lineas = []
    with open(ruta, encoding="utf-8") as f:
        for n, texto in enumerate(f, 1):
            if texto.strip():
                try:
                    lineas.append(json.loads(texto))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{ruta}: línea {n} no es JSON válido ({e})")
    return lineas


def elegir_linea(lineas, request_id=None):
    """Devuelve la línea con ese request_id, o la última si no se da."""
    if not lineas:
        raise ValueError("el log no tiene registros")
    if request_id is None:
        return lineas[-1]
    for linea in lineas:
        if linea.get("request_id") == request_id:
            return linea
    raise ValueError(f"no hay ningún registro con request_id={request_id}")


def sha256_archivo(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_md5_dvc(ruta):
    """Saca el md5 del puntero .dvc (texto YAML simple). None si no existe."""
    ruta = Path(ruta)
    if not ruta.exists():
        return None
    m = re.search(r"md5:\s*([0-9a-f]{32})", ruta.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def verificar_pesos(ruta, sha_esperado):
    """('ausente'|'coincide'|'NO coincide', sha_calculado_o_None)."""
    ruta = Path(ruta)
    if not ruta.exists():
        return "ausente", None
    sha = sha256_archivo(ruta)
    return ("coincide" if sha == sha_esperado else "NO coincide"), sha


def buscar_muestra(sha, carpeta=MUESTRAS):
    """Nombre del archivo de la carpeta cuyo SHA256 es `sha`, o None."""
    carpeta = Path(carpeta)
    if not carpeta.is_dir():
        return None
    for ruta in sorted(carpeta.iterdir()):
        if ruta.is_file() and sha256_archivo(ruta) == sha:
            return ruta.name
    return None


def tracking_uri_por_defecto():
    return "sqlite:///" + (Path.home() / ".mlflow-pc12" / "mlflow.db").as_posix()


def buscar_mlflow(model_version, tracking_uri):
    """Corrida y versión del registro para ese model_version.

    Devuelve (info_dict, None) o (None, motivo) si se omite.
    """
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError:
        return None, "mlflow no está instalado (pip install -r mlops/requirements.txt)"
    if tracking_uri.startswith("sqlite:///"):
        db = tracking_uri[len("sqlite:///"):]
        if not Path(db).exists():
            return None, f"no existe el almacén de MLflow en {db}"
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        exp = client.get_experiment_by_name(EXPERIMENTO)
        if exp is None:
            return None, f"no existe el experimento {EXPERIMENTO}"
        corridas = client.search_runs(
            [exp.experiment_id], f"tags.model_version = '{model_version}'", max_results=1
        )
        if not corridas:
            return None, f"no hay corrida con model_version={model_version}"
        run = corridas[0]
        info = {"run_id": run.info.run_id, "run_name": run.info.run_name,
                "experimento": EXPERIMENTO, "version_registro": None, "alias": []}
        alias = client.get_registered_model(MODELO_REGISTRADO).aliases  # {alias: versión}
        for v in client.search_model_versions(f"name='{MODELO_REGISTRADO}'"):
            if v.run_id == run.info.run_id:
                info["version_registro"] = v.version
                info["alias"] = sorted(a for a, n in alias.items() if str(n) == str(v.version))
        return info, None
    except Exception as e:  # almacén ilegible, versión incompatible, etc.
        return None, f"no se pudo consultar MLflow ({type(e).__name__}: {e})"


def comandos_reproduccion(model_version, linea, muestra=None):
    etiqueta = f"model-{model_version}"
    foto = f"samples/{muestra}" if muestra else "<la misma imagen>"
    return [
        f"git checkout {etiqueta}",
        "dvc pull   # trae model/weights/model.onnx (ver docs/versionado.md)",
        "PREDICTOR=real MODEL_PATH=model/weights/model.onnx API_USER=... API_PASS=... "
        "uvicorn service.app:app --port 8000",
        f'curl -u USUARIO:CLAVE -F "file=@{foto}" http://127.0.0.1:8000/predict',
        f"# Esperado: verdict={linea.get('verdict')}, confidence={linea.get('confidence')}",
    ]


def construir_informe(linea, tarjeta, md5_dvc, estado_pesos, sha_pesos, muestra,
                      mlflow_info, mlflow_motivo):
    """Texto de la cadena de trazabilidad (función pura, fácil de probar)."""
    mv = linea.get("model_version")
    sha_tarjeta = tarjeta.get("metrics", {}).get("test", {}).get("model_sha256")
    out = ["TRAZABILIDAD DE UN VEREDICTO", "=" * 28, ""]
    out.append("1. Línea del log (C5)")
    for k, v in linea.items():
        out.append(f"   {k}: {v}")
    out.append("")
    out.append("2. Versiones")
    out.append(f"   model_version: {mv}")
    out.append(f"   data_version:  {linea.get('data_version')}")
    out.append("")
    out.append("3. Model card (model/model_card.json)")
    if tarjeta.get("model_version") != mv:
        out.append(f"   AVISO: la tarjeta actual es {tarjeta.get('model_version')}, "
                   f"no {mv}; usa el commit/etiqueta de esa versión.")
    out.append(f"   model_name: {tarjeta.get('model_name')}")
    out.append(f"   model_sha256: {sha_tarjeta}")
    out.append(f"   umbral: {tarjeta.get('threshold')}  banda de revisión: {tarjeta.get('review_band')}")
    out.append(f"   data_version de la tarjeta {'coincide' if tarjeta.get('data_version') == linea.get('data_version') else 'NO coincide'} con el log")
    out.append("")
    out.append("4. Pesos (DVC)")
    out.append(f"   puntero model/weights/model.onnx.dvc -> md5: {md5_dvc or 'no encontrado'}")
    if estado_pesos == "ausente":
        out.append("   model/weights/model.onnx local: ausente (haz dvc pull)")
    else:
        out.append(f"   model/weights/model.onnx local: SHA256 {estado_pesos} con la tarjeta ({sha_pesos})")
    out.append("")
    out.append("5. MLflow")
    if mlflow_info:
        out.append(f"   experimento: {mlflow_info['experimento']}")
        out.append(f"   corrida: {mlflow_info['run_name']} ({mlflow_info['run_id']})")
        out.append(f"   registro: {MODELO_REGISTRADO} v{mlflow_info['version_registro']}, "
                   f"alias: {', '.join(mlflow_info['alias']) or 'ninguno'}")
    else:
        out.append(f"   omitido: {mlflow_motivo}")
    out.append("")
    out.append("6. Imagen")
    if muestra:
        out.append(f"   el image_sha256 coincide con samples/{muestra}")
    else:
        out.append("   el image_sha256 no coincide con ningún archivo de samples/ "
                   "(la foto original debe pedirse a quien la envió)")
    out.append("")
    out.append("7. Cómo reproducirlo")
    for c in comandos_reproduccion(mv, linea, muestra):
        out.append(f"   {c}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cadena de trazabilidad de un veredicto.")
    ap.add_argument("--log", required=True, help="JSONL del log de producción")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--request-id", help="request_id de la línea a trazar")
    g.add_argument("--ultima", action="store_true", help="usar la última línea (por defecto)")
    ap.add_argument("--tracking-uri",
                    default=os.getenv("MLFLOW_TRACKING_URI") or tracking_uri_por_defecto())
    args = ap.parse_args(argv)

    try:
        linea = elegir_linea(leer_lineas(args.log), args.request_id)
        tarjeta = json.loads(TARJETA.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    sha_tarjeta = tarjeta.get("metrics", {}).get("test", {}).get("model_sha256")
    estado, sha = verificar_pesos(PESOS, sha_tarjeta)
    muestra = buscar_muestra(linea.get("image_sha256"))
    info, motivo = buscar_mlflow(linea.get("model_version"), args.tracking_uri)
    print(construir_informe(linea, tarjeta, leer_md5_dvc(PUNTERO_DVC), estado, sha,
                            muestra, info, motivo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
