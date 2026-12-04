"""Generador de logs de producción SIMULADOS (no son datos reales).

Sirve SOLO para probar y demostrar mlops/monitor.py antes de tener tráfico
real. Produce un JSONL con exactamente las claves del contrato C5.

Qué simula (números inventados, razonables para este modelo):
  - Días antes de --deriva-desde: ~12% DEFECTO, confianza OK casi siempre
    0.95-1.0 (algunas 0.80-0.95), confianza DEFECTO entre 0.20 y 0.80,
    latencia ~ N(320, 25) ms.
  - Desde --deriva-desde: cambio de iluminación en la estación. Más falsas
    alarmas (~30% DEFECTO), confianzas OK más bajas, latencia +10%.

Uso:
    python -m mlops.fake_logs --dias 14 --por-dia 45 --semilla 42 \
        --deriva-desde 8 --salida docs/evidencia_mlops/logs_simulados.jsonl
"""

import argparse
import json
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARD = RAIZ / "model" / "model_card.json"
INICIO = datetime(2026, 1, 5, 8, 0, 0, tzinfo=timezone.utc)  # fecha fija (reproducible)
CLAVES = (
    "timestamp", "request_id", "station", "model_version", "data_version",
    "verdict", "confidence", "n_detections", "inference_ms", "image_sha256",
    "needs_review",
)


def generar(dias=14, por_dia=45, semilla=42, deriva_desde=8, card=None):
    """Devuelve la lista de registros SIMULADOS (dicts con las claves C5)."""
    card = card or json.loads(CARD.read_text(encoding="utf-8"))
    lo, hi = card.get("review_band", [0.4, 0.6])
    registros = []
    for dia in range(1, dias + 1):
        rng = random.Random(semilla * 1000 + dia)  # un flujo por día: estable y reproducible
        deriva = deriva_desde is not None and dia >= deriva_desde
        p_defecto = 0.30 if deriva else 0.12
        p_ok_alto = 0.55 if deriva else 0.92  # OK con confianza 0.95-1.0
        t0 = INICIO + timedelta(days=dia - 1)
        segundos = sorted(rng.uniform(0, 8 * 3600) for _ in range(por_dia))
        # Para que el demo sea estable, el nº de DEFECTO del día varía poco
        # alrededor de p*n (una simulación binomial pura sería muy ruidosa con n=45).
        n_def = max(0, round(p_defecto * por_dia) + rng.randint(-1, 1))
        es_def = [True] * n_def + [False] * (por_dia - n_def)
        rng.shuffle(es_def)
        for seg, es_defecto in zip(segundos, es_def):
            if es_defecto:
                verdict = "DEFECTO"
                moda = 0.28 if deriva else 0.40
                conf = rng.triangular(0.20, 0.80, moda)
                n_det = rng.randint(1, 3)
            else:
                verdict = "OK"
                if rng.random() < p_ok_alto:
                    conf = rng.uniform(0.95, 1.0)
                else:
                    conf = rng.uniform(0.80, 0.95)
                n_det = 0
            conf = round(conf, 4)
            ms = rng.gauss(320, 25) * (1.10 if deriva else 1.0)
            ms = round(min(max(ms, 150.0), 800.0), 1)
            registros.append({
                "timestamp": (t0 + timedelta(seconds=seg)).isoformat(),
                "request_id": str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                "station": card["station"],
                "model_version": card["model_version"],
                "data_version": card["data_version"],
                "verdict": verdict,
                "confidence": conf,
                "n_detections": n_det,
                "inference_ms": ms,
                "image_sha256": f"{rng.getrandbits(256):064x}",
                "needs_review": lo <= conf <= hi,
            })
    return registros


def main(argv=None):
    p = argparse.ArgumentParser(description="Genera logs SIMULADOS de producción (contrato C5)")
    p.add_argument("--dias", type=int, default=14)
    p.add_argument("--por-dia", type=int, default=45)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--deriva-desde", type=int, default=8, help="día (1..N) donde empieza el cambio de luz")
    p.add_argument("--salida", default="docs/evidencia_mlops/logs_simulados.jsonl")
    a = p.parse_args(argv)
    regs = generar(a.dias, a.por_dia, a.semilla, a.deriva_desde)
    out = Path(a.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in regs:
            f.write(json.dumps(r) + "\n")
    print(f"SIMULADO: {len(regs)} registros escritos en {out}")


if __name__ == "__main__":
    main()
