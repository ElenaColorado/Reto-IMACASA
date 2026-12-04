"""Compuerta de promoción champion/challenger (offline).

Decide si un modelo nuevo (challenger) puede reemplazar al actual (champion):
  1) compuerta absoluta: el challenger cumple los mínimos de producción;
  2) no regresión: el challenger no empeora al champion.
Los límites viven en mlops/criterios_promocion.json y son PROPUESTAS
que IMACASA QA debe aprobar.

Uso básico:
    python -m mlops.promote --challenger nuevo.json
    python -m mlops.promote --challenger nuevo.json --solo-compuerta

Código de salida: 0 = PROMOVER, 1 = RECHAZAR, 2 = error.

Modo MLflow opcional (alias del Model Registry):
    python -m mlops.promote --challenger nuevo.json --mlflow \
        --modelo pc12-detector --version-challenger 2 --aplicar
    python -m mlops.promote --mlflow --modelo pc12-detector --rollback
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARD_POR_DEFECTO = RAIZ / "model" / "model_card.json"
CRITERIOS_POR_DEFECTO = Path(__file__).resolve().parent / "criterios_promocion.json"

# Metricas que usamos (nombre -> descripcion corta).
METRICAS = ("recall_defecto", "precision_defecto", "fpr", "map50", "latencia_ms")


@dataclass
class Decision:
    promover: bool
    filas: list = field(default_factory=list)  # dicts: criterio, valor, limite, ok
    razones: list = field(default_factory=list)  # textos de rechazo


def _mostrar(ruta):
    """Ruta corta para imprimir (relativa al repo si se puede)."""
    try:
        return Path(ruta).resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        return str(ruta)


def _div(a, b):
    return a / b if b else None


def metricas_de_card(card):
    """Saca las métricas de test de una model card. Falta algo -> None."""
    test = (card.get("metrics") or {}).get("test") or {}
    m = test.get("metrics") or {}
    tp, fp, tn, fn = (m.get(k) for k in ("TP", "FP", "TN", "FN"))
    tiene_conteos = None not in (tp, fp, tn, fn)
    # map50: solo el de test (el de validacion no sirve para comparar en el golden set)
    map50 = m.get("map50", test.get("map50"))
    latencia = test.get("p95_api_inference_ms", test.get("median_api_inference_ms"))
    return {
        "recall_defecto": _div(tp, tp + fn) if tiene_conteos else None,
        "precision_defecto": _div(tp, tp + fp) if tiene_conteos else None,
        "fpr": _div(fp, fp + tn) if tiene_conteos else None,
        "map50": map50,
        "latencia_ms": latencia,
    }


def _fmt(x):
    if x is None:
        return "N/D"
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def decidir(challenger, champion, criterios):
    """Aplica compuerta absoluta y (si hay champion) no regresión."""
    filas, razones = [], []

    def agregar(nombre, valor, limite, ok, razon):
        filas.append({"criterio": nombre, "valor": valor, "limite": limite, "ok": ok})
        if ok is False:
            razones.append(razon)

    for met, reglas in criterios.get("compuerta_absoluta", {}).items():
        v = challenger.get(met)
        for tipo, lim in reglas.items():
            op = ">=" if tipo == "min" else "<="
            nombre = f"[compuerta] {met}"
            limite = f"{op} {lim}"
            if v is None:
                agregar(nombre, v, limite, False, f"Falta la métrica {met} en el challenger (se rechaza por prudencia).")
                continue
            ok = v >= lim if tipo == "min" else v <= lim
            agregar(nombre, v, limite, ok, f"{met}={_fmt(v)} no cumple {limite}.")

    if champion is not None:
        for met, reglas in criterios.get("no_regresion", {}).items():
            v, c = challenger.get(met), champion.get(met)
            for tipo, delta in reglas.items():
                nombre = f"[vs champion] {met}"
                if c is None:
                    # Sin dato del champion no se puede comparar; la compuerta
                    # absoluta ya protege. Se deja constancia (ok=None).
                    filas.append({"criterio": nombre, "valor": v, "limite": "champion sin dato", "ok": None})
                    continue
                if tipo == "delta_min":
                    limite_num, op = c + delta, ">="
                else:
                    limite_num, op = c + delta, "<="
                limite = f"{op} {limite_num:.4f} (champion {_fmt(c)})"
                if v is None:
                    agregar(nombre, v, limite, False, f"Falta la métrica {met} en el challenger (se rechaza por prudencia).")
                    continue
                ok = v >= limite_num - 1e-12 if tipo == "delta_min" else v <= limite_num + 1e-12
                agregar(nombre, v, limite, ok, f"{met}={_fmt(v)} empeora al champion ({_fmt(c)}); límite {op} {limite_num:.4f}.")

    return Decision(promover=not razones, filas=filas, razones=razones)


def tabla_texto(decision):
    """Tabla de texto simple (criterio, valor, límite, resultado)."""
    filas = [("criterio", "valor", "límite", "resultado")]
    for f in decision.filas:
        res = "N/A" if f["ok"] is None else ("OK" if f["ok"] else "FALLA")
        filas.append((f["criterio"], _fmt(f["valor"]), str(f["limite"]), res))
    anchos = [max(len(r[i]) for r in filas) for i in range(4)]
    out = []
    for i, r in enumerate(filas):
        out.append("  ".join(c.ljust(anchos[j]) for j, c in enumerate(r)).rstrip())
        if i == 0:
            out.append("  ".join("-" * a for a in anchos))
    return "\n".join(out)


# ---------------------------------------------------------------- MLflow
def uri_por_defecto():
    return "sqlite:///" + (Path.home() / ".mlflow-pc12" / "mlflow.db").as_posix()


def _version_de_alias(client, modelo, alias):
    try:
        return int(client.get_model_version_by_alias(modelo, alias).version)
    except Exception:  # alias inexistente
        return None


def aplicar_promocion(client, modelo, version_challenger):
    """previous <- champion actual; champion <- challenger. Devuelve (previa, nueva)."""
    actual = _version_de_alias(client, modelo, "champion")
    if actual is not None:
        client.set_registered_model_alias(modelo, "previous", str(actual))
    client.set_registered_model_alias(modelo, "champion", str(version_challenger))
    return actual, int(version_challenger)


def hacer_rollback(client, modelo):
    """champion <- version marcada como previous. Devuelve (era_champion, ahora_champion)."""
    previa = _version_de_alias(client, modelo, "previous")
    if previa is None:
        raise RuntimeError("No existe el alias 'previous': no hay a qué versión volver.")
    era = _version_de_alias(client, modelo, "champion")
    client.set_registered_model_alias(modelo, "champion", str(previa))
    return era, previa


def _cliente_mlflow(uri):
    from mlflow.tracking import MlflowClient  # import perezoso

    return MlflowClient(tracking_uri=uri, registry_uri=uri)


# ------------------------------------------------------------------- CLI
def _leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Compuerta de promoción champion/challenger")
    p.add_argument("--challenger", help="model card JSON del challenger")
    p.add_argument("--champion", default=str(CARD_POR_DEFECTO), help="model card del champion")
    p.add_argument("--criterios", default=str(CRITERIOS_POR_DEFECTO))
    p.add_argument("--solo-compuerta", action="store_true", help="no comparar contra champion")
    p.add_argument("--mlflow", action="store_true", help="usar alias del Model Registry")
    p.add_argument("--modelo", default="pc12-detector")
    p.add_argument("--version-challenger", type=int)
    p.add_argument("--aplicar", action="store_true", help="mover alias si la decisión es PROMOVER")
    p.add_argument("--rollback", action="store_true", help="champion vuelve a la versión 'previous'")
    p.add_argument("--tracking-uri", default=None)
    a = p.parse_args(argv)

    try:
        if a.rollback:
            if not a.mlflow:
                print("--rollback requiere --mlflow", file=sys.stderr)
                return 2
            uri = a.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or uri_por_defecto()
            era, ahora = hacer_rollback(_cliente_mlflow(uri), a.modelo)
            print(f"ROLLBACK hecho: champion v{era} -> v{ahora} (modelo {a.modelo}).")
            print("Recuerda volver el proxy a blue (docs/blue_green.md).")
            return 0

        if not a.challenger:
            print("Falta --challenger", file=sys.stderr)
            return 2
        criterios = _leer_json(a.criterios)
        challenger = metricas_de_card(_leer_json(a.challenger))
        champion = None if a.solo_compuerta else metricas_de_card(_leer_json(a.champion))
        if a.mlflow and a.aplicar and a.version_challenger is None:
            print("--aplicar requiere --version-challenger", file=sys.stderr)
            return 2

        d = decidir(challenger, champion, criterios)
        print(f"Challenger: {_mostrar(a.challenger)}")
        print("Champion:   " + ("(solo compuerta absoluta)" if champion is None else _mostrar(a.champion)))
        print(f"Criterios:  {_mostrar(a.criterios)}  (PROPUESTA, pendiente de aprobación de QA)\n")
        print(tabla_texto(d))
        print()
        if d.promover:
            print("DECISION: PROMOVER")
        else:
            print("DECISION: RECHAZAR")
            for r in d.razones:
                print(f"  - {r}")

        if a.mlflow and a.aplicar:
            if d.promover:
                uri = a.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or uri_por_defecto()
                previa, nueva = aplicar_promocion(_cliente_mlflow(uri), a.modelo, a.version_challenger)
                print(f"MLflow: previous=v{previa}, champion=v{nueva} (modelo {a.modelo}).")
            else:
                print("MLflow: no se movieron alias (la decisión fue RECHAZAR).")
        return 0 if d.promover else 1
    except Exception as e:  # error de uso o de lectura
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
