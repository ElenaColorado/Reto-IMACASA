"""Monitoreo diario del log de producción (contrato C5).

Lee un JSONL (real: logs/predictions.jsonl, o el simulado de
mlops/fake_logs.py) y calcula por día: n, % DEFECTO, confianza media,
% needs_review, latencia p50/p95 y PSI de la confianza contra una
ventana de referencia (los primeros --ref-dias días).

PSI (Population Stability Index), por cada bin i:
    PSI = Σ (actual_i − ref_i) · ln(actual_i / ref_i)
Los bins son cuantiles de la referencia (--bins, 4 por defecto); se usa un
epsilon pequeño para evitar ln(0). Regla práctica: < 0.1 estable,
0.1-0.2 cambio moderado (aviso), > 0.2 cambio fuerte (alerta).

Alertas (baseline = ventana de referencia):
  - PSI > 0.2 (aviso si 0.1-0.2)
  - % needs_review > 2x baseline
  - % DEFECTO > 2x baseline
  - latencia p95 > 1.5x baseline

Uso:
    python -m mlops.monitor --log docs/evidencia_mlops/logs_simulados.jsonl \
        --ref-dias 7 --figura docs/figs/fig_monitoreo.png \
        --resumen docs/evidencia_mlops/monitor_resumen.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EPS = 1e-4
PSI_AVISO = 0.1
PSI_ALERTA = 0.2


def leer_log(ruta):
    """Lee el JSONL; ignora líneas vacías."""
    regs = []
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                regs.append(json.loads(linea))
    return regs


def psi(ref, actual, bins=4):
    """PSI entre dos muestras. Bins = cuantiles de la referencia."""
    ref = np.asarray(ref, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(ref) == 0 or len(actual) == 0:
        return float("nan")
    bordes = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    bordes[0], bordes[-1] = -np.inf, np.inf
    if len(bordes) < 3:  # referencia casi constante: un solo bin, PSI = 0
        return 0.0
    r = np.histogram(ref, bordes)[0] / len(ref)
    a = np.histogram(actual, bordes)[0] / len(actual)
    r, a = np.clip(r, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - r) * np.log(a / r)))


def _dia(reg):
    return reg["timestamp"][:10]


def _resumen_dia(regs):
    conf = np.array([r["confidence"] for r in regs], dtype=float)
    ms = np.array([r["inference_ms"] for r in regs], dtype=float)
    n = len(regs)
    return {
        "n": n,
        "pct_defecto": sum(r["verdict"] == "DEFECTO" for r in regs) / n,
        "conf_media": float(conf.mean()),
        "pct_review": sum(bool(r["needs_review"]) for r in regs) / n,
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
    }


def agregar_por_dia(registros):
    """Agrupa por fecha (UTC) -> lista de (dia, [registros]) ordenada."""
    por_dia = {}
    for r in registros:
        por_dia.setdefault(_dia(r), []).append(r)
    return sorted(por_dia.items())


def analizar(registros, ref_dias=7, bins=4):
    """Devuelve (filas_por_dia, baseline, alertas)."""
    dias = agregar_por_dia(registros)
    if not dias:
        raise ValueError("El log está vacío.")
    ref_dias = min(ref_dias, len(dias))
    ref_regs = [r for _, rs in dias[:ref_dias] for r in rs]
    ref_conf = [r["confidence"] for r in ref_regs]
    base = _resumen_dia(ref_regs)

    filas, alertas = [], []
    for i, (dia, rs) in enumerate(dias):
        f = _resumen_dia(rs)
        f.update({"dia": dia, "idx": i + 1, "en_ref": i < ref_dias})
        f["psi"] = psi(ref_conf, [r["confidence"] for r in rs], bins)
        filas.append(f)

        def avisar(nivel, texto, _dia=dia, _i=i):
            alertas.append({"dia": _dia, "idx": _i + 1, "nivel": nivel, "texto": texto})

        if f["psi"] > PSI_ALERTA:
            avisar("ALERTA", f"PSI {f['psi']:.2f} > {PSI_ALERTA}")
        elif f["psi"] > PSI_AVISO:
            avisar("AVISO", f"PSI {f['psi']:.2f} entre {PSI_AVISO} y {PSI_ALERTA}")
        lim_rev = 2 * base["pct_review"] if base["pct_review"] > 0 else 0.05
        if f["pct_review"] > lim_rev:
            avisar("ALERTA", f"% revisión {f['pct_review']:.1%} > 2x baseline ({base['pct_review']:.1%})")
        lim_def = 2 * base["pct_defecto"] if base["pct_defecto"] > 0 else 0.05
        if f["pct_defecto"] > lim_def:
            avisar("ALERTA", f"% DEFECTO {f['pct_defecto']:.1%} > 2x baseline ({base['pct_defecto']:.1%})")
        if f["p95_ms"] > 1.5 * base["p95_ms"]:
            avisar("ALERTA", f"latencia p95 {f['p95_ms']:.0f} ms > 1.5x baseline ({base['p95_ms']:.0f} ms)")
    return filas, base, alertas


def tabla_texto(filas):
    enc = ("dia", "n", "%DEF", "conf", "%rev", "p50ms", "p95ms", "PSI", "ref")
    out = [enc]
    for f in filas:
        out.append((
            f["dia"], str(f["n"]), f"{f['pct_defecto']:.1%}", f"{f['conf_media']:.3f}",
            f"{f['pct_review']:.1%}", f"{f['p50_ms']:.0f}", f"{f['p95_ms']:.0f}",
            f"{f['psi']:.3f}", "*" if f["en_ref"] else "",
        ))
    anchos = [max(len(r[i]) for r in out) for i in range(len(enc))]
    lineas = []
    for k, r in enumerate(out):
        lineas.append("  ".join(c.rjust(anchos[j]) for j, c in enumerate(r)).rstrip())
        if k == 0:
            lineas.append("  ".join("-" * a for a in anchos))
    return "\n".join(lineas)


def dibujar(filas, base, ruta, titulo="Monitoreo diario de la estación PC12"):
    """Figura de 4 paneles (matplotlib se importa aquí, es opcional)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [f["idx"] for f in filas]
    n_ref = sum(f["en_ref"] for f in filas)
    azul, naranja, rojo = "#2a6fb0", "#d9822b", "#c0392b"
    fig, ejes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=130, sharex=True)

    def base_panel(ax, titulo, ylabel):
        ax.axvspan(0.5, n_ref + 0.5, color="#dddddd", alpha=0.6, label="ventana de referencia")
        ax.set_title(titulo, fontsize=13, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=10)

    ax = ejes[0][0]
    base_panel(ax, "% de veredictos DEFECTO", "% DEFECTO")
    ax.plot(x, [100 * f["pct_defecto"] for f in filas], "o-", color=azul, lw=2)
    ax.axhline(200 * base["pct_defecto"], color=rojo, ls="--", label="umbral: 2x baseline")
    ax.legend(fontsize=9)

    ax = ejes[0][1]
    base_panel(ax, "PSI de la confianza vs referencia", "PSI")
    ax.plot(x, [f["psi"] for f in filas], "o-", color=azul, lw=2)
    ax.axhline(PSI_AVISO, color=naranja, ls="--", label="0.1 (aviso)")
    ax.axhline(PSI_ALERTA, color=rojo, ls="--", label="0.2 (alerta)")
    ax.legend(fontsize=9)

    ax = ejes[1][0]
    base_panel(ax, "% enviado a revisión humana", "% needs_review")
    ax.plot(x, [100 * f["pct_review"] for f in filas], "o-", color=azul, lw=2)
    ax.axhline(200 * base["pct_review"], color=rojo, ls="--", label="umbral: 2x baseline")
    ax.legend(fontsize=9)
    ax.set_xlabel("día del log", fontsize=11)

    ax = ejes[1][1]
    base_panel(ax, "Latencia de inferencia", "ms")
    ax.plot(x, [f["p50_ms"] for f in filas], "o-", color=azul, lw=2, label="p50")
    ax.plot(x, [f["p95_ms"] for f in filas], "s-", color=naranja, lw=2, label="p95")
    ax.axhline(1.5 * base["p95_ms"], color=rojo, ls="--", label="umbral p95: 1.5x baseline")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlabel("día del log", fontsize=11)

    ax.set_xticks(x)
    fig.suptitle(titulo, fontsize=15, fontweight="bold")
    fig.tight_layout()
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)


def resumen_md(filas, base, alertas, ref_dias, log):
    L = [
        "# Resumen de monitoreo", "",
        f"Log analizado: `{log}`. Ventana de referencia: primeros {ref_dias} días (marcados con `*`).", "",
        "```", tabla_texto(filas), "```", "",
        f"Baseline: %DEFECTO {base['pct_defecto']:.1%}, %revisión {base['pct_review']:.1%}, "
        f"latencia p95 {base['p95_ms']:.0f} ms.", "",
        "## Alertas", "",
    ]
    if alertas:
        L += [f"- Día {a['idx']} ({a['dia']}) {a['nivel']}: {a['texto']}" for a in alertas]
    else:
        L.append("Sin alertas.")
    return "\n".join(L) + "\n"


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Monitoreo diario del log C5")
    p.add_argument("--log", required=True)
    p.add_argument("--ref-dias", type=int, default=7)
    p.add_argument("--bins", type=int, default=4)
    p.add_argument("--figura", default=None)
    p.add_argument("--resumen", default=None)
    p.add_argument("--titulo", default="Monitoreo diario de la estación PC12",
                   help="título de la figura (con logs simulados, dilo en el título)")
    a = p.parse_args(argv)
    try:
        regs = leer_log(a.log)
        filas, base, alertas = analizar(regs, a.ref_dias, a.bins)
    except (OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(tabla_texto(filas))
    print()
    if alertas:
        for al in alertas:
            print(f"{al['nivel']}  dia {al['idx']} ({al['dia']}): {al['texto']}")
    else:
        print("Sin alertas.")
    if a.figura:
        dibujar(filas, base, a.figura, a.titulo)
        print(f"Figura: {a.figura}")
    if a.resumen:
        Path(a.resumen).parent.mkdir(parents=True, exist_ok=True)
        Path(a.resumen).write_text(resumen_md(filas, base, alertas, min(a.ref_dias, len(filas)), Path(a.log).as_posix()), encoding="utf-8")
        print(f"Resumen: {a.resumen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
