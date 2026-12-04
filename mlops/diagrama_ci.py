"""Genera docs/figs/fig_ci.png (pipeline del CI de GitHub Actions).

Uso: python -m mlops.diagrama_ci   (requiere matplotlib)
Refleja .github/workflows/ci.yml; si cambias el workflow, actualiza PASOS_*.
"""

import sys
from pathlib import Path

PASOS_LINT = ["Instalar dependencias", "ruff check .", "pytest -q\n(PREDICTOR=dummy)"]
PASOS_DOCKER = ["docker build", "Esperar /health", "smoke_test.sh", "401 y 400\ncon curl", "HEALTHCHECK\nhealthy"]


def dibujar(ruta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    azul, claro = "#2a6fb0", "#e8f0fa"
    verde, claro_v = "#2e8b57", "#e6f4ec"
    gris = "#444444"

    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=130)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def caja(x, y, w, h, texto, fc, ec, fs=11, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=2))
        ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#1b1b1b")

    def flecha(a, b, color=gris):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, lw=2, color=color))

    ax.text(6.5, 6.3, "CI de GitHub Actions (.github/workflows/ci.yml)", ha="center",
            fontsize=15, fontweight="bold")

    # Disparador
    caja(0.2, 3.15, 1.9, 1.0, "push a main\no Pull Request", "#f4f4f4", gris, 11, True)

    # Job 1
    ax.add_patch(FancyBboxPatch((2.6, 4.2), 10.2, 1.7, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="white", ec=azul, lw=2.5))
    ax.text(2.8, 5.65, 'Job 1: "Lint y pruebas"  (Python 3.12)', fontsize=12, fontweight="bold", color=azul, va="center")
    for i, t in enumerate(PASOS_LINT):
        x = 2.9 + i * 3.2
        caja(x, 4.4, 2.8, 0.95, t, claro, azul, 10.5)
        if i:
            flecha((x - 0.38, 4.88), (x - 0.02, 4.88), azul)

    # Job 2
    ax.add_patch(FancyBboxPatch((2.6, 1.55), 10.2, 1.9, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="white", ec=azul, lw=2.5))
    ax.text(2.8, 3.2, 'Job 2: "Build Docker y smoke test"  (solo si el Job 1 pasó)', fontsize=12,
            fontweight="bold", color=azul, va="center")
    for i, t in enumerate(PASOS_DOCKER):
        x = 2.8 + i * 2.0
        caja(x, 1.75, 1.75, 1.0, t, claro, azul, 10)
        if i:
            flecha((x - 0.24, 2.25), (x - 0.01, 2.25), azul)

    # Flechas del disparador y entre jobs
    flecha((2.15, 3.85), (2.55, 5.0), gris)
    flecha((2.15, 3.45), (2.55, 2.5), gris)
    ax.add_patch(FancyArrowPatch((7.7, 4.2), (7.7, 3.5), arrowstyle="-|>", mutation_scale=18, lw=2,
                                 color=gris, ls="--"))
    ax.text(7.9, 3.85, "needs", fontsize=9, color=gris, va="center")

    # Resultado
    caja(2.6, 0.2, 3.6, 0.85, "Check verde en el PR", claro_v, verde, 12, True)
    caja(7.0, 0.2, 3.6, 0.85, "Merge a main", claro_v, verde, 12, True)
    flecha((6.25, 0.62), (6.95, 0.62), verde)
    flecha((7.7, 1.55), (4.4, 1.08), gris)
    ax.text(11.0, 0.62, "Si algo falla: X roja,\nse corrige y se vuelve a empujar", fontsize=9.5,
            color="#c0392b", va="center")

    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    destino = sys.argv[1] if len(sys.argv) > 1 else "docs/figs/fig_ci.png"
    dibujar(destino)
    print(f"Figura: {destino}")
