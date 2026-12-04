"""Genera docs/figs/fig_ciclo_reentrenamiento.png (ciclo de reentrenamiento).

Uso: python -m mlops.diagrama_ciclo   (requiere matplotlib)
"""

import sys
from pathlib import Path

PASOS = [
    ("1. Monitoreo", "mlops/monitor.py\n(PSI, % DEFECTO, % revisión)"),
    ("2. Disparador", "alerta, cambio de modelo/\nlote/cámara/luz, escape QA"),
    ("3. Datos nuevos", "revisados por QA\nDVC, split por pieza"),
    ("4. Challenger", "misma receta y semilla\nregistrado en MLflow"),
    ("5. Compuerta offline", "golden set congelado\nmlops/promote.py"),
    ("6. Modo sombra", "ambos predicen,\nsolo el champion decide"),
    ("7. Promoción", "alias champion (MLflow)\n+ blue/green"),
]


def dibujar(ruta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=130)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    w, h = 2.7, 1.25
    # posiciones: fila superior 1-4 (izq->der), fila inferior 5-7 (der->izq)
    pos = {
        0: (0.3, 4.2), 1: (3.5, 4.2), 2: (6.7, 4.2), 3: (9.9, 4.2),
        4: (9.9, 1.6), 5: (6.7, 1.6), 6: (3.5, 1.6),
    }
    azul, claro, rojo = "#2a6fb0", "#e8f0fa", "#c0392b"
    for i, (tit, sub) in enumerate(PASOS):
        x, y = pos[i]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    fc=claro, ec=azul, lw=2))
        ax.text(x + w / 2, y + h * 0.70, tit, ha="center", va="center", fontsize=12, fontweight="bold", color=azul)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=9, color="#222222")

    def flecha(a, b, estilo="-", color=azul, rad=0.0, texto=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, lw=2,
                                     ls=estilo, color=color, connectionstyle=f"arc3,rad={rad}"))
        if texto:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.35, texto, ha="center", fontsize=9, color=color,
                    fontweight="bold")

    for i in range(3):  # fila superior
        x, y = pos[i]
        flecha((x + w + 0.05, y + h / 2), (pos[i + 1][0] - 0.05, y + h / 2))
    flecha((pos[3][0] + w / 2, pos[3][1] - 0.05), (pos[4][0] + w / 2, pos[4][1] + h + 0.05))
    flecha((pos[4][0] - 0.05, pos[4][1] + h / 2), (pos[5][0] + w + 0.05, pos[5][1] + h / 2))
    flecha((pos[5][0] - 0.05, pos[5][1] + h / 2), (pos[6][0] + w + 0.05, pos[6][1] + h / 2))
    # de Promocion de vuelta a Monitoreo
    flecha((pos[6][0] + 0.2, pos[6][1] + h + 0.05), (pos[0][0] + 0.8, pos[0][1] - 0.05), rad=-0.15)
    # rollback (punteada)
    flecha((pos[6][0] + 0.2, pos[6][1] - 0.05), (0.9, 0.55), estilo="--", color=rojo, rad=0.0)
    ax.text(0.3, 0.25, "Rollback: alias champion -> previous\n+ proxy de vuelta a blue", fontsize=10,
            color=rojo, fontweight="bold", va="center")
    ax.text(6.5, 6.0, "Ciclo de reentrenamiento y promoción - PC12", ha="center", fontsize=15, fontweight="bold")
    ax.text(12.9, 0.2, "Límites = propuestas pendientes de aprobación de QA", ha="right", fontsize=8, color="#555555")
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    destino = sys.argv[1] if len(sys.argv) > 1 else "docs/figs/fig_ciclo_reentrenamiento.png"
    dibujar(destino)
    print(f"Figura: {destino}")
