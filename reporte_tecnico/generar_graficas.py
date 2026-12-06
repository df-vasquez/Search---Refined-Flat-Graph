#!/usr/bin/env python3
"""Genera las figuras PNG del informe a partir de las mediciones registradas."""

from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CARPETA = Path(__file__).resolve().parent
CONJUNTOS = ["Fashion-MNIST", "SIFT-1M"]
MOTORES = ["USearch + HNSW", "USearch + RFG"]
COLORES = ["#4472C4", "#ED7D31"]

MEDICIONES = {
    "recall": np.array([[0.995911, 0.997689], [0.953067, 0.980267]]),
    "indexado": np.array([[6.19461, 62.0579], [91.5779, 564.134]]),
    "consulta": np.array([[0.437471, 0.475289], [0.394989, 3.45221]]),
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def dibujar_barras(
    valores: np.ndarray,
    nombre_archivo: str,
    titulo: str,
    etiqueta_y: str,
    limite_y: Optional[Tuple[float, float]] = None,
    formato: str = "{:.3f}",
) -> None:
    posiciones = np.arange(len(CONJUNTOS))
    ancho = 0.34
    figura, eje = plt.subplots(figsize=(7.1, 3.8), constrained_layout=True)

    for indice, motor in enumerate(MOTORES):
        alturas = valores[:, indice]
        barras = eje.bar(
            posiciones + (indice - 0.5) * ancho,
            alturas,
            width=ancho,
            label=motor,
            color=COLORES[indice],
            edgecolor="white",
            linewidth=0.7,
        )
        for barra, valor in zip(barras, alturas):
            eje.annotate(
                formato.format(valor),
                (barra.get_x() + barra.get_width() / 2, barra.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    eje.set_title(titulo, pad=12, weight="semibold")
    eje.set_ylabel(etiqueta_y)
    eje.set_xticks(posiciones, CONJUNTOS)
    eje.grid(axis="y", color="#D9DEE7", linewidth=0.7)
    eje.set_axisbelow(True)
    if limite_y:
        eje.set_ylim(*limite_y)
    eje.legend(frameon=False, loc="best")
    figura.savefig(CARPETA / nombre_archivo, format="png", dpi=300, bbox_inches="tight")
    plt.close(figura)


def main() -> None:
    dibujar_barras(
        MEDICIONES["recall"],
        "recall_at_75.png",
        "Recall@75 (75 consultas únicas)",
        "Recall",
        limite_y=(0.94, 1.005),
        formato="{:.6f}",
    )
    dibujar_barras(
        MEDICIONES["indexado"],
        "tiempo_indizado.png",
        "Tiempo de construcción del índice",
        "Segundos",
        limite_y=(0, 620),
        formato="{:.2f}",
    )
    dibujar_barras(
        MEDICIONES["consulta"],
        "tiempo_consulta.png",
        "Tiempo promedio por consulta",
        "Milisegundos",
        limite_y=(0, 3.9),
        formato="{:.3f}",
    )
    print(f"Figuras generadas en {CARPETA}")


if __name__ == "__main__":
    main()
