"""Krzywe ROC dla obcych osób i deepfake'ów oraz dobór progu."""

from __future__ import annotations
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

GROUP_STYLES = {
    "far_impostor": {"label": "obca osoba", "color": "#257de0"},
    "far_deepfake": {"label": "deepfake", "color": "#f47230"},
}


def load_sweep(sweep_path: Path) -> dict[str, np.ndarray]:
    """Wczytuje far_frr.csv jako słownik kolumna -> tablica liczb."""
    with open(sweep_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}

def compute_auc(far: np.ndarray, tpr: np.ndarray) -> float:
    """Pole pod krzywą ROC metodą trapezów"""
    order = np.argsort(far)
    return float(np.trapezoid(tpr[order], far[order]))


def plot_roc(sweep: dict[str, np.ndarray], output_path: Path) -> None:
    """Rysuje krzywe ROC obu grup oszustów na jednym wykresie i zapisuje do PNG."""
    tpr = 1.0 - sweep["frr"] # odsetek wpuszczonych prawdziwych osób

    fig, ax = plt.subplots(figsize=(6, 6))
    for far_key, style in GROUP_STYLES.items():
        far = sweep[far_key]
        auc = compute_auc(far, tpr)
        ax.plot(far, tpr, color=style["color"], linewidth=2,
                label=f"{style['label']} (AUC = {auc:.2f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="losowe zgadywanie")

    ax.set_xlabel("FAR: odsetek wpuszczonych oszustów")
    ax.set_ylabel("1 - FRR: odsetek wpuszczonych prawdziwych osób")
    ax.set_title("Krzywa ROC weryfikatora")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)  
    ax.legend(loc="lower right")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    sweep = load_sweep(Path("results/far_frr.csv"))
    plot_roc(sweep, Path("results/roc.png"))
    print("Zapisano wykres do results/roc.png")