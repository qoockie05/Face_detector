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


def plot_roc(sweep: dict[str, np.ndarray], output_path: Path, chosen_index: int | None = None) -> None:    
    """Rysuje krzywe ROC obu grup oszustów na jednym wykresie i zapisuje do PNG."""
    tpr = 1.0 - sweep["frr"] # odsetek wpuszczonych prawdziwych osób

    fig, ax = plt.subplots(figsize=(6, 6))
    for far_key, style in GROUP_STYLES.items():
        far = sweep[far_key]
        auc = compute_auc(far, tpr)
        ax.plot(far, tpr, color=style["color"], linewidth=2,
                label=f"{style['label']} (AUC = {auc:.2f})")

        if chosen_index is not None:
            ax.plot(far[chosen_index], tpr[chosen_index], "o", color=style["color"], markersize=8,)
    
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


def choose_threshold(sweep: dict[str, np.ndarray], far_key: str = "far_deepfake", max_frr: float = 0.0) -> int:

    """Zwraca indeks progu"""

    far = sweep[far_key]
    # progi spełniające warunek 1
    allowed = sweep["frr"] <= max_frr
    # najmniejszy FAR spośród dozwolonych progów
    best_far = far[allowed].min()
    # Indeksy wszystkich progów, które mają najlepszy wynik
    candidates = np.flatnonzero(allowed & (far == best_far))
    return int(candidates[len(candidates) // 2]) # srodkowy


if __name__ == "__main__":
    sweep = load_sweep(Path("results/far_frr.csv"))
    chosen = choose_threshold(sweep)

    print(f"Wybrany próg: {sweep['threshold'][chosen]:.2f}")
    print(f"  FRR:              {sweep['frr'][chosen]:.1%}")
    print(f"  FAR (obca osoba): {sweep['far_impostor'][chosen]:.1%}")
    print(f"  FAR (deepfake):   {sweep['far_deepfake'][chosen]:.1%}")

    plot_roc(sweep, Path("results/roc.png"), chosen_index=chosen)
    print("Zapisano wykres do results/roc.png")