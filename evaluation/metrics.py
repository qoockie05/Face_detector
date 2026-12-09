"""Miary skuteczności weryfikatora: FAR, FRR, EER."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

def load_scores(scores_path: Path) -> dict[str, np.ndarray]:
    """Wczytuje scores.csv i grupuje wyniki końcowe według grupy"""
    scores_by_group: dict[str, list[float]] = {}
    with open(scores_path, newline="", encoding="utf-8") as f:
       for row in csv.DictReader(f):
           # każdy wiersz jako słownik
           scores_by_group.setdefault(row["group"], []).append(float(row["final_score"]))
           # zamiana na tablice numpy, żeby liczyć na wszystkich na raz 
    return {group: np.array(scores) for group, scores in scores_by_group.items()}   


def compute_far_frr(scores_by_group: dict[str, np.ndarray], threshold: float) -> dict:
    """Liczy FRR i FAR dla obcych osób i deepfake'ów osobno przy danych progu"""
    genuine = scores_by_group["genuine"]
    impostor = scores_by_group["impostor"]
    deepfake = scores_by_group["deepfake"]
    return {
        "threshold": threshold,
        # porównanie daje tablice True/False a średnia daje odsetek
        "frr": float(np.mean(genuine < threshold)),
        "far_impostor": float(np.mean(impostor >= threshold)),
        "far_deepfake": float(np.mean(deepfake >= threshold)),
    }


def threshold_sweep(scores_by_group: dict[str, np.ndarray], step: float = 0.01) -> list[dict]:
    """Liczy FAR/FRR dla progów z siatki co `step` ORAZ dla każdego wyniku z danych."""
    # siatka
    grid = np.round(np.arange(-1.0, 1.0 + step / 2, step), 4)
    # Wszystkie wyniki ze wszystkich grup
    all_scores = np.concatenate(list(scores_by_group.values()))
    thresholds = np.unique(np.concatenate([grid, all_scores]))
    return [compute_far_frr(scores_by_group, float(t)) for t in thresholds]

def compute_eer(sweep: list[dict], far_key: str) -> dict:
    """Szuka progu, przy którym FAR i FRR są najbliżej siebie"""

    frr = np.array([row["frr"] for row in sweep])
    far = np.array([row[far_key] for row in sweep])

    # zwraca najmniejszą różnicę między FAR i FRR
    # przy kilku równych wybiera pierwszy - najniższy próg
    best = int(np.argmin(np.abs(frr - far)))
    return {
        "threshold": sweep[best]["threshold"],
        # na mało próbek rzadko są dokładnie równe => EER - średnia w najbliżśzym punkcie
        "eer": float((frr[best] + far[best]) / 2),
    }


def save_sweep(sweep: list[dict], output_path: Path) -> None:
    """Zapisuje tabelę próg -> FAR/FRR"""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sweep[0].keys())
        writer.writeheader()
        writer.writerows(sweep)


if __name__ == "__main__":
    scores_by_group = load_scores(Path("results/scores.csv"))
    sweep = threshold_sweep(scores_by_group)
    save_sweep(sweep, Path("results/far_frr.csv"))

    print("Próg domyślny (0.35):", compute_far_frr(scores_by_group, 0.35))
    for far_key in ["far_impostor", "far_deepfake"]:
        eer = compute_eer(sweep, far_key)
        print(f"EER ({far_key}): {eer['eer']:.1%} przy progu {eer['threshold']}")