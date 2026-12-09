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
