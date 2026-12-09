"""Przepuszczanie par przez weryfikator i zapis wyników"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import csv
from evaluation.pairs import build_pairs

FAKE_SCORE_PARAMS = {
    "genuine": (0.60, 0.08),
    "impostor": (0.10, 0.08),
    "deepfake": (0.60, 0.12),
}

rng = np.random.default_rng(seed=42)

def fake_verify_video(video_path: Path, group: str, num_frames: int = 15) -> dict:
    """Lokalny, pomocniczy weryfikator"""
    mean, std = FAKE_SCORE_PARAMS[group]

    # losowanie wyniku dla każdej klatki z rozkładu normalnego grupy
    frame_scores = np.clip(rng.normal(mean,std,size=num_frames),-1.0,1.0)
    return {
        "video": str(video_path),
        "frame_indices": list(range(0, num_frames * 10, 10)),  # co 10 klatka
        "frame_scores": frame_scores.tolist(),
        # mediana - odporna na pojedyncze dziwne klatki
        "final_score": float(np.median(frame_scores)),
        "n_valid_frames": num_frames,
    }

def evaluate_pairs(pairs: list[dict]) ->list[dict]:
    """Przepuszcza pary przez weryfikator i zapisuje wyniki"""
    results = []
    for pair in pairs:
        # miejsce na prawdziwy model
        verification = fake_verify_video(pair["test_video"], pair["group"])
        results.append({
            "template_person": pair["template_person"],
            "test_video": pair["test_video"].name,  # sama nazwa pliku, bez folderu
            "group": pair["group"],
            "should_accept": pair["should_accept"],
            "final_score": verification["final_score"],
            "frame_indices": verification["frame_indices"],
            "frame_scores": verification["frame_scores"],
        })
    return results

def save_scores(results: list[dict], output_path: Path) -> None:
        """Jeden wiersz = jedna para + wynik końcowy"""
        fieldnames = ["template_person", "test_video", "group", "should_accept", "final_score"]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

def save_frame_scores(results: list[dict], output_path: Path) -> None:
    """Jeden wiersz = jedna klatka jednej pary"""
    fieldnames = ["template_person", "test_video", "group", "should_accept", "final_score"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["template_person", "test_video", "group", "frame_index", "frame_score" ])
        for result in results:
            for frame_index, frame_score in zip(result["frame_indices"], result["frame_scores"]):
                writer.writerow([result["template_person"], result["test_video"],result["group"], frame_index, frame_score])


if __name__ == "__main__":
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    pairs = build_pairs(Path("data"))
    results = evaluate_pairs(pairs)
    save_scores(results, output_dir / "scores.csv")
    save_frame_scores(results, output_dir / "frame_scores.csv")

    print(f"Oceniono {len(results)} par. Wyniki w {output_dir}/")
    for r in results:
        print(f"{r['group']:9} {r['template_person']:8} {r['test_video']:18} {r['final_score']:.3f}")

