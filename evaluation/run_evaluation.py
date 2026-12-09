"""Przepuszczanie par przez weryfikator i zapis wyników"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FAKE_SCORE_PARAMS = {
    "genuine": (0.60, 0.08),
    "impostor": (0.10, 0.08),
    "deepfake": (0.40, 0.12),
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