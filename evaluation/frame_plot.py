"""Wykres wyników klatka po klatce: nagranie vs deepfake"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from evaluation.roc import choose_threshold, load_sweep

GROUP_STYLES = {
    "genuine": {"label": "prawdziwe", "color": "#00b894"},
    "deepfake": {"label": "deepfake", "color": "#f47230"},
}


def load_frame_scores(frame_scores_path: Path) -> dict[tuple[str, str], dict]:
    """Grupuje wiersze frame_scores.csv w serie: (wzorzec, film) -> klatki i wyniki."""
    series: dict[tuple[str, str], dict] = {}
    with open(frame_scores_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["template_person"], row["test_video"])
            entry = series.setdefault(key, {"group": row["group"], "frames": [], "scores": []})
            entry["frames"].append(int(row["frame_index"]))
            entry["scores"].append(float(row["frame_score"]))
    return series

def plot_frame_scores(series: dict, threshold: float, output_path: Path) -> None:
    """Jeden panel na osobę: jej prawdziwe nagranie i jej deepfake na tle progu."""
    persons = sorted({person for person, _ in series})# usunięte powtórzenia

    # sharey=True: wspólna oś Y dla lepszego porównania
    # squeeze=False: axes zawsze jest tablicą 2D
    fig, axes = plt.subplots(1, len(persons), figsize=(5 * len(persons), 4),
                             sharey=True, squeeze=False)

    for ax, person in zip(axes[0], persons):
        for (template_person, test_video), entry in series.items():
            if template_person != person or entry["group"] not in GROUP_STYLES:
                continue # pomijamy cudze wzorce i obce osoby
            style = GROUP_STYLES[entry["group"]]
            ax.plot(entry["frames"], entry["scores"], color=style["color"], linewidth=2,
                    marker="o", markersize=5, label=f"{style['label']}: {test_video}")

        # Pozioma linia progu - wszystko nad nią model akceptuje
        ax.axhline(threshold, linestyle="--", color="gray", linewidth=1,
                   label=f"próg ({threshold:.2f})")
        ax.set_title(f"Wzorzec: {person}")
        ax.set_xlabel("numer klatki")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8)

    axes[0][0].set_ylabel("podobieństwo do wzorca")
    fig.suptitle("Wyniki klatka po klatce: prawdziwe nagranie vs deepfake")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sweep = load_sweep(Path("results/far_frr.csv"))
    threshold = float(sweep["threshold"][choose_threshold(sweep)])

    series = load_frame_scores(Path("results/frame_scores.csv"))
    plot_frame_scores(series, threshold, Path("results/frame_scores.png"))
    print(f"Zapisano wykres do results/frame_scores.png (próg {threshold:.2f})")