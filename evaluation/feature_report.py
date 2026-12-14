import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # rysuje do pliku, bez otwierania okienek
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def feature_auc(values, kinds):
    """AUC jednej cechy dla real vs ai (1 = ai zawsze wyżej, 0 = zawsze niżej, 0.5 = losowo).

    Pomija puste wartości. Zwraca None, gdy brakuje którejś z klas.
    """
    mask = values.notna()
    if kinds[mask].nunique() < 2:
        return None
    return float(roc_auc_score(kinds[mask] == "ai", values[mask]))


REAL_COLOR = "#257de0"  # niebieski
AI_COLOR = "#f47230"    # pomarańczowy


def plot_feature(df, column, out_path):
    """Wykres kropkowy: dla każdej osoby jej filmy real (niebieskie kółka) i ai (pomarańczowe trójkąty).

    Każdy film to jedna kropka. Pod imieniem jest AUC tej osoby.
    Gdy wszystkie wartości są dodatnie, oś Y jest logarytmiczna
    (każda kreska = 10 razy więcej), żeby małe i duże wartości były równie czytelne.
    """
    people = sorted(df["osoba"].unique())
    fig, ax = plt.subplots(figsize=(1.8 * len(people) + 2, 4.5))

    for i, person in enumerate(people):
        group = df[df["osoba"] == person]
        real = group.loc[group["typ"] == "real", column].dropna()
        ai = group.loc[group["typ"] == "ai", column].dropna()
        ax.scatter(np.full(len(real), i - 0.15), real, s=70, marker="o", color=REAL_COLOR,
                   edgecolor="white", linewidth=1.5, label="real" if i == 0 else None, zorder=3)
        ax.scatter(np.full(len(ai), i + 0.15), ai, s=80, marker="^", color=AI_COLOR,
                   edgecolor="white", linewidth=1.5, label="ai" if i == 0 else None, zorder=3)

    labels = []
    for person in people:
        auc = feature_auc(df.loc[df["osoba"] == person, column], df.loc[df["osoba"] == person, "typ"])
        labels.append(f"{person}\nAUC {auc:.2f}" if auc is not None else person)
    ax.set_xticks(range(len(people)), labels)
    ax.set_xlim(-0.6, len(people) - 0.4)

    values = df[column].dropna()
    if len(values) and (values > 0).all():
        ax.set_yscale("log")
    total_auc = feature_auc(df[column], df["typ"])
    title = column if total_auc is None else f"{column}   (AUC wszyscy: {total_auc:.2f})"
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    """Liczy AUC i rysuje boxploty dla wszystkich cech z pliku features_*.csv."""
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="np. results/features_fft.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    name = csv_path.stem.removeprefix("features_")  # np. fft albo fft_wyrownane
    df = pd.read_csv(csv_path)
    feature_cols = df.columns[3:]  # pierwsze trzy to zawsze plik, osoba, typ

    rows = []
    for col in feature_cols:
        rows.append({"cecha": col, "osoba": "wszyscy", "auc": feature_auc(df[col], df["typ"])})
        for person, group in df.groupby("osoba"):
            rows.append({"cecha": col, "osoba": person, "auc": feature_auc(group[col], group["typ"])})

    report = pd.DataFrame(rows)
    report.to_csv(csv_path.parent / f"auc_{name}.csv", index=False)  # obok pliku z cechami
    table = report.pivot(index="cecha", columns="osoba", values="auc")
    print(table[["wszyscy"] + [c for c in table.columns if c != "wszyscy"]].round(2))

    out_dir = csv_path.parent / "wykresy" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for col in feature_cols:
        plot_feature(df, col, out_dir / f"{col}.png")
    print(f"Wykresy zapisane w {out_dir}")


if __name__ == "__main__":
    main()
