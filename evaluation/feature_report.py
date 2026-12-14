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


def plot_feature(df, column, out_path):
    """Boxplot real vs ai dla jednej cechy, z każdym filmem jako kropką podpisaną imieniem."""
    fig, ax = plt.subplots(figsize=(5, 4))
    groups = [df[df["typ"] == k].dropna(subset=[column]) for k in ("real", "ai")]
    ax.boxplot([g[column] for g in groups], tick_labels=["real", "ai"])
    rng = np.random.default_rng(0)  # stały rozrzut, żeby wykres był taki sam przy każdym uruchomieniu
    for i, group in enumerate(groups, start=1):
        x = i + rng.uniform(-0.08, 0.08, len(group))  # lekki rozrzut, żeby kropki się nie nakładały
        ax.scatter(x, group[column], alpha=0.7)
        for xi, yi, person in zip(x, group[column], group["osoba"]):
            ax.annotate(person, (xi, yi), fontsize=7, xytext=(4, 0), textcoords="offset points")
    ax.set_title(column)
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
    report.to_csv(Path("results") / f"auc_{name}.csv", index=False)
    table = report.pivot(index="cecha", columns="osoba", values="auc")
    print(table[["wszyscy"] + [c for c in table.columns if c != "wszyscy"]].round(2))

    out_dir = Path("results") / "wykresy" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for col in feature_cols:
        plot_feature(df, col, out_dir / f"{col}.png")
    print(f"Wykresy zapisane w {out_dir}")


if __name__ == "__main__":
    main()
