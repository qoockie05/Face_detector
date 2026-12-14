import subprocess
import sys
from pathlib import Path

# WPISZ METODY DO POLICZENIA

METHODS = ["lbp"]
#METHODS = ["fft","dct"]
DATASETS = [("data", ""), ("data/wyrownane", "_wyrownane"), ("data/scisniete", "_scisniete")]
ONLY_REPORT = False  # True = nie licz cech, tylko przerysuj raport z gotowych CSV; False = licz wszystko od nowa

ROOT = Path(__file__).resolve().parent.parent 


def run(module, *args):
    """Uruchamia moduł projektu tym samym Pythonem (z .venv), z głównego folderu."""
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)


def main():
    """Dla każdej metody i każdego zestawu filmów liczy cechy i robi raport AUC."""
    for method in METHODS:
        for data_dir, suffix in DATASETS:
            if not (ROOT / data_dir).exists():
                print(f"Pomijam {data_dir} (brak folderu)")
                continue
            print(f"\n=== {method} | {data_dir} ===")
            csv_dir = "results/kontrola" if suffix else "results"  # testy kontrolne osobno
            csv_path = f"{csv_dir}/features_{method}{suffix}.csv"
            if not ONLY_REPORT:
                run("scripts.run_feature", method, "--data", data_dir, "--suffix", suffix)
            elif not (ROOT / csv_path).exists():
                print(f"Pomijam {csv_path} (brak pliku, najpierw policz cechy)")
                continue
            run("evaluation.feature_report", csv_path)


if __name__ == "__main__":
    main()