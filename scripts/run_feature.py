import argparse
import csv
import importlib
from pathlib import Path
from tqdm import tqdm


def parse_name(filename):
    """Z nazwy filmu odczytuje (osoba, typ)"""
    parts = Path(filename).stem.split("_")
    kind = "ai" if "ai" in parts[1:] else "real"
    return parts[0], kind


def main():
    """Liczy cechy wybranej metody dla wszystkich filmów i zapisuje CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("method", help="nazwa pliku z features/, np. fft")
    parser.add_argument("--data", default="data", help="folder z filmami")
    parser.add_argument("--suffix", default="", help="dopisek do nazwy CSV, np. _wyrownane")
    args = parser.parse_args()

    module = importlib.import_module(f"features.{args.method}")
    videos = sorted(Path(args.data).glob("*.mp4"))

    rows = []
    for path in tqdm(videos, desc=args.method, unit="film"):
        person, kind = parse_name(path.name)
        features = module.licz(str(path))
        rows.append({"plik": path.name, "osoba": person, "typ": kind, **features})

    # z dopiskiem (np. _scisniete) = test kontrolny, osobny folder, NIE do łączenia metod
    out_dir = Path("results") / "kontrola" if args.suffix else Path("results")
    out = out_dir / f"features_{args.method}{args.suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Zapisano {out}")

if __name__ == "__main__":
    main()