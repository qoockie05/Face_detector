# Wyniki metod analizy obrazu

## Co tu leży

| Plik / folder | Co to jest |
| --- | --- |
| `features_<metoda>.csv` | **Wyniki właściwe.** Cechy metody dla oryginalnych filmów z `data/`, jeden wiersz = jeden film. |
| `auc_<metoda>.csv` | AUC każdej cechy (real vs ai), łącznie i dla każdej osoby. |
| `wykresy/<metoda>/` | Wykres kropkowy każdej cechy po osobach. **Nie ma ich w repo** – odtwórz u siebie: `scripts/run_all.py` z `ONLY_REPORT = True` (kilka sekund). |
| `kontrola/` | **Testy kontrolne** – te same filmy w zmienionych wersjach. Tylko do sprawdzania metody, NIE do łączenia. |

## Do łączenia metod / drzewa decyzyjnego bierzemy TYLKO

```
results/features_<metoda>.csv
```

czyli pliki **w tym folderze, bez dopisku**. Nie bierzemy niczego z `kontrola/`:

- to te same 12 filmów w innych wersjach – model widziałby każdy film kilka razy i wyniki byłyby zawyżone,
- w `_scisniete` prawdziwe filmy są celowo popsute, to nie są nagrania „z życia”.

Skrypt łączący powinien szukać `results/features_*.csv` (bez podfolderów), wtedy `kontrola/` nie zostanie złapana.

## Testy kontrolne (`kontrola/`)

Sprawdzają, czy metoda wykrywa deepfake, a nie tylko sposób zapisu pliku
(prawdziwe filmy są z iPhone'a, ~10,5 Mb/s, deepfake'i z eksportu, 1,2–8,6 Mb/s).

| Dopisek | Filmy | Pytanie |
| --- | --- | --- |
| `_wyrownane` | wszystkie 12 przekodowane jednakowo (libx264, CRF 23, GOP 30, bez dźwięku) | Czy różnica nie wynika z różnych ustawień zapisu? |
| `_scisniete` | prawdziwe ściśnięte do ~2 Mb/s (gorzej niż większość deepfake'ów), deepfake'i bez zmian | Czy metoda mierzy tylko bitrate? Jeśli tak, prawdziwe spadną do poziomu deepfake'ów. |

## Jak to policzyć

W `scripts/run_all.py` wpisz metodę do `METHODS` i uruchom (▶ w VS Code albo `python -m scripts.run_all`).
Liczy oryginały i oba testy kontrolne, potem robi raporty. `ONLY_REPORT = True` – tylko przerysowanie wykresów.

## Jak czytać AUC

Szansa, że losowy deepfake ma wyższą wartość cechy niż losowy prawdziwy film.
1,0 lub 0,0 = idealne rozróżnienie (w jedną albo drugą stronę), 0,5 = cecha nic nie mówi.
Per osoba to tylko 2 real + 2 ai, więc wynik to wskazówka, nie dowód.
