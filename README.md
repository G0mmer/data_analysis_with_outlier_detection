# Detekcja anomalii — AZD

Kod eksperymentów znajduje się w czterech notatnikach:

1. `general_eda.ipynb` — EDA, diagnostyka i wspólne podziały danych.
2. `tasks/task_1/task_01.ipynb` — klasyczne detektory i dobór hiperparametrów.
3. `tasks/task_2/task_02.ipynb` — wspólne strojenie reprezentacji i detektora.
4. `tasks/task_3/task_03.ipynb` — normalizacja ocen, głosowanie i fuzja detektorów.

`helpers/eda_checks.py` zawiera diagnostykę używaną przez EDA. Notatniki zadań zawierają własne implementacje; nie uruchamiają zewnętrznych skryptów obliczeniowych.

## Uruchomienie

Zainstaluj pakiety z `requirements.txt` w środowisku Python 3.12 i wybierz to środowisko jako kernel notatników. Uruchom wszystkie komórki w powyższej kolejności. Zadanie 3 korzysta z konfiguracji i wyników bazowych Zadania 1; Zadanie 2 niezależnie stroi detektory w każdej reprezentacji.

Nie zmieniaj podziałów pomiędzy zadaniami. EDA zapisuje `data/prepared/*.csv`; wyniki każdego zadania trafiają do `results/task_*/`, a wykresy do `latex/figures/task_*/`. Pełne uruchomienie nadpisuje wyniki tych samych obliczeń.

## Pliki w repozytorium

| Co zapisujemy w Gicie | Po co |
|---|---|
| Cztery notatniki z wynikami komórek, `helpers/eda_checks.py`, `requirements.txt`, README | Kod, opis uruchomienia i wyniki dostępne bez treningu |
| `general_instructions.md` i PDF-y z treścią zadań | Wymagania do porównania z wykonaniem |
| `data/raw/` i `data/metadata/` | Dane wejściowe, źródła i sprawdzenie nazw cech, także offline |
| `data/prepared/` | Utrwalone podziały wspólne dla trzech zadań |
| `latex/raport_AZD_2026.tex`, `latex/tables/`, `latex/figures/` i końcowy PDF w katalogu głównym | Raport oraz materiały potrzebne do jego kompilacji |
| Tabele w `results/` poza wyjątkami w `.gitignore` | Parametry, metryki, predykcje testowe, przypadki błędów, diagnostyki i wyniki kontroli |

Zachowujemy podsumowania CV z wynikami konfiguracji mających trzy poprawne foldy: średnim F1, jego SD i średnim AP. `results/task_2/cv_summary.csv` ma około 35 MB, ale pozwala sprawdzić dobór parametrów bez ponownego uruchamiania siatki. W zadaniach 1 i 3 zostają również niewielkie pełne tabele `cv_grid.csv`.

Poza Gitem pozostają środowisko Pythona, ustawienia edytora, logi, pliki pomocnicze LaTeX, checkpointy i historie AE, kopie CV dla pojedynczych foldów oraz pośrednie oceny OOF. Pomijamy też surowy `results/task_2/cv_grid.csv` (około 157 MB), który powiela wyniki foldów, oraz dodatkową kopię kontroli `review_verification.json`.

Te pliki pozostają lokalnie. Pełne uruchomienie notatników odtworzy pominięte wyniki i modele. Komórki diagnostyczne odczytujące checkpointy AE wymagają wcześniejszego wykonania części treningowej. Do przeczytania raportu, obejrzenia zapisanych wyników i sprawdzenia końcowych metryk checkpointy nie są potrzebne.

## Protokół

Stały test obejmuje około 20% obserwacji. Pozostałe dane tworzą development z trzema foldami walidacyjnymi. Podział jest stratyfikowany; identyczne wektory cech należą do jednej grupy i pozostają razem. Seed testu: 42, seed foldów: 100, seed modeli: 42.

Skalowanie i reprezentacje dopasowujemy wyłącznie na odpowiednim treningu. Konfigurację wybiera średnie F1 walidacyjne, następnie AP. Test nie służy do strojenia. AP oznacza Average Precision, bez interpolacji trapezowej. Wynik testowy jest pojedynczą oceną, bez SD z powtarzanych testów.

## Raport

Źródło: `latex/raport_AZD_2026.tex`. Tabele: `latex/tables/`. Gotowy raport: `raport_AZD_2026.pdf`.

Kompilacja z katalogu głównego repozytorium:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=latex latex/raport_AZD_2026.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=latex latex/raport_AZD_2026.tex
Copy-Item latex/raport_AZD_2026.pdf raport_AZD_2026.pdf
```

## Wykonana siatka rozszerzona

Notatniki zadań mają ustawione `SEARCH_GRID = "extended"`. W tej konfiguracji przeliczono kolejno Zadanie 1, Zadanie 2 i Zadanie 3. Podziały pozostały wspólne; Zadanie 2 sprawdza zgodność siatki i danych z ukończonym Zadaniem 1, a Zadanie 3 odczytuje jego aktualnie wybrane konfiguracje.

Siatka obejmuje 952 konfiguracje pięciu detektorów na trening walidacyjny (8568 wierszy CV łącznie). Zadanie 2 bada 79 reprezentacji, 718 konfiguracji trzech detektorów na reprezentację oraz cztery progi rekonstrukcji dla każdego AE: 56878 wierszy na fold i 511902 łącznie. Tabele obejmują też odrzucone niezbieżne dopasowania. AE ma limit 200 epok i patience 25. W raporcie i wykresach przedstawiono wyniki tej siatki.

Dodatkowa diagnostyka AE na musk porównuje tę samą konfigurację przy limitach 80 i 200 epok na trzech walidacjach. Nie zmienia wyborów głównej siatki. Plik `results/task_2/ae_budget_diagnostic.csv` i odpowiedni wykres pokazują, dlaczego lepsza rekonstrukcja nie musi poprawiać wykrywania anomalii.

Krótszy wariant `base` pozostaje dostępny po zmianie flagi w obu notatnikach zadań 1 i 2; trzeba potem przeliczyć także Zadanie 3. Nie należy mieszać wyników różnych siatek. Ukończone foldy Zadania 2 są używane ponownie wyłącznie przy zgodnym podpisie kodu, danych, wersji pakietów i zawartości CSV.

Konfiguracje wybiera walidacja, bez maksymalizacji wyniku testowego. Ponieważ rozszerzenie nastąpiło po wcześniejszym oglądaniu tego samego testu, kolejna seria jest porównaniem na znanym benchmarku, a nie niezależnym potwierdzeniem. Dalsze wnioski wymagają nowych danych.

## Metadane i źródła cech

`data/metadata/features.csv` zawiera mapowanie wszystkich cech; `mapping_checks.csv` potwierdza dopasowanie wektorów. Tabele referencyjne pozwalają odtworzyć sprawdzenie offline w EDA. Cardio pochodzi z precyzyjnych kolumn arkusza **Data** w CTG.xls, po pozostawieniu NSP=1 lub 3. Nowszy CSV zaokrągla część częstości zdarzeń. Musk i satimage-2 dopasowano bez zmiany wartości cech.

Źródła UCI, udostępnione na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- D. Campos i J. Bernardes: [Cardiotocography](https://doi.org/10.24432/C51S4N).
- D. Chapman i A. Jain: [Musk (Version 2)](https://doi.org/10.24432/C51608).
- A. Srinivasan: [Statlog (Landsat Satellite)](https://doi.org/10.24432/C55887).

W musk odtworzono pięć cząsteczek. Podział chroni przed identycznymi wektorami, ale wszystkie konformacje testowe należą do cząsteczek obecnych w development. Nie jest to ocena generalizacji na nowe cząsteczki. Satimage-2 zawiera sąsiedztwa z jednego obrazu; podział nie jest walidacją na niezależnym regionie geograficznym.

