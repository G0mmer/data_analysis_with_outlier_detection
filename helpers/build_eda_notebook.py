"""Zbuduj i opcjonalnie wykonaj notebook ogólnego EDA (bez eksperymentów)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
for key, value in {
    "MPLCONFIGDIR": ROOT / "tmp/matplotlib",
    "JUPYTER_CONFIG_DIR": ROOT / "tmp/jupyter/config",
    "JUPYTER_DATA_DIR": ROOT / "tmp/jupyter/data",
    "JUPYTER_RUNTIME_DIR": ROOT / "tmp/jupyter/runtime",
    "IPYTHONDIR": ROOT / "tmp/ipython",
}.items():
    os.environ[key] = str(value)
    value.mkdir(parents=True, exist_ok=True)

import nbformat as nbf


def build() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md("""# Ogólne EDA: Cardio, Musk i Satimage-2

Wspólna baza do zadań AZD 1-3. Zakres: pochodzenie danych, cechy, kompletność,
duplikaty, rozkłady, niezbalansowanie klas, wartości skrajne i korelacje. Wyniki
to opis danych i CSV; detektory, PCA/UMAP, autoencoder oraz ensemble należą do kolejnych zadań.

## Wymagania i decyzje

Przejrzano `general_instructions.md` oraz trzy PDF-y `tasks/Zadanie0[1-3]_AZD_2026.pdf`.
Zadanie 1 wymaga m.in. typów cech, braków, rozkładów, skrajności i liczebności klas.
Zadanie 2 potrzebuje danych z co najmniej 20-30 cechami: zestaw daje 21, 166 i 36;
Musk i Satimage-2 spełniają także wariant wymagający >=30 cech. Zadanie 3 korzysta
z wyników wcześniejszych etapów, dlatego warto zachować te same dane i późniejsze podziały.

Całe EDA ma charakter opisowy. Nie dobiera się tu parametrów, wag ani progów
z etykiet. Nie wyznaczono jeszcze zbioru testowego. W kolejnych zadaniach należy
raz ustalić train/validation/test (seed=42), zapisać indeksy i używać ich we wszystkich
porównaniach. Po zamrożeniu testu nie używać go do dalszego projektowania pipeline'u.
Skalowanie, imputacja, selekcja i uczenie reprezentacji wymagają fit wyłącznie na treningu.

W eksporcie pozostają wszystkie cechy, duplikaty i wartości skrajne.
Nie wykonujemy imputacji, winsoryzacji, balansowania, usuwania cech ani redukcji wymiarów.
Nazwy `f001`, `f002`, ... odpowiadają kolejności X w MAT; `is_anomaly`: 0=norma, 1=anomalia.
Nazw fizycznych nie zgadujemy. Dla Cardio potwierdzono zgodność z kolumnami lokalnego UCI.
"""), code("""from pathlib import Path
import os
import sys

ROOT = Path.cwd()
if not (ROOT / 'general_instructions.md').exists():
    ROOT = ROOT.parent
assert (ROOT / 'general_instructions.md').exists(), 'Uruchom notebook w katalogu projektu.'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
from helpers.general_eda import (
    DATASETS, PREPARED, RESULTS, profile_dataset, plot_dataset,
    interpretation, load_prepared, validate_exports,
)
pd.set_option('display.max_columns', 30)
pd.set_option('display.precision', 4)
"""), md("""## Źródła i warianty danych

Gotowe benchmarki pobrano z linków autora ODDS:
[Cardio](https://shebuti.com/cardiotocogrpahy-dataset/),
[Musk](https://shebuti.com/musk-dataset/),
[Satimage-2](https://shebuti.com/satimage-2-dataset/).
Pliki MAT, adresy pobrania i SHA256 są w `data/raw/odds/`.
Ponowne pobranie: `python helpers/download_odds.py`. Ponowne EDA działa lokalnie, bez sieci.

**Cardio:** ODDS ma już standaryzację. Główny eksport bierze oryginalną skalę z
`CTG.xls`, arkusz Data: odrzucono suspect (NSP=2), etykieta 1 oznacza NSP=3.
Sprawdzana jest zgodność wszystkich obserwacji i etykiet z ODDS. Osobny `cardio_odds.csv`
zachowuje wersję już standaryzowaną. W późniejszych zadaniach używaj konsekwentnie głównego pliku.

**Musk:** gotowy ODDS zawiera konformacje 3 cząsteczek non-musk i 2 musk,
a nie całe UCI clean2. Klasy są definicją benchmarku, nie ogólną definicją anomalii chemicznej.

**Satimage-2:** ODDS połączył źródłowe train/test UCI i ograniczył klasę 2 do 71
obserwacji anomalnych. Lokalnych `sat.trn` i `sat.tst` nie traktujemy jako tego samego benchmarku.
"""), code("""sources = json.loads((ROOT / 'data/raw/odds/sources.json').read_text(encoding='utf-8'))
source_table = pd.DataFrame([
    {'dataset': name, 'rows': spec['shape'][0], 'features': spec['shape'][1],
     'outliers': spec['outliers'], 'source': spec['page'], 'sha256': spec['sha256']}
    for name, spec in sources.items()
])
display(source_table)
"""), md("""## Zestawienie danych

Tabela 1 porównuje rozmiar, udział anomalii, kompletność i powtórzenia.
`majority_accuracy` to wynik trywialnego przewidywania zawsze normy, nie wynik wytrenowanego detektora.
Przy dużym niezbalansowaniu może być wysoki mimo zerowego recall anomalii.
"""), code("""analyses = {name: profile_dataset(name) for name in DATASETS}
overview = pd.DataFrame([r['summary'] for r in analyses.values()])
overview.to_csv(RESULTS / 'datasets_summary.csv', index=False, encoding='utf-8')
display(overview)
""")]
    for name in ("cardio", "musk", "satimage-2"):
        cells.extend([md(f"""## {name}

Tabela cech obejmuje liczność, typ, unikalność, braki, średnią, SD, kwantyle,
skośność, kurtozę, udział zer i udział obserwacji poza 1.5 IQR. Pełna tabela jest zapisana w CSV.
Osobne raporty diagnostyczne zachowują funkcje `analyze_X` i `analyze_y` z istniejącego helpera.
"""), code(f"""result = analyses[{name!r}]
display(result['classes'])
display(result['profile'].head(12))
display(result['x_checks'][['kolumna', 'poziom', 'problem', 'shapiro_status', 'shapiro_q_BH']])
display(Markdown(interpretation({name!r}, result)))
"""), md("""### Wykresy

Rysunek 1: liczebność klas, kompletność, SD i liczby unikalnych wartości.
Rysunki 2: histogram każdej cechy, w oryginalnej skali, po maksymalnie 24 panele.
Rysunek 3: gęstości pierwszych 6 cech osobno dla obu klas; nie pokazują proporcji klas.
Rysunek 4: boxploty pierwszych maksymalnie 20 cech po pomocniczym przeskalowaniu medianą i IQR
wyłącznie do rysunku. Dla IQR=0 cechę pomijamy na tym wykresie. Dane CSV zachowują oryginalne wartości.
Oś Y boxplotu ma skalę symlog: liniową między -2 i 2, logarytmiczną w ogonach.
Rysunek 5: korelacje Pearsona i Spearmana; silne zależności to wskazówka do późniejszej analizy reprezentacji.
Każdy histogram pokazuje pełny zakres; skrajności mogą ścisnąć główną masę rozkładu.
"""), code(f"""figures = plot_dataset({name!r}, result)
for path in figures:
    display(Markdown(f'**{{path.stem}}**'))
    display(Image(filename=str(path), width=1100))
""")])
    cells.extend([md("""## Wnioski i granice EDA

Rozkłady, zakresy i korelacje są opisem całych danych, a nie wynikiem ewaluacji.
Nie określamy tutaj, czy wyjątki są lokalne czy globalne na podstawie etykiety lub pojedynczego histogramu.
Wysoka korelacja nie oznacza automatycznie zbędnej cechy; odrzucenie normalności
nie uzasadnia automatycznej transformacji. Takie decyzje należy oceniać w treningu/walidacji.

Do późniejszego podziału dostępny jest `row_metadata.csv`: `row_id` to pozycja
wiersza w eksporcie (od 0), `duplicate_group` identyfikuje identyczne X.
Kopie jednego wektora warto umieścić w tym samym podziale; nie usuwać ich po cichu.
To nie jest identyfikator pacjenta, cząsteczki ani sąsiedztwa przestrzennego.

Musk ma tylko 2 anomalne cząsteczki: pełna ocena nowych cząsteczek z 3 podziałami
zawierającymi obie klasy jest niemożliwa. Podział losowy wierszy ma ograniczoną interpretację.
Cardio może zawierać segmenty jednego badania, a Satimage pochodzi z sąsiedztw pikseli;
benchmarki nie zapewniają pełnych identyfikatorów potrzebnych do podziału niezależnych podmiotów.
To ograniczenia, które trzeba zachować w późniejszych raportach.

## Gotowe CSV i użycie w zadaniach

Główne pliki: `data/prepared/cardio.csv`, `musk.csv`, `satimage-2.csv`.
Każdy zawiera wyłącznie cechy `f...` oraz ostatnią kolumnę `is_anomaly`; nie ma indeksu ani metadanych jako cech.
`results/eda/eda_X_*.csv` to raporty diagnostyczne, **nie dane do uczenia**.
Wyniki EDA i interpretacja są też w `results/eda/README.md`.

Poniższy przykład tylko wczytuje dane; nie wykonuje eksperymentów ani skalowania.
"""), code("""X, y = load_prepared('cardio')  # lub 'musk', 'satimage-2'
display(X.head())
print('X:', X.shape, '| y:', y.shape, '| etykiety:', sorted(y.unique()))
# Alternatywnie bez helpera:
# df = pd.read_csv(ROOT / 'data/prepared/musk.csv')
# y = df.pop('is_anomaly')
# X = df
"""), md("""## Kontrola eksportu

Kontrola ponownie czyta CSV i wymaga zgodności każdej liczby, etykiety oraz kolejności
wierszy ze źródłem analizy. Sprawdza także profile i metadane grup duplikatów.
Cardio porównuje oryginalną skalę UCI; jej zgodność z ODDS została sprawdzona przy odczycie.
"""), code("""validation = validate_exports()
validation.to_csv(RESULTS / 'export_validation.csv', index=False)
display(validation)

report = ['# Ogólne EDA do zadań AZD 1-3',
          'Źródła: general_instructions.md i trzy PDF-y w tasks/. Zakres: wyłącznie EDA.',
          'Główne dane: data/prepared/{cardio,musk,satimage-2}.csv. Kolumny f... i is_anomaly (0=norma, 1=anomalia).',
          'Cardio używa oryginalnej skali UCI CTG zweryfikowanej względem ODDS; cardio_odds.csv to wersja referencyjna.',
          'Notebook: general_eda.ipynb. Ponowne wykonanie: python helpers/build_eda_notebook.py --execute.',
          'Nie wykonano podziałów, uczenia detektorów, strojenia, imputacji ani redukcji wymiarów.',
          'Po EDA zamroź wspólny train/validation/test (seed=42) i zapisz indeksy dla wszystkich zadań. Fit transformacji tylko na treningu.',
          'Metadane wierszy: results/eda/<zbiór>/row_metadata.csv, row_id od 0; grupy identycznych X trzymaj razem w podziale.',
          'datasets_summary.csv: porównanie zbiorów. feature_profile.csv: wszystkie cechy i statystyki.',
          'W podkatalogach zbiorów: liczebność klas, statystyki według klasy, korelacje, silnie skorelowane pary, duplikaty, słownik cech i figures/.',
          'eda_X_*.csv i eda_y_*.csv to diagnostyka, nie macierze do eksperymentów.',
          'Histogramy: wszystkie cechy, pełny zakres; wykres klas: gęstości pierwszych 6 cech; boxploty: pierwsze 20 cech z IQR>0.',
          'Przeskalowanie medianą/IQR służy tylko boxplotom; oś Y symlog jest liniowa w [-2,2] i logarytmiczna w ogonach. CSV zachowują oryginalną skalę źródła analizy.',
          'Korelacje i wartości poza 1.5 IQR/3 SD są opisowe. Nie usunięto cech ani obserwacji.',
          'Wymiary: Musk i Satimage-2 mają >=30 cech; Cardio ma 21. Zestaw nadaje się do kolejnych etapów porównania reprezentacji.',
          'Nie oceniono jeszcze skuteczności detekcji ani lokalnego/globalnego charakteru anomalii.',
          'Musk ma tylko 5 cząsteczek (2 anomalne); losowy podział konformacji nie ocenia generalizacji do nowych cząsteczek.']
for name in DATASETS:
    report.extend(['## ' + name, interpretation(name, analyses[name]),
                   'Źródło: ' + sources[name]['page']])
(RESULTS / 'README.md').write_text('\\n\\n'.join(report) + '\\n', encoding='utf-8')

import importlib.metadata
versions = {p: importlib.metadata.version(p) for p in
            ['numpy', 'pandas', 'scipy', 'matplotlib', 'seaborn', 'xlrd', 'nbformat', 'nbclient', 'ipykernel']}
provenance = {'seed': 42, 'scope': 'descriptive EDA, no models or split', 'python': sys.version,
              'versions': versions, 'sources': sources,
              'cardio_feature_source': 'data/raw/CTG.xls, Data, header=1, cols=10:31, NSP in [1,3], stable sort NSP',
              'cardio_uci_sha256': __import__('hashlib').sha256((ROOT / 'data/raw/CTG.xls').read_bytes()).hexdigest()}
(RESULTS / 'provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\\n', encoding='utf-8')
print('Eksport i weryfikacja zakończone.')
""")])
    return nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (EDA)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    target = ROOT / "general_eda.ipynb"
    backup = ROOT / "tmp/general_eda.before.ipynb"
    if target.exists() and not backup.exists():
        shutil.copy2(target, backup)
    nb = build()
    if args.execute:
        from nbclient import NotebookClient
        client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
        try:
            client.execute()
        except Exception:
            nbf.write(nb, ROOT / "tmp/general_eda.failed.ipynb")
            raise
    nbf.write(nb, target)
    print(f"Zapisano {target}")
