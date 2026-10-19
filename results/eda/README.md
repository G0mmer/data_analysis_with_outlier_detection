# Ogólne EDA do zadań AZD 1-3

Źródła: general_instructions.md i trzy PDF-y w tasks/. Zakres: wyłącznie EDA.

Główne dane: data/prepared/{cardio,musk,satimage-2}.csv. Kolumny f... i is_anomaly (0=norma, 1=anomalia).

Cardio używa oryginalnej skali UCI CTG zweryfikowanej względem ODDS; cardio_odds.csv to wersja referencyjna.

Notebook: general_eda.ipynb. Ponowne wykonanie: python helpers/build_eda_notebook.py --execute.

Nie wykonano podziałów, uczenia detektorów, strojenia, imputacji ani redukcji wymiarów.

Po EDA zamroź wspólny train/validation/test (seed=42) i zapisz indeksy dla wszystkich zadań. Fit transformacji tylko na treningu.

Metadane wierszy: results/eda/<zbiór>/row_metadata.csv, row_id od 0; grupy identycznych X trzymaj razem w podziale.

datasets_summary.csv: porównanie zbiorów. feature_profile.csv: wszystkie cechy i statystyki.

W podkatalogach zbiorów: liczebność klas, statystyki według klasy, korelacje, silnie skorelowane pary, duplikaty, słownik cech i figures/.

eda_X_*.csv i eda_y_*.csv to diagnostyka, nie macierze do eksperymentów.

Histogramy: wszystkie cechy, pełny zakres; wykres klas: gęstości pierwszych 6 cech; boxploty: pierwsze 20 cech z IQR>0.

Przeskalowanie medianą/IQR służy tylko boxplotom; oś Y symlog jest liniowa w [-2,2] i logarytmiczna w ogonach. CSV zachowują oryginalną skalę źródła analizy.

Korelacje i wartości poza 1.5 IQR/3 SD są opisowe. Nie usunięto cech ani obserwacji.

Wymiary: Musk i Satimage-2 mają >=30 cech; Cardio ma 21. Zestaw nadaje się do kolejnych etapów porównania reprezentacji.

Nie oceniono jeszcze skuteczności detekcji ani lokalnego/globalnego charakteru anomalii.

Musk ma tylko 5 cząsteczek (2 anomalne); losowy podział konformacji nie ocenia generalizacji do nowych cząsteczek.

## cardio

**cardio:** 1831 obserwacji i 21 cech liczbowych. Anomalie: 176 (9.61%); stosunek norma/anomalia 9.4:1. Przewidywanie zawsze normy dałoby accuracy 90.39% i recall anomalii równy 0.

Braki: 0, inf: 0. Cechy stałe: 0; niemal stałe (dominacja >=99%): ['f006']. Dodatkowe kopie identycznych X: 9; grupy identycznych X ze sprzecznymi etykietami: 0. Braków i rzadkich wartości nie utożsamiamy z anomalią z etykiety. Duplikaty pozostają w CSV.

Iloraz największego i najmniejszego dodatniego SD wynosi 557167.31. Liczba par o |Pearson r| >=0.9: 2; o |Spearman rho| >=0.9: 2. Heatmapy wskazują redundancję opisową; nie usuwamy na tej podstawie cech.

Największa bezwzględna skośność (pełny zbiór): f006=16.52, f003=7.65, f007=4.16, f016=3.39. Histogramy obejmują każdą cechę, boxploty pomagają zobaczyć ogony. Porównania klas używają gęstości osobno w każdej klasie, więc pokazują kształt, a nie udział klas. Pokazano pierwsze 6 cech w kolejności źródła, bez selekcji według separacji klas.

Punkty poza 1.5 IQR i 3 SD to sygnały opisowe, nie powód automatycznego usuwania. Test Shapiro-Wilka na maksymalnie 5000 obserwacjach z seed=42 i korekta BH są pomocnicze; odrzucenie normalności nie dyskwalifikuje danych ani metod detekcji.

**Skala Cardio:** plik ODDS jest już standaryzowany na całym benchmarku. Dlatego główny `cardio.csv` bierze oryginalne wartości z lokalnego CTG.xls (arkusz Data, 21 cech, NSP=1 lub 3; pominięto 295 suspect). Zweryfikowano wszystkie wartości po kontrolnym z-score (tolerancja 1e-6), kolejność obserwacji i etykiety względem ODDS. Z-score służy tylko kontroli zgodności. W CSV nie ma tego przekształcenia. `cardio_odds.csv` zachowuje gotowy benchmark jako wariant referencyjny. Do późniejszych eksperymentów zalecany jest główny plik w oryginalnej skali. Nie należy mieszać tych dwóch wariantów przy porównywaniu zadań. CTG może zawierać segmenty tego samego badania; benchmark nie gwarantuje niezależności pacjentów.

Źródło: https://shebuti.com/cardiotocogrpahy-dataset/

## musk

**musk:** 3062 obserwacji i 166 cech liczbowych. Anomalie: 97 (3.17%); stosunek norma/anomalia 30.6:1. Przewidywanie zawsze normy dałoby accuracy 96.83% i recall anomalii równy 0.

Braki: 0, inf: 0. Cechy stałe: 0; niemal stałe (dominacja >=99%): brak. Dodatkowe kopie identycznych X: 0; grupy identycznych X ze sprzecznymi etykietami: 0. Braków i rzadkich wartości nie utożsamiamy z anomalią z etykiety. Duplikaty pozostają w CSV.

Iloraz największego i najmniejszego dodatniego SD wynosi 13.07. Liczba par o |Pearson r| >=0.9: 156; o |Spearman rho| >=0.9: 79. Heatmapy wskazują redundancję opisową; nie usuwamy na tej podstawie cech.

Największa bezwzględna skośność (pełny zbiór): f005=11.69, f145=11.60, f067=6.15, f147=4.76. Histogramy obejmują każdą cechę, boxploty pomagają zobaczyć ogony. Porównania klas używają gęstości osobno w każdej klasie, więc pokazują kształt, a nie udział klas. Pokazano pierwsze 6 cech w kolejności źródła, bez selekcji według separacji klas.

Punkty poza 1.5 IQR i 3 SD to sygnały opisowe, nie powód automatycznego usuwania. Test Shapiro-Wilka na maksymalnie 5000 obserwacjach z seed=42 i korekta BH są pomocnicze; odrzucenie normalności nie dyskwalifikuje danych ani metod detekcji.

**Zależność obserwacji:** ODDS wybrał tylko 5 cząsteczek (3 normalne i 2 anomalne), a wiersze to ich konformacje. Losowy podział wierszy bada nowe konformacje tych samych grup, nie nowe cząsteczki. Nie da się utworzyć 3 rozłącznych podziałów po cząsteczce z anomalią w każdym z nich przy tylko 2 anomalnych grupach. MAT nie zawiera identyfikatorów grup.

Źródło: https://shebuti.com/musk-dataset/

## satimage-2

**satimage-2:** 5803 obserwacji i 36 cech liczbowych. Anomalie: 71 (1.22%); stosunek norma/anomalia 80.7:1. Przewidywanie zawsze normy dałoby accuracy 98.78% i recall anomalii równy 0.

Braki: 0, inf: 0. Cechy stałe: 0; niemal stałe (dominacja >=99%): brak. Dodatkowe kopie identycznych X: 2; grupy identycznych X ze sprzecznymi etykietami: 0. Braków i rzadkich wartości nie utożsamiamy z anomalią z etykiety. Duplikaty pozostają w CSV.

Iloraz największego i najmniejszego dodatniego SD wynosi 1.53. Liczba par o |Pearson r| >=0.9: 71; o |Spearman rho| >=0.9: 68. Heatmapy wskazują redundancję opisową; nie usuwamy na tej podstawie cech.

Największa bezwzględna skośność (pełny zbiór): f026=-0.44, f002=-0.44, f034=-0.43, f010=-0.43. Histogramy obejmują każdą cechę, boxploty pomagają zobaczyć ogony. Porównania klas używają gęstości osobno w każdej klasie, więc pokazują kształt, a nie udział klas. Pokazano pierwsze 6 cech w kolejności źródła, bez selekcji według separacji klas.

Punkty poza 1.5 IQR i 3 SD to sygnały opisowe, nie powód automatycznego usuwania. Test Shapiro-Wilka na maksymalnie 5000 obserwacjach z seed=42 i korekta BH są pomocnicze; odrzucenie normalności nie dyskwalifikuje danych ani metod detekcji.

**Wariant danych:** to gotowy ODDS Satimage-2, nie pełny Satimage z UCI. Źródłowe train/test połączono przed ograniczeniem klasy 2 do 71 anomalii. Do późniejszych eksperymentów trzeba zdefiniować własny wspólny podział tego benchmarku.

Źródło: https://shebuti.com/satimage-2-dataset/
