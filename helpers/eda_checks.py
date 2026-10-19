"""Kompaktowe testy EDA dla macierzy cech X i celu y.

Funkcje wypisują tylko diagnostykę podejrzanych cech. analyze_X zwraca
jeden wiersz na cechę, wraz z testem normalności w osobnych kolumnach;
analyze_y zwraca alerty. Można połączyć wyniki w jeden CSV.
Nie modyfikują danych wejściowych.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_COLUMNS = ["poziom", "kolumna", "problem", "szczegóły"]
_GLOBAL_X = "[cały zbiór X]"


def _show(issues: list[dict], *, max_print: int = 30) -> pd.DataFrame:
    result = pd.DataFrame(issues, columns=_COLUMNS)
    if result.empty:
        print("Brak istotnych sygnałów ostrzegawczych przy przyjętych progach.")
    else:
        print(f"Liczba sygnałów ostrzegawczych: {len(result)}")
        for row in result.head(max_print).itertuples(index=False):
            print(f"  [{row.poziom}] {row.kolumna}: {row.problem} — {row.szczegóły}")
        if len(result) > max_print:
            print(f"  ... pominięto w konsoli {len(result) - max_print}; pełna lista w wyniku funkcji.")
    return result


def analyze_X(
    X: pd.DataFrame,
    *,
    sigma: float = 3.0,
    outlier_fraction: float = 0.01,
    scale_ratio: float = 100.0,
    normality_alpha: float = 0.01,
    shapiro_sample: int = 5000,
    random_state: int = 42,
    max_print: int = 30,
) -> pd.DataFrame:
    """Diagnostyka cech: null/inf, stałe, skala, >sigma, normalność, kategorie.

    Test Shapiro jest wykonywany na co najwyżej `shapiro_sample` obserwacjach.
    W konsoli pokazuje tylko zbiorczy wynik Shapiro-Wilka (bez listy cech).
    Zwraca JEDNĄ tabelę: jeden wiersz na cechę, alerty i statystyki
    Shapiro-Wilka jako zwykłe kolumny (W, p, q_BH, skośność, kurtoza).
    Korekta Benjamini-Hochberga (q_BH) ogranicza problem wielu testów.
    Nieodrzucenie H0 nie dowodzi normalności; znaczący wynik testu
    przy dużej liczbie obserwacji nie musi oznaczać dużego odchylenia.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X musi być pandas.DataFrame")
    if not X.columns.is_unique:
        raise ValueError("X ma powtarzające się nazwy kolumn")
    if len(X) == 0 or X.shape[1] == 0:
        raise ValueError("X musi zawierać wiersze i kolumny")
    if sigma <= 0 or not 0 <= outlier_fraction <= 1 or scale_ratio <= 1:
        raise ValueError("Niepoprawne progi: sigma, outlier_fraction lub scale_ratio")
    if not 0 < normality_alpha < 1 or not 3 <= shapiro_sample <= 5000:
        raise ValueError("normality_alpha musi być w (0, 1), a shapiro_sample w [3, 5000]")

    is_num = X.dtypes.apply(
        lambda dt: pd.api.types.is_numeric_dtype(dt)
        and not pd.api.types.is_bool_dtype(dt)
    )
    numeric = X.columns[is_num]
    categorical = X.columns[~is_num]
    datetime_cols = [c for c in categorical if pd.api.types.is_datetime64_any_dtype(X[c])]
    bool_cols = [c for c in categorical if pd.api.types.is_bool_dtype(X[c])]
    cat_count = len(categorical) - len(datetime_cols) - len(bool_cols)
    print(
        f"X: {len(X)} wierszy, {X.shape[1]} kolumn "
        f"(numeryczne: {len(numeric)}, kategoryczne/inne: {cat_count}, "
        f"logiczne: {len(bool_cols)}, czasowe: {len(datetime_cols)})."
    )

    issues: list[dict] = []

    def add(level: str, name: object, problem: str, details: str) -> None:
        issues.append(dict(poziom=level, kolumna=str(name), problem=problem, szczegóły=details))

    for col in X.columns:
        missing = int(X[col].isna().sum())
        if missing:
            add("WARN", col, "brakujące wartości", f"{missing}/{len(X)} ({missing / len(X):.1%})")

    dup = int(X.duplicated().sum())
    if dup:
        add("WARN", _GLOBAL_X, "zduplikowane wiersze", f"{dup} duplikatów ({dup / len(X):.1%})")

    stds: dict[str, float] = {}
    rng = np.random.default_rng(random_state)
    shapiro_details: list[dict] = []

    def skip_shapiro(col: object, reason: str, n: int) -> None:
        shapiro_details.append(dict(
            kolumna=str(col), status="pominięto", powód=reason,
            n_obserwacji=n, n_test=0, W=np.nan, p_value=np.nan,
            skewness=np.nan, excess_kurtosis=np.nan,
        ))

    for col in numeric:
        arr = X[col].to_numpy(dtype=float, na_value=np.nan)
        inf_count = int(np.isinf(arr).sum())
        if inf_count:
            add("WARN", col, "wartości +/-inf", f"{inf_count} wartości")
        v = arr[np.isfinite(arr)]
        if not len(v):
            add("ERROR", col, "brak poprawnych liczb", "kolumna nie zawiera wartości skończonych")
            skip_shapiro(col, "brak wartości skończonych", 0)
            continue

        uniques = np.unique(v).size
        if uniques == 1:
            add("WARN", col, "kolumna stała", f"wartość={v[0]:.5g}")
            skip_shapiro(col, "kolumna stała", len(v))
            continue
        if len(v) >= 100 and np.max(np.unique(v, return_counts=True)[1]) / len(v) >= 0.99:
            add("WARN", col, "niemal stała cecha", ">=99% wartości jest identycznych")

        if len(v) >= 20 and uniques <= 10 and pd.api.types.is_integer_dtype(X[col]):
            add("INFO", col, "możliwy kod kategorii", f"liczbowa kolumna ma tylko {uniques} wartości")

        sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        if sd <= 0:
            skip_shapiro(col, "zerowe odchylenie standardowe", len(v))
            continue
        stds[str(col)] = sd
        mean = float(np.mean(v))
        z = np.abs((v - mean) / sd)
        mask = z > sigma
        count = int(mask.sum())
        if count and (count / len(v) > outlier_fraction or z.max() > 6):
            abnormal = v[mask]
            examples = ", ".join(f"{value:.5g}" for value in abnormal[:4])
            add(
                "WARN", col, f"obserwacje poza {sigma:g}σ",
                f"{count}/{len(v)} ({count / len(v):.1%}), "
                f"średnia={mean:.4g}, SD={sd:.4g}, "
                f"zakres odstających=[{abnormal.min():.5g}, {abnormal.max():.5g}], "
                f"przykłady: {examples}",
            )

        if len(v) < 20 or uniques < 8:
            skip_shapiro(col, "wymagane min. 20 próbek i 8 różnych wartości", len(v))
        else:
            sample = (v if len(v) <= shapiro_sample else
                      rng.choice(v, size=shapiro_sample, replace=False))
            if np.unique(sample).size < 3:
                skip_shapiro(col, "zbyt mało różnych wartości w próbce", len(v))
            else:
                test = stats.shapiro(sample)
                p = float(test.pvalue)
                shapiro_details.append(dict(
                    kolumna=str(col),
                    status="oczekuje na korektę BH",
                    powód="",
                    n_obserwacji=len(v), n_test=len(sample),
                    W=float(test.statistic), p_value=p,
                    skewness=float(stats.skew(sample, bias=False)),
                    excess_kurtosis=float(stats.kurtosis(sample, fisher=True, bias=False)),
                ))

    positive_stds = [sd for sd in stds.values() if sd > 0]
    if len(positive_stds) >= 2:
        ordered = sorted(stds.items(), key=lambda pair: pair[1])
        ratio = ordered[-1][1] / ordered[0][1]
        if ratio > scale_ratio:
            add(
                "WARN", _GLOBAL_X, "duża różnica skal cech",
                f"max(SD)/min(SD)={ratio:.1f}; "
                f"najmniejsze: {ordered[0]}, największe: {ordered[-1]}",
            )

    for col in categorical:
        s = X[col].dropna()
        if col in datetime_cols:
            add("INFO", col, "kolumna czasowa", "może wymagać osobnej reprezentacji lub podziału czasowego")
            continue
        if s.empty:
            add("ERROR", col, "kolumna bez danych", "wszystkie wartości to NA")
            continue
        counts = s.value_counts(dropna=False)
        k = len(counts)
        if k == 1:
            add("WARN", col, "kolumna stała", f"kategoria={str(counts.index[0])[:40]}")
        elif k >= 20 and (k > 50 or k / len(s) > 0.5):
            add("WARN", col, "wysoka liczba kategorii", f"{k} kategorii na {len(s)} obserwacji; najmniejsza: {int(counts.iloc[-1])}, największa: {int(counts.iloc[0])}")
        if len(s) >= 100 and counts.iloc[0] / len(s) >= 0.98 and k > 1:
            add("INFO", col, "dominująca kategoria", f"{str(counts.index[0])[:35]}: {counts.iloc[0] / len(s):.1%}")
        if k > 1 and int(counts.iloc[-1]) == 1:
            add("INFO", col, "rzadka kategoria", f"kategorii: {k}; min=1, max={int(counts.iloc[0])}")
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            converted = pd.to_numeric(s, errors="coerce")
            if converted.notna().mean() >= 0.95:
                add("INFO", col, "liczby zapisane jako tekst", f"{converted.notna().mean():.1%} wartości daje się sparsować")

    # Tylko alerty trafiają do konsoli. Wynik zawiera także cechy bez alertów.
    alerts = _show(issues, max_print=max_print)

    details = pd.DataFrame(shapiro_details, columns=[
        "kolumna", "status", "powód", "n_obserwacji", "n_test", "W", "p_value",
        "skewness", "excess_kurtosis",
    ])

    # Korekta FDR Benjamini-Hochberga dla wszystkich przetestowanych cech.
    # Przy silnych zależnościach między cechami traktujemy ją eksploracyjnie.
    details["q_BH"] = np.nan
    tested_mask = details["p_value"].notna()
    pvalues = details.loc[tested_mask, "p_value"].to_numpy(dtype=float)
    if len(pvalues):
        order = np.argsort(pvalues)
        m = len(pvalues)
        ranked = pvalues[order] * m / np.arange(1, m + 1)
        adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
        adjusted = np.empty(m, dtype=float)
        adjusted[order] = np.clip(adjusted_sorted, 0, 1)
        details.loc[tested_mask, "q_BH"] = adjusted
        details.loc[tested_mask, "status"] = np.where(
            adjusted < normality_alpha,
            "odrzucono H0 (BH)",
            "nie odrzucono H0 (BH)",
        )

    accepted = int((details["status"] == "nie odrzucono H0 (BH)").sum())
    rejected = int((details["status"] == "odrzucono H0 (BH)").sum())
    skipped = int((details["status"] == "pominięto").sum())
    tested = accepted + rejected
    if tested:
        print(
            f"Shapiro-Wilk + BH (alpha={normality_alpha:g}): "
            f"{accepted}/{tested} bez podstaw do odrzucenia H0 ({accepted/tested:.1%}); "
            f"{rejected}/{tested} z odrzuconą H0 ({rejected/tested:.1%}); "
            f"pominięto {skipped}."
        )
    else:
        print(f"Shapiro-Wilk: brak cech kwalifikujących się do testu; pominięto {skipped}.")

    # Raport: 1 wiersz na cechę, alerty zagregowane do kolumny „problem”.
    # Wpisy globalne (np. duża różnica skali, duplikaty) to osobny wiersz.
    rows = []
    for name in list(X.columns) + ([_GLOBAL_X] if (alerts["kolumna"] == _GLOBAL_X).any() else []):
        name_str = str(name)
        sub = alerts.loc[alerts["kolumna"] == name_str]
        severity = ("ERROR" if (sub["poziom"] == "ERROR").any() else
                    "WARN" if (sub["poziom"] == "WARN").any() else
                    "INFO" if not sub.empty else "OK")
        rows.append({
            "źródło": "X",
            "kolumna": name_str,
            "typ_danych": str(X[name].dtype) if name in X.columns else "podsumowanie",
            "poziom": severity,
            "problem": "; ".join(sub["problem"].astype(str)),
            "szczegóły": " | ".join(sub["szczegóły"].astype(str)),
        })
    result = pd.DataFrame(rows)
    normality_columns = {
        "status": "shapiro_status",
        "powód": "shapiro_powód_pominięcia",
        "n_obserwacji": "shapiro_n_dostępnych",
        "n_test": "shapiro_n_test",
        "W": "shapiro_W",
        "p_value": "shapiro_p",
        "q_BH": "shapiro_q_BH",
        "skewness": "skośność",
        "excess_kurtosis": "kurtoza_nadmiarowa",
    }
    result = result.merge(
        details.rename(columns=normality_columns), on="kolumna", how="left",
        validate="one_to_one",
    )
    return result


def analyze_y(
    y: pd.DataFrame | pd.Series,
    *,
    task: str = "auto",
    expected_binary: bool = True,
    imbalance_ratio: float = 5.0,
    min_class_count: int = 20,
    max_print: int = 30,
) -> pd.DataFrame:
    """Diagnostyka targetu; task: auto / classification / regression.

    Tryb auto jest heurystyką, więc dla niejednoznacznego y podaj task jawnie.
    """
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y musi być Series lub DataFrame z dokładnie jedną kolumną")
        s = y.iloc[:, 0]
    elif isinstance(y, pd.Series):
        s = y
    else:
        raise TypeError("y musi być pandas.Series albo jednokolumnowym DataFrame")
    if task not in {"auto", "classification", "regression"}:
        raise ValueError("task: 'auto', 'classification' lub 'regression'")
    if imbalance_ratio <= 1 or min_class_count < 1:
        raise ValueError("Niepoprawny imbalance_ratio albo min_class_count")
    issues: list[dict] = []

    def add(level: str, problem: str, details: str) -> None:
        issues.append(dict(poziom=level, kolumna=str(s.name or "y"), problem=problem, szczegóły=details))

    missing = int(s.isna().sum())
    if missing:
        add("ERROR", "brak etykiet", f"{missing}/{len(s)} ({missing / max(len(s), 1):.1%})")
    valid = s.dropna()
    if valid.empty:
        print(f"y: {len(s)} wierszy, wszystkie wartości brakujące.")
        return _show(issues, max_print=max_print)

    numeric = pd.api.types.is_numeric_dtype(valid) and not pd.api.types.is_bool_dtype(valid)
    k = int(valid.nunique())
    if task == "auto":
        if not numeric:
            inferred = "classification"
        else:
            values = valid.to_numpy(dtype=float)
            finite_values = values[np.isfinite(values)]
            integer_like = bool(len(finite_values) and np.all(np.isclose(finite_values, np.round(finite_values))))
            inferred = (
                "classification"
                if k <= 2 or (integer_like and k <= min(30, max(10, int(0.05 * len(valid)))))
                else "regression"
            )
    else:
        inferred = task
    print(f"y: {len(s)} wierszy, {k} unikalnych wartości; typ zadania: {inferred}"
          + (" (heurystyka)" if task == "auto" else ""))

    if k == 1:
        add("ERROR", "stały target", "tylko jedna wartość: brak informacji do uczenia/oceny")
        return _show(issues, max_print=max_print)

    if numeric:
        arr = valid.to_numpy(dtype=float)
        n_inf = int(np.isinf(arr).sum())
        if n_inf:
            add("ERROR", "target zawiera +/-inf", f"{n_inf} wartości")

    if inferred == "classification":
        counts = valid.value_counts()
        minority = int(counts.iloc[-1])
        majority = int(counts.iloc[0])
        if expected_binary and k != 2:
            add("WARN", "target nie jest binarny", f"{k} klas; detekcja anomalii zwykle wymaga 0/1")
        if expected_binary and k == 2 and set(valid.unique()) != {0, 1}:
            add("INFO", "niestandardowe etykiety", "ustal mapowanie: 0=norma, 1=anomalia")
        if majority / minority > imbalance_ratio:
            distribution = ", ".join(f"{str(v)[:25]}={n} ({n / len(valid):.1%})" for v, n in counts.head(8).items())
            add("WARN", "silne niezbalansowanie", f"max/min={majority / minority:.1f}; {distribution}")
        if minority < min_class_count:
            add("WARN", "bardzo mała klasa", f"najmniejsza klasa ma {minority} próbek — niestabilna ewaluacja")
    else:
        if not numeric:
            add("ERROR", "nieliczbowy target regresyjny", "regresja wymaga wartości liczbowych")
        else:
            finite = valid.to_numpy(dtype=float)
            finite = finite[np.isfinite(finite)]
            if len(finite) > 2 and np.std(finite) > 0:
                skew = float(stats.skew(finite, bias=False))
                if abs(skew) > 2:
                    add("INFO", "silnie asymetryczny target", f"skew={skew:.2f}")
    return _show(issues, max_print=max_print)
