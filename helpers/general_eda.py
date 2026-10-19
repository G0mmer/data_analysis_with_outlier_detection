"""Odtwarzalne EDA ODDS. Bez uczenia detektorów i bez przekształcania eksportu."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from helpers.download_odds import CATALOG, ROOT, validate_mat
from helpers.eda_checks import analyze_X, analyze_y

SEED = 42
DATASETS = tuple(CATALOG)
PREPARED = ROOT / "data/prepared"
RESULTS = ROOT / "results/eda"
COLORS = ["#2879a9", "#dc663f"]


def read_source(name: str) -> tuple[pd.DataFrame, pd.Series]:
    path = ROOT / f"data/raw/odds/{name}.mat"
    manifest = json.loads((path.parent / "sources.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"]:
        raise ValueError(f"Niezgodna suma kontrolna: {path}")
    values, labels = validate_mat(path, name)
    if name == "cardio":
        # ODDS zawiera z-score wyznaczony przed przyszłym podziałem. Lokalny UCI
        # pozwala zachować te same obserwacje/etykiety i odzyskać oryginalną skalę.
        raw = pd.read_excel(ROOT / "data/raw/CTG.xls", sheet_name="Data", header=1)
        selected = raw.loc[raw.NSP.isin([1, 3])].sort_values("NSP", kind="stable")
        unscaled = selected.iloc[:, 10:31].to_numpy(dtype=float)
        raw_y = selected.NSP.eq(3).to_numpy(dtype=int)
        check_z = (unscaled - unscaled.mean(axis=0)) / unscaled.std(axis=0, ddof=1)
        np.testing.assert_allclose(check_z, values, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(raw_y, labels)
        values = unscaled
    X = pd.DataFrame(values, columns=[f"f{i:03d}" for i in range(1, values.shape[1] + 1)])
    return X, pd.Series(labels, name="is_anomaly")


def load_prepared(name: str, *, root: Path | str = ROOT) -> tuple[pd.DataFrame, pd.Series]:
    """Wczytaj eksport do zadania. X zawiera wyłącznie cechy; y to etykiety 0/1."""
    if name not in DATASETS:
        raise ValueError(f"Dostępne zbiory: {DATASETS}")
    table = pd.read_csv(Path(root) / "data/prepared" / f"{name}.csv", float_precision="round_trip")
    y = table.pop("is_anomaly").astype(int)
    return table, y


def _csv(frame: pd.DataFrame | pd.Series, path: Path, *, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, encoding="utf-8", lineterminator="\n")


def feature_profile(X: pd.DataFrame) -> pd.DataFrame:
    finite = X.replace([np.inf, -np.inf], np.nan)
    profile = finite.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    profile.index.name = "feature"
    profile = profile.rename(columns={"50%": "median"})
    profile["dtype"] = X.dtypes.astype(str)
    profile["missing_count"] = X.isna().sum()
    profile["missing_fraction"] = X.isna().mean()
    profile["inf_count"] = np.isinf(X).sum()
    profile["n_unique"] = finite.nunique()
    profile["numeric_kind"] = [
        "discrete_or_category_code" if finite[c].nunique() <= 10
        and np.allclose(finite[c].dropna(), np.round(finite[c].dropna())) else "numeric"
        for c in X
    ]
    profile["zero_fraction"] = finite.eq(0).sum() / finite.notna().sum()
    profile["dominant_fraction"] = [finite[c].value_counts(normalize=True).iloc[0] for c in X]
    profile["constant"] = profile.n_unique <= 1
    profile["near_constant_99pct"] = profile.dominant_fraction >= .99
    profile["iqr"] = profile["75%"] - profile["25%"]
    profile["skewness_full"] = finite.skew()
    profile["excess_kurtosis_full"] = finite.kurt()
    outside = finite.lt(profile["25%"] - 1.5 * profile.iqr) | finite.gt(profile["75%"] + 1.5 * profile.iqr)
    profile["outside_1_5_iqr_count"] = outside.sum()
    profile["outside_1_5_iqr_fraction"] = outside.sum() / finite.notna().sum()
    return profile.reset_index()


def _correlation_pairs(correlation: pd.DataFrame, threshold: float = .9) -> pd.DataFrame:
    row, col = np.triu_indices(len(correlation), k=1)
    pairs = pd.DataFrame({"feature_a": correlation.index[row], "feature_b": correlation.columns[col],
                          "correlation": correlation.to_numpy()[row, col]})
    pairs["abs_correlation"] = pairs.correlation.abs()
    return pairs.loc[pairs.abs_correlation >= threshold].sort_values("abs_correlation", ascending=False)


def profile_dataset(name: str) -> dict:
    X, y = read_source(name)
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    # Nie usuwamy duplikatów, cech stałych ani obserwacji skrajnych.
    _csv(pd.concat([X, y], axis=1), PREPARED / f"{name}.csv")
    profile = feature_profile(X)
    with redirect_stdout(io.StringIO()) as diagnostics:
        x_checks = analyze_X(X, random_state=SEED)
        y_checks = analyze_y(y, task="classification")
    (folder / "diagnostics.txt").write_text(diagnostics.getvalue(), encoding="utf-8")
    _csv(profile, folder / "feature_profile.csv")
    # Zachowana konwencja istniejących raportów; te pliki to diagnostyka, a nie macierz X.
    _csv(x_checks, RESULTS / f"eda_X_{name}.csv")
    _csv(y_checks, RESULTS / f"eda_y_{name}.csv")
    classes = y.value_counts().sort_index().rename_axis("is_anomaly").reset_index(name="count")
    classes["fraction"] = classes["count"] / len(y)
    _csv(classes, folder / "class_balance.csv")
    by_class = pd.concat([
        X.loc[y == label].describe().T.rename_axis("feature").reset_index().assign(is_anomaly=label)
        for label in (0, 1)
    ], ignore_index=True)
    _csv(by_class, folder / "feature_stats_by_class.csv")
    pearson, spearman = X.corr(), X.corr(method="spearman")
    for method, corr in [("pearson", pearson), ("spearman", spearman)]:
        _csv(corr.rename_axis("feature"), folder / f"correlation_{method}.csv", index=True)
        _csv(_correlation_pairs(corr), folder / f"high_correlation_{method}.csv")

    # Stabilne grupy identycznych wektorów do wykorzystania przy późniejszym podziale.
    hashes = pd.util.hash_pandas_object(X, index=False)
    groups = pd.factorize(hashes, sort=False)[0]
    duplicates = X.duplicated(keep=False)
    label_counts = y.groupby(groups).nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    rows = pd.DataFrame({"row_id": np.arange(len(X)), "duplicate_group": groups,
                         "is_duplicate_X": duplicates, "conflicting_labels": np.isin(groups, list(conflicting)),
                         "is_anomaly": y})
    _csv(rows, folder / "row_metadata.csv")
    _csv(rows.loc[duplicates], folder / "duplicate_rows.csv")
    dictionary = pd.DataFrame({"feature": X.columns, "mat_column_1based": np.arange(1, X.shape[1] + 1),
                               "role": "numeric_feature", "description": "Oryginalna kolumna X z pliku ODDS; bez nadawania niepotwierdzonej semantyki."})
    if name == "cardio":
        source = pd.read_excel(ROOT / "data/raw/CTG.xls", sheet_name="Data", header=1)
        dictionary["source_feature"] = [str(c).removesuffix(".1") for c in source.columns[10:31]]
        dictionary["description"] = "Oryginalna skala UCI CTG, arkusz Data; obserwacje i etykiety zgodne z ODDS."
        benchmark_X, benchmark_y = validate_mat(ROOT / "data/raw/odds/cardio.mat", "cardio")
        _csv(pd.concat([pd.DataFrame(benchmark_X, columns=X.columns), pd.Series(benchmark_y, name="is_anomaly")], axis=1), PREPARED / "cardio_odds.csv")
    _csv(dictionary, folder / "feature_dictionary.csv")
    valid_stds = profile.loc[profile["std"] > 0, "std"]
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    summary = {
        "dataset": name, "n_rows": len(X), "n_features": X.shape[1],
        "n_normal": n0, "n_anomaly": n1, "anomaly_fraction": n1 / len(y),
        "majority_accuracy": n0 / len(y), "normal_to_anomaly_ratio": n0 / n1,
        "missing_cells": int(X.isna().sum().sum()), "inf_cells": int(np.isinf(X).sum().sum()),
        "constant_features": int(profile.constant.sum()),
        "near_constant_features_99pct": int(profile.near_constant_99pct.sum()),
        "duplicate_rows_extra": int(X.duplicated().sum()), "rows_in_duplicate_groups": int(duplicates.sum()),
        "conflicting_duplicate_groups": len(conflicting),
        "std_max_to_min": float(valid_stds.max() / valid_stds.min()),
        "high_pearson_pairs_abs_ge_0_9": len(_correlation_pairs(pearson)),
        "high_spearman_pairs_abs_ge_0_9": len(_correlation_pairs(spearman)),
        "features_abs_skew_gt_2": int((profile.skewness_full.abs() > 2).sum()),
        "source_looks_standardized": bool(np.allclose(X.mean(), 0, atol=1e-6) and np.allclose(X.std(), 1, atol=1e-6)),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"X": X, "y": y, "profile": profile, "summary": summary,
            "pearson": pearson, "spearman": spearman, "x_checks": x_checks,
            "y_checks": y_checks, "classes": classes, "rows": rows}


def plot_dataset(name: str, result: dict) -> list[Path]:
    X, y, profile = result["X"], result["y"], result["profile"]
    folder = RESULTS / name / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=.9)
    paths = []

    def save(fig, stem):
        path = folder / f"{stem}.png"
        fig.savefig(path, dpi=135, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    counts = y.value_counts().reindex([0, 1])
    axes[0, 0].bar(["Norma (0)", "Anomalia (1)"], counts, color=COLORS)
    for i, n in enumerate(counts):
        axes[0, 0].text(i, n, f"{n} ({n / len(y):.2%})", ha="center", va="bottom")
    axes[0, 0].set(title="Liczebność klas", ylabel="Liczba obserwacji", ylim=(0, counts.max() * 1.18))
    missing = profile.set_index("feature")["missing_count"]
    if missing.sum() == 0:
        axes[0, 1].text(.5, .5, "Braki NaN: 0\nWartości nieskończone: " + str(int(profile.inf_count.sum())), ha="center", va="center", transform=axes[0, 1].transAxes, fontsize=15)
        axes[0, 1].set_axis_off()
    else:
        missing.sort_values().tail(15).plot.barh(ax=axes[0, 1], color=COLORS[0])
    axes[0, 1].set_title("Kompletność macierzy cech")
    axes[1, 0].bar(np.arange(1, len(profile) + 1), profile["std"], color=COLORS[0])
    axes[1, 0].set(title="Skala cech w danych do EDA", xlabel="Numer cechy (kolejność X)", ylabel="Odchylenie standardowe (log)", yscale="log")
    axes[1, 1].hist(profile.n_unique, bins=min(25, X.shape[1]), color=COLORS[0])
    axes[1, 1].set(title="Zróżnicowanie cech", xlabel="Liczba unikalnych wartości cechy", ylabel="Liczba cech")
    fig.suptitle(f"{name} - jakość danych i niezbalansowanie", fontsize=15)
    save(fig, "01_overview")

    for start in range(0, X.shape[1], 24):
        cols = X.columns[start:start + 24]
        nrows = (len(cols) + 3) // 4
        fig, axes = plt.subplots(nrows, 4, figsize=(15, nrows * 2.3), squeeze=False, layout="constrained")
        for ax, col in zip(axes.flat, cols):
            ax.hist(X[col].replace([np.inf, -np.inf], np.nan).dropna(), bins=35, color=COLORS[0], alpha=.85)
            ax.set(title=col, ylabel="Liczba", xlabel="Wartość")
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))
        for ax in list(axes.flat)[len(cols):]:
            ax.set_axis_off()
        fig.suptitle(f"{name} - rozkłady cech {start + 1}-{start + len(cols)} (cały zbiór)", fontsize=15)
        save(fig, f"02_histograms_{start // 24 + 1:02d}")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, col in zip(axes.flat, X.columns[:6]):
        v = X[col].replace([np.inf, -np.inf], np.nan).dropna()
        bins = np.histogram_bin_edges(v, bins=35)
        for label in (0, 1):
            ax.hist(X.loc[y == label, col].dropna(), bins=bins, density=True,
                    histtype="step", linewidth=1.8, color=COLORS[label], label=f"y={label}")
        ax.set(title=col, xlabel="Wartość", ylabel="Gęstość w klasie")
        ax.legend()
    fig.suptitle(f"{name} - pierwsze 6 cech w podziale na klasy", fontsize=15)
    save(fig, "03_distributions_by_class")

    # Porównanie kształtu rozkładów; skala pomocnicza wyłącznie do rysunku.
    cols = X.columns[:min(20, X.shape[1])]
    med = X[cols].median()
    iqr = X[cols].quantile(.75) - X[cols].quantile(.25)
    scaled_for_plot = (X[cols] - med) / iqr.replace(0, np.nan)
    usable = scaled_for_plot.dropna(axis=1, how="all")
    fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
    if len(usable.columns):
        sns.boxplot(data=usable, ax=ax, color="#87bad5", fliersize=2)
    ax.set_yscale("symlog", linthresh=2)
    ax.tick_params(axis="x", rotation=60)
    ax.set(title=f"{name} - pierwsze 20 cech: ogony i asymetria", ylabel="(x - mediana) / IQR; oś symlog", xlabel="Cecha; IQR=0 pominięto na rysunku")
    save(fig, "04_boxplots")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    tick_step = max(1, X.shape[1] // 12)
    for ax, method in zip(axes, ("pearson", "spearman")):
        sns.heatmap(result[method], ax=ax, cmap="vlag", center=0, vmin=-1, vmax=1,
                    square=True, xticklabels=tick_step, yticklabels=tick_step, cbar_kws={"shrink": .7})
        ax.set_title(method.capitalize())
    fig.suptitle(f"{name} - korelacje cech, bez etykiety y", fontsize=15)
    save(fig, "05_correlations")
    return paths


def interpretation(name: str, result: dict) -> str:
    s, p = result["summary"], result["profile"]
    skewed = p.loc[p.skewness_full.abs().sort_values(ascending=False).index].head(4)
    near = p.loc[p.near_constant_99pct, "feature"].tolist()
    text = (
        f"**{name}:** {s['n_rows']} obserwacji i {s['n_features']} cech liczbowych. "
        f"Anomalie: {s['n_anomaly']} ({s['anomaly_fraction']:.2%}); stosunek norma/anomalia "
        f"{s['normal_to_anomaly_ratio']:.1f}:1. Przewidywanie zawsze normy dałoby accuracy "
        f"{s['majority_accuracy']:.2%} i recall anomalii równy 0.\n\n"
        f"Braki: {s['missing_cells']}, inf: {s['inf_cells']}. Cechy stałe: {s['constant_features']}; "
        f"niemal stałe (dominacja >=99%): {near or 'brak'}. "
        f"Dodatkowe kopie identycznych X: {s['duplicate_rows_extra']}; "
        f"grupy identycznych X ze sprzecznymi etykietami: {s['conflicting_duplicate_groups']}. "
        "Braków i rzadkich wartości nie utożsamiamy z anomalią z etykiety. Duplikaty pozostają w CSV.\n\n"
        f"Iloraz największego i najmniejszego dodatniego SD wynosi {s['std_max_to_min']:.2f}. "
        f"Liczba par o |Pearson r| >=0.9: {s['high_pearson_pairs_abs_ge_0_9']}; "
        f"o |Spearman rho| >=0.9: {s['high_spearman_pairs_abs_ge_0_9']}. "
        "Heatmapy wskazują redundancję opisową; nie usuwamy na tej podstawie cech.\n\n"
        "Największa bezwzględna skośność (pełny zbiór): "
        + ", ".join(f"{r.feature}={r.skewness_full:.2f}" for r in skewed.itertuples())
        + ". Histogramy obejmują każdą cechę, boxploty pomagają zobaczyć ogony. "
        "Porównania klas używają gęstości osobno w każdej klasie, więc pokazują kształt, a nie udział klas. "
        "Pokazano pierwsze 6 cech w kolejności źródła, bez selekcji według separacji klas.\n\n"
        "Punkty poza 1.5 IQR i 3 SD to sygnały opisowe, nie powód automatycznego usuwania. "
        "Test Shapiro-Wilka na maksymalnie 5000 obserwacjach z seed=42 i korekta BH są pomocnicze; "
        "odrzucenie normalności nie dyskwalifikuje danych ani metod detekcji."
    )
    if s["source_looks_standardized"]:
        text += ("\n\n**Skala źródła:** dostarczony ODDS ma średnie bliskie 0 i SD bliskie 1. "
                 "To zastana standaryzacja benchmarku, nie skalowanie dopasowane w tym notebooku. "
                 "Nie można uznać jej za estymację wyłącznie na przyszłym treningu. "
                 "Przy ścisłym protokole od surowych danych należy wrócić do UCI i przetwarzać je po podziale; "
                 "w raportach dla benchmarku trzeba jawnie opisać to ograniczenie.")
    if name == "cardio":
        text += ("\n\n**Skala Cardio:** plik ODDS jest już standaryzowany na całym benchmarku. "
                 "Dlatego główny `cardio.csv` bierze oryginalne wartości z lokalnego CTG.xls (arkusz Data, "
                 "21 cech, NSP=1 lub 3; pominięto 295 suspect). "
                 "Zweryfikowano wszystkie wartości po kontrolnym z-score (tolerancja 1e-6), "
                 "kolejność obserwacji i etykiety względem ODDS. Z-score służy tylko kontroli zgodności. "
                 "W CSV nie ma tego przekształcenia. `cardio_odds.csv` zachowuje gotowy benchmark jako wariant "
                 "referencyjny. Do późniejszych eksperymentów zalecany jest główny plik w oryginalnej skali. "
                 "Nie należy mieszać tych dwóch wariantów przy porównywaniu zadań. "
                 "CTG może zawierać segmenty tego samego badania; benchmark nie gwarantuje niezależności pacjentów.")
    if name == "musk":
        text += ("\n\n**Zależność obserwacji:** ODDS wybrał tylko 5 cząsteczek (3 normalne i 2 anomalne), "
                 "a wiersze to ich konformacje. Losowy podział wierszy bada nowe konformacje tych samych grup, "
                 "nie nowe cząsteczki. Nie da się utworzyć 3 rozłącznych podziałów po cząsteczce "
                 "z anomalią w każdym z nich przy tylko 2 anomalnych grupach. MAT nie zawiera identyfikatorów grup.")
    if name == "satimage-2":
        text += ("\n\n**Wariant danych:** to gotowy ODDS Satimage-2, nie pełny Satimage z UCI. "
                 "Źródłowe train/test połączono przed ograniczeniem klasy 2 do 71 anomalii. "
                 "Do późniejszych eksperymentów trzeba zdefiniować własny wspólny podział tego benchmarku.")
    return text


def validate_exports() -> pd.DataFrame:
    checks = []
    for name in DATASETS:
        source_X, source_y = read_source(name)
        X, y = load_prepared(name)
        np.testing.assert_array_equal(X.to_numpy(), source_X.to_numpy())
        np.testing.assert_array_equal(y.to_numpy(), source_y.to_numpy())
        if name == "cardio":
            reference = pd.read_csv(PREPARED / "cardio_odds.csv", float_precision="round_trip")
            ref_y = reference.pop("is_anomaly")
            mat_X, mat_y = validate_mat(ROOT / "data/raw/odds/cardio.mat", "cardio")
            np.testing.assert_array_equal(reference.to_numpy(), mat_X)
            np.testing.assert_array_equal(ref_y.to_numpy(), mat_y)
        assert list(X) == list(source_X) and "is_anomaly" not in X
        rows = pd.read_csv(RESULTS / name / "row_metadata.csv")
        assert len(rows) == len(X) and rows.row_id.tolist() == list(range(len(X)))
        assert rows.duplicate_group.nunique() == len(X.drop_duplicates())
        assert rows.groupby("duplicate_group").size().sub(1).sum() == X.duplicated().sum()
        assert rows.is_anomaly.tolist() == y.tolist()
        assert len(pd.read_csv(RESULTS / name / "feature_profile.csv")) == X.shape[1]
        checks.append({"dataset": name, "csv_equals_analysis_source": True, "rows": len(X),
                       "features": X.shape[1], "labels_0_1": True, "row_order_preserved": True})
    return pd.DataFrame(checks)
