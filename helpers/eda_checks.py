"""Compact EDA diagnostics for a feature matrix X and target vector y.

Functions print only warning/error diagnostics. `analyze_X` returns one row per
feature together with Shapiro-Wilk normality statistics (with Benjamini-Hochberg
FDR adjustment); `analyze_y` returns target alerts. Input objects are never mutated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_COLUMNS = ["level", "column", "issue", "details"]
_GLOBAL_X = "[entire X]"


def _show(issues: list[dict], *, max_print: int = 30) -> pd.DataFrame:
    result = pd.DataFrame(issues, columns=_COLUMNS)
    if result.empty:
        print("No warning signals detected under the configured thresholds.")
    else:
        print(f"Warning signals detected: {len(result)}")
        for row in result.head(max_print).itertuples(index=False):
            print(f"  [{row.level}] {row.column}: {row.issue} -- {row.details}")
        if len(result) > max_print:
            print(f"  ... omitted {len(result) - max_print} in console; full list in returned DataFrame.")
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
    """Feature diagnostics: missing/inf, constants, scale ratios, >sigma tails, normality.

    Shapiro-Wilk runs on at most `shapiro_sample` observations. Returns a single table
    with one row per feature, aggregated alerts, and Shapiro-Wilk / shape statistics
    (`W`, `p`, `q_BH`, `skewness`, `excess_kurtosis`).
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas.DataFrame")
    if not X.columns.is_unique:
        raise ValueError("X contains duplicate column names")
    if len(X) == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one row and one column")
    if sigma <= 0 or not 0 <= outlier_fraction <= 1 or scale_ratio <= 1:
        raise ValueError("Invalid thresholds: sigma, outlier_fraction, or scale_ratio")
    if not 0 < normality_alpha < 1 or not 3 <= shapiro_sample <= 5000:
        raise ValueError("normality_alpha must be in (0, 1) and shapiro_sample in [3, 5000]")

    is_num = X.dtypes.apply(
        lambda dt: pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt)
    )
    numeric = X.columns[is_num]
    categorical = X.columns[~is_num]
    datetime_cols = [c for c in categorical if pd.api.types.is_datetime64_any_dtype(X[c])]
    bool_cols = [c for c in categorical if pd.api.types.is_bool_dtype(X[c])]
    cat_count = len(categorical) - len(datetime_cols) - len(bool_cols)
    print(
        f"X: {len(X)} rows, {X.shape[1]} columns "
        f"(numeric: {len(numeric)}, categorical/other: {cat_count}, "
        f"boolean: {len(bool_cols)}, datetime: {len(datetime_cols)})."
    )

    issues: list[dict] = []

    def add(level: str, name: object, issue: str, details: str) -> None:
        issues.append(dict(level=level, column=str(name), issue=issue, details=details))

    for col in X.columns:
        missing = int(X[col].isna().sum())
        if missing:
            add("WARN", col, "missing values", f"{missing}/{len(X)} ({missing / len(X):.1%})")

    dup = int(X.duplicated().sum())
    if dup:
        add("WARN", _GLOBAL_X, "duplicate rows", f"{dup} duplicates ({dup / len(X):.1%})")

    stds: dict[str, float] = {}
    rng = np.random.default_rng(random_state)
    shapiro_details: list[dict] = []

    def skip_shapiro(col: object, reason: str, n: int) -> None:
        shapiro_details.append(
            dict(
                column=str(col),
                status="skipped",
                reason=reason,
                n_obs=n,
                n_test=0,
                W=np.nan,
                p_value=np.nan,
                skewness=np.nan,
                excess_kurtosis=np.nan,
            )
        )

    for col in numeric:
        arr = X[col].to_numpy(dtype=float, na_value=np.nan)
        inf_count = int(np.isinf(arr).sum())
        if inf_count:
            add("WARN", col, "+/-inf values", f"{inf_count} values")
        v = arr[np.isfinite(arr)]
        if not len(v):
            add("ERROR", col, "no finite numbers", "column contains no finite values")
            skip_shapiro(col, "no finite values", 0)
            continue

        uniques = np.unique(v).size
        if uniques == 1:
            add("WARN", col, "constant column", f"value={v[0]:.5g}")
            skip_shapiro(col, "constant column", len(v))
            continue
        if len(v) >= 100 and np.max(np.unique(v, return_counts=True)[1]) / len(v) >= 0.99:
            add("WARN", col, "near-constant feature", ">=99% of values are identical")

        if len(v) >= 20 and uniques <= 10 and pd.api.types.is_integer_dtype(X[col]):
            add("INFO", col, "possible categorical code", f"numeric column has only {uniques} unique values")

        sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        if sd <= 0:
            skip_shapiro(col, "zero standard deviation", len(v))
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
                "WARN",
                col,
                f"values beyond {sigma:g} sigma",
                f"{count}/{len(v)} ({count / len(v):.1%}), "
                f"mean={mean:.4g}, SD={sd:.4g}, "
                f"range=[{abnormal.min():.5g}, {abnormal.max():.5g}], "
                f"examples: {examples}",
            )

        if len(v) < 20 or uniques < 8:
            skip_shapiro(col, "requires >=20 samples and >=8 unique values", len(v))
        else:
            sample = v if len(v) <= shapiro_sample else rng.choice(v, size=shapiro_sample, replace=False)
            if np.unique(sample).size < 3:
                skip_shapiro(col, "too few unique values in sample", len(v))
            else:
                test = stats.shapiro(sample)
                p = float(test.pvalue)
                shapiro_details.append(
                    dict(
                        column=str(col),
                        status="pending BH adjustment",
                        reason="",
                        n_obs=len(v),
                        n_test=len(sample),
                        W=float(test.statistic),
                        p_value=p,
                        skewness=float(stats.skew(sample, bias=False)),
                        excess_kurtosis=float(stats.kurtosis(sample, fisher=True, bias=False)),
                    )
                )

    positive_stds = [sd for sd in stds.values() if sd > 0]
    if len(positive_stds) >= 2:
        ordered = sorted(stds.items(), key=lambda pair: pair[1])
        ratio = ordered[-1][1] / ordered[0][1]
        if ratio > scale_ratio:
            add(
                "WARN",
                _GLOBAL_X,
                "large feature scale disparity",
                f"max(SD)/min(SD)={ratio:.1f}; smallest: {ordered[0]}, largest: {ordered[-1]}",
            )

    for col in categorical:
        s = X[col].dropna()
        if col in datetime_cols:
            add("INFO", col, "datetime column", "may require dedicated encoding or temporal splitting")
            continue
        if s.empty:
            add("ERROR", col, "empty column", "all values are NA")
            continue
        counts = s.value_counts(dropna=False)
        k = len(counts)
        if k == 1:
            add("WARN", col, "constant column", f"category={str(counts.index[0])[:40]}")
        elif k >= 20 and (k > 50 or k / len(s) > 0.5):
            add(
                "WARN",
                col,
                "high cardinality",
                f"{k} categories across {len(s)} rows; min={int(counts.iloc[-1])}, max={int(counts.iloc[0])}",
            )
        if len(s) >= 100 and counts.iloc[0] / len(s) >= 0.98 and k > 1:
            add("INFO", col, "dominant category", f"{str(counts.index[0])[:35]}: {counts.iloc[0] / len(s):.1%}")
        if k > 1 and int(counts.iloc[-1]) == 1:
            add("INFO", col, "rare category", f"categories: {k}; min=1, max={int(counts.iloc[0])}")
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            converted = pd.to_numeric(s, errors="coerce")
            if converted.notna().mean() >= 0.95:
                add("INFO", col, "numbers stored as text", f"{converted.notna().mean():.1%} parseable as numeric")

    alerts = _show(issues, max_print=max_print)

    details = pd.DataFrame(
        shapiro_details,
        columns=["column", "status", "reason", "n_obs", "n_test", "W", "p_value", "skewness", "excess_kurtosis"],
    )

    # Benjamini-Hochberg FDR adjustment across all tested features (exploratory under correlation).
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
            "rejected H0 (BH)",
            "not rejected H0 (BH)",
        )

    accepted = int((details["status"] == "not rejected H0 (BH)").sum())
    rejected = int((details["status"] == "rejected H0 (BH)").sum())
    skipped = int((details["status"] == "skipped").sum())
    tested = accepted + rejected
    if tested:
        print(
            f"Shapiro-Wilk + BH (alpha={normality_alpha:g}): "
            f"{accepted}/{tested} not rejected ({accepted / tested:.1%}); "
            f"{rejected}/{tested} rejected ({rejected / tested:.1%}); "
            f"skipped {skipped}."
        )
    else:
        print(f"Shapiro-Wilk: no eligible features; skipped {skipped}.")

    rows = []
    for name in list(X.columns) + ([_GLOBAL_X] if (alerts["column"] == _GLOBAL_X).any() else []):
        name_str = str(name)
        sub = alerts.loc[alerts["column"] == name_str]
        severity = (
            "ERROR"
            if (sub["level"] == "ERROR").any()
            else "WARN"
            if (sub["level"] == "WARN").any()
            else "INFO"
            if not sub.empty
            else "OK"
        )
        rows.append(
            {
                "source": "X",
                "column": name_str,
                "dtype": str(X[name].dtype) if name in X.columns else "summary",
                "level": severity,
                "issue": "; ".join(sub["issue"].astype(str)),
                "details": " | ".join(sub["details"].astype(str)),
            }
        )
    result = pd.DataFrame(rows)
    normality_columns = {
        "status": "shapiro_status",
        "reason": "shapiro_skip_reason",
        "n_obs": "shapiro_n_available",
        "n_test": "shapiro_n_test",
        "W": "shapiro_W",
        "p_value": "shapiro_p",
        "q_BH": "shapiro_q_BH",
        "skewness": "skewness",
        "excess_kurtosis": "excess_kurtosis",
    }
    result = result.merge(
        details.rename(columns=normality_columns),
        on="column",
        how="left",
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
    """Target diagnostics; task in {'auto', 'classification', 'regression'}."""
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y must be a Series or single-column DataFrame")
        s = y.iloc[:, 0]
    elif isinstance(y, pd.Series):
        s = y
    else:
        raise TypeError("y must be a pandas.Series or single-column DataFrame")
    if task not in {"auto", "classification", "regression"}:
        raise ValueError("task must be 'auto', 'classification', or 'regression'")
    if imbalance_ratio <= 1 or min_class_count < 1:
        raise ValueError("Invalid imbalance_ratio or min_class_count")

    issues: list[dict] = []

    def add(level: str, issue: str, details: str) -> None:
        issues.append(dict(level=level, column=str(s.name or "y"), issue=issue, details=details))

    missing = int(s.isna().sum())
    if missing:
        add("ERROR", "missing labels", f"{missing}/{len(s)} ({missing / max(len(s), 1):.1%})")
    valid = s.dropna()
    if valid.empty:
        print(f"y: {len(s)} rows, all values missing.")
        return _show(issues, max_print=max_print)

    numeric = pd.api.types.is_numeric_dtype(valid) and not pd.api.types.is_bool_dtype(valid)
    k = int(valid.nunique())
    if task == "auto":
        if not numeric:
            inferred = "classification"
        else:
            values = valid.to_numpy(dtype=float)
            finite_values = values[np.isfinite(values)]
            integer_like = bool(
                len(finite_values) and np.all(np.isclose(finite_values, np.round(finite_values)))
            )
            inferred = (
                "classification"
                if k <= 2 or (integer_like and k <= min(30, max(10, int(0.05 * len(valid)))))
                else "regression"
            )
    else:
        inferred = task
    print(f"y: {len(s)} rows, {k} unique values; inferred task: {inferred}" + (" (heuristic)" if task == "auto" else ""))

    if k == 1:
        add("ERROR", "constant target", "single unique value: no signal for training/evaluation")
        return _show(issues, max_print=max_print)

    if numeric:
        arr = valid.to_numpy(dtype=float)
        n_inf = int(np.isinf(arr).sum())
        if n_inf:
            add("ERROR", "target contains +/-inf", f"{n_inf} values")

    if inferred == "classification":
        counts = valid.value_counts()
        minority = int(counts.iloc[-1])
        majority = int(counts.iloc[0])
        if expected_binary and k != 2:
            add("WARN", "non-binary target", f"{k} classes; anomaly detection typically expects 0/1")
        if expected_binary and k == 2 and set(valid.unique()) != {0, 1}:
            add("INFO", "non-standard labels", "map explicitly to 0=normal, 1=anomaly")
        if majority / minority > imbalance_ratio:
            distribution = ", ".join(f"{str(v)[:25]}={n} ({n / len(valid):.1%})" for v, n in counts.head(8).items())
            add("WARN", "strong class imbalance", f"max/min={majority / minority:.1f}; {distribution}")
        if minority < min_class_count:
            add("WARN", "very small minority class", f"smallest class has {minority} samples -- unstable evaluation")
    else:
        if not numeric:
            add("ERROR", "non-numeric regression target", "regression requires numeric values")
        else:
            finite = valid.to_numpy(dtype=float)
            finite = finite[np.isfinite(finite)]
            if len(finite) > 2 and np.std(finite) > 0:
                skew = float(stats.skew(finite, bias=False))
                if abs(skew) > 2:
                    add("INFO", "strongly skewed target", f"skew={skew:.2f}")
    return _show(issues, max_print=max_print)
