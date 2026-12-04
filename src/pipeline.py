"""Core data splitting, detector fitting, scoring, and evaluation utilities.

Shared across all task notebooks and the multi-seed robustness evaluation.
All anomaly scores follow the convention: larger value = more anomalous.
"""

from __future__ import annotations

import json
import os
import warnings
from itertools import product
from pathlib import Path
from time import perf_counter

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

SEED = 42
N_JOBS = 3
NAMES = ["cardio", "musk", "satimage-2"]
METRICS = ["euclidean", "manhattan", "cosine"]


def find_root(start: Path | None = None) -> Path:
    """Locate repository root containing data/raw."""
    root = (start or Path.cwd()).resolve()
    while not (root / "data/raw").exists() and root != root.parent:
        root = root.parent
    return root


ROOT = find_root()


def load_prepared_data(root: Path | None = None) -> dict[str, pd.DataFrame]:
    base = root or ROOT
    return {name: pd.read_csv(base / f"data/prepared/{name}.csv") for name in NAMES}


def get_grid_constants(search_grid: str = "extended") -> tuple[list, list[int]]:
    assert search_grid in ["base", "extended"]
    contaminations = (
        [0.01, 0.03, 0.05, 0.10, "auto"]
        if search_grid == "base"
        else [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, "auto"]
    )
    neighbors = [5, 20, 50] if search_grid == "base" else [5, 10, 20, 35, 50, 100]
    return contaminations, neighbors


def config_key(config: dict) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def arrays(
    dataset: str,
    fold: int | None = None,
    data: dict[str, pd.DataFrame] | None = None,
):
    """Return train/eval scaled feature matrices, labels, indices, and fitted scaler.

    If fold is None, returns full development as train and frozen test as eval.
    Otherwise returns 2 CV folds as train and the held-out fold as eval.
    StandardScaler is always fitted strictly on the training indices.
    """
    source = data if data is not None else load_prepared_data()
    df = source[dataset]
    X = df.filter(regex=r"^f\d+$").to_numpy(float)
    y = df.is_anomaly.to_numpy(int)
    dev = df.partition.eq("development").to_numpy()

    if fold is None:
        tr, va = np.flatnonzero(dev), np.flatnonzero(~dev)
    else:
        tr = np.flatnonzero(dev & df.fold.ne(fold).to_numpy())
        va = np.flatnonzero(dev & df.fold.eq(fold).to_numpy())

    assert not set(df.group_id.iloc[tr]) & set(df.group_id.iloc[va])
    scaler = StandardScaler().fit(X[tr])
    return scaler.transform(X[tr]), y[tr], scaler.transform(X[va]), y[va], tr, va, scaler


def metrics(y, score, pred) -> dict[str, float]:
    assert np.isfinite(score).all()
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        ap=average_precision_score(y, score),
        roc_auc=roc_auc_score(y, score),
    )


def normalize(train_score, eval_score, method: str) -> np.ndarray:
    """Normalize evaluation scores relative to the training score distribution."""
    a, b = np.asarray(train_score), np.asarray(eval_score)
    if method == "minmax":
        return np.clip((b - a.min()) / max(float(np.ptp(a)), 1e-12), 0, 1)
    if method == "robust_sigmoid":
        med = np.median(a)
        iqr = max(float(np.percentile(a, 75) - np.percentile(a, 25)), 1e-12)
        return 1 / (1 + np.exp(-np.clip((b - med) / iqr, -30, 30)))
    if method == "rank_ecdf":
        return np.searchsorted(np.sort(a), b, side="right") / len(a)
    raise ValueError(f"Unknown normalization method: {method}")


def optimal_threshold(y, score) -> float:
    """Return the score threshold maximizing F1 on the precision-recall curve."""
    p, r, t = precision_recall_curve(y, score)
    f = np.divide(
        2 * p[:-1] * r[:-1],
        p[:-1] + r[:-1],
        out=np.zeros(len(t)),
        where=(p[:-1] + r[:-1]) > 0,
    )
    return float(t[np.argmax(f)])


def chaining_distance(local_D: np.ndarray) -> np.ndarray:
    """Vectorized Prim's algorithm for average chaining distance (ac-dist, Tang et al. 2002).

    local_D has shape (N, k + 1, k + 1) with index 0 denoting the query point.
    """
    N, kp1, _ = local_D.shape
    k = kp1 - 1
    row_idx = np.arange(N)
    visited = np.zeros((N, kp1), dtype=bool)
    visited[:, 0] = True
    min_dist = local_D[:, 0, :].copy()
    min_dist[:, 0] = np.inf
    edges = np.empty((N, k), dtype=float)

    for step in range(k):
        next_node = np.argmin(min_dist, axis=1)
        edges[:, step] = min_dist[row_idx, next_node]
        visited[row_idx, next_node] = True
        new_dists = local_D[row_idx, next_node, :]
        min_dist = np.minimum(min_dist, new_dists)
        min_dist[visited] = np.inf

    weights = 2.0 * np.arange(k, 0, -1, dtype=float) / (k * (k + 1))
    return edges @ weights


def base_grid(model: str, search_grid: str = "extended") -> list[dict]:
    _, neighbors = get_grid_constants(search_grid)
    if search_grid == "extended":
        if model == "IsolationForest":
            return [
                dict(n_estimators=n, max_samples=m, bootstrap=b)
                for n, m, b in product(
                    [50, 100, 200, 500],
                    [128, 256, 0.25, 0.5, 0.75],
                    [False, True],
                )
            ]
        if model in ["LOF", "COF"]:
            return [dict(n_neighbors=k, metric=m) for k, m in product(neighbors, METRICS)]
        if model == "OneClassSVM":
            return [
                dict(kernel=k, gamma=g, nu=n)
                for k, g, n in product(
                    ["rbf", "sigmoid", "poly"],
                    ["scale", "auto", 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                    [0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
                )
            ] + [
                dict(kernel="linear", gamma="scale", nu=n)
                for n in [0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3]
            ]
        if model == "DBSCAN":
            return [
                dict(min_samples=k, eps_quantile=q)
                for k, q in product(
                    [3, 5, 10, 20, 35, 50],
                    [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.98, 0.99, 0.995],
                )
            ]

    if model == "IsolationForest":
        return [
            dict(n_estimators=n, max_samples=m, bootstrap=b)
            for n, m, b in product([100, 200], [128, 256], [False, True])
        ]
    if model in ["LOF", "COF"]:
        return [dict(n_neighbors=k, metric=m) for k, m in product(neighbors, METRICS)]
    if model == "OneClassSVM":
        return [
            dict(kernel=k, gamma=g, nu=n)
            for k, g, n in product(["rbf", "sigmoid"], ["scale", 0.01, 0.1], [0.01, 0.03, 0.05, 0.1, 0.2])
        ] + [
            dict(kernel="linear", gamma="scale", nu=n)
            for n in [0.01, 0.03, 0.05, 0.1, 0.2]
        ]
    if model == "DBSCAN":
        return [
            dict(min_samples=k, eps_quantile=q)
            for k, q in product([5, 10, 20, 35], [0.5, 0.75, 0.85, 0.9, 0.95, 0.98])
        ]
    raise ValueError(f"Unknown model: {model}")


def fit_scores(model: str, config: dict, tr: np.ndarray, ev: np.ndarray, seed: int = SEED):
    """Fit detector on tr only; return (train_scores, eval_scores, native_cutoff, fitted_model)."""
    if model == "IsolationForest":
        fitted = IsolationForest(**config, contamination="auto", random_state=seed, n_jobs=1).fit(tr)
        a, b = -fitted.score_samples(tr), -fitted.score_samples(ev)
        cutoff = 0.5
    elif model == "LOF":
        fitted = LocalOutlierFactor(**config, contamination="auto", novelty=True, n_jobs=1).fit(tr)
        a, b = -fitted.negative_outlier_factor_, -fitted.score_samples(ev)
        cutoff = 1.5
    elif model == "OneClassSVM":
        fitted = OneClassSVM(**config, max_iter=100000).fit(tr)
        if fitted.fit_status_:
            raise RuntimeError("OC-SVM did not converge")
        a, b = -fitted.decision_function(tr), -fitted.decision_function(ev)
        cutoff = 0.0
    elif model == "DBSCAN":
        k = config["min_samples"]
        d = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(tr).kneighbors(tr)[0][:, -1]
        cutoff = max(float(np.quantile(d, config["eps_quantile"])), 1e-9)
        fitted = DBSCAN(eps=cutoff, min_samples=k, n_jobs=1).fit(tr)
        cores = tr[fitted.core_sample_indices_]
        if len(cores):
            nn = NearestNeighbors(n_neighbors=1, n_jobs=1).fit(cores)
            a, b = nn.kneighbors(tr)[0][:, 0], nn.kneighbors(ev)[0][:, 0]
        else:
            a, b = np.full(len(tr), cutoff + 1), np.full(len(ev), cutoff + 1)
    elif model == "COF":
        k = config["n_neighbors"]
        met = {"manhattan": "cityblock"}.get(config["metric"], config["metric"])
        D = cdist(tr, tr, metric=met)
        if not np.isfinite(D).all():
            raise ValueError("COF: undefined distances (e.g. cosine distance on a zero vector)")
        np.fill_diagonal(D, np.inf)
        nn = np.argsort(D, axis=1)[:, :k]
        np.fill_diagonal(D, 0)
        idx = np.column_stack([np.arange(len(tr)), nn])
        ac = chaining_distance(D[idx[:, :, None], idx[:, None, :]])
        den = ac[nn].mean(axis=1)
        a = np.divide(ac, den, out=np.ones_like(ac), where=den > 1e-12)

        E = cdist(ev, tr, metric=met)
        if not np.isfinite(E).all():
            raise ValueError("COF: undefined distance for an evaluation point")
        ne = np.argsort(E, axis=1)[:, :k]
        local = np.zeros((len(ev), k + 1, k + 1))
        dist = E[np.arange(len(ev))[:, None], ne]
        local[:, 0, 1:] = dist
        local[:, 1:, 0] = dist
        local[:, 1:, 1:] = D[ne[:, :, None], ne[:, None, :]]
        ace = chaining_distance(local)
        de = ac[ne].mean(axis=1)
        b = np.divide(ace, de, out=np.ones_like(ace), where=de > 1e-12)
        fitted = {"train": tr, "config": config}
        cutoff = 1.5
    else:
        raise ValueError(f"Unknown model: {model}")
    return a, b, cutoff, fitted


def cutoff_for(model: str, config: dict, train_score: np.ndarray, native: float) -> float:
    c = config.get("contamination", "auto")
    return native if c == "auto" else float(np.quantile(train_score, 1 - float(c)))


def score_grid(
    tr: np.ndarray,
    ev: np.ndarray,
    y: np.ndarray,
    models: list[str],
    search_grid: str = "extended",
    seed: int = SEED,
) -> pd.DataFrame:
    contaminations, _ = get_grid_constants(search_grid)
    rows = []
    with threadpool_limits(limits=1):
        for model in models:
            for config in base_grid(model, search_grid=search_grid):
                start = perf_counter()
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always", ConvergenceWarning)
                    try:
                        a, b, native, _ = fit_scores(model, config, tr, ev, seed=seed)
                    except RuntimeError as error:
                        rows.append(
                            dict(model=model, config=config_key(config), valid=False, error=str(error))
                        )
                        continue
                elapsed = perf_counter() - start
                cs = contaminations if model in ["IsolationForest", "LOF", "COF"] else ["auto"]
                for c in cs:
                    full = {
                        **config,
                        **({"contamination": c} if model in ["IsolationForest", "LOF", "COF"] else {}),
                    }
                    threshold = cutoff_for(model, full, a, native)
                    rows.append(
                        dict(
                            model=model,
                            config=config_key(full),
                            valid=True,
                            threshold=threshold,
                            time_s=elapsed,
                            **metrics(y, b, b > threshold),
                        )
                    )
    return pd.DataFrame(rows)


def fit_selected(model: str, config: dict, tr: np.ndarray, ev: np.ndarray, seed: int = SEED):
    cfg = dict(config)
    contamination = cfg.pop("contamination", "auto")
    a, b, native, fitted = fit_scores(model, cfg, tr, ev, seed=seed)
    threshold = cutoff_for(model, {"contamination": contamination}, a, native)
    return a, b, threshold, fitted


def select_cv(rows: pd.DataFrame, keys: list[str], expected_folds: int = 3):
    good = rows[rows.valid.eq(True)]
    agg = good.groupby(keys + ["config"], as_index=False).agg(
        cv_f1=("f1", "mean"),
        cv_f1_sd=("f1", "std"),
        cv_ap=("ap", "mean"),
        n_folds=("fold", "nunique"),
    )
    agg = agg[agg.n_folds.eq(expected_folds)].round({"cv_f1": 12, "cv_ap": 12})
    agg = agg.sort_values(["cv_f1", "cv_ap", "config"], ascending=[False, False, True], kind="stable")
    return agg.groupby(keys, sort=False).head(1).reset_index(drop=True), agg


def show_figure() -> None:
    """Display plot in interactive backends; stay quiet under headless Agg."""
    if plt.get_backend().lower() != "agg":
        plt.show()


def savefig(fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / name, dpi=180, bbox_inches="tight")
    show_figure()
    plt.close("all")


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    pd.set_option("display.max_columns", 30)
