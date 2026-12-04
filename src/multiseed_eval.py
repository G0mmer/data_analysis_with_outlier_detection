"""5-seed repeated group-stratified outer split evaluation across Tasks 1, 2, and 3.

Evaluates split-to-split stability (mean +/- SD across 5 independent 80/20 test splits,
seeds 42..46) without any test-set leakage: for every seed, hyperparameters,
representations, OOF ensemble weights, and thresholds are tuned strictly on that seed's
3-fold development CV, refitted on full development, and scored once on its held-out test set.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from joblib import Parallel, delayed
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, jaccard_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (
    NAMES,
    N_JOBS,
    config_key,
    fit_selected,
    metrics,
    normalize,
    optimal_threshold,
    score_grid,
    select_cv,
)

SEEDS = [42, 43, 44, 45, 46]
SEARCH_GRID = "base"
T1_MODELS = ["IsolationForest", "LOF", "COF", "OneClassSVM", "DBSCAN"]
T2_DETECTORS = ["IsolationForest", "LOF", "OneClassSVM"]
T3_BASE = ["IsolationForest", "LOF", "OneClassSVM", "DBSCAN", "PCA_Reconstruction"]
NORMS = ["minmax", "robust_sigmoid", "rank_ecdf"]

OUT = ROOT / "results/multiseed"
FIG_DIR = ROOT / "latex/figures/multiseed"
TABLES = ROOT / "latex/tables"


class Autoencoder(nn.Module):
    def __init__(self, d: int, arch: str, k: int):
        super().__init__()
        widths = {"shallow": [64], "medium": [64, 32]}[arch]
        enc, dims = [], [d] + widths + [k]
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            enc.append(nn.Linear(a, b))
            if i < len(dims) - 2:
                enc.append(nn.ReLU())
        dec, rev = [], [k] + list(reversed(widths)) + [d]
        for i, (a, b) in enumerate(zip(rev[:-1], rev[1:])):
            dec.append(nn.Linear(a, b))
            if i < len(rev) - 2:
                dec.append(nn.ReLU())
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit_ae_fast(tr: np.ndarray, ev: np.ndarray, arch: str, k: int, seed: int, fixed_epochs: int | None = None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x = torch.tensor(tr, dtype=torch.float32)
    v = torch.tensor(ev, dtype=torch.float32)
    model = Autoencoder(tr.shape[1], arch, k)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    if fixed_epochs is None:
        groups = pd.factorize(pd.MultiIndex.from_arrays(tr.T))[0]
        fit_g, stop_g = train_test_split(np.unique(groups), test_size=0.1, random_state=seed)
        tr_ids = np.concatenate([np.flatnonzero(groups == g) for g in fit_g])
        st_ids = np.concatenate([np.flatnonzero(groups == g) for g in stop_g])
        train_x, stop_x = x[tr_ids], x[st_ids]
    else:
        train_x, stop_x = x, None

    loader = DataLoader(
        TensorDataset(train_x),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best, best_epoch, state, patience = np.inf, 1, None, 0
    max_epochs = fixed_epochs or 150
    for epoch in range(1, max_epochs + 1):
        model.train()
        for (batch,) in loader:
            opt.zero_grad()
            loss = ((model(batch) - batch) ** 2).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            stop_loss = float(((model(stop_x) - stop_x) ** 2).mean()) if stop_x is not None else np.nan
        if stop_x is None or stop_loss < best - 1e-6:
            best, best_epoch, patience = stop_loss, epoch, 0
            state = {key: t.detach().clone() for key, t in model.state_dict().items()}
        else:
            patience += 1
        if fixed_epochs is None and patience >= 20:
            break

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        zt = model.encoder(x).numpy()
        ze = model.encoder(v).numpy()
        et = ((model(x) - x) ** 2).mean(dim=1).numpy()
        ee = ((model(v) - v) ** 2).mean(dim=1).numpy()
    return zt, ze, et, ee, best_epoch


def make_split_df(dataset: str, seed: int) -> pd.DataFrame:
    mat = loadmat(ROOT / f"data/raw/{dataset}.mat")
    X = pd.DataFrame(np.asarray(mat["X"], dtype=float), columns=[f"f{i:03d}" for i in range(1, mat["X"].shape[1] + 1)])
    y = pd.Series(np.asarray(mat["y"]).ravel().astype(int), name="is_anomaly")

    groups = pd.Series(pd.factorize(pd.MultiIndex.from_frame(X))[0], index=X.index)
    unique = pd.DataFrame({"group": groups, "y": y}).drop_duplicates("group")
    dev_groups, _ = train_test_split(unique.group, test_size=0.2, random_state=seed, stratify=unique.y)
    dev = groups.isin(dev_groups).to_numpy()

    df = X.copy()
    df["is_anomaly"] = y
    df["row_id"] = np.arange(len(X))
    df["group_id"] = groups
    df["partition"] = np.where(dev, "development", "test")
    df["fold"] = -1

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + (seed - 42))
    dev_ids = np.flatnonzero(dev)
    for f, (train, val) in enumerate(sgkf.split(X.loc[dev], y.loc[dev], groups.loc[dev])):
        df.loc[dev_ids[val], "fold"] = f
        assert not set(groups.iloc[dev_ids[train]]) & set(groups.iloc[dev_ids[val]])
    assert not set(groups[dev]) & set(groups[~dev])
    return df


def split_arrays(df: pd.DataFrame, fold: int | None = None):
    X = df.filter(regex=r"^f\d+$").to_numpy(float)
    y = df.is_anomaly.to_numpy(int)
    dev = df.partition.eq("development").to_numpy()
    if fold is None:
        tr, va = np.flatnonzero(dev), np.flatnonzero(~dev)
    else:
        tr = np.flatnonzero(dev & df.fold.ne(fold).to_numpy())
        va = np.flatnonzero(dev & df.fold.eq(fold).to_numpy())
    scaler = StandardScaler().fit(X[tr])
    return scaler.transform(X[tr]), y[tr], scaler.transform(X[va]), y[va], tr, va


def pca_errors(tr: np.ndarray, ev: np.ndarray, k: int, seed: int):
    pca = PCA(n_components=k, svd_solver="full", random_state=seed).fit(tr)
    a = np.mean((tr - pca.inverse_transform(pca.transform(tr))) ** 2, axis=1)
    b = np.mean((ev - pca.inverse_transform(pca.transform(ev))) ** 2, axis=1)
    return a, b


def ensemble_weights(y, scores, pred, config):
    scheme = config["scheme"]
    K = scores.shape[1]
    if scheme == "Equal":
        return np.full(K, 1 / K)
    quality = np.array([average_precision_score(y, scores[:, i]) for i in range(K)])
    w = quality ** config.get("power", 2)
    if scheme in ["DQ", "DQP"]:
        J = np.array([[jaccard_score(pred[:, i], pred[:, j], zero_division=1) for j in range(K)] for i in range(K)])
        w *= 1 - (J.sum(axis=1) - 1) / (K - 1)
        if scheme == "DQP":
            f1 = np.array([f1_score(y, pred[:, i], zero_division=0) for i in range(K)])
            w *= f1 >= config["prune_fraction"] * f1.max()
    if w.sum() <= 1e-12:
        w = np.zeros(K)
        w[np.argmax(quality)] = 1.0
    return w / w.sum()


def calibrate_and_predict(y_cal, s_cal, p_cal, s_eval, p_eval, config):
    kind = config["kind"]
    if kind == "Single":
        i = T3_BASE.index(config["model"])
        return s_eval["raw"][:, i], p_eval[:, i]
    if kind == "Voting":
        score = p_eval.sum(axis=1)
        return score, (score >= config["votes"]).astype(int)
    norm = config["norm"]
    w = (
        np.eye(len(T3_BASE))[T3_BASE.index(config["model"])]
        if kind == "SingleTuned"
        else ensemble_weights(y_cal, s_cal[norm], p_cal, config)
    )
    t = optimal_threshold(y_cal, s_cal[norm] @ w)
    score = s_eval[norm] @ w
    return score, (score >= t).astype(int)


def run_one(dataset: str, seed: int) -> list[dict]:
    t0 = perf_counter()
    df = make_split_df(dataset, seed)
    rows = []

    with threadpool_limits(limits=1):
        # --- Task 1: Classical detectors ---
        cv1_parts = []
        for fold in range(3):
            tr, _, va, yv, *_ = split_arrays(df, fold)
            part = score_grid(tr, va, yv, T1_MODELS, search_grid=SEARCH_GRID, seed=seed)
            part["fold"] = fold
            cv1_parts.append(part)
        cv1 = pd.concat(cv1_parts, ignore_index=True)
        sel1, _ = select_cv(cv1, ["model"])
        sel1_map = {r.model: json.loads(r.config) for r in sel1.itertuples()}

        tr_full, _, te_full, yt_full, _, ite = split_arrays(df, None)
        t1_test_scores = {}
        for r in sel1.itertuples():
            a, b, t, _ = fit_selected(r.model, json.loads(r.config), tr_full, te_full, seed=seed)
            m = metrics(yt_full, b, b > t)
            rows.append(dict(dataset=dataset, seed=seed, task=1, method=r.model, cv_f1=r.cv_f1, cv_ap=r.cv_ap, **m))
            t1_test_scores[r.model] = (a, b, (b > t).astype(int))

        # --- Task 2: PCA-k and AE-lat / AE-rec ---
        d = tr_full.shape[1]
        reps = [("PCA-k", dict(k=k)) for k in [2, 3, 5, 10] if k < d]
        reps += [("AE-lat", dict(architecture=a, k=k)) for a, k in product(["shallow", "medium"], [2, 4, 8, 16])]

        cv2_parts = []
        for fold in range(3):
            tr, _, va, yv, *_ = split_arrays(df, fold)
            for fam, rcfg in reps:
                if fam == "PCA-k":
                    pca = PCA(n_components=rcfg["k"], svd_solver="full", random_state=seed).fit(tr)
                    zt, zv, epochs = pca.transform(tr), pca.transform(va), 0
                    et = ev = None
                else:
                    zt, zv, et, ev, epochs = fit_ae_fast(tr, va, rcfg["architecture"], rcfg["k"], seed=seed)
                part = score_grid(zt, zv, yv, T2_DETECTORS, search_grid=SEARCH_GRID, seed=seed)
                part["family"] = fam
                part["representation_config"] = config_key(rcfg)
                part["epochs"] = epochs
                part["fold"] = fold
                cv2_parts.append(part)
                if fam == "AE-lat":
                    rec = []
                    for c in [0.01, 0.03, 0.05, 0.10]:
                        thr = float(np.quantile(et, 1 - c))
                        rec.append(
                            dict(
                                model="Reconstruction",
                                config=config_key(dict(contamination=c)),
                                valid=True,
                                family="AE-rec",
                                representation_config=config_key(rcfg),
                                epochs=epochs,
                                fold=fold,
                                **metrics(yv, ev, ev > thr),
                            )
                        )
                    cv2_parts.append(pd.DataFrame(rec))

        cv2 = pd.concat(cv2_parts, ignore_index=True)
        valid2 = cv2[cv2.valid.eq(True)]
        sum2 = valid2.groupby(["family", "model", "representation_config", "config"], as_index=False).agg(
            cv_f1=("f1", "mean"), cv_ap=("ap", "mean"), n_folds=("fold", "nunique"), epochs=("epochs", "median")
        )
        sum2 = sum2[sum2.n_folds.eq(3)].round({"cv_f1": 12, "cv_ap": 12}).sort_values(
            ["cv_f1", "cv_ap", "representation_config", "config"], ascending=[False, False, True, True], kind="stable"
        )
        sel2 = sum2.groupby(["family", "model"], sort=False).head(1).reset_index(drop=True)

        rep_cache = {}
        for r in sel2.itertuples():
            base_fam = "AE-lat" if r.family == "AE-rec" else r.family
            rcfg = json.loads(r.representation_config)
            rkey = (base_fam, r.representation_config)
            if rkey not in rep_cache:
                if base_fam == "PCA-k":
                    pca = PCA(n_components=rcfg["k"], svd_solver="full", random_state=seed).fit(tr_full)
                    rep_cache[rkey] = (pca.transform(tr_full), pca.transform(te_full), None, None)
                else:
                    fixed_ep = max(1, int(np.floor(r.epochs + 0.5)))
                    zt, ze, et, ee, _ = fit_ae_fast(tr_full, te_full, rcfg["architecture"], rcfg["k"], seed=seed, fixed_epochs=fixed_ep)
                    rep_cache[rkey] = (zt, ze, et, ee)
            zt, ze, et, ee = rep_cache[rkey]
            if r.family == "AE-rec":
                thr = float(np.quantile(et, 1 - json.loads(r.config)["contamination"]))
                b = ee
            else:
                _, b, thr, _ = fit_selected(r.model, json.loads(r.config), zt, ze, seed=seed)
            m = metrics(yt_full, b, b > thr)
            label = "AE-rec" if r.family == "AE-rec" else f"{r.family}+{r.model}"
            rows.append(dict(dataset=dataset, seed=seed, task=2, method=label, cv_f1=r.cv_f1, cv_ap=r.cv_ap, **m))

        # --- Task 3: OOF Ensembles ---
        pca_cv = []
        for fold in range(3):
            tr, _, va, yv, *_ = split_arrays(df, fold)
            for k, c in product([3, 5, 10, 15], [0.01, 0.03, 0.05, 0.10]):
                a, b = pca_errors(tr, va, k, seed)
                thr = float(np.quantile(a, 1 - c))
                pca_cv.append(dict(fold=fold, k=k, contamination=c, **metrics(yv, b, b > thr)))
        pca_choice = (
            pd.DataFrame(pca_cv)
            .groupby(["k", "contamination"], as_index=False)[["f1", "ap"]]
            .mean()
            .round(12)
            .sort_values(["f1", "ap", "k", "contamination"], ascending=[False, False, True, True])
            .iloc[0]
        )
        pca_k, pca_c = int(pca_choice.k), float(pca_choice.contamination)

        oof_frames = []
        for fold in range(3):
            tr, _, va, yv, _, ids = split_arrays(df, fold)
            for model in T3_BASE:
                if model == "PCA_Reconstruction":
                    a, b = pca_errors(tr, va, pca_k, seed)
                    t = float(np.quantile(a, 1 - pca_c))
                else:
                    a, b, t, _ = fit_selected(model, sel1_map[model], tr, va, seed=seed)
                part = pd.DataFrame(dict(row_id=df.row_id.iloc[ids].to_numpy(), y=yv, fold=fold, model=model, score=b, pred=(b > t).astype(int)))
                for norm in NORMS:
                    part[norm] = normalize(a, b, norm)
                oof_frames.append(part)
        oof = pd.concat(oof_frames, ignore_index=True)

        a_pca, b_pca = pca_errors(tr_full, te_full, pca_k, seed)
        t_pca = float(np.quantile(a_pca, 1 - pca_c))
        test_frames = []
        for model in T3_BASE:
            if model == "PCA_Reconstruction":
                a, b, pred_bin = a_pca, b_pca, (b_pca > t_pca).astype(int)
            else:
                a, b, pred_bin = t1_test_scores[model]
            part = pd.DataFrame(dict(row_id=df.row_id.iloc[ite].to_numpy(), y=yt_full, fold=-1, model=model, score=b, pred=pred_bin))
            for norm in NORMS:
                part[norm] = normalize(a, b, norm)
            test_frames.append(part)
        final_df = pd.concat(test_frames, ignore_index=True)

        def pack_df(frame):
            idx = np.sort(frame.row_id.unique())
            meta = frame.drop_duplicates("row_id").set_index("row_id").loc[idx]
            scores = {n: frame.pivot(index="row_id", columns="model", values=n).loc[idx, T3_BASE].to_numpy() for n in NORMS}
            scores["raw"] = frame.pivot(index="row_id", columns="model", values="score").loc[idx, T3_BASE].to_numpy()
            pred = frame.pivot(index="row_id", columns="model", values="pred").loc[idx, T3_BASE].to_numpy()
            return meta.y.to_numpy(int), meta.fold.to_numpy(int), scores, pred

        y_oof, folds_oof, s_oof, p_oof = pack_df(oof)
        y_te, _, s_te, p_te = pack_df(final_df)

        cands = [dict(kind="SingleTuned", model=m, norm=n) for m, n in product(T3_BASE, NORMS)]
        cands += [dict(kind="Voting", votes=t) for t in range(1, 6)]
        for norm in NORMS:
            cands.append(dict(kind="Fusion", scheme="Equal", norm=norm))
            for scheme, power in product(["Quality", "DQ", "DQP"], [1, 2]):
                for frac in ([0.25, 0.5] if scheme == "DQP" else [None]):
                    cands.append(
                        dict(kind="Fusion", scheme=scheme, norm=norm, power=power, **({"prune_fraction": frac} if frac is not None else {}))
                    )

        cv3_rows = []
        for cfg in cands:
            for fold in range(3):
                cal, ev = folds_oof != fold, folds_oof == fold
                sc, pr = calibrate_and_predict(
                    y_oof[cal],
                    {n: s[cal] for n, s in s_oof.items()},
                    p_oof[cal],
                    {n: s[ev] for n, s in s_oof.items()},
                    p_oof[ev],
                    cfg,
                )
                cv3_rows.append(dict(kind=cfg["kind"], scheme=cfg.get("scheme", ""), config=config_key(cfg), fold=fold, **metrics(y_oof[ev], sc, pr)))

        sum3 = pd.DataFrame(cv3_rows).groupby(["kind", "scheme", "config"], as_index=False).agg(cv_f1=("f1", "mean"), cv_ap=("ap", "mean"))
        sum3 = sum3.round({"cv_f1": 12, "cv_ap": 12}).sort_values(["cv_f1", "cv_ap", "config"], ascending=[False, False, True], kind="stable")

        chosen3 = [
            ("BestSingleTuned", sum3[sum3.kind.eq("SingleTuned")].iloc[0]),
            ("Voting (best T)", sum3[sum3.kind.eq("Voting")].iloc[0]),
        ]
        for scheme in ["Equal", "Quality", "DQ", "DQP"]:
            chosen3.append((scheme, sum3[sum3.kind.eq("Fusion") & sum3.scheme.eq(scheme)].iloc[0]))

        for label, r in chosen3:
            sc, pr = calibrate_and_predict(y_oof, s_oof, p_oof, s_te, p_te, json.loads(r.config))
            m = metrics(y_te, sc, pr)
            rows.append(dict(dataset=dataset, seed=seed, task=3, method=label, cv_f1=r.cv_f1, cv_ap=r.cv_ap, **m))

    print(f"[{dataset} | seed={seed}] done in {perf_counter() - t0:.1f}s", flush=True)
    return rows


def export_summary(raw: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    raw.to_csv(OUT / "multiseed_raw.csv", index=False)

    summary = raw.groupby(["dataset", "task", "method"], as_index=False).agg(
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
        f1_min=("f1", "min"),
        f1_max=("f1", "max"),
        ap_mean=("ap", "mean"),
        ap_sd=("ap", "std"),
        roc_mean=("roc_auc", "mean"),
    )
    summary.to_csv(OUT / "multiseed_summary.csv", index=False)

    # Compact LaTeX table for key methods across Tasks 1, 2, 3
    key_methods = [
        "IsolationForest",
        "LOF",
        "OneClassSVM",
        "DBSCAN",
        "PCA-k+IsolationForest",
        "PCA-k+LOF",
        "AE-lat+IsolationForest",
        "AE-lat+LOF",
        "AE-rec",
        "BestSingleTuned",
        "Voting (best T)",
        "DQP",
    ]
    sub = summary[summary.method.isin(key_methods)].copy()
    sub["ord"] = sub.method.map(key_methods.index)
    sub = sub.sort_values(["dataset", "ord"])

    def tex(v):
        return str(v).replace("_", "\\_").replace("%", "\\%")

    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Multi-seed stability across 5 independent 80/20 outer splits (seeds 42--46; base search grid, full CV re-tuning per seed). Values show mean $\\pm$ SD across the 5 test splits.}",
        "\\label{tab:multiseed}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Dataset & Method & Test F1 (mean $\\pm$ SD) & F1 range & Test AP (mean $\\pm$ SD) & ROC-AUC \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for r in sub.itertuples():
        if prev_ds is not None and r.dataset != prev_ds:
            lines.append("\\midrule")
        prev_ds = r.dataset
        lines.append(
            f"{tex(r.dataset)} & {tex(r.method)} & "
            f"{r.f1_mean:.3f} $\\pm$ {r.f1_sd:.3f} & "
            f"{r.f1_min:.2f}--{r.f1_max:.2f} & "
            f"{r.ap_mean:.3f} $\\pm$ {r.ap_sd:.3f} & "
            f"{r.roc_mean:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / "multiseed_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Plot mean +/- SD across 5 seeds
    sns.set_theme(style="whitegrid", context="notebook")
    plot_methods = [
        ("IsolationForest", "IF (orig)"),
        ("LOF", "LOF (orig)"),
        ("DBSCAN", "DBSCAN"),
        ("PCA-k+IsolationForest", "PCA+IF"),
        ("PCA-k+LOF", "PCA+LOF"),
        ("AE-lat+IsolationForest", "AE+IF"),
        ("AE-rec", "AE-rec"),
        ("BestSingleTuned", "SingleTuned"),
        ("DQP", "DQP Ens."),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), layout="constrained")
    for j, ds in enumerate(NAMES):
        ds_sub = summary[summary.dataset.eq(ds)].set_index("method")
        labels = [lbl for m, lbl in plot_methods if m in ds_sub.index]
        ms = [m for m, _ in plot_methods if m in ds_sub.index]
        x = np.arange(len(ms))
        for i, (col, err, ylabel) in enumerate([("f1_mean", "f1_sd", "Test F1 (mean ± SD)"), ("ap_mean", "ap_sd", "Test AP (mean ± SD)")]):
            ax = axes[i, j]
            vals = [ds_sub.loc[m, col] for m in ms]
            sds = [ds_sub.loc[m, err] for m in ms]
            colors = ["#4c78a8"] * 3 + ["#f58518"] * 4 + ["#54a24b"] * 2
            ax.bar(x, vals, yerr=sds, capsize=3, color=colors[: len(ms)], alpha=0.88)
            ax.set_xticks(x, labels, rotation=35, ha="right")
            ax.set_ylim(0, 1.08)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(ds)
    fig.suptitle("5-Seed Split Stability (Seeds 42-46, Full Per-Seed CV Tuning)", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "multiseed_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved multiseed summary, LaTeX table, and figure.")


def main():
    t_start = perf_counter()
    jobs = [(d, s) for d in NAMES for s in SEEDS]
    results = Parallel(n_jobs=N_JOBS, max_nbytes=None)(delayed(run_one)(d, s) for d, s in jobs)
    raw = pd.DataFrame([r for chunk in results for r in chunk])
    export_summary(raw)
    print(f"All 15 (dataset, seed) evaluations finished in {perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
