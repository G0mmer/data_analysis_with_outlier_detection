# Tabular Anomaly Detection Benchmark

An empirical study comparing **classical anomaly detectors**, **representation learning** (PCA, UMAP, PyTorch autoencoders), and **out-of-fold calibrated ensembles** on three high-dimensional tabular benchmarks from ODDS (`cardio`, `musk`, `satimage-2`).

Full report: **[report.pdf](report.pdf)** | Polish university archive branch: `pl-version`

---

## Key Findings

1. **No single intervention wins everywhere.**
   - **`cardio` (21 features, 9.6% anomalies):** Representation learning matters most. `AE-lat + IsolationForest` raises frozen test F1 from `0.538` to **`0.841`** (AP `0.623 → 0.875`). Across 5 independent splits, it stays #1 (`0.689 ± 0.110` vs `0.551 ± 0.027` for original IF).
   - **`musk` (166 features, 3.2% anomalies):** Original-space `IsolationForest` is rock-solid across all 5 splits (`F1 = 0.978 ± 0.023`, `AP = 1.000 ± 0.000`), matched by `PCA-k + IF` (`0.972 ± 0.028`).
   - **`satimage-2` (36 features, 1.2% anomalies):** Simple methods (`PCA-k + IF`: `0.882 ± 0.060`, `IF`: `0.861 ± 0.047`) and `DQP` (`0.869 ± 0.133`, best `AP = 0.923 ± 0.055`) outperform deep embeddings (`AE+IF`: `0.822 ± 0.168`).

2. **5-seed splits expose brittleness hidden by a single test set.**
   On seed 42, inductive `DBSCAN` hit `F1 = 0.966` on `satimage-2`. Across 5 independent 80/20 splits (seeds 42--46, full per-seed CV re-tuning), `DBSCAN` swings from `0.13` to `1.00` (`0.656 ± 0.396`) and `Voting` from `0.13` to `0.93` (`0.475 ± 0.379`).

![5-Seed Split Stability](docs/figures/multiseed_comparison.png)

3. **Ranking (AP) and cutoff transfer (F1) fail independently.**
   On `musk`, validation-selected `LOF` ($k=100$, Manhattan, `auto=1.5`) wins CV with `F1 = AP = 1.000`, yet drops to **`F1 = 0.000`** after refitting on full `development` while keeping **`AP = 1.000`**. Refitting increases training anomalies from 52 (CV fold) to 78 (full dev), so anomalies average 77.9 anomalous neighbors out of 100 and their LOF scores drop from `1.59–1.62` down to `1.28–1.37`—below the fixed `1.5` threshold despite remaining strictly above every normal point (`≤ 1.209`).

![LOF Threshold Transfer Failure on Musk](docs/figures/lof_threshold_transfer.png)

4. **Lower autoencoder MSE can destroy reconstruction-based anomaly detection.**
   On `musk`, extending training from 80 to 200 epochs reduces validation median MSE for both normal points (`0.544 → 0.453`) and anomalies (`2.390 → 0.541`), yet collapses reconstruction **AP from `1.000` to `0.289`** (`F1: 0.974 → 0.273`). Extra epochs let the network reconstruct anomalies too, erasing error contrast.

![Autoencoder Epoch Budget Diagnostic](docs/figures/ae_budget_diagnostic.png)

5. **Weighted ensembles rarely beat a well-tuned single detector on F1.**
   Controlling for threshold tuning via `BestSingleTuned` (same OOF calibration loop as fusion) shows that `DQP` improves AP on `satimage-2` (`0.949` primary / `0.923 ± 0.055` 5-seed) but does not offer a universal F1 advantage over `IsolationForest` or `PCA + IF`.

---

## Summary Results

### Primary Frozen Split (`extended` grid, seed 42, CV-selected winners)

| Dataset | Task 1 (Classical) | Test F1 / AP | Task 2 (Representation) | Test F1 / AP | Task 3 (Ensemble) | Test F1 / AP |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: |
| `cardio` | `IsolationForest` | `0.538 / 0.623` | `AE-lat + IsolationForest` | **`0.841 / 0.875`** | `Voting-3` | `0.518 / 0.402` |
| `musk` | `LOF` *(cutoff shift)* | `0.000 / 1.000` | `AE-lat + LOF` | `0.914 / 0.984` | `DBSCAN` | **`0.950 / 1.000`** |
| `satimage-2` | `IsolationForest` | **`0.903 / 0.937`** | `AE-lat + IsolationForest` | `0.815 / 0.919` | `BestSingleTuned` | **`0.903 / 0.937`** |

### 5-Seed Repeated Split Stability (`base` grid, seeds 42--46, full per-seed CV re-tuning)

| Dataset | `IF` (orig) | `DBSCAN` | `PCA-k + IF` | `AE-lat + IF` | `BestSingleTuned` | `DQP` Ensemble |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cardio` (F1) | `0.551 ± 0.027` | `0.558 ± 0.069` | `0.577 ± 0.061` | **`0.689 ± 0.110`** | `0.547 ± 0.031` | `0.531 ± 0.023` |
| `musk` (F1) | **`0.978 ± 0.023`** | `0.764 ± 0.238` | `0.972 ± 0.028` | `0.909 ± 0.072` | `0.838 ± 0.198` | `0.863 ± 0.151` |
| `satimage-2` (F1) | `0.861 ± 0.047` | `0.656 ± 0.396` | **`0.882 ± 0.060`** | `0.822 ± 0.168` | `0.762 ± 0.203` | `0.869 ± 0.133` |

*(Full per-method F1, range, AP, and ROC-AUC tables are in [report.pdf](report.pdf), Section 5.2.)*

---

## Protocol & Leakage Controls

- **Group-stratified splitting:** Exact duplicate feature vectors share a `group_id` so identical rows never cross train, validation, or test partitions (`80%` development / `20%` frozen test; 3-fold `StratifiedGroupKFold` inside development).
- **Strict in-fold preprocessing:** `StandardScaler`, PCA, UMAP, and PyTorch autoencoders are fitted exclusively on training rows of each fold.
- **Unsupervised AE early stopping:** Autoencoders reserve an internal 10% group holdout inside the training fold for MSE early stopping; external CV folds never control epochs. Final refits use the rounded median of best CV epochs.
- **Honest dataset audit:** Exact nearest-neighbor verification against UCI source tables revealed that ODDS `musk` contains conformations of only **5 molecules**, with all test molecules also present in `development`. High scores therefore measure unseen conformations of known molecules, not novel-molecule OOD generalization.

---

## Repository Layout

```text
├── src/
│   ├── pipeline.py           # Shared splits, scaling, 5 detectors (incl. vectorized COF & inductive DBSCAN), metrics
│   └── multiseed_eval.py     # Independent 5-seed outer split stability benchmark (Tasks 1–3)
├── helpers/
│   └── eda_checks.py         # Automated feature/target diagnostics (tails, scale ratios, Shapiro-Wilk + BH FDR)
├── general_eda.ipynb         # EDA, group-stratified split generation, UCI feature metadata verification
├── tasks/
│   ├── task_1/task_01.ipynb  # Classical detectors, 1D/2D sensitivity, concordance, permutation AP drop, refit audit
│   ├── task_2/task_02.ipynb  # Joint tuning of PCA / UMAP / AE + IF / LOF / OC-SVM, epoch-budget diagnostic
│   └── task_3/task_03.ipynb  # OOF normalization, voting, Equal/Quality/DQ/DQP fusion, case-level attribution
├── data/
│   ├── raw/                  # Original ODDS .mat files
│   ├── prepared/             # Deterministic split CSVs (seed 42)
│   └── metadata/             # Verified UCI feature names & molecule identifiers
├── docs/figures/             # Key summary plots embedded in README
├── report.pdf                # Full English report (methodology, tables, diagnostics, appendices)
└── requirements.txt          # Pinned Python dependencies
```

---

## Reproducing the Experiments

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

1. **Data preparation & EDA:** run `general_eda.ipynb`
2. **Primary benchmark (`extended` grid, seed 42):** run `tasks/task_1/task_01.ipynb`, then `task_02.ipynb`, then `task_03.ipynb` *(set `SEARCH_GRID = "base"` in Cell 1 for a fast smoke run)*
3. **5-seed split stability benchmark:**
   ```bash
   python src/multiseed_eval.py
   ```
