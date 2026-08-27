# Lab 2 — Heart Failure Clinical Records: Data Cleaning & Enrichment

**Course:** B.Tech — AI in Healthcare (CSET343)
**Faculty:** Dr. Amritesh Kumar
**Student:** Bhavuk Agrawal · E23CSEU1938
**University:** Bennett University
**Year / Semester:** 4th Year / Semester VII

---

## Objective

> Perform data cleaning and enrichment on a sample clinical dataset
> (**Heart Failure Clinical Records Dataset**, Chicco & Jurman, 2020) and
> demonstrate the full preprocessing pipeline: missing-value analysis,
> outlier handling, inconsistency correction, feature engineering,
> encoding, scaling, and validation.

## Dataset

| Name | Source | Rows | Columns |
|------|--------|-----:|--------:|
| Heart Failure Clinical Records Dataset | UCI ML Repository (BMC Medical Informatics & Decision Making, 2020) | 299 | 13 |

The dataset ships with this lab in
`heart_failure_clinical_records_dataset.csv` so the notebook is fully
reproducible offline.

## Tasks Performed

| # | Task | Output |
|--:|------|--------|
| 1 | Dataset acquisition | `heart_failure_clinical_records_dataset.csv` |
| 2 | Load with pandas | `df_raw` |
| 3 | Summarize (shape, dtypes, missing) | inline print |
| 4 | Missing-value heatmap | `output/task4_missing_heatmap.png` |
| 5 | Histograms + boxplots (raw) | `output/task5_histograms.png`, `output/task5_boxplots.png` |
| 6 | Imputation (median / mode) | `df` |
| 7 | Outlier removal (IQR) | `df` (trimmed) |
| 8 | Inconsistency correction | `df` |
| 9 | Feature engineering (`age_group`, `risk_score`) | `df` |
| 10 | One-hot encoding | `df_encoded` |
| 11 | MinMax scaling | `df_encoded` |
| 12 | Summary stats before/after | `output/task12_mean_before_after.png` |
| 13 | Validation histograms + boxplots | `output/task13_histograms_cleaned.png`, `output/task13_boxplots_cleaned.png` |
| 14 | Final missing-value check | `output/heart_failure_cleaned.csv` |

## Files

```
lab_2/
├── README.md                                      ← this file
├── heart_failure_data_cleaning.ipynb              ← main notebook (all 14 tasks)
├── heart_failure_clinical_records_dataset.csv     ← raw dataset
├── .venv/                                         ← per-lab venv (gitignored)
└── output/                                        ← generated plots + cleaned CSV
```

## How to Run

**Local Jupyter:**
```bash
cd lab_2
source .venv/bin/activate
jupyter notebook heart_failure_data_cleaning.ipynb
```

The notebook auto-installs its own dependencies on first cell. Open the
notebook, then **Runtime → Run all** (Colab) or **Kernel → Restart & Run
All** (local).

## Pipeline Overview

The pipeline follows a strict left-to-right data lineage:
`df_raw -> df (imputed, outlier-trimmed, inconsistencies fixed, features
added) -> df_encoded (one-hot) -> df_encoded (MinMax-scaled) -> saved as
output/heart_failure_cleaned.csv`.

Before/after summary statistics (Task 12) are computed by inverse-
transforming the cleaned+scaled features back to their original units
with a dedicated stats-only `MinMaxScaler`, so the comparison is
intuitive.

## References

1. Davide Chicco, Giuseppe Jurman. "Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone." *BMC Medical Informatics and Decision Making* 20, 16 (2020).
2. UCI Machine Learning Repository — Heart Failure Clinical Records Dataset.
3. scikit-learn `MinMaxScaler` documentation.

---

© 2026 Bhavuk Agrawal · Bennett University · CSET343
