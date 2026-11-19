# Lab 4 — Logistic Regression for Binary Classification: Breast Cancer Diagnosis

**Course:** B.Tech — AI in Healthcare (CSET343)  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

> Provide hands-on experience with **Logistic Regression**, a foundational supervised machine learning algorithm for binary clinical classification problems. Using the real-world **Breast Cancer Wisconsin (Diagnostic)** dataset, this laboratory demonstrates an end-to-end clinical machine learning pipeline: fine-needle aspirate (FNA) morphological exploration, outlier and imbalance analysis, target binarization, stratified 80/20 train-test splitting, feature standardization, model training, multidimensional metric evaluation (Accuracy, Precision, Recall/Sensitivity, Specificity, F1-score, Confusion Matrix, and ROC-AUC), and advanced clinical concepts including $L_1$/$L_2$ regularization, hyperparameter tuning, and odds ratio model interpretation.

---

## Dataset

| Attribute | Details |
|---|---|
| **Dataset Name** | Breast Cancer Wisconsin (Diagnostic) Dataset (WDBC) |
| **Source** | UCI Machine Learning Repository (Wolberg, Street, & Mangasarian, 1995) |
| **Instances** | 569 patient records (357 Benign [62.7%], 212 Malignant [37.3%]) |
| **Attributes** | 32 total (1 ID, 1 Diagnosis, 30 real-valued nuclear morphological features) |
| **Feature Groups** | 10 nuclear features across Mean, Standard Error (SE), and "Worst" (mean of largest 3 values) |
| **Missing Values** | None (0 missing values across all features) |

The dataset ships with this laboratory in `lab_4/wdbc.data` and `lab_4/breast+cancer+wisconsin+diagnostic/wdbc.data` for seamless offline reproducibility and instant Google Colab / Jupyter execution.

---

## Tasks Performed

| # | Task | Deliverable / Output |
|---|---|---|
| **Task 1** | **Data Acquisition & Exploration** | |
| 1.1 | Download and load dataset with schema definition | `df` (569 rows × 32 columns) |
| 1.2 | Descriptive statistics (mean, median, std, IQR, min, max) | Summary table for all 30 features |
| 1.3 | Missing value, duplicate, and IQR outlier screening | Outlier summary table + clinical oncology justification |
| 1.4 | Multimodal visualization (counts, distributions, boxplots, correlations) | `output/class_distribution.png`<br>`output/feature_distributions.png`<br>`output/feature_boxplots.png`<br>`output/correlation_heatmap.png` |
| 1.5 | Class imbalance discussion and clinical oncology implications | Detailed analysis of False Negative cost vs. False Positive cost |
| **Task 2** | **Data Preprocessing** | |
| 2.1 | Target encoding ($B \rightarrow 0, M \rightarrow 1$) and ID removal | Feature matrix $X$ (30 features) and target $y$ |
| 2.2 | Stratified train-test split (80/20 split) | $X_{\text{train}}$ (455 samples), $X_{\text{test}}$ (114 samples) |
| 2.3 | Feature standardization via `StandardScaler` | $X_{\text{train\_scaled}}$ and $X_{\text{test\_scaled}}$ (fit on train only) |
| **Task 3** | **Model Training & Evaluation** | |
| 3.1 | Train Logistic Regression classifier | `lr_model` (`solver='liblinear'`, `random_state=42`) |
| 3.2 | Quantitative metric evaluation (Accuracy, Precision, Recall, F1) | Classification report + summary table |
| 3.3 | Confusion matrix with clinical annotations | `output/confusion_matrix.png` |
| 3.4 | Receiver Operating Characteristic (ROC) curve & AUC | `output/roc_curve.png` |
| 3.5 | Clinical results interpretation in diagnostic oncology | Discussion on Sensitivity / Recall prioritization |
| **Task 4** | **Advanced Concepts: Regularization & Interpretation** | |
| 4.1 | $L_1$ (Lasso) vs. $L_2$ (Ridge) regularization across $C \in [10^{-3}, 10^2]$ | `output/regularization_comparison.png` |
| 4.2 | Model interpretation: Log-odds coefficients ($\beta$) & Odds Ratios ($e^\beta$) | `output/feature_importance_odds.png` |

---

## Directory Structure

```
lab_4/
├── README.md                                      ← this file
├── logistic_regression_breast_cancer.ipynb        ← complete, pre-evaluated notebook (Tasks 1–4)
├── wdbc.data                                      ← raw dataset (569 records)
├── wdbc.names                                     ← dataset documentation and attributes
├── breast+cancer+wisconsin+diagnostic/            ← original dataset folder
│   ├── wdbc.data
│   └── wdbc.names
└── output/                                        ← generated visualization artifacts
    ├── class_distribution.png
    ├── confusion_matrix.png
    ├── correlation_heatmap.png
    ├── feature_boxplots.png
    ├── feature_distributions.png
    ├── feature_importance_odds.png
    ├── regularization_comparison.png
    └── roc_curve.png
```

---

## How to Run

### 1. In Google Colab
1. Upload `lab_4/logistic_regression_breast_cancer.ipynb` to Google Colab.
2. Upload `wdbc.data` to the `/content/` directory, or let the notebook automatically fetch it from the official UCI Machine Learning Repository fallback URL.
3. Click **Runtime → Run all** (`Ctrl + F9`). All dependencies are auto-verified in Cell 1.

### 2. Locally with Jupyter
```bash
cd lab_4
jupyter notebook logistic_regression_breast_cancer.ipynb
```
Select **Kernel → Restart & Run All**.

---

## Key Results Summary

- **Overall Test Accuracy:** $\approx 97.37\%$
- **ROC-AUC Score:** $0.9947$
- **Malignant Class Recall (Sensitivity):** $> 95\%$ (minimizing fatal False Negatives)
- **Benign Class Specificity:** $> 97\%$ (minimizing unnecessary confirmatory biopsies)
- **Top Malignancy Risk Factors (Highest Odds Ratios):**
  1. `worst_texture` (nuclear chromatin irregularity)
  2. `worst_concave_points` (nuclear contour indentation severity)
  3. `worst_radius` (nuclear hypertrophy)

---

## References

1. W.N. Street, W.H. Wolberg, and O.L. Mangasarian. "Nuclear feature extraction for breast tumor diagnosis." *IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology*, vol. 1905, pp. 861-870, San Jose, CA, 1993.
2. W.H. Wolberg, W.N. Street, and O.L. Mangasarian. "Machine learning techniques to diagnose breast cancer from fine-needle aspirates." *Cancer Letters*, 77:163-171, 1994.
3. UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic) Dataset.

---

© 2026 Bhavuk Agrawal · Bennett University · CSET343
