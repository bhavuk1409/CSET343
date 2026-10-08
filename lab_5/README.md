# Lab 5 — Multiclass Classification for Erythematosquamous Skin Diseases

**Course:** B.Tech — AI in Healthcare (Specialization Elective)  
**Course Code:** CSET343  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

> Provide hands-on experience with **Multiclass Classification** in medical diagnostics, tackling clinical classification problems with more than two target classes. Using the real-world **Dermatology** database, this laboratory implements an end-to-end clinical machine learning framework to diagnose six clinically challenging erythematosquamous skin diseases. The study emphasizes rigorous clinical data hygiene (handling disguised missing values in `age`), class imbalance management via stratified sampling, feature standardization, and the mathematical and operational role of the **Softmax Output Layer** ($\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}$) in generating calibrated posterior probability distributions. Five distinct machine learning architectures—Multinomial Logistic Regression (Softmax), Support Vector Machine (SVC), Random Forest, k-Nearest Neighbors (KNN), and Multi-Layer Perceptron (MLP)—are implemented, cross-evaluated, and clinically interpreted.

---

## Dataset

| Attribute | Details |
|---|---|
| **Dataset Name** | Dermatology Database (Erythematosquamous Skin Diseases) |
| **Source** | UCI Machine Learning Repository (H. Altay Guvenir & N. Cakir, Bilkent University / Gulhane Military Medical Academy) |
| **Instances** | 366 patient clinical records |
| **Attributes** | 34 diagnostic features (12 clinical evaluation attributes + 22 histopathological microscopic biopsy attributes) + 1 target class |
| **Target Variable** | `class` (Multiclass: 1 through 6, zero-indexed 0 to 5) |
| **Target Classes** | 1. **Psoriasis** (112 patients, 30.6%)<br>2. **Seborrheic Dermatitis** (61 patients, 16.7%)<br>3. **Lichen Planus** (72 patients, 19.7%)<br>4. **Pityriasis Rosea** (49 patients, 13.4%)<br>5. **Chronic Dermatitis** (52 patients, 14.2%)<br>6. **Pityriasis Rubra Pilaris** (20 patients, 5.5%) |
| **Feature Scales** | 33 features scored on an ordinal clinical scale: `0` = Absent, `1` = Mild, `2` = Moderate, `3` = Severe.<br>`family_history` is binary (`0` = No, `1` = Yes).<br>`age` is a continuous integer variable in years. |
| **Missing Values** | 8 patient records contain missing entries in the `age` feature (recorded as `'?'`), successfully imputed via the cohort median ($35.0$ years). |

The dataset is stored in `lab_5/dataset/dermatology_database_1.csv` with online automated fallback to the official UCI ML repository for reproducible execution across environments.

---

## Tasks Performed & Artifact Deliverables

| # | Task | Clinical / ML Technique | Deliverable / Output Artifact |
|---|---|---|---|
| **Task 1** | **Data Acquisition & Exploration** | | |
| 1.1 | Download and load dataset with full schema | Ingestion of 34 diagnostic features and mapping 6 clinical disease entities | `df` (366 rows × 35 columns) |
| 1.2 | Compute comprehensive summary statistics | Mean, median, std, IQR, min, max, and skewness across all 34 features | Summary statistics matrix |
| 1.3 | Missing value, duplicate, and outlier screening | Detection and median imputation of disguised `'?'` in `age`; duplicate screening ($0$ duplicates); clinical ordinal severity distinction | Imputed, validated dataset |
| 1.4 | Multidimensional data visualization | Class distributions, key feature histograms, boxplots across disease classes, and Pearson correlation heatmap | `output/class_distribution.png`<br>`output/feature_distributions.png`<br>`output/feature_boxplots.png`<br>`output/correlation_heatmap.png` |
| 1.5 | Class imbalance discussion & clinical implications | Prevalence skew analysis: Psoriasis ($30.6\%$) vs rare Pityriasis Rubra Pilaris ($5.5\%$); necessity of stratified sampling | Detailed imbalance discussion in report & notebook |
| **Task 2** | **Data Preprocessing** | | |
| 2.1 | Encode target variable | Zero-indexed mapping ($0$ to $5$) for cross-entropy and Softmax mathematical compatibility | Feature matrix $X$ ($366 \times 34$) & target vector $y$ |
| 2.2 | Stratified 80/20 train-test partitioning | `train_test_split(stratify=y, test_size=0.20, random_state=42)` | $X_{\text{train}}$ (292 samples), $X_{\text{test}}$ (74 samples) preserving class proportions |
| 2.3 | Feature standardization via `StandardScaler` | Fit on $X_{\text{train}}$ only, transform both $X_{\text{train}}$ and $X_{\text{test}}$ to prevent clinical data leakage | Scaled feature matrices $X_{\text{train\_scaled}}$ & $X_{\text{test\_scaled}}$ |
| **Task 3** | **Model Training & Evaluation** | | |
| 3.1 | Implement 5 diverse multiclass ML algorithms | Multinomial Logistic Regression (Softmax), SVC (RBF), Random Forest (100 trees), KNN ($k=5$), MLP Neural Net | Trained models dictionary |
| 3.2 | Quantitative metric evaluation & comparison | Accuracy, Macro/Weighted Precision, Recall, F1-Score, and Macro ROC-AUC | Performance comparison table & `output/model_comparison_metrics.png` |
| 3.3 | Confusion matrix visualization across all models | Multi-panel heatmaps annotated with clinical diagnostic class codes | `output/confusion_matrices_comparison.png` |
| 3.4 | Multiclass One-vs-Rest (OvR) ROC & AUC curves | Binarized OvR ROC curves for each disease class + Micro/Macro-average curves | `output/roc_curves_multiclass.png` |
| 3.5 | Softmax output layer probability analysis | Extraction of posterior probability vectors $\sigma(\mathbf{z})$ for test patients across all 6 classes; certainty analysis | `output/softmax_probability_distribution.png` |
| 3.6 | Pathognomonic feature importance & clinical interpretation | Random Forest Gini importance and clinical biomarker attribution | `output/feature_importance.png` |

---

## Directory Structure

```
lab_5/
├── README.md                                      ← this file (comprehensive documentation)
├── multiclass_classification_dermatology.ipynb    ← fully executed, pre-computed Jupyter Notebook (Tasks 1–3)
├── dataset/
│   ├── dermatology_database_1.csv                 ← primary clinical dermatology dataset (366 records)
│   └── vertebral+column/                          ← supplementary vertebral dataset
│       ├── column_2C.dat
│       ├── column_2C_weka.arff
│       ├── column_3C.dat
│       └── column_3C_weka.arff
└── output/                                        ← generated publication-quality visual artifacts
    ├── class_distribution.png
    ├── confusion_matrices_comparison.png
    ├── correlation_heatmap.png
    ├── feature_boxplots.png
    ├── feature_distributions.png
    ├── feature_importance.png
    ├── model_comparison_metrics.png
    ├── roc_curves_multiclass.png
    └── softmax_probability_distribution.png
```

---

## Comparative Model Performance

Evaluation on the unseen stratified testing cohort ($N = 74$ patients):

| Rank | Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score | Macro ROC-AUC |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **Support Vector Machine (SVC - RBF)** | **97.30%** | **0.9722** | **0.9722** | **0.9697** | **0.9730** | 0.9981 |
| 2 | **Multi-Layer Perceptron (MLP)** | **97.30%** | **0.9722** | **0.9722** | **0.9697** | **0.9730** | 0.9990 |
| 3 | **Multinomial Logistic Regression (Softmax)** | 95.95% | 0.9615 | 0.9611 | 0.9574 | 0.9606 | **0.9991** |
| 4 | **Random Forest Classifier** | 95.95% | 0.9545 | 0.9556 | 0.9545 | 0.9595 | 0.9983 |
| 5 | **k-Nearest Neighbors (KNN)** | 90.54% | 0.9071 | 0.9094 | 0.9034 | 0.9081 | 0.9863 |

### Per-Class Detailed Performance: Multinomial Logistic Regression (Softmax)

$$\text{Class Score}: P(Y = c \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_c^\top \mathbf{x} + b_c)}{\sum_{j=1}^6 \exp(\mathbf{w}_j^\top \mathbf{x} + b_j)}$$

| Disease Class | Support | Precision | Recall | F1-Score | Clinical Finding |
|---|:---:|:---:|:---:|:---:|---|
| **Psoriasis** | 23 | 1.000 | 1.000 | 1.000 | Perfect separation via Munro microabscesses & extensor involvement |
| **Seborrheic Dermatitis** | 12 | 1.000 | 0.833 | 0.909 | Slight overlap with Psoriasis due to shared erythema/scaling |
| **Lichen Planus** | 15 | 1.000 | 0.933 | 0.966 | Pathognomonic saw-tooth rete pegs and band-like infiltrates |
| **Pityriasis Rosea** | 10 | 0.769 | 1.000 | 0.870 | High sensitivity; captures self-limiting herald-patch presentations |
| **Chronic Dermatitis** | 10 | 1.000 | 1.000 | 1.000 | Distinguishable by prominent papillary dermal fibrosis |
| **Pityriasis Rubra Pilaris** | 4 | 1.000 | 1.000 | 1.000 | Perfect classification despite severe class rarity (5.5% cohort) |
| **Macro Average** | **74** | **0.962** | **0.961** | **0.957** | Balanced multi-class diagnostic efficacy across all conditions |

---

## Technical & Clinical Insights

### 1. The Mathematical Role of the Softmax Output Layer
In binary classification, the sigmoid function maps a single scalar logit into $[0, 1]$. In multiclass classification ($K = 6$), the **Softmax function** generalizes sigmoid to a vector of $K$ logits $\mathbf{z} = [z_1, \dots, z_K]^\top$:

$$\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}} \quad \text{for } i \in \{1, \dots, K\}$$

Properties critical to healthcare diagnostics:
- **Normalization to Probability Simplex:** Ensures $\sum_{i=1}^K \sigma(\mathbf{z})_i = 1$ and $\sigma(\mathbf{z})_i > 0$.
- **Clinical Differential Diagnosis:** Rather than providing an opaque hard label, the Softmax vector provides calibrated posterior probabilities. If a patient exhibits $78\%$ probability for Psoriasis and $21\%$ for Seborrheic Dermatitis, the clinician is alerted to subtle overlapping histopathology, directly mirroring a clinical differential diagnostic workup.
- **Cross-Entropy Loss Alignment:** Paired with Categorical Cross-Entropy $\mathcal{L} = -\sum_{i=1}^K y_i \log(\hat{y}_i)$, Softmax produces clean gradients $\frac{\partial \mathcal{L}}{\partial z_i} = \hat{y}_i - y_i$, accelerating gradient convergence without gradient saturation.

### 2. Pathognomonic Biomarkers in Skin Disease Classification
Random Forest Gini importance and Logistic Regression coefficient weights reveal key histopathological discriminators:
1. **Fibrosis of the Papillary Dermis:** Virtually unique to **Chronic Dermatitis**; completely absent in acute erythematosquamous eruptions.
2. **Saw-tooth Appearance of Rete Pegs & Band-like Lymphocytic Infiltrate:** Strictly pathognomonic for **Lichen Planus**, leading to near $100\%$ precision across models.
3. **Munro Microabscess & Thinning of Suprapapillary Epidermis:** Neutrophilic collections in the stratum corneum that definitively isolate **Psoriasis** from Seborrheic Dermatitis.
4. **Spongiosis:** Prominent intercellular edema typical of **Chronic Dermatitis** and **Seborrheic Dermatitis**.
5. **Koebner Phenomenon & Knee/Elbow Involvement:** Isomorphic response to skin trauma and classic extensor plaque predilection distinguishing **Psoriasis**.

---

## How to Run

### 1. In Google Colab
1. Upload `lab_5/multiclass_classification_dermatology.ipynb` to Google Colab.
2. Upload `dermatology_database_1.csv` to `/content/`, or let the notebook automatically retrieve the raw data from the official UCI Machine Learning Repository fallback URL.
3. Select **Runtime → Run all** (`Ctrl + F9`). All dependencies and environment paths are auto-configured in Cell 1.

### 2. Locally with Jupyter
```bash
cd lab_5
jupyter notebook multiclass_classification_dermatology.ipynb
```
Select **Kernel → Restart & Run All**.

---

## References

1. H.A. Guvenir, G. Demiroz, and N. Cakir. "Learning differential diagnosis of erythematosquamous diseases using voting feature intervals." *Artificial Intelligence in Medicine*, vol. 13, no. 3, pp. 147-165, 1998.
2. C.M. Bishop. *Pattern Recognition and Machine Learning*. Springer, New York, 2006. (Chapter 4: Linear Models for Classification — Softmax regression).
3. UCI Machine Learning Repository — Dermatology Dataset (Bilkent University).

---

© 2026 Bhavuk Agrawal · Bennett University · CSET343
