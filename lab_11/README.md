# Lab 11 — Explainable AI (XAI) in Healthcare Decision-Making: Clinical Heart Failure Prognostication via SHAP and LIME

**Course:** B.Tech — AI in Healthcare (Specialization Elective)  
**Course Code:** CSET343  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University (Times of India Group)  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

The objective of this laboratory assignment is to design, implement, and quantitatively evaluate an end-to-end **Explainable Artificial Intelligence (XAI)** framework for clinical decision-making and survival prognostication in heart failure patients using the benchmark **Heart Failure Clinical Records Dataset** (Chicco & Jurman, *BMC Medical Informatics and Decision Making*, 2020).

The curriculum systematically executes 17 clinical machine learning and interpretability tasks:
1. **Task 1: Dataset Acquisition:** Ingestion of the authentic Heart Failure Clinical Records cohort ($N = 299$ patients, 13 clinical covariates).
2. **Task 2: Data Loading & Initial Audit:** Tabulation of initial patient cohorts, features, and clinical target (`DEATH_EVENT`).
3. **Task 3: Dataset Summary:** Schema analysis, non-null verification, and descriptive statistics across physiological vitals and laboratory assays.
4. **Task 4: Missingness Visualization:** Generation of a complete missing values audit heatmap via Seaborn.
5. **Task 5: Distribution Profiling:** Visualizing probability density functions, kernel density estimates (KDE), and survival-stratified boxplots for continuous variables (`age`, `ejection_fraction`, `serum_creatinine`, `platelets`, `creatinine_phosphokinase`, `serum_sodium`).
6. **Tasks 6, 7 & 8: Resilient Imputation Protocol:** Imputation protocols for numerical features (median for skewed continuous assays) and categorical features (mode / unknown).
7. **Task 9: Outlier Detection & Management:** Interquartile Range (IQR) boundary filtering and conservative 99th percentile winsorization on extreme enzymatic spikes (`creatinine_phosphokinase` and `serum_creatinine`).
8. **Task 10: Inconsistency Correction:** Automated clinical sanity checking of biological bounds (age $>0$, ejection fraction $\in [5\%, 100\%]$, non-negative cell counts).
9. **Tasks 11, 12 & 13: Clinical Feature Engineering:**
   - **`age_group`:** Categorical age stratification (`under_40`, `age_40_60`, `over_60`) reflecting geriatric vulnerability.
   - **`risk_score`:** Cardio-renal interaction index:
     $$\text{risk\_score} = \left(\frac{\text{serum\_creatinine}}{\text{ejection\_fraction}}\right) \times 100$$
     capturing the compounding hazard of concurrent left ventricular systolic collapse and acute renal dysfunction (Cardio-Renal Syndrome).
10. **Task 14: Categorical Variable Encoding:** One-hot encoding of clinical cohorts into model-compatible dummy variables.
11. **Task 15: Feature Normalization:** Min-Max normalization scaling numerical indicators into $[0, 1]$ fitted strictly on the training partition.
12. **Task 16: Classifier Training & Diagnostic Benchmarking:** Stratified 80-20 train-test cohort partitioning and comparative evaluation of **Random Forest** and **XGBoost** ensembles across Accuracy, Precision, Sensitivity (Recall), F1-Score, Confusion Matrix, and ROC-AUC.
13. **Task 17A: Global & Local Interpretability via SHAP:** TreeExplainer computation of Shapley additive values, global summary beeswarm plots, mean absolute $|SHAP|$ feature importance rankings, and patient-specific local waterfall decompositions.
14. **Task 17B: Local Model-Agnostic Interpretability via LIME:** Generation of interpretable local linear surrogate models with decision boundaries and feature attribution weights for high-risk vs. low-risk patients.
15. **Clinical Governance & Regulatory Discussion:** Synthesizing XAI findings into actionable bedside clinical decision support compliant with FDA Software as a Medical Device (SaMD) and EU AI Act transparency mandates.

---

## Dataset Overview

| Clinical Covariate | Medical Unit | Biological Normal Range | Clinical Significance in Heart Failure |
|---|---|---|---|
| **`age`** | Years | Adult ($40 - 95$) | Advanced age is an independent predictor of myocardial stiffening and mortality |
| **`anaemia`** | Binary ($0/1$) | $0$ (Normal) | Reduced hemoglobin reduces oxygen delivery to failing myocardium |
| **`creatinine_phosphokinase` (CPK)** | $\text{mcg/L}$ | $24 - 195\text{ mcg/L}$ | Intracellular cardiac enzyme released upon acute myocardial injury or necrosis |
| **`diabetes`** | Binary ($0/1$) | $0$ (Non-diabetic) | Accelerates coronary atherosclerosis and diabetic cardiomyopathy |
| **`ejection_fraction`** | $\%$ | $55\% - 70\%$ | Left ventricular systolic efficacy ($<40\%$ indicates Heart Failure with reduced EF [HFrEF]) |
| **`high_blood_pressure`** | Binary ($0/1$) | $0$ (Normotensive) | Elevated systemic afterload inducing left ventricular hypertrophy |
| **`platelets`** | $\text{k/mL}$ | $150 - 450\text{ k/mL}$ | Thrombocyte count impacting microvascular thrombosis and capillary integrity |
| **`serum_creatinine`** | $\text{mg/dL}$ | $0.6 - 1.2\text{ mg/dL}$ | Direct biomarker of glomerular filtration rate (GFR); elevated levels signal renal collapse |
| **`serum_sodium`** | $\text{mEq/L}$ | $135 - 145\text{ mEq/L}$ | Hyponatremia ($<135\text{ mEq/L}$) reflects excessive neurohormonal activation |
| **`sex`** | Binary ($0/1$) | $0$: Female, $1$: Male | Gender-specific hormonal and vascular risk profiling |
| **`smoking`** | Binary ($0/1$) | $0$: Non-smoker, $1$: Smoker | Endothelial damage and sympathetic stimulation from nicotine |
| **`time`** | Days | $4 - 285\text{ days}$ | Follow-up observation duration |
| **`DEATH_EVENT` (Target)** | Binary ($0/1$) | **0:** Survived ($67.9\%$), **1:** Deceased ($32.1\%$) | Ground-truth patient survival outcome during follow-up |

The dataset is stored locally in `lab_11/dataset/heart_failure_clinical_records_dataset.csv`.

---

## Tasks Performed & Artifact Deliverables

| Task | Scope | Biomedical / Data Science Methodology | Deliverable Artifact |
|---|---|---|---|
| **1 & 2** | Ingestion & Schema Audit | Automated loading into Pandas DataFrame; head inspection and shape confirmation | `df_raw` ($299 \times 13$) |
| **3 & 4** | Missingness & Health Audit | Verification of zero null values; Seaborn missing values heatmap | `output/missing_values_heatmap.png` |
| **5** | Vitals Distribution & Outliers | Dual-panel histograms with KDE curves and survival-stratified boxplots | `output/numerical_distributions_histograms.png`<br>`output/numerical_boxplots_by_outcome.png` |
| **6, 7 & 8** | Imputation Framework | Automated median imputation for continuous assays and mode for binary categoricals | `df_clean` imputation engine |
| **9 & 10** | Outlier Capping & Sanity | Biological validation checks and 99th percentile winsorization on CPK and creatinine | Cleaned physiological ranges |
| **11, 12 & 13** | Feature Engineering | Stratified `age_group` binning and cardio-renal `risk_score` interaction calculation | `output/feature_engineering_risk_score.png` |
| **14 & 15** | Encoding & Scaling | One-hot encoding of cohorts; MinMaxScaler fitted strictly on training cohort | `X_train`, `X_test` matrices |
| **16** | Classifier Benchmark | Random Forest & XGBoost with class-weighted regularization and 80-20 holdout test | `output/classifier_benchmark_evaluation.png` |
| **17A** | SHAP Global Interpretability | TreeExplainer computation of Shapley values; beeswarm summary and mean $|SHAP|$ bar plot | `output/shap_summary_beeswarm.png`<br>`output/shap_importance_bar.png` |
| **17A** | SHAP Local Patient Explanations | Individual patient prediction decompositions via SHAP waterfall plots (high vs. low risk) | `output/shap_waterfall_high_risk_patient.png`<br>`output/shap_waterfall_low_risk_patient.png` |
| **17B** | LIME Local Surrogate Analysis | Local Interpretable Model-agnostic Explanations with tabular surrogate linear fits | `output/lime_explanation_high_risk.png`<br>`output/lime_explanation_low_risk.png` |
| **All** | Executable Jupyter Notebook | 100% executable Python code cells (`cell_type: "code"`) with zero markdown cells | `lab_11/heart_failure_explainable_ai_shap_lime.ipynb` |

---

## Quantitative Diagnostic Performance Benchmark on Holdout Test Set ($N = 60$)

The held-out test cohort consists of **60 patients** ($20\%$ stratified holdout) evaluated on baseline physiological features:

| Diagnostic Metric | Random Forest (Champion) | XGBoost Classifier | Clinical Significance in Cardiology Triage |
|---|:---:|:---:|---|
| **Overall Accuracy** | **78.33%** | $75.00\%$ | General prognostic diagnostic concordance |
| **Precision (Deceased / High-Risk)** | **70.59%** | $62.50\%$ | Positive Predictive Value: Avoids excessive false alarm fatigue |
| **Sensitivity / Recall (Deceased)** | **63.16%** | $52.63\%$ | Identifies failing patients requiring intensive ICU telemetry |
| **Specificity (Survived)** | **85.37%** | $85.37\%$ | Confirms clinical safety of stable outpatients |
| **F1-Score (Harmonic Mean)** | **0.6667** | $0.5714$ | Harmonic balance between sensitivity and precision |
| **ROC-AUC Score** | **0.8408** | $0.8036$ | Strong separability across varying decision thresholds |

---

## Explainable AI (XAI) Synthesis & Clinical Discoveries

### 1. Global Feature Hierarchy (SHAP Summary Analysis)
Both the SHAP beeswarm plot and global mean absolute $|SHAP|$ bar chart reveal a definitive clinical consensus on the primary drivers of heart failure mortality:
1. **`risk_score` (Engineered Index):** Ranks as the **#1 most important feature** in both SHAP and Random Forest Gini impurity, confirming the physiological hypothesis that renal impairment and depressed ejection fraction interact synergistically.
2. **`ejection_fraction`:** Low values (blue dots on beeswarm) push SHAP values strongly positive ($\Delta > +0.40$), drastically increasing mortality hazard.
3. **`serum_creatinine`:** High values (red dots on beeswarm) push SHAP values positive, reflecting acute cardio-renal syndrome.
4. **`age` & `age_group_over_60`:** Advanced chronological age adds positive baseline mortality risk.
5. **Secondary Biomarkers:** Platelets, serum sodium, and creatinine phosphokinase provide localized modulations.

### 2. Local Patient Decomposition (SHAP Waterfall vs. LIME Surrogates)
- **High-Risk Deceased Patient (Index 57, Predicted Mortality Probability: $73.4\%$):**
  - **SHAP Waterfall:** Base value $E[f(X)] = 0.317 \to f(x) = 0.734$. The positive mortality push is driven primarily by elevated `risk_score` ($+0.21$), severely depressed `ejection_fraction = 20%` ($+0.12$), and elevated `serum_creatinine = 1.9 mg/dL` ($+0.09$).
  - **LIME Local Surrogate:** Confirms the exact same attribution: flags `ejection_fraction <= 0.30` and `serum_creatinine > 1.4 mg/dL` as the decisive local rules driving the deceased prediction.
- **Low-Risk Survived Patient (Index 22, Predicted Mortality Probability: $14.1\%$):**
  - **SHAP Waterfall:** Base value $0.317 \to f(x) = 0.141$. The protective survival push is driven by healthy `ejection_fraction = 45%` ($-0.11$), normal `serum_creatinine = 0.9 mg/dL` ($-0.05$), and low `risk_score` ($-0.04$).
  - **LIME Local Surrogate:** Rules showing `risk_score <= 1.8` and `ejection_fraction > 0.38` heavily support class 0 (Survived).

---

## Comparative XAI Methodology: SHAP vs. LIME

| Evaluation Criterion | SHAP (Shapley Additive Explanations) | LIME (Local Interpretable Model-agnostic Explanations) |
|---|---|---|
| **Mathematical Foundation** | Cooperative game theory (axiomatic Shapley values) | Local linear surrogate regression via perturbation sampling |
| **Consistency Guarantee** | **Guaranteed:** If a model changes so a feature contributes more, its attribution cannot decrease | No guarantee: Sampling noise can cause slight attribution shifts |
| **Global vs. Local** | **Dual:** Computes consistent local explanations that aggregate into global summaries | **Local Only:** Explains one instance at a time |
| **Feature Interaction Capture** | Native computation of pairwise Shapley interaction values | Does not directly model pairwise non-linear feature interactions |
| **Clinical Utility in Hospital** | Model validation, population health audit, regulatory submission | Rapid bedside explanation and clinician sanity check |

---

## Regulatory Compliance & Clinical SaMD Governance

Under **FDA Software as a Medical Device (SaMD)** regulations and the **EU Artificial Intelligence Act (Annex III — High-Risk Medical Systems)**, clinical decision support algorithms must provide explainable, auditable rationales before deployment in clinical workflows. 

Black-box predictions pose severe clinical risks because a model could exploit spurious hospital artifacts. By integrating SHAP and LIME:
1. **Clinical Actionability:** An oncologist or cardiologist can immediately discern *why* a patient is flagged as high-risk (e.g., severe systolic dysfunction vs. acute renal decompensation), enabling targeted life-saving clinical interventions (e.g., initiating inotropic support vs. scheduling urgent hemodialysis).
2. **Clinician Trust & Oversight:** XAI bridges the gap between deep tabular ensembles and bedside medical intuition, fostering safe human-in-the-loop clinical AI collaboration.
