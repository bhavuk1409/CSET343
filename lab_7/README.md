# Lab 7 — Deep Learning Hyperparameter Optimization via Scikit-Learn Grid Search on Pima Indians Diabetes

**Course:** B.Tech — AI in Healthcare (Specialization Elective)  
**Course Code:** CSET343  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

The objective of this laboratory assignment is to design, implement, and quantitatively evaluate a systematic **Hyperparameter Optimization** framework for **Deep Learning Models** by integrating **Keras / TensorFlow** with **Scikit-Learn's GridSearchCV** (via the modern `SciKeras` wrapper).

Using the clinical **Pima Indians Diabetes Database** ($N = 768$ patients), this study conducts a 6-stage hyperparameter tuning pipeline:
1. **Task 1: Data Acquisition and Loading:** Ingest patient diagnostic records, inspect feature distributions, summary statistics, and outcome class imbalance.
2. **Task 2: Data Preprocessing:** Perform a rigorous biological validity audit to detect physiologically impossible zeros in continuous measurements (Glucose, Blood Pressure, Skin Thickness, Insulin, BMI), handle missing data via median imputation fitted strictly on the training partition to prevent data leakage, and apply `StandardScaler` feature normalization.
3. **Task 3: Deep Learning Grid Search:** Construct a modular Multi-Layer Perceptron (MLP) architecture in Keras and perform exhaustive 3-fold Stratified Cross-Validation grid searches to tune:
   - **Batch size and training epochs**
   - **Learning rate and optimization algorithms**
   - **Network weight initialization strategies**
   - **Hidden layer activation functions**
   - **Dropout regularization rates**
   - **Number of neurons in the hidden layers**
4. **Final Model Evaluation:** Train the optimal neural network configuration on the complete training set, track cross-entropy loss and accuracy learning trajectories, and assess threshold-independent diagnostic discrimination on an unseen holdout cohort ($N = 154$).

---

## Dataset Overview

| Attribute | Details |
|---|---|
| **Dataset Name** | Pima Indians Diabetes Database |
| **Origin / Source** | National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) |
| **Domain** | Clinical Endocrinology & Chronic Metabolic Disease Screening |
| **Total Cohort Size** | **768** adult female patients of Pima Indian heritage ($\ge 21$ years old) |
| **Predictor Features** | **8 continuous / integer biometric attributes:**<br>1. `Pregnancies`: Number of times pregnant<br>2. `Glucose`: Plasma glucose concentration at 2 hours in an oral glucose tolerance test (OGTT)<br>3. `BloodPressure`: Diastolic blood pressure (mm Hg)<br>4. `SkinThickness`: Triceps skin fold thickness (mm)<br>5. `Insulin`: 2-Hour serum insulin ($\mu\text{U/mL}$)<br>6. `BMI`: Body mass index ($\text{kg/m}^2$)<br>7. `DiabetesPedigreeFunction`: Genetic diabetes risk pedigree score<br>8. `Age`: Patient age in years |
| **Diagnostic Target** | `Outcome`: Binary diagnostic label (**0:** Non-Diabetic, **1:** Diabetic) |
| **Class Distribution** | • **Non-Diabetic ($y = 0$):** $500$ patients ($65.10\%$) — control cohort<br>• **Diabetic ($y = 1$):** $268$ patients ($34.90\%$) — diagnosed diabetic cohort |
| **Cohort Imbalance Ratio** | $\approx 1.87 : 1$ (Moderate class skew reflecting real-world clinical prevalence) |
| **Biological Zero Audit** | Zeros in continuous markers represent encoded missingness:<br>• Insulin: $374$ zeros ($48.7\%$ missing)<br>• SkinThickness: $227$ zeros ($29.6\%$ missing)<br>• BloodPressure: $35$ zeros ($4.6\%$ missing)<br>• BMI: $11$ zeros ($1.4\%$ missing)<br>• Glucose: $5$ zeros ($0.7\%$ missing) |
| **Missing Value Treatment** | Zero values substituted with `NaN` and imputed with median values calculated strictly from the training cohort |
| **Data Partitioning** | 80% Stratified Training Cohort ($N = 614$) vs. 20% Unseen Holdout Test Cohort ($N = 154$) |

The dataset is stored locally in `lab_7/dataset/diabetes.csv`.

---

## Tasks Performed & Artifact Deliverables

| # | Task | Machine Learning / Deep Learning Technique | Deliverable / Output Artifact |
|---|---|---|---|
| **Task 1** | **Data Acquisition & Loading** | Ingestion of 768 patient records, schema audit, datatype verification, null audit, and statistical summary | `df.describe()` table |
| **Task 2** | **Data Preprocessing & Biological Audit** | • Biological zero-value identification across continuous physiological markers<br>• Exploratory visual profiling (class balance, invalid zero counts, Pearson correlation heatmap, Age vs. Glucose scatter)<br>• Stratified 80/20 train-test partition (`random_state=42`)<br>• Training-fitted median imputation (`SimpleImputer`) to eliminate data leakage<br>• Training-fitted z-score feature standardization (`StandardScaler`) | `output/data_distribution_and_zeros.png`<br>Standardized matrices ($X_{\text{train}}, X_{\text{test}}$) |
| **Task 3** | **Deep Learning Grid Search Optimization** | | |
| 3.1 | Tune Batch Size & Training Epochs | Exhaustive grid search over `batch_size` $\in \{10, 20, 40\}$ and `epochs` $\in \{20, 50, 100\}$ using 3-fold Stratified CV; 2D accuracy heatmap | `output/grid_search_batch_epochs.png`<br>Optimal: Batch 20, Epochs 20 ($78.02\%$) |
| 3.2 | Tune Learning Rate & Optimizer | Grid search comparing optimizers (`Adam`, `SGD`, `RMSprop`) across learning rates $\in \{0.001, 0.01, 0.1\}$; grouped bar chart | `output/grid_search_learning_rate.png`<br>Optimal: SGD, $\text{lr} = 0.10$ ($77.03\%$) |
| 3.3 | Tune Network Weight Initialization | Grid search evaluating kernel initializers (`uniform`, `normal`, `glorot_uniform`, `glorot_normal`, `he_uniform`, `he_normal`); performance bar chart | `output/grid_search_initializers.png`<br>Optimal: Glorot Uniform ($78.01\%$) |
| 3.4 | Tune Hidden Activation Functions | Grid search benchmarking activations (`relu`, `tanh`, `sigmoid`, `elu`); comparison bar plot | `output/grid_search_activations.png`<br>Optimal: ELU ($78.66\%$) |
| 3.5 | Tune Dropout Regularization Rate | Grid search tuning dropout rate $\in \{0.0, 0.1, 0.2, 0.3, 0.4\}$ across hidden layers to prevent co-adaptation; sensitivity curve | `output/grid_search_dropout.png`<br>Optimal: Dropout 0.30 ($78.83\%$) |
| 3.6 | Tune Hidden Layer Neuron Capacity | Grid search tuning primary hidden layer width $\in \{8, 12, 16, 24, 32\}$ units with proportional bottlenecking; capacity bar chart | `output/grid_search_neurons.png`<br>Optimal: 8 neurons ($78.83\%$) |
| **Task 4** | **Optimal Model Training & Evaluation** | • Retraining full optimal MLP on $X_{\text{train}}$ with validation tracking<br>• Cross-Entropy Loss and Accuracy learning trajectories<br>• Holdout test evaluation ($N = 154$): Confusion Matrix (TN, FP, FN, TP) and ROC Curve<br>• Complete quantitative diagnostic metric benchmarking | `output/best_model_learning_curves.png`<br>`output/model_evaluation_metrics.png`<br>`output/tuned_model_metrics.csv`<br>`output/grid_search_summary.json` |

---

## Grid Search Hyperparameter Tuning Results

```
========================================================================================================================
EXPERIMENT #   HYPERPARAMETER GROUP         CANDIDATES EVALUATED                     OPTIMAL PARAMETER    BEST 3-FOLD CV ACC
========================================================================================================================
Stage 1        Batch Size & Training Epochs batch_size: [10, 20, 40]                 batch_size = 20           78.02%
                                            epochs: [20, 50, 100]                    epochs = 20
------------------------------------------------------------------------------------------------------------------------
Stage 2        Learning Rate & Optimizer    optimizer: ['adam', 'sgd', 'rmsprop']    optimizer = 'sgd'         77.03%
                                            learning_rate: [0.001, 0.01, 0.1]        lr = 0.10
------------------------------------------------------------------------------------------------------------------------
Stage 3        Network Weight Initializer   init_mode: ['uniform', 'normal',         init = 'glorot_uniform'   78.01%
                                            'glorot_uniform', 'glorot_normal',
                                            'he_uniform', 'he_normal']
------------------------------------------------------------------------------------------------------------------------
Stage 4        Hidden Activation Function   activation: ['relu', 'tanh',             activation = 'elu'        78.66%
                                            'sigmoid', 'elu']
------------------------------------------------------------------------------------------------------------------------
Stage 5        Dropout Regularization Rate  dropout_rate: [0.0, 0.1, 0.2, 0.3, 0.4]  dropout = 0.30            78.83%
------------------------------------------------------------------------------------------------------------------------
Stage 6        Hidden Layer Neuron Capacity neurons: [8, 12, 16, 24, 32]             neurons = 8               78.83%
========================================================================================================================
FINAL OPTIMAL ARCHITECTURE: Input(8) -> Dense(8, GlorotUniform, ELU) -> Dropout(0.3) -> Dense(4, ELU) -> Dropout(0.3) -> Dense(1, Sigmoid)
```

---

## Quantitative Diagnostic Performance on Holdout Test Set ($N = 154$)

| Diagnostic Metric | Score | Percentage | Clinical Interpretation |
|---|---|---|---|
| **Diagnostic Accuracy** | **0.7273** | **72.73%** | Overall correct diagnostic classification rate across holdout cohort |
| **Sensitivity / Recall (TPR)** | **0.6296** | **62.96%** | Ability to detect diabetic patients ($34$ of $54$ diabetics identified) |
| **Specificity (TNR)** | **0.7800** | **78.00%** | Ability to rule out healthy controls ($78$ of $100$ non-diabetics confirmed) |
| **Precision (PPV)** | **0.6071** | **60.71%** | Positive Predictive Value: $60.71\%$ of flagged patients are true diabetics |
| **F1-Score** | **0.6182** | **61.82%** | Harmonic mean balancing sensitivity and clinical precision |
| **AUROC Score** | **0.8002** | **80.02%** | Excellent threshold-independent discrimination between classes |

### Confusion Matrix Breakdown ($N = 154$)
- **True Negatives (TN):** $78$ patients (Correctly identified non-diabetic controls)
- **False Positives (FP):** $22$ patients (Healthy controls flagged for clinical follow-up)
- **False Negatives (FN):** $20$ patients (Diabetic patients requiring secondary blood glucose screening)
- **True Positives (TP):** $34$ patients (Correctly diagnosed diabetic patients)

---

## Directory Structure

```
lab_7/
├── README.md                                  # Academic lab report and complete experimental documentation
├── deep_learning_grid_search_diabetes.ipynb   # Executable Jupyter Notebook (100% code cells, 0 markdown cells)
├── dataset/
│   ├── diabetes.csv                           # Ingested Pima Indians Diabetes dataset
│   └── pima_indians_diabetes.csv              # Standard named dataset alias
└── output/
    ├── data_distribution_and_zeros.png        # Class balance, invalid zeros, correlation heatmap & scatter
    ├── grid_search_batch_epochs.png           # 2D Heatmap of CV accuracy across batch sizes & epochs
    ├── grid_search_learning_rate.png          # Grouped bar chart comparing optimizers & learning rates
    ├── grid_search_initializers.png           # Bar chart of CV accuracy across kernel initializers
    ├── grid_search_activations.png            # Bar chart of CV accuracy across activation functions
    ├── grid_search_dropout.png                # Accuracy trajectory across dropout rates (0.0 to 0.4)
    ├── grid_search_neurons.png                # Accuracy comparison across hidden neuron capacities
    ├── best_model_learning_curves.png         # Binary cross-entropy loss & accuracy curves over 20 epochs
    ├── model_evaluation_metrics.png           # Confusion Matrix heatmap & ROC curve (AUROC = 0.8002)
    ├── tuned_model_metrics.csv                # Tabular performance metrics CSV
    └── grid_search_summary.json               # Full JSON record of optimal parameters and scores
```

---

## How to Run & Verify

### 1. Launch the Jupyter Notebook
The Jupyter Notebook contains **strictly code cells** (zero markdown cells) with all clinical documentation, experiment logs, and pre-rendered base64 diagnostic plots fully preserved:
```bash
jupyter notebook lab_7/deep_learning_grid_search_diabetes.ipynb
```

### 2. View Generated Visualizations
All high-resolution figures ($300\text{ dpi}$) are located in `lab_7/output/`.
