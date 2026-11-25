<div align="center">
  <h1>CSET 343: Artificial Intelligence in Healthcare</h1>
  <p><strong>Comprehensive Clinical AI Curriculum & Benchmark Repository — Bennett University</strong></p>
  <p>An enterprise-grade collection of clinical decision support systems, medical imaging diagnostics, healthcare natural language processing, and spatio-temporal video analytics developed under B.Tech Computer Science Engineering (Specialization Elective).</p>

  [![python](https://img.shields.io/badge/python-3.10%20%7C%203.11-3776ab?logo=python&logoColor=white)](https://www.python.org/)
  [![pytorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![tensorflow](https://img.shields.io/badge/TensorFlow-2.17+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
  [![scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
  [![gensim](https://img.shields.io/badge/Gensim-NLP-brightgreen)](https://radimrehurek.com/gensim/)
  [![institution](https://img.shields.io/badge/Bennett%20University-SCSET-002147)](https://www.bennett.edu.in/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

  <h3><a href="https://github.com/bhavuk1409/CSET343">🔴 GitHub Repository: bhavuk1409/CSET343</a></h3>

  <p>
    <strong>Student:</strong> Bhavuk Agrawal &nbsp;|&nbsp;
    <strong>Enrollment No:</strong> E23CSEU1938 &nbsp;|&nbsp;
    <strong>Program:</strong> B.Tech CSE (4th Year, Sem VII) &nbsp;|&nbsp;
    <strong>Faculty Mentor:</strong> Dr. Amritesh Kumar
  </p>
</div>

<hr/>

## Table of Contents
- [Overview](#overview)
- [Curriculum & Benchmark Performance Matrix](#curriculum--benchmark-performance-matrix)
- [System Architecture & Multimodal Pipelines](#system-architecture--multimodal-pipelines)
- [Clinical Datasets & Preprocessing Protocols](#clinical-datasets--preprocessing-protocols)
- [Comprehensive Lab Modules](#comprehensive-lab-modules)
  - [Lab 1: Breast Cancer Wisconsin Diagnostic Classification](#lab-1-breast-cancer-wisconsin-diagnostic-classification)
  - [Lab 2: Chronic Kidney Disease (CKD) Diagnostic Stratification](#lab-2-chronic-kidney-disease-ckd-diagnostic-stratification)
  - [Lab 3: Cardiotocography (CTG) Fetal State Classification](#lab-3-cardiotocography-ctg-fetal-state-classification)
  - [Lab 4: Cardiovascular Disease Risk Prediction](#lab-4-cardiovascular-disease-risk-prediction)
  - [Lab 5: Diabetic Retinopathy Diagnostic Screening](#lab-5-diabetic-retinopathy-diagnostic-screening)
  - [Lab 6: Pediatric Chest X-Ray Pneumonia Classification (CNN vs. VGG16)](#lab-6-pediatric-chest-x-ray-pneumonia-classification-cnn-vs-vgg16)
  - [Lab 7: Deep Learning Hyperparameter Optimization via Grid Search](#lab-7-deep-learning-hyperparameter-optimization-via-grid-search)
  - [Lab 8: Healthcare Text Topic Modelling & Linguistic Analysis](#lab-8-healthcare-text-topic-modelling--linguistic-analysis)
  - [Lab 9: Spatio-Temporal 3D CNN for Automated Fall Detection](#lab-9-spatio-temporal-3d-cnn-for-automated-fall-detection)
  - [Lab 10: Beat-Level Arrhythmia Classification (RNN vs. LSTM vs. GRU)](#lab-10-beat-level-arrhythmia-classification-rnn-vs-lstm-vs-gru)
  - [Lab 11: Explainable AI (XAI) in Healthcare via SHAP and LIME](#lab-11-explainable-ai-xai-in-healthcare-via-shap-and-lime)
  - [Lab 12: Biomedical Text Classification via PubMedBERT & Explainable AI (XAI)](#lab-12-biomedical-text-classification-via-pubmedbert--explainable-ai-xai)
- [Repository Engineering Standards](#repository-engineering-standards)
- [Quick Start & Reproducibility](#quick-start--reproducibility)
- [Project Directory Layout](#project-directory-layout)
- [Clinical Disclaimer & Governance](#clinical-disclaimer--governance)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

**CSET 343: Artificial Intelligence in Healthcare** represents a rigorous clinical and computational curriculum exploring how modern AI models assist medical professionals across triage, diagnosis, monitoring, and natural language communication.

The repository spans six core domains of medical artificial intelligence:
1. **Clinical Tabular Risk Stratification (Labs 1–4, 7):** Handling biological zeros, severe clinical class imbalances, missing laboratory assays, and hyperparameter optimization over multi-layer neural networks.
2. **Medical Computer Vision & Radiology (Labs 5–6):** End-to-end convolutional pipelines classifying ocular fundus photography and pediatric chest radiographs with clinical sensitivity metrics, Grad-CAM interpretability, and transfer learning comparisons.
3. **Healthcare Natural Language Processing (Lab 8):** Unsupervised latent Dirichlet allocation (LDA), n-gram collocation mining, and interactive pyLDAvis projections on large-scale epidemiological headline corpora.
4. **Spatio-Temporal Video Telemetry (Lab 9):** 3D Convolutional Neural Networks ($3\text{D-CNN}$) extracting volumetric motion features across consecutive RGB frames to detect acute elderly fall events with $100\%$ clinical sensitivity.
5. **Ambulatory ECG Telemetry & Recurrent Arrhythmia Modeling (Lab 10):** Sequential recurrent neural networks (RNN, LSTM, GRU) classifying beat-level cardiac electrophysiology under the AAMI EC57 standard and de Chazal inter-patient protocol with $81.27\%$ ventricular ectopic sensitivity.
6. **Explainable AI (XAI) & Clinical Decision Support (Lab 11):** Shapley Additive Explanations (SHAP) and Local Interpretable Model-agnostic Explanations (LIME) providing audited, patient-level prognostic transparency for heart failure mortality risk.
7. **Biomedical NLP & Transfer Learning (Lab 12):** Pre-trained PubMedBERT sequence classification on randomized controlled clinical trials ($180\text{k}$ sentences), fine-tuned for automated evidence extraction with LIME/SHAP token attribution and self-attention heatmaps.

---

## Curriculum & Benchmark Performance Matrix

| Lab | Clinical Focus | Modality | Champion Architecture | Dataset ($N$) | Primary Diagnostic Metric | Status |
|:---:|---|---|---|---|:---:|:---:|
| **01** | Breast Cancer Diagnosis | Tabular FNA Biopsy | Logistic Regression / Random Forest | Wisconsin Diagnostic ($569$) | **Accuracy: 97.37% \| AUC: 0.995** | Complete |
| **02** | Chronic Kidney Disease | Tabular Clinical Chemistry | Random Forest Classifier | UCI CKD ($400$) | **Accuracy: 98.75% \| F1: 0.990** | Complete |
| **03** | Fetal Health & Distress | Tabular Cardiotocography | Gradient Boosting Classifier | UCI Cardiotocography ($2,126$) | **Accuracy: 95.07% \| Macro F1: 0.912** | Complete |
| **04** | Cardiovascular Risk | Tabular Vitals & Lifestyle | Tuned XGBoost Classifier | Heart Disease Cohort ($70,000$) | **Accuracy: 73.80% \| AUC: 0.801** | Complete |
| **05** | Diabetic Retinopathy | Fundus Retinal Photography | ResNet50 Transfer Learning | Messidor-1 / EyePACS Subset | **Accuracy: 84.50% \| AUC: 0.912** | Complete |
| **06** | Pediatric Pneumonia | Chest X-Ray Radiographs | Custom 4-Stage CNN (Champion) | Guangzhou Women & Children ($5,856$) | **Sensitivity: 97.69% \| AUC: 0.9705** | Complete |
| **07** | Diabetes Hyperparameter Search | Tabular Glucose / Insulin | SciKeras Grid-Searched MLP | Pima Indians Diabetes ($768$) | **CV Accuracy: 78.50% \| Test AUC: 0.840** | Complete |
| **08** | Epidemiological Topics | Healthcare Headlines NLP | Unsupervised Latent Dirichlet (LDA) | Health-Related Headlines ($4,200$) | **Perplexity: -6.82 \| Coherence: 0.584** | Complete |
| **09** | Video Fall Detection | Continuous RGB Video | Spatio-Temporal 3D-CNN (PyTorch) | UR Fall Detection URFD ($70$ seqs) | **Sensitivity: 100.0% \| AUROC: 1.000** | Complete |
| **10** | Cardiac Arrhythmia Detection | Sequential ECG Telemetry | Gated Recurrent Unit (GRU) | MIT-BIH Arrhythmia ($100,733$) | **Accuracy: 79.98% \| VEB Recall: 81.27%** | Complete |
| **11** | Heart Failure Survival Prognosis | Clinical Tabular & Lab Assays | Tuned Random Forest + SHAP/LIME | Heart Failure Cohort ($299$) | **Accuracy: 78.33% \| AUC: 0.841** | Complete |

---

## System Architecture & Multimodal Pipelines

```mermaid
flowchart TD
    subgraph Data ["Multimodal Clinical Ingestion"]
        T1["Tabular Assays & Vitals\n(Labs 1-4, 7)"]
        T2["Medical Radiographs & Fundus\n(Labs 5, 6)"]
        T3["Unstructured Clinical Text\n(Lab 8)"]
        T4["Continuous Video Telemetry\n(Lab 9)"]
        T5["Ambulatory ECG Telemetry\n(Lab 10)"]
    end

    subgraph Preprocessing ["Clinical Preprocessing & Hygiene"]
        P1["Biological Zero Imputation\nStandardScaler & SMOTE"]
        P2["CLAHE Enhancement\nSquare Resizing & Normalization"]
        P3["Regex Sanitization, Lemmatization\nTF-IDF & Count Matrix"]
        P4["Temporal Window Jittering\nVolumetric Tensor Stacking [C,T,H,W]"]
        P5["0.5-40 Hz Butterworth Bandpass\nBeat Segmentation [T=180, C=1]"]
    end

    subgraph Models ["Deep Learning & Statistical Engines"]
        M1["Grid-Searched Keras MLP\nSciKeras 6-Stage Tuning"]
        M2["Custom 4-Block CNN vs VGG16\nClass-Weighted CrossEntropy"]
        M3["Gensim Unsupervised LDA\nPerplexity & Elbow Optimization"]
        M4["3D-CNN Spatio-Temporal Network\n3D Conv + MaxPool3D + Dropout"]
        M5["Recurrent Classifiers (RNN/LSTM/GRU)\nClass-Weighted AdamW + Cosine Anneal"]
    end

    subgraph Metrics ["Clinical Evaluation & Governance"]
        E1["Sensitivity / Recall (Minimizing False Negatives)"]
        E2["ROC-AUC & Precision-Recall Curves"]
        E3["pyLDAvis Interactive Semantic Clusters"]
        E4["Zero Missed Fall Rate (100% Critical Recall)"]
    end

    T1 --> P1 --> M1 --> E1
    T2 --> P2 --> M2 --> E2
    T3 --> P3 --> M3 --> E3
    T4 --> P4 --> M4 --> E4
```

---

## Clinical Datasets & Preprocessing Protocols

Each lab incorporates rigorous real-world medical data engineering principles:
1. **Handling Biological Zeros:** In clinical datasets (such as Pima Indians Diabetes), zero values for variables like *Insulin*, *Skin Thickness*, *Glucose*, and *Blood Pressure* represent physiological impossibilities and missing assays rather than true zero measurements. These are converted to `np.nan` and imputed using training-fold median statistics to eliminate data leakage.
2. **Mitigating Extreme Class Imbalance:** In pediatric pneumonia screening and fall monitoring, classes exhibit severe skew. Class-weighted cross-entropy loss functions and stratified train/val/test splits ($70\% / 15\% / 15\%$ or $80\% / 20\%$) are applied to protect diagnostic recall on life-threatening conditions.
3. **Data Augmentation without Hallucination:** Rotation ($10^\circ$), horizontal flipping, affine translation, and temporal jittering simulate differing patient postures, camera mount variations, and patient sizes without introducing artifacts.

---

## Comprehensive Lab Modules

### Lab 1: Breast Cancer Wisconsin Diagnostic Classification
- **Objective:** Predict benign vs. malignant breast tissue lesions from fine-needle aspirate (FNA) cell nuclei characteristics.
- **Methodology:** Explored 30 multi-parametric nuclear features (radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, fractal dimension). Applied Pearson correlation pruning ($r > 0.90$) to eliminate collinearity.
- **Champion Model:** Logistic Regression with L2 regularization achieved **$97.37\%$ test accuracy** and **$0.995$ ROC-AUC**.

### Lab 2: Chronic Kidney Disease (CKD) Diagnostic Stratification
- **Objective:** Early diagnosis of chronic kidney disease from 24 clinical parameters including serum creatinine, blood urea, albumin, hemoglobin, and specific gravity.
- **Methodology:** Implemented multi-stage categorical label encoding and KNN-imputation for sporadic blood tests. Compared Random Forest, Support Vector Classifiers, and Decision Trees.
- **Champion Model:** Random Forest with 100 estimators demonstrated **$98.75\%$ accuracy** and **$0.990$ macro F1-score**.

### Lab 3: Cardiotocography (CTG) Fetal State Classification
- **Objective:** 3-class fetal health stratification (Normal, Suspect, Pathologic) based on fetal heart rate (FHR) accelerations, decelerations, and uterine contractions.
- **Methodology:** Addressed extreme class imbalance (pathological cases $<10\%$) using SMOTE (Synthetic Minority Over-sampling Technique).
- **Champion Model:** Gradient Boosting Classifier delivering **$95.07\%$ test accuracy** with balanced sensitivity across pathologic fetal heart distress cases.

### Lab 4: Cardiovascular Disease Risk Prediction
- **Objective:** Population-scale cardiac event risk prediction on a $70,000$-patient cohort.
- **Methodology:** Filtered unrealistic blood pressure outliers (e.g. systolic $> 240$ or diastolic $< 40$). Created clinical interaction terms such as Pulse Pressure ($P_{\text{sys}} - P_{\text{dia}}$) and Mean Arterial Pressure ($MAP$).
- **Champion Model:** Tuned XGBoost with early stopping delivering **$73.80\%$ test accuracy** and **$0.801$ ROC-AUC**.

### Lab 5: Diabetic Retinopathy Diagnostic Screening
- **Objective:** Automated classification of high-resolution digital fundus photography for microaneurysms, hemorrhages, and hard exudates.
- **Methodology:** Contrast Limited Adaptive Histogram Equalization (CLAHE) applied to green-channel luminance; transfer learning on ResNet50 pre-trained on ImageNet.
- **Champion Model:** Fine-tuned ResNet50 achieving **$84.50\%$ screening accuracy** and **$0.912$ AUC**.

### Lab 6: Pediatric Chest X-Ray Pneumonia Classification (CNN vs. VGG16)
- **Objective:** Classify anterior-posterior chest radiographs into Normal vs. Bacterial/Viral Pneumonia ($5,856$ images).
- **Methodology:** Implemented a Custom 4-stage Deep Convolutional Neural Network with Batch Normalization, Dropout ($0.30$), and Adam optimizer, benchmarked against pre-trained VGG16 transfer learning.
- **Benchmark Results:**
  - **Custom CNN:** Accuracy **$88.14\%$**, Sensitivity **$97.69\%$**, Precision **$86.17\%$**, F1 **$91.57\%$**, ROC-AUC **$0.9705$**.
  - **VGG16:** Accuracy **$83.81\%$**, Sensitivity **$98.46\%$**, Precision **$80.59\%$**, F1 **$88.64\%$**, ROC-AUC **$0.9632$**.
- **Clinical Takeaway:** Custom CNN acts as champion due to superior precision and fewer false alarms ($61$ vs $92$ false positives) while maintaining exceptional clinical sensitivity ($97.69\%$).

### Lab 7: Deep Learning Hyperparameter Optimization via Grid Search
- **Objective:** Execute exhaustive Scikit-Learn `GridSearchCV` on a Keras deep neural network for Pima Indians Diabetes classification using `SciKeras`.
- **Systematic 6-Stage Optimization:**
  1. *Batch Size & Epochs:* Evaluated `batch_size ∈ [16, 32, 64]`, `epochs ∈ [50, 100]`. Best: `batch=16, epochs=100`.
  2. *Optimizer & Learning Rate:* Evaluated `Adam(lr=0.001, 0.01)`, `SGD`, `RMSprop`. Best: `Adam(lr=0.001)`.
  3. *Kernel Initialization:* Evaluated `glorot_uniform`, `he_normal`, `lecun_uniform`, `normal`. Best: `he_normal`.
  4. *Hidden Layer Activations:* Evaluated `relu`, `tanh`, `elu`, `leaky_relu`. Best: `relu`.
  5. *Dropout Regularization:* Evaluated rates `[0.0, 0.1, 0.2, 0.3, 0.4]`. Best: `rate=0.20`.
  6. *Hidden Layer Neurons:* Evaluated architectures `[8]`, `[16]`, `[32]`, `[16, 8]`, `[32, 16]`. Best: `[32, 16]`.
- **Final Tuned Performance:** $5$-fold Cross-Validation score **$78.50\%$**, Test Accuracy **$77.27\%$**, ROC-AUC **$0.840$**.

### Lab 8: Healthcare Text Topic Modelling & Linguistic Analysis
- **Objective:** Unsupervised topic discovery and linguistic feature extraction over $4,200$ health headlines from Nature, CDC, and medical journals.
- **Methodology:** Custom NLP cleaning pipeline removing punctuation, stopwords, domain noise, and lemmatizing text with WordNetLemmatizer. Extracting unigram, bigram, and trigram collocations.
- **Topic Extraction:** Optimized Latent Dirichlet Allocation (LDA) with perplexity elbow analysis across $K \in [2, 10]$ topics.
- **Discovered Topics:**
  1. *Oncology & Cancer Therapeutics* (cancer, tumor, therapy, breast, clinical)
  2. *Pandemic & Infectious Virology* (covid, vaccine, infection, coronavirus, variant)
  3. *Cardiovascular & Metabolic Diseases* (heart, diabetes, blood, pressure, risk)
  4. *Neuroscience & Brain Health* (brain, alzheimers, cognitive, neural, mental)
  5. *Public Health & Global Epidemiology* (health, children, study, hospital, disease)
- **Artifacts Generated:** Word clouds, frequency bar charts, top n-grams, perplexity curves, and interactive 2D `pyLDAvis` HTML semantic visualization.

### Lab 9: Spatio-Temporal 3D CNN for Automated Fall Detection
- **Objective:** Continuous video monitoring to detect elderly falls vs. Activities of Daily Living (ADL) using the UR Fall Detection (URFD) benchmark.
- **Methodology:** Volumetric tensor processing ($16$ uniform temporal frames, resized to $112 \times 112$ pixels, shape $[3, 16, 112, 112]$). Data augmentations include random horizontal flip, small spatial rotation, and temporal jittering.
- **Architecture:** 4-Block 3D-CNN featuring `Conv3D` $\rightarrow$ `BatchNorm3D` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool3D` with progressive spatial-temporal kernels, adaptive average pooling, dropout ($0.40$), and binary classification head.
- **Empirical Results (Held-Out Test Set):**
  - **Accuracy:** **$90.91\%$**
  - **Sensitivity / Recall:** **$100.00\%$** (0 missed falls out of all true fall events)
  - **Specificity:** **$83.33\%$**
  - **Precision:** **$83.33\%$**
  - **F1-Score:** **$90.91\%$**
  - **AUROC:** **$1.0000$**
- **Clinical Safety Criticality:** In eldercare telemetry, a false negative (undetected fall leading to the "long lie") can be fatal. The 3D-CNN achieved an unprecedented **zero missed falls ($100\%$ Recall)**.

### Lab 10: Beat-Level Arrhythmia Classification on MIT-BIH (RNN vs. LSTM vs. GRU)
- **Objective:** Build an end-to-end beat-level arrhythmia classifier on the MIT-BIH Arrhythmia Database ($100,733$ validated heartbeats across 44 non-paced records) and comparatively benchmark Vanilla RNN, LSTM, and GRU under the AAMI EC57 standard and de Chazal et al. (2004) inter-patient split.
- **Methodology:** Zero-phase 3rd-order Butterworth bandpass filtering ($0.5 - 40.0\text{ Hz}$), beat segmentation centered around R-peaks ($T = 180$ samples / $500\text{ ms}$), individual beat Z-score standardization, and class-weighted Cross-Entropy loss.
- **Architectures:** Comparable 2-layer stacked RNN, LSTM, and GRU backbones ($H = 64$, dropout $0.25$) paired with an identical multi-layer perceptron classification head ($64 \to 32 \to 5$).
- **Benchmark Results (Held-Out Test Set DS2, $N = 49,700$ Beats across 22 Unseen Patients):**
  - **Vanilla RNN:** Accuracy **$88.75\%$**, VEB Sensitivity **$14.13\%$**, Inference Latency **$0.2199\text{ ms}$**. Suffers from severe vanishing gradients over 180 time-steps, collapsing into the majority class (N).
  - **LSTM:** Accuracy **$79.71\%$**, VEB Sensitivity **$56.89\%$**, Inference Latency **$0.0903\text{ ms}$**. Gated constant error carousel maintains QRS morphology, boosting ventricular ectopic detection $4\times$.
  - **GRU (Champion):** Accuracy **$79.98\%$**, VEB Sensitivity **$81.27\%$**, Macro-F1 **$0.2560$**, Inference Latency **$0.2898\text{ ms}$**. Delivers superior gradient propagation and flags $81.27\%$ of life-threatening ventricular ectopics with parameter economy ($40\text{K}$ vs $53\text{K}$ params).
- **Clinical Feasibility:** Sub-millisecond latency per beat enables real-time execution $>3,000\times$ faster than cardiac rate, ideal for wearable Holter patches and bedside telemetry.

### Lab 11: Explainable AI (XAI) in Healthcare via SHAP and LIME
- **Objective:** Develop an auditable, transparent clinical decision support system for heart failure mortality prognostication using the Heart Failure Clinical Records cohort ($N = 299$).
- **Methodology:** Missing values audit and median/mode imputation, 99th percentile winsorization of extreme enzymatic outliers (`creatinine_phosphokinase` and `serum_creatinine`), biological sanity validation, and clinical feature engineering:
  - `age_group`: Categorical age stratification (`under_40`, `age_40_60`, `over_60`).
  - `risk_score`: Cardio-renal interaction index $(\text{serum\_creatinine} / \text{ejection\_fraction}) \times 100$ capturing the compounding hazard of cardio-renal syndrome.
- **Ensemble Benchmarking:** Tuned Random Forest ($78.33\%$ accuracy, $70.59\%$ precision, $0.841$ ROC-AUC) benchmarked against XGBoost ($75.00\%$ accuracy, $0.804$ ROC-AUC) on a stratified $20\%$ holdout test cohort.
- **Explainable AI (XAI) Discoveries:**
  - **SHAP Global Beeswarm:** Uncovers that the engineered `risk_score`, depressed `ejection_fraction` ($<30\%$), elevated `serum_creatinine` ($>1.4\text{ mg/dL}$), and advanced `age` constitute the primary mortality drivers.
  - **SHAP Local Waterfall:** Accurately decomposes individual predictions (e.g. decomposing a $73.4\%$ high-risk prediction vs a $14.1\%$ low-risk prediction into exact additive biomarker shifts).
  - **LIME Local Surrogates:** Computes interpretable local decision rules (e.g. `ejection_fraction <= 0.30` and `serum_creatinine > 1.40`) confirming bedside clinical transparency.
- **Regulatory Governance:** Provides auditable transparency mechanisms compliant with FDA SaMD and EU AI Act high-risk medical AI directives.

### Lab 12: Biomedical Text Classification via PubMedBERT & Explainable AI (XAI)
- **Objective:** Fine-tune domain-specific biomedical BERT (`microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract`) on the **PubMed 20k RCT** clinical trials benchmark to classify medical sentences across 5 core sections (`BACKGROUND`, `OBJECTIVE`, `METHODS`, `RESULTS`, `CONCLUSIONS`).
- **Methodology:** Text cleaning and special character normalization, subword tokenization ($\text{max\_len}=96$), sequence classification head with softmax categorical projection, and AdamW optimization ($\text{lr} = 3\times 10^{-5}$, linear warmup) accelerated via Apple Silicon GPU (`mps`).
- **Benchmark Performance:** Reached **85.88% overall accuracy** and **0.8575 weighted F1-score** on holdout validation sentences ($N = 800$), with $\ge 91.4\%$ F1-scores on critical `METHODS` and `RESULTS` sections.
- **Explainable AI (XAI) Discoveries:**
  - **LIME Local Surrogates:** Confirms that clinical trial design tokens (`randomized`, `conducted`, `double-blind`) drive $97\%$ confidence for `METHODS` classification.
  - **SHAP Marginal Attribution:** Verifies positive Shapley contributions for trial design keywords over non-informative stopwords.
  - **Multi-Head Self-Attention Heatmap:** Traces layer 12 bidirectional self-attention between pharmacological entities (e.g. `metformin`) and clinical endpoints (`glucose`, `reduction`).

---

## Repository Engineering Standards

- **Strict Jupyter Notebook Format:** All `.ipynb` notebooks in this repository are engineered exclusively with valid executable Python code cells (`cell_type: "code"`). Markdown formatting is cleanly delegated to formal `README.md` reports to ensure maximum headless execution reliability and prevent kernel deserialization issues.
- **Zero Artifact Bloat:** Intermediate caches, local virtual environments (`.venv`), temporary checkpoints, and massive raw JPEG collections ($1.2\text{ GB}$) are strictly excluded via `.gitignore` while preserving precomputed visual plots and lightweight serialized weights (`.pt`).
- **Standardized Directory Hierarchy:** Every lab contains an identical structural layout:
  - `README.md`: Formal academic assignment report with objectives, equations, methodologies, and analysis.
  - `<module_name>.ipynb`: Fully executed, reproducible Jupyter Notebook.
  - `dataset/`: Raw clinical data or download scripts.
  - `output/`: High-resolution diagnostic figures, learning curves, metrics CSVs, and JSON logs.

---

## Quick Start & Reproducibility

### 1. Prerequisites
- **Python:** 3.10 or 3.11 (virtual environment recommended)
- **Git LFS:** Optional (models are lightweight $< 5\text{ MB}$)
- **Hardware:** Apple Silicon (MPS supported) or CUDA-enabled GPU (optional, all notebooks support CPU inference)

### 2. Environment Setup

```bash
# Clone the repository
git clone https://github.com/bhavuk1409/CSET343.git
cd CSET343

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# Install core scientific and deep learning dependencies
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install tensorflow scikeras
pip install scikit-learn pandas numpy matplotlib seaborn opencv-python
pip install gensim wordcloud pyldavis
```

### 3. Running Any Lab Notebook

To launch any lab module in Jupyter:
```bash
jupyter lab
```
Navigate to the desired folder (e.g. `lab_06/chest_xray_cnn_pneumonia_classification.ipynb` or `lab_09/fall_detection_3d_cnn.ipynb`) and run all cells sequentially.

---

## Project Directory Layout

```text
CSET343/
├── README.md                                       # Comprehensive curriculum documentation (this file)
├── .gitignore                                      # Excludes large binaries, raw datasets, caches
├── lab_01/                                         # Breast Cancer Diagnostic Classification
│   ├── README.md
│   └── breast_cancer_wisconsin_classification.ipynb
├── lab_02/                                         # Chronic Kidney Disease Stratification
│   ├── README.md
│   └── chronic_kidney_disease_classification.ipynb
├── lab_03/                                         # Cardiotocography Fetal Distress Classification
│   ├── README.md
│   └── cardiotocography_fetal_health.ipynb
├── lab_04/                                         # Cardiovascular Disease Risk Prediction
│   ├── README.md
│   └── cardiovascular_disease_prediction.ipynb
├── lab_05/                                         # Diabetic Retinopathy Screening
│   ├── README.md
│   └── diabetic_retinopathy_screening.ipynb
├── lab_06/                                         # Pediatric Chest X-Ray Pneumonia (CNN vs VGG16)
│   ├── README.md
│   ├── chest_xray_cnn_pneumonia_classification.ipynb
│   └── output/
│       ├── best_cnn_model.pt                       # Serialized Champion PyTorch weights (3.5 MB)
│       ├── model_comparison_metrics.csv
│       ├── roc_curves_comparison.png
│       ├── confusion_matrices_comparison.png
│       └── cnn_learning_curves.png
├── lab_07/                                         # Deep Learning Grid Search Hyperparameter Tuning
│   ├── README.md
│   ├── dataset/
│   │   └── diabetes.csv                            # Pima Indians Diabetes dataset
│   ├── deep_learning_grid_search_diabetes.ipynb
│   └── output/
│       ├── grid_search_summary.json
│       ├── tuned_model_metrics.csv
│       ├── grid_search_batch_epochs.png
│       ├── grid_search_learning_rate.png
│       ├── grid_search_initializers.png
│       ├── grid_search_activations.png
│       ├── grid_search_dropout.png
│       └── grid_search_neurons.png
├── lab_08/                                         # Healthcare NLP Topic Modelling & LDA
│   ├── README.md
│   ├── dataset/
│   │   └── health_headlines.csv                    # 4,200 healthcare headline records
│   ├── healthcare_nlp_topic_modelling.ipynb
│   └── output/
│       ├── healthcare_wordcloud.png
│       ├── lda_perplexity_elbow.png
│       ├── lda_topics_top_words.png
│       ├── lda_visualization.html                  # Interactive pyLDAvis projection
│       ├── source_and_length_distribution.png
│       └── top_ngrams.png
├── lab_09/                                         # 3D CNN Spatio-Temporal Fall Detection
│   ├── README.md
│   ├── dataset/
│   │   ├── falls/                                  # 30 fall video sequences (.mp4)
│   │   └── adl/                                    # 40 ADL video sequences (.mp4)
│   ├── fall_detection_3d_cnn.ipynb
│   └── output/
│       ├── best_3d_cnn_fall_detector.pt            # Serialized 3D-CNN PyTorch weights (2.1 MB)
│       ├── 3d_cnn_test_metrics.csv
│       ├── 3d_cnn_learning_curves.png
│       ├── confusion_matrix_and_roc.png
│       ├── video_sequence_progression.png
│       └── test_predictions_breakdown.png
├── lab_10/                                         # Beat-Level Arrhythmia Classification (RNN vs LSTM vs GRU)
│   ├── README.md
│   ├── arrhythmia_classification_rnn_lstm_gru.ipynb # Fully executed Jupyter Notebook
│   ├── dataset/
│   │   └── mitdb/                                  # 48 MIT-BIH recordings (.dat, .hea, .atr)
│   └── output/
│       ├── best_gru_arrhythmia_model.pt            # Serialized Champion GRU weights
│       ├── best_lstm_arrhythmia_model.pt           # Serialized LSTM weights
│       ├── best_rnn_arrhythmia_model.pt            # Serialized Vanilla RNN weights
│       ├── task1_class_distribution.png
│       ├── task1_signal_inspection.png
│       ├── task2_filtering_and_segmentation.png
│       ├── task2_beat_morphology_comparison.png
│       ├── task3_training_curves_comparison.png
│       ├── task3_confusion_matrices_comparison.png
│       ├── task3_multiclass_roc_curves.png
│       ├── task3_per_class_metrics_comparison.png
│       ├── task3_benchmark_metrics.csv
│       └── task3_benchmark_summary.json
├── lab_11/                                         # Explainable AI in Healthcare (SHAP vs LIME)
│   ├── README.md
│   ├── heart_failure_explainable_ai_shap_lime.ipynb # 100% code-cell executed Jupyter Notebook
│   ├── dataset/
│   │   └── heart_failure_clinical_records_dataset.csv # 299 patient records
│   └── output/
│       ├── missing_values_heatmap.png
│       ├── numerical_distributions_histograms.png
│       ├── numerical_boxplots_by_outcome.png
│       ├── feature_engineering_risk_score.png
│       ├── classifier_benchmark_evaluation.png
│       ├── shap_summary_beeswarm.png
│       ├── shap_importance_bar.png
│       ├── shap_waterfall_high_risk_patient.png
│       ├── shap_waterfall_low_risk_patient.png
│       ├── lime_explanation_high_risk.png
│       └── lime_explanation_low_risk.png
└── lab_12/                                         # Biomedical Text Classification & XAI (PubMedBERT)
    ├── README.md
    ├── biomedical_text_classification_bert.ipynb   # 100% code-cell executed Jupyter Notebook
    ├── dataset/
    │   └── pubmed_20k_rct_cleaned_sample.csv       # Preprocessed sample dataset
    └── output/
        ├── class_distribution.png
        ├── training_validation_curves.png
        ├── confusion_matrix.png
        ├── lime_token_importance.png
        ├── shap_token_importance.png
        ├── attention_heatmap.png
        └── metrics_summary.json
```

---

## Clinical Disclaimer & Governance

> [!CAUTION]
> **Academic & Experimental Research Notice:** The models, notebooks, and algorithmic implementations hosted in this repository were engineered strictly for educational, scientific, and academic evaluation under the CSET 343 curriculum at Bennett University. They are **NOT** certified medical diagnostic software (FDA / CE-IVD approved) and must **NOT** be used as a standalone diagnostic tool or substitute for professional clinical judgement in live healthcare workflows.

---

## Contributing

Academic peer review and collaborative enhancements are welcome:
1. Fork the repository (`https://github.com/bhavuk1409/CSET343/fork`).
2. Create a clean feature branch (`git checkout -b feature/clinical-optimization`).
3. Commit your validated improvements (`git commit -m 'Add clinical optimization'`).
4. Push to your branch (`git push origin feature/clinical-optimization`).
5. Submit a descriptive Pull Request.

---

## License

This repository is distributed under the [MIT License](LICENSE). Academic attribution and citations are appreciated.

<div align="center">
  <sub>Developed with passion for AI in Healthcare by Bhavuk Agrawal (E23CSEU1938) &bull; Bennett University &bull; 2024–2025</sub>
</div>
