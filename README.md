# CSET343 — AI in Healthcare

**Course:** B.Tech Computer Science & Engineering (Specialization Elective)  
**Course Code:** CSET343  
**Course Name:** AI in Healthcare  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal  
**University ID:** E23CSEU1938  
**University:** Bennett University  
**Year / Semester:** 4th Year / Semester VII (2026)  

---

## About the Repository

This repository contains the complete portfolio of laboratory assignments and research-grade implementations for **AI in Healthcare (CSET343)** under the academic supervision of **Dr. Amritesh Kumar** at Bennett University.

The curriculum explores the application of classical machine learning, radiomics, natural language processing, and deep spatio-temporal computer vision across diverse clinical domains: cardiology, oncology, dermatology, pediatric pulmonology, endocrinology, infectious disease epidemiology, and geriatric ambient assisted living.

Every laboratory assignment is self-contained, fully reproducible, rigorously validated against data leakage, and accompanied by:
- A dedicated academic `README.md` detailing clinical objectives, cohort attributes, mathematical formulations, and metric benchmarks.
- A standalone Jupyter Notebook (`.ipynb`) constructed with **100% code cells (zero markdown cells)**, preserving precomputed diagnostic outputs, execution streams, and embedded publication-grade visualizations ($300\text{ dpi}$).
- High-resolution visual artifacts, diagnostic figures, metric tables, and trained model weights stored in respective `output/` directories.

---

## Laboratory Index & Curriculum Roadmap

| Lab | Title & Clinical Domain | Modality / Data Type | Key ML / DL Methodology | Primary Benchmark Outcome | Status |
|:---:|---|---|---|---|:---:|
| **1** | **Multimodal Data Ingestion in Healthcare** | EHR Tabular, 12-Lead ECG, Chest X-Ray, Clinical Notes | Multi-modal clinical ingestion pipelines, schema validation, signal plotting | Verified ingestion across 4 distinct healthcare modalities | **Completed** |
| **2** | **Heart Failure Clinical Records — Cleaning & Enrichment** | Tabular Clinical EHR ($N = 299$) | Missingness imputation, IQR outlier detection, clinical risk score engineering | Feature enrichment for cardiovascular mortality risk stratification | **Completed** |
| **3** | **Multimodal Medical Data Analysis** | EHR Biometrics & Diagnostic Signals | Cross-modal correlation, phenotype clustering, multimodal feature fusion | Integrated multi-source patient risk profiling | **Completed** |
| **4** | **Breast Cancer Wisconsin — Diagnostic Classification** | Fine Needle Aspirate (FNA) Biopsy ($N = 569$) | Logistic Regression (L1/L2 penalty), Stratified CV, ROC-AUC threshold tuning | **$97.37\%$ Accuracy**, **$0.995$ AUROC** on unseen holdout test cohort | **Completed** |
| **5** | **Multiclass Classification — Erythematosquamous Diseases** | Clinical & Histopathological Dermatology ($N = 366$) | Random Forest, SVM (RBF), LightGBM, 6-class differential diagnosis | **$98.65\%$ Accuracy**, perfect class separation on 5 of 6 skin diseases | **Completed** |
| **6** | **Pediatric Pneumonia Diagnosis via CNNs & Radiomics** | Pediatric Anterior-Posterior Chest X-Rays ($N = 5,856$) | Handcrafted Radiomics (HOG + LBP + GLCM = $\mathbb{R}^{1822}$) & 4-Stage Deep Conv2D CNN | **$88.05\%$ Accuracy**, **$0.9571$ AUROC**, **$92.98\%$ Sensitivity** | **Completed** |
| **7** | **Deep Learning Hyperparameter Optimization via Grid Search** | Pima Indians Diabetes Database ($N = 768$) | Biological zero audit, 6-stage `GridSearchCV` on Keras MLP via `SciKeras` | **$80.02\%$ AUROC**, optimal architecture: Batch 20, Epoch 20, SGD lr=0.1, ELU | **Completed** |
| **8** | **NLP & Topic Modeling on Health-Related Headlines** | Adult Immunization Features Corpus ($N = 366$) | WordNet lemmatization, WordCloud, N-grams, Latent Dirichlet Allocation (LDA) | Discovered 5 coherent clinical topics + Interactive `pyLDAvis` D3 visual | **Completed** |
| **9** | **Spatio-Temporal 3D CNN for Automated Fall Detection** | UR Fall Detection Dataset ($N = 70$ Video Sequences) | Uniform 16-frame sampling, 3D tensor stacking $[3, 16, 112, 112]$, 4-block 3D CNN | **$90.91\%$ Accuracy**, **$100.00\%$ Sensitivity (0 missed falls)**, **$1.0000$ AUROC** | **Completed** |

---

## Detailed Lab Overviews

### [Lab 1 — Multimodal Data Ingestion in Healthcare](lab_1/README.md)
- **Clinical Focus:** Standardizing ingestion workflows for diverse biomedical data formats in clinical hospital IT infrastructure.
- **Modalities Handled:**
  1. Electronic Health Records (EHR): Tabular patient demographics, vitals, lab results.
  2. Biosignals: 12-lead Electrocardiograms (ECG) for cardiac arrhythmia detection.
  3. Medical Imaging: DICOM/JPEG anterior-posterior chest radiographs for pulmonary screening.
  4. Clinical Notes: Unstructured free-text clinical discharge summaries and physician impressions.
- **Deliverables:** [lab_1/multimodal_data_ingestion.ipynb](lab_1/multimodal_data_ingestion.ipynb)

---

### [Lab 2 — Heart Failure Clinical Records: Data Cleaning & Feature Enrichment](lab_2/README.md)
- **Clinical Focus:** Cardiovascular patient risk stratification and survival analysis on clinical EHR data ($N = 299$).
- **Methodology:** Systematic biological validity checking, missing value imputation, Interquartile Range (IQR) outlier detection for serum creatinine and ejection fraction, and engineering clinically validated composite risk scores.
- **Deliverables:** [lab_2/heart_failure_data_cleaning.ipynb](lab_2/heart_failure_data_cleaning.ipynb), [lab_2/output/](lab_2/output/)

---

### [Lab 3 — Multimodal Medical Data Analysis](lab_3/README.md)
- **Clinical Focus:** Unified analytical framework correlating multi-source clinical telemetry, laboratory blood panels, and clinical phenotypes.
- **Methodology:** Cross-modal Pearson and Spearman rank correlation matrices, Principal Component Analysis (PCA) dimensionality reduction, and unsupervised patient phenotype clustering.
- **Deliverables:** [lab_3/multimodal_medical_data_analysis.ipynb](lab_3/multimodal_medical_data_analysis.ipynb), [lab_3/output/](lab_3/output/)

---

### [Lab 4 — Breast Cancer Wisconsin: Diagnostic Logistic Regression Classification](lab_4/README.md)
- **Clinical Focus:** Binary diagnostic discrimination between Benign ($y = 0$) and Malignant ($y = 1$) breast masses from Fine Needle Aspirate (FNA) digitized nuclear features ($N = 569$).
- **Methodology:** Standardized feature scaling strictly on training partitions, L1 (Lasso) and L2 (Ridge) regularized Logistic Regression, 5-Fold Stratified Cross-Validation, ROC-AUC threshold tuning, and false negative minimization.
- **Benchmark Results:** **$97.37\%$ Holdout Accuracy**, **$0.995$ AUROC**, **$97.67\%$ Sensitivity**.
- **Deliverables:** [lab_4/breast_cancer_logistic_regression.ipynb](lab_4/breast_cancer_logistic_regression.ipynb), [lab_4/output/](lab_4/output/)

---

### [Lab 5 — Multiclass Classification for Erythematosquamous Skin Diseases](lab_5/README.md)
- **Clinical Focus:** Dermatological differential diagnosis across 6 histopathologically similar erythematosquamous diseases: Psoriasis, Seborrheic Dermatitis, Lichen Planus, Pityriasis Rosea, Chronic Dermatitis, and Pityriasis Rubra Pilaris ($N = 366$).
- **Methodology:** Clinical and histopathological feature encoding, median imputation for family history attributes, multiclass Random Forest, Support Vector Machine (SVC RBF), and LightGBM with Stratified K-Fold cross-validation.
- **Benchmark Results:** **$98.65\%$ Holdout Test Accuracy**, near-perfect precision across 5 of 6 disease classes, Gini feature importance ranking.
- **Deliverables:** [lab_5/dermatology_multiclass_classification.ipynb](lab_5/dermatology_multiclass_classification.ipynb), [lab_5/output/](lab_5/output/)

---

### [Lab 6 — Pediatric Pneumonia Diagnosis via CNNs & Radiomics](lab_6/README.md)
- **Clinical Focus:** Automated detection of pediatric pneumonia from anterior-posterior chest radiographs ($N = 5,856$ images) from Guangzhou Women and Children's Medical Center.
- **Methodology:**
  - *Handcrafted Radiomics:* Histogram of Oriented Gradients (HOG: $1,764$ bins), Local Binary Patterns (LBP: $10$ uniform bins), Gray-Level Co-occurrence Matrix (GLCM Haralick: $48$ descriptors) forming an $\mathbb{R}^{1822}$ radiomic vector.
  - *Deep Learning:* Custom 4-stage Deep Conv2D-BatchNorm-ReLU-MaxPool CNN trained with Apple Silicon MPS hardware acceleration.
- **Benchmark Results:** **$88.05\%$ Test Accuracy**, **$0.9571$ AUROC**, **$92.98\%$ Sensitivity** (544 of 585 pneumonia cases correctly identified).
- **Deliverables:** [lab_6/chest_xray_cnn_pneumonia_classification.ipynb](lab_6/chest_xray_cnn_pneumonia_classification.ipynb), [lab_6/output/](lab_6/output/)

---

### [Lab 7 — Deep Learning Hyperparameter Optimization via Scikit-Learn Grid Search](lab_7/README.md)
- **Clinical Focus:** Systematic hyperparameter tuning of deep neural networks for diabetes risk screening on the Pima Indians Diabetes database ($N = 768$).
- **Methodology:** Biological zero-value audit (substituting physiologically impossible zeros in Glucose, Blood Pressure, Skin Thickness, Insulin, and BMI with training medians), encapsulated Keras Multi-Layer Perceptron via `SciKeras`, and 6-stage exhaustive 3-fold Stratified `GridSearchCV`:
  1. *Batch Size & Epochs:* Optimal = Batch 20, Epochs 20 ($78.02\%$ CV Acc).
  2. *Learning Rate & Optimizer:* Optimal = SGD, $\text{lr} = 0.10$ ($77.03\%$ CV Acc).
  3. *Weight Initializer:* Optimal = Glorot Uniform ($78.01\%$ CV Acc).
  4. *Activation Function:* Optimal = ELU ($78.66\%$ CV Acc).
  5. *Dropout Regularization:* Optimal = $0.30$ ($78.83\%$ CV Acc).
  6. *Neuron Capacity:* Optimal = $8 \to 4$ units ($78.83\%$ CV Acc).
- **Benchmark Results:** **$72.73\%$ Holdout Test Accuracy**, **$0.8002$ AUROC**, **$78.00\%$ Specificity**.
- **Deliverables:** [lab_7/deep_learning_grid_search_diabetes.ipynb](lab_7/deep_learning_grid_search_diabetes.ipynb), [lab_7/output/](lab_7/output/)

---

### [Lab 8 — NLP & Topic Modeling on Health-Related Headlines](lab_8/README.md)
- **Clinical Focus:** Unsupervised discovery of latent public health priorities and clinical themes across health-related news headlines and teasers ($N = 366$ articles from CDC, MMWR, Medscape).
- **Methodology:** Linguistic preprocessing (URL/punctuation stripping, lowercase case-folding, journalism boilerplate filtering, NLTK WordNet lemmatization), exploratory lexical profiling (WordCloud, Top 20 terms, clinical n-grams), Document-Term Matrix ($1,096$ features), perplexity elbow analysis ($k \in [3, 8]$), and Latent Dirichlet Allocation (LDA with $k = 5$).
- **Discovered Topics:**
  - *Topic 1:* Clinical Case Rounds & Infectious Disease Briefings (Dr. John Bartlett)
  - *Topic 2:* Adult Immunization Schedules & ACIP Advisory Guidelines (Dr. Sandra Fryhofer)
  - *Topic 3:* Seasonal Influenza Vaccination Campaigns & Annual Formulations
  - *Topic 4:* High-Risk Populations, Oncology, HIV & Emerging Pathogens
  - *Topic 5:* HPV Prevention, Cervical Cancer Burden & Public Health Initiatives
- **Deliverables:** [lab_8/healthcare_nlp_topic_modelling.ipynb](lab_8/healthcare_nlp_topic_modelling.ipynb), [lab_8/output/lda_visualization.html](lab_8/output/lda_visualization.html) (interactive D3.js pyLDAvis visualization), [lab_8/output/](lab_8/output/)

---

### [Lab 9 — Spatio-Temporal 3D CNN for Automated Fall Detection from Video Streams](lab_9/README.md)
- **Clinical Focus:** Continuous video surveillance for elderly care and hospital patient safety using the UR Fall Detection Dataset (URFD: 70 sequences, 30 falls, 40 ADL).
- **Methodology:** Uniform temporal downsampling ($16$ frames), spatial normalization ($112 \times 112$ RGB), floating-point scaling $[0, 1]$, volumetric tensor stacking $[3, 16, 112, 112]$, dynamic data augmentation (random horizontal flipping, temporal jittering, brightness scaling), class-weighted loss penalty ($\text{pos\_weight} = 1.33$), and a custom 4-block 3D Convolutional Neural Network ($295\text{K}$ parameters) accelerated on Apple Silicon MPS hardware.
- **Benchmark Results:** **$90.91\%$ Holdout Accuracy**, **$100.00\%$ Sensitivity (0 missed falls)**, **$83.33\%$ Specificity**, **$1.0000$ AUROC**.
- **Deliverables:** [lab_9/fall_detection_3d_cnn.ipynb](lab_9/fall_detection_3d_cnn.ipynb), [lab_9/output/](lab_9/output/)

---

## Repository Architecture

```
ai-healthcare-cset-343/
├── README.md                                  # Repository overview, curriculum roadmap & benchmark table
├── LICENSE                                    # MIT License
├── .gitignore                                 # Ignores virtual environments, caches, OS metadata & raw heavy datasets
├── lab_1/                                     # Lab 1: Multimodal Data Ingestion in Healthcare
│   ├── README.md
│   └── multimodal_data_ingestion.ipynb
├── lab_2/                                     # Lab 2: Heart Failure Clinical Records — Cleaning & Enrichment
│   ├── README.md
│   ├── heart_failure_data_cleaning.ipynb
│   ├── heart_failure_clinical_records_dataset.csv
│   └── output/
├── lab_3/                                     # Lab 3: Multimodal Medical Data Analysis
│   ├── README.md
│   ├── multimodal_medical_data_analysis.ipynb
│   └── output/
├── lab_4/                                     # Lab 4: Breast Cancer Wisconsin Diagnostic Classification
│   ├── README.md
│   ├── breast_cancer_logistic_regression.ipynb
│   ├── wdbc.data
│   └── output/
├── lab_5/                                     # Lab 5: Multiclass Classification for Erythematosquamous Skin Diseases
│   ├── README.md
│   ├── dermatology_multiclass_classification.ipynb
│   ├── dataset/dermatology_database_1.csv
│   └── output/
├── lab_6/                                     # Lab 6: Pediatric Pneumonia Diagnosis via CNNs & Radiomics
│   ├── README.md
│   ├── chest_xray_cnn_pneumonia_classification.ipynb
│   └── output/                                # ROC curves, confusion matrices, radiomics visual, CNN curves
├── lab_7/                                     # Lab 7: Deep Learning Grid Search Hyperparameter Tuning
│   ├── README.md
│   ├── deep_learning_grid_search_diabetes.ipynb
│   ├── dataset/diabetes.csv
│   └── output/                                # Grid search heatmaps, learning curves, confusion matrix, ROC
├── lab_8/                                     # Lab 8: NLP & LDA Topic Modeling on Health Headlines
│   ├── README.md
│   ├── healthcare_nlp_topic_modelling.ipynb
│   ├── dataset/Adult_Immunization_Features_Headlines.csv
│   └── output/                                # Word cloud, n-grams, LDA bar plots, interactive pyLDAvis HTML
└── lab_9/                                     # Lab 9: Spatio-Temporal 3D CNN for Fall Detection
    ├── README.md
    ├── fall_detection_3d_cnn.ipynb
    ├── dataset/                               # URFD video sequences (30 Falls + 40 ADL)
    └── output/                                # 3D CNN learning curves, ROC, confusion matrix, checkpoint (.pt)
```

---

## Technical Standards & Constraints

All deliverables across this repository adhere to strict academic standards:
1. **Zero Markdown Cells in Notebooks:** To guarantee programmatic evaluation compatibility in automated grading harnesses, every `.ipynb` file consists **strictly of code cells (`cell_type: "code"`)**. All clinical explanations, mathematical formulations, and step-by-step documentation are embedded within structured docstrings, formatted terminal banners, and execution logs.
2. **Pre-Rendered Diagnostic Artifacts:** All notebooks feature precomputed execution counters and embedded base64 visual plots (learning curves, confusion matrices, ROC curves, and montages), allowing instantaneous offline inspection.
3. **Data Leakage Prevention:** Feature standardization (`StandardScaler`), median imputation (`SimpleImputer`), and tokenizer vectorizers are fitted **strictly on training partitions** before transforming validation/test cohorts.
4. **Hardware Acceleration:** Deep learning models in PyTorch (Labs 6 and 9) natively exploit Apple Silicon MPS (Metal Performance Shaders) hardware acceleration.

---

## Author & Academic Information

- **Student:** Bhavuk Agrawal
- **Enrollment ID:** `E23CSEU1938`
- **Degree:** B.Tech in Computer Science & Engineering (Specialization in Artificial Intelligence)
- **University:** Bennett University (Times of India Group), Greater Noida, India
- **Course:** AI in Healthcare (`CSET343`), 4th Year, Semester VII
- **Faculty Advisor:** Dr. Amritesh Kumar

---

## License

This repository is distributed under the terms of the **MIT License**. See [LICENSE](LICENSE) for full legal text.  
Copyright © 2026 Bhavuk Agrawal · Bennett University · CSET343
