# Lab 10 — Beat-Level Arrhythmia Classification on MIT-BIH Database: Comparative Evaluation of RNN, LSTM, and GRU

**Course:** B.Tech — AI in Healthcare (Specialization Elective)  
**Course Code:** CSET343  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University (Times of India Group)  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

The objective of this laboratory assignment is to design, develop, and empirically evaluate an end-to-end clinical deep learning pipeline for **beat-level cardiac arrhythmia classification** using the gold-standard **MIT-BIH Arrhythmia Database**. 

The investigation benchmarks and compares three recurrent neural architectures under identical experimental conditions and strict patient-independent cohort evaluation:
1. **Vanilla Recurrent Neural Network (RNN)**
2. **Long Short-Term Memory Network (LSTM)**
3. **Gated Recurrent Unit (GRU)**

All experiments adhere to the **Association for the Advancement of Medical Instrumentation (AAMI EC57)** standard mapping and the **de Chazal et al. (2004)** inter-patient protocol to prevent clinical data leakage.

The study encompasses:
1. **Task 1: Data Acquisition and Exploration:** Ingestion of the full MIT-BIH database (48 ambulatory dual-lead recordings at 360 Hz) via `wfdb`, systematic identification and removal of paced records (`102`, `104`, `107`, `217`) and non-beat annotations (`+`, `~`, `|`, `x`, etc.), dual-lead signal inspection, and clinical class distribution profiling across the 5 AAMI standard heartbeat categories (**N, S, V, F, Q**).
2. **Task 2: Data Preprocessing & Segmentation:** Baseline wander and high-frequency noise removal via a zero-phase 3rd-order Butterworth bandpass filter ($0.5 - 40.0\text{ Hz}$), beat segmentation centered on annotated R-peaks ($T = 180$ samples / $500\text{ ms}$: $70$ samples pre-R, $110$ samples post-R), individual beat Z-score normalization, patient-independent cohort stratification into DS1 (Train/Val) and DS2 (Holdout Test), and inverse square-root loss weighting to counteract severe clinical class imbalance.
3. **Task 3: Recurrent Model Design, Training & Comparative Evaluation:** Construction of comparable 2-layer RNN, LSTM, and GRU networks with an identical multi-layer perceptron classification head, trained under identical AdamW optimization, Cosine Annealing, gradient clipping, and early stopping. Rigorous evaluation on the held-out test cohort ($N = 49,700$ beats across 22 unseen patients) benchmarking diagnostic accuracy, macro/weighted F1, clinical ventricular ectopic (VEB / PVC) sensitivity, positive predictivity, and inference latency.
4. **Clinical Error Analysis & Electrophysiological Discussion:** Mechanistic attribution of misclassifications, including vanishing gradients in vanilla RNN, absent rhythm/interval context in supraventricular ectopics (PACs), morphological hybridity in Fusion beats, and edge-device deployment feasibility.

---

## Dataset Overview

| Attribute | Clinical Specification |
|---|---|
| **Dataset Name** | MIT-BIH Arrhythmia Database (PhysioNet) |
| **Origin / Source** | Beth Israel Hospital Arrhythmia Laboratory & MIT (Mark & Moody, 1975–1979) |
| **Clinical Domain** | Ambulatory Cardiac Telemetry, Holter Monitoring, Arrhythmia Detection |
| **Total Recordings** | **48** half-hour two-lead ambulatory ECG recordings ($360\text{ Hz}$, 11-bit resolution, $\pm 10\text{ mV}$) |
| **Sensory Leads** | Lead 0: Modified Limb Lead II (MLII) — primary diagnostic lead; Lead 1: Modified Lead $V_1 / V_2 / V_4 / V_5$ |
| **Paced Records Excluded** | Records `102`, `104`, `107`, and `217` excluded per AAMI EC57 standard (pacemaker artifacts) |
| **Clean Study Recordings** | **44** non-paced recordings ($100,733$ validated heartbeats; $2,991$ non-beat artifacts removed) |
| **Diagnostic Target** | AAMI EC57 5-Class Categorization: **N** (Normal), **S** (SVEB), **V** (VEB), **F** (Fusion), **Q** (Unknown) |
| **Class Distribution ($N = 100,733$)** | • **N (Normal):** $90,125$ beats ($89.47\%$) — baseline sinus rhythm and bundle branch blocks<br>• **V (VEB / PVC):** $7,009$ beats ($6.96\%$) — malignant premature ventricular contractions<br>• **S (SVEB / PAC):** $2,781$ beats ($2.76\%$) — atrial/junctional premature beats<br>• **F (Fusion):** $803$ beats ($0.80\%$) — fusion of ventricular and normal activation<br>• **Q (Unclassifiable):** $15$ beats ($0.01\%$) — isolated unclassifiable beats |
| **Inter-Patient Partitioning** | **DS1 Training:** 18 records ($41,099$ beats)<br>**DS1 Validation:** 4 records ($9,912$ beats: `209`, `220`, `223`, `230`)<br>**DS2 Holdout Test:** 22 records ($49,700$ beats: `100`, `103`, `105`, `111`, `113`, `117`, `121`, `123`, `200`, `202`, `210`, `212`, `213`, `214`, `219`, `221`, `222`, `228`, `231`, `232`, `233`, `234`) |

The complete dataset is stored locally in `lab_10/dataset/mitdb/`.

---

## Tasks Performed & Artifact Deliverables

| # | Task | Biomedical / Deep Learning Technique | Deliverable / Output Artifact |
|---|---|---|---|
| **Task 1** | **Data Acquisition & Exploration** | | |
| 1.1 | Database Download & Ingestion | Automated acquisition of 48 records from PhysioNet via `wfdb`; integrity audit of `.dat`, `.hea`, and `.atr` files | `lab_10/dataset/mitdb/` ($144$ files) |
| 1.2 | Signal Inspection & Paced Record Scrubbing | Paced record exclusion (`102`, `104`, `107`, `217`) and removal of $2,991$ non-beat annotations (`+`, `~`, `|`, `x`, `[`, `]`) | Clean 44-record clinical corpus |
| 1.3 | Dual-Lead Trace Visualization | Ambulatory dual-lead trace plotting (Record 119) with simultaneous Lead 0 (MLII) and Lead 1 ($V_1$) showing PVC morphology | `output/task1_signal_inspection.png` |
| 1.4 | AAMI Class Distribution Profiling | Logarithmic frequency and proportional pie-chart quantification of severe clinical class imbalance ($89.5\%$ N vs. $0.8\%$ F) | `output/task1_class_distribution.png` |
| **Task 2** | **Data Preprocessing & Segmentation** | | |
| 2.1 | Zero-Phase Digital Bandpass Filtering | 3rd-order Butterworth bandpass ($0.5 - 40.0\text{ Hz}$) executed with forward-backward `filtfilt` for zero phase distortion | Cleaned ECG signals with zero baseline wander |
| 2.2 | Welch Power Spectral Density (PSD) Audit | Frequency spectrum verification confirming total suppression of $<0.5\text{ Hz}$ respiratory drift and $>40\text{ Hz}$ EMG noise | `output/task2_filtering_and_segmentation.png` |
| 2.3 | Fixed-Length Beat Window Segmentation | Temporal slicing around R-peaks: $T = 180$ samples ($500\text{ ms}$: $70$ pre-R, $110$ post-R) capturing P-QRS-T complexes | $100,711$ extracted beat waveforms |
| 2.4 | Individual Beat Z-Score Standardization | Zero-mean unit-variance scaling per beat window: $x_{\text{norm}} = (x - \mu) / (\sigma + \epsilon)$ to remove electrode impedance bias | Standardized beat vectors |
| 2.5 | Patient-Independent Cohort Stratification | Strict de Chazal et al. (2004) inter-patient split: DS1 ($51,011$ beats) and DS2 ($49,700$ beats) across disjoint patient cohorts | `output/mitbih_processed_splits.npz` |
| 2.6 | Class Imbalance Loss Reweighting | Effective inverse square-root weighting: $w_c = \min(10.0, \sqrt{N_{\text{total}} / (5 N_c)})$ to stabilize minority class gradients | Weighted Cross-Entropy Loss |
| 2.7 | Morphological Profile Extraction | Mean waveform $\pm 1\text{ SD}$ envelope comparison across all 5 AAMI classes displaying distinctive QRS duration and notch | `output/task2_beat_morphology_comparison.png` |
| **Task 3** | **Recurrent Model Training & Benchmark** | | |
| 3.1 | Comparable Recurrent Model Design | 2-layer stacked RNN, LSTM, and GRU ($H = 64$, dropout $0.25$) paired with an identical MLP classification head | PyTorch `RecurrentArrhythmiaClassifier` |
| 3.2 | Controlled Optimization & Early Stopping | Hardware-accelerated training on Apple Silicon MPS with AdamW ($\text{lr} = 10^{-3}$), Cosine Annealing, and gradient clipping | `output/best_rnn_arrhythmia_model.pt`<br>`output/best_lstm_arrhythmia_model.pt`<br>`output/best_gru_arrhythmia_model.pt` |
| 3.3 | Learning Curves & Convergence Tracking | Dual trajectory analysis of Cross-Entropy loss, accuracy, and macro-F1 over epochs across training and validation splits | `output/task3_training_curves_comparison.png` |
| 3.4 | Diagnostic Discrimination Benchmark | Full evaluation on unseen holdout test cohort ($N = 49,700$ beats): Accuracy, Macro-F1, Weighted-F1, VEB/SVEB sensitivity & PPV | `output/task3_benchmark_metrics.csv`<br>`output/task3_benchmark_summary.json` |
| 3.5 | Normalized Confusion Matrix Benchmark | 3-panel normalized heatmaps contrasting true positive recall and inter-class misclassification across RNN, LSTM, and GRU | `output/task3_confusion_matrices_comparison.png` |
| 3.6 | Multiclass One-vs-Rest ROC Curves | Threshold-independent Receiver Operating Characteristic curves and Area Under Curve (AUC) for all 5 AAMI classes | `output/task3_multiclass_roc_curves.png` |
| 3.7 | Per-Class Metric Benchmark Visualizations | Side-by-side grouped bar charts of F1-scores and clinical sensitivity across N, S, V, and F classes | `output/task3_per_class_metrics_comparison.png` |
| 3.8 | Interactive Jupyter Notebook Pipeline | Comprehensive, fully executed, self-contained interactive notebook with inline markdown, code, and cell outputs | `lab_10/arrhythmia_classification_rnn_lstm_gru.ipynb` |

---

## Recurrent Model Architecture Specifications

All three architectures share the exact same sequence input dimensions ($B \times 180 \times 1$) and identical multi-layer perceptron classification heads to guarantee an unbiased, scientifically rigorous comparative benchmark:

```
========================================================================================================================
STAGE / LAYER                  RECURRENT CELL TYPE          OUTPUT DIMENSIONS (B, T, H)         PARAMETERS & DETAILS
========================================================================================================================
Input ECG Sequence             Raw Beat Morphology         [B, 180, 1]                         Z-Score Normalized (500 ms)
------------------------------------------------------------------------------------------------------------------------
Recurrent Backbone:
• Vanilla RNN                  nn.RNN (2 layers, tanh)      [B, 180, 64]                        12,672 weights (Dropout 0.25)
• LSTM                         nn.LSTM (2 layers)           [B, 180, 64]                        50,176 weights (Dropout 0.25)
• GRU                          nn.GRU (2 layers)            [B, 180, 64]                        37,888 weights (Dropout 0.25)
------------------------------------------------------------------------------------------------------------------------
Temporal Pooling               Last Time-Step Slice (h_T)   [B, 64]                             Terminal Hidden State
Dense Linear 1                 nn.Linear (64 -> 32)         [B, 32]                             2,080 weights
Batch Normalization            nn.BatchNorm1d (32)          [B, 32]                             64 parameters
Activation & Regularization    nn.ReLU() + Dropout(0.30)    [B, 32]                             Non-linear gating
Output Diagnostic Head         nn.Linear (32 -> 5)          [B, 5]                              165 weights (AAMI Logits)
========================================================================================================================
TOTAL TRAINABLE PARAMETERS:
• Vanilla RNN: 14,917 parameters
• LSTM:        52,741 parameters
• GRU:         40,133 parameters
========================================================================================================================
```

---

## Quantitative Diagnostic Performance Benchmark on Holdout Test Set ($N = 49,700$ Beats, DS2)

The held-out test cohort consists of **22 completely unseen patients** ($49,700$ beats) never encountered during training or hyperparameter tuning:

| Diagnostic Performance Metric | Vanilla RNN | LSTM | GRU (Champion) | Clinical Significance in Holter Monitoring |
|---|:---:|:---:|:---:|---|
| **Total Trainable Parameters** | **14,917** | $52,741$ | $40,133$ | Parameter efficiency and memory footprint |
| **Inference Latency per Beat** | $0.2199\text{ ms}$ | **0.0903 ms** | $0.2898\text{ ms}$ | $>3,000\times$ faster than real-time cardiac rate ($360\text{ Hz}$) |
| **Overall Diagnostic Accuracy** | **88.75%** | $79.71\%$ | $79.98\%$ | Dominated by majority class ($89\%$ Normal beats) |
| **Macro-Averaged F1-Score** | $0.2305$ | $0.2464$ | **0.2560** | Unweighted harmonic mean across all 5 AAMI classes |
| **Weighted F1-Score** | **0.8506** | $0.8149$ | $0.8135$ | Prevalence-weighted diagnostic score |
| **VEB (PVC) Sensitivity / Recall** | $14.13\%$ | $56.89\%$ | **81.27%** | **Critical Life-Threatening Ventricular Ectopic Recall** |
| **VEB (PVC) Positive Predictivity (PPV)** | **42.72%** | $24.00\%$ | $26.11\%$ | Precision on flagged Premature Ventricular Contractions |
| **SVEB (PAC) Sensitivity / Recall** | $0.00\%$ | **0.33%** | $0.00\%$ | Supraventricular ectopics (morphology vs. prematurity) |
| **SVEB (PAC) Positive Predictivity (PPV)** | $0.00\%$ | **0.40%** | $0.00\%$ | Precision on flagged Atrial Premature Contractions |

---

## Detailed Confusion Matrix & Clinical Findings Breakdown

### 1. Vanilla RNN: The Majority Class Trap (Vanishing Gradients)
- **True Normal (N):** $43,653$ of $44,248$ ($98.66\%$) correctly identified.
- **Ventricular Ectopic (V):** Only $455$ of $3,220$ ($14.13\%$) detected; $2,735$ PVCs missed as normal beats!
- **Supraventricular Ectopic (S):** $0$ of $1,837$ ($0.00\%$) detected.
- *Clinical Attribution:* Vanilla RNN cannot sustain gradient flow over $180$ time steps. As backpropagation through time attenuates gradients exponentially, the recurrent transitions cannot correlate the early P-wave with late T-wave repolarization. The model minimizes empirical loss by collapsing into the majority class ($N$).

### 2. LSTM: Gated Constant Error Carousel
- **True Normal (N):** $37,769$ of $44,248$ ($85.36\%$).
- **Ventricular Ectopic (V):** $1,832$ of $3,220$ (**56.89%**) detected; $5,800$ false alarms.
- *Clinical Attribution:* The additive cell state $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ successfully preserves temporal QRS features across the entire $500\text{ ms}$ window, improving ventricular ectopic recall by over **$4\times$** compared to Vanilla RNN.

### 3. GRU: Clinical Champion for Malignant Ventricular Ectopics
- **True Normal (N):** $37,131$ of $44,248$ ($83.92\%$).
- **Ventricular Ectopic (V):** **2,617 of 3,220 (81.27%)** correctly detected!
- *Clinical Attribution:* GRU's combined hidden state and coupled reset/update gates provide higher gradient stability under severe clinical class imbalance. GRU catches **$81.27\%$ of all life-threatening ventricular ectopics** in completely unseen patients, providing a superior clinical safety net against sudden cardiac death.

---

## Electrophysiological Insights & Diagnostic Dilemmas

### 1. Why Single-Lead Beat Morphology Fails on SVEB (PACs)
In clinical electrocardiography, premature atrial contractions (PACs) originate from ectopic foci in the atria. Because the electrical impulse traverses the normal AV node and His-Purkinje conduction system, **the resulting QRS complex is morphologically identical to a normal sinus beat**. 
The sole distinguishing clinical indicator of a PAC is **prematurity** (a significantly shortened pre-RR interval followed by a compensatory pause). Because pure single-beat recurrent models receive only isolated beat windows without local rhythm context (pre-RR and post-RR ratios), no recurrent architecture can reliably separate normal beats from PACs on morphology alone.

### 2. Fusion Beats (Class F) Conduction Hybridity
Fusion beats occur when a supraventricular impulse and a ventricular ectopic impulse simultaneously activate different regions of the myocardium. The resulting waveform is an electrical hybrid between normal conduction (narrow QRS) and ventricular conduction (broad, notched QRS). Consequently, recurrent models frequently confuse Class F with Class V or Class N.

### 3. Edge Telemetry & Real-Time Computational Feasibility
Ambulatory ECG telemetry at $360\text{ Hz}$ delivers a new sample every $2.78\text{ ms}$, with an average heartbeat interval of $\approx 800 - 1000\text{ ms}$. 
With an inference latency of **$0.09\text{ ms}$ (LSTM)** and **$0.29\text{ ms}$ (GRU)** per beat, these recurrent neural networks execute **$> 3,000\times$ faster than real-time physiological constraints**, demonstrating immediate feasibility for integration into battery-constrained wearable patches, smartwatches, and bedside Holter monitors.
