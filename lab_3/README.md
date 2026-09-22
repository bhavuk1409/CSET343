# Lab 3 — Multimodal Medical Data Analysis: Tabular, Textual, Image, and Signal Modalities

**Course:** B.Tech — AI in Healthcare (CSET343)  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

> Perform end-to-end medical data acquisition, clinical cleaning, preprocessing, exploratory data analysis (EDA), and model-ready tensor formatting across **four core healthcare modalities**:
> 1. **Tabular:** Pima Indians Diabetes Database (biological zero detection, stratified median imputation, Welch's t-test, Chi-square independence test, One-Way ANOVA, feature selection, and standardization).
> 2. **Textual:** MTSamples Clinical Transcriptions (HIPAA Safe Harbor PHI de-identification, clinical negation preservation, vocabulary curation, sublinear TF-IDF, and padded token sequences).
> 3. **Image:** Chest X-Ray Pneumonia Dataset (DICOM/EXIF sanitization, radiologic contrast analysis, CLAHE enhancement, clinically safe affine transformations, and 4D tensor conversion).
> 4. **Signal:** MIT-BIH Arrhythmia Database (360 Hz Lead MLII/V5 ECG, zero-phase Butterworth bandpass filtering, Welch PSD / FFT, Pan-Tompkins R-peak detector, HRV metrics, and sliding-window 3D tensor segmentation).
> 5. **Synthesis:** In-depth conceptual analysis of healthcare data rigor (disguised missingness, asymmetric risk, privacy mandates, sensor artifacts, and clinical domain shift).

---

## Modality & Dataset Specifications

| Modality | Dataset | Source | Clinical Domain | Instances / Dimensions | Key Healthcare Consideration |
|---|---|---|---|---|---|
| **Tabular** | Pima Indians Diabetes | UCI / NIDDK | Endocrinology / Type 2 Diabetes | 768 patient records × 9 variables | Biologically impossible zeros in Glucose, BP, and BMI represent disguised missingness |
| **Textual** | MTSamples Transcriptions | Kaggle / MTSamples | Clinical Documentation / EHR | 4,999 clinical narrative reports | Strict HIPAA Safe Harbor de-identification while preserving diagnostic negations |
| **Image** | Chest X-Ray (Pneumonia) | Kaggle / Mooney et al. | Diagnostic Radiology / Pulmonology | $512 \times 512$ Radiographs $\rightarrow 224 \times 224$ | Safe affine rotations vs. clinically hazardous vertical flips (inverts cephalic anatomy) |
| **Signal** | MIT-BIH Arrhythmia Database | PhysioNet / Moody & Mark | Cardiology / Electrophysiology | 360 Hz Lead MLII & V5 time-series | Respiration baseline drift (0.25 Hz) & 50 Hz powerline hum suppressed via zero-phase IIR |

---

## Tasks Performed & Artifact Deliverables

| Part | Task Description | Method / Clinical Technique | Deliverable / Output Artifact |
|---|---|---|---|
| **Part A: Tabular** | **1. Data Inspection & Implausible Zeros** | Screen for physiological zeros in Glucose, BP, SkinThickness, Insulin, and BMI | `output/task_a_missing_zeros.png` |
| | **2. Healthcare Imputation Strategy** | Replace impossible zeros with class-stratified medians | Verified 0 null values |
| | **3. Exploratory Data Analysis** | Feature correlation heatmap & KDE distributions stratified by `Outcome` | `output/task_a_correlation_heatmap.png`<br>`output/task_a_distributions_by_class.png` |
| | **4. Welch's Two-Sample t-test** | Compare fasting glucose in Diabetic vs Non-Diabetic cohorts | $t = 14.86, p = 2.44 \times 10^{-42}$ (Cohen's $d = 1.16$) |
| | **5. Chi-Square ($\chi^2$) Independence Test** | Contingency cross-tabulation of Age brackets vs Diabetes Outcome | $\chi^2 = 55.45, p = 9.08 \times 10^{-13}$ (Cramér's $V = 0.269$) |
| | **6. One-Way ANOVA ($F$-test)** | Compare BMI variations across Young, Middle, and Older age brackets | $F = 5.67, p = 0.0036, \eta^2 = 0.015$ |
| | **7. Statistical Summary Dashboard** | Multi-panel visual summary of all three clinical hypothesis tests | `output/task_a_statistical_tests.png` |
| | **8. Feature Engineering & Selection** | Insulin-to-Glucose ratio, WHO Obesity class, Metabolic Risk score, ANOVA F-scores | Top features: Glucose ($F=238.1$), BMI ($F=72.1$) |
| | **9. Model-Ready Formatting** | Stratified 80/20 train/test split, `StandardScaler`, tensor conversion | $X_{\\text{train}}: (614, 10)$, $X_{\\text{test}}: (154, 10)$ |
| **Part B: Textual** | **1. Specialty Cohort Inspection** | Aggregate note volumes across surgical and clinical specialties | `output/task_b_specialty_distribution.png` |
| | **2. HIPAA Safe Harbor De-identification** | Regex rule-based engine masking Names, Dates, Phones, MRNs, and Ages > 89 | Automated redaction to `[NAME]`, `[DATE]`, `[PHONE]` |
| | **3. Clinical Negation Preservation** | Stopword curation protecting `"no"`, `"not"`, `"without"`, `"denies"` | Prevents inverted diagnostic semantics |
| | **4. Word Length & N-gram Analysis** | Raw vs cleaned word count histograms & top cardiovascular bigrams | `output/task_b_text_lengths.png`<br>`output/task_b_top_clinical_terms.png` |
| | **5. Model-Ready Text Vectorization** | Sublinear TF-IDF (5,000 features) & fixed-length padded token sequences | Matrix: $(1500, 5000)$, Padded Tensor: $(1500, 256)$ |
| **Part C: Image** | **1. Metadata Scrubbing** | Strip EXIF / DICOM header attributes to avoid demographic leakage | `sanitize_image_metadata()` pipeline |
| | **2. Visual Radiographic Comparison** | Normal lung hyperlucency vs Pneumonia alveolar consolidation | `output/task_c_chest_xray_samples.png` |
| | **3. Pixel Intensity Distribution** | Histogram of air density ($0-80$) vs inflammatory opacity ($100-200$) | `output/task_c_intensity_histograms.png` |
| | **4. Contrast Enhancement & Norm** | Adaptive histogram equalization (CLAHE) & standardization ($\mu=0.485, \sigma=0.229$) | Resized to standardized $224 \times 224$ tensors |
| | **5. Safe Medical Augmentation** | Affine rotation ($\pm 8^\circ$) and contrast scaling vs hazardous vertical flips | `output/task_c_augmented_samples.png` |
| | **6. Model-Ready Image Tensor** | Batch tensor aggregation with channels-first formatting | 4D Batch Tensor: $(32, 1, 224, 224)$ |
| **Part D: Signal** | **1. Lead MLII/V5 Signal Ingestion** | 360 Hz continuous ECG inspection with baseline wander & powerline hum | Time-domain waveform trace |
| | **2. Butterworth Bandpass Filtering** | Zero-phase 3rd-order filter ($0.5 - 40.0$ Hz) suppressing drift and 50 Hz hum | `output/task_d_ecg_raw_vs_filtered.png` |
| | **3. Spectral Analysis (PSD & FFT)** | Welch Power Spectral Density & Fast Fourier Transform magnitude spectrum | `output/task_d_ecg_psd_fft.png` |
| | **4. Pan-Tompkins R-Peak Extraction** | Derivative-energy squared integration with 200 ms refractory blanking | Overlay of detected R-peaks ($n=12$ cycles) |
| | **5. Autonomic HRV Analysis** | RR interval tachogram, Mean Heart Rate (75 BPM), SDNN, RMSSD | `output/task_d_ecg_rpeaks_hrv.png` |
| | **6. Model-Ready Sliding Windowing** | 2.0-second sliding windows (720 samples, 50% overlap) + feature extraction | 3D Windowed Tensor: $(9, 720, 2)$ |
| **Part E: Synthesis** | **Healthcare Rigor Analysis** | Conceptual synthesis of the 5 foundational pillars of medical ML | Comprehensive analytical documentation |

---

## Directory Layout

```
lab_3/
├── README.md                                      ← this academic laboratory documentation
├── lab3_multimodal_analysis.ipynb                 ← complete, pre-evaluated multimodal notebook (Parts A–E)
├── data/                                          ← raw and processed medical datasets
│   ├── diabetes.csv                               ← Pima Indians Diabetes dataset (768 patient records)
│   ├── mtsamples.csv                              ← MTSamples clinical transcription dataset (4,999 records)
│   ├── chest_xray/                                ← structured chest radiography dataset
│   │   ├── train/
│   │   │   ├── NORMAL/                            ← normal chest radiographs (clear lung fields)
│   │   │   └── PNEUMONIA/                         ← pneumonia radiographs (alveolar consolidation)
│   │   └── test/
│   │       ├── NORMAL/
│   │       └── PNEUMONIA/
│   └── mit-bih/                                   ← physiological biopotential records
│       ├── ecg_record100.csv                      ← calibrated 360 Hz 2-lead ECG signal (MLII & V5)
│       └── ecg_rpeaks.csv                         ← ground-truth R-peak timestamps and annotations
└── output/                                        ← generated publication-quality visualization artifacts
    ├── task_a_missing_zeros.png                   ← disguised missingness bar chart
    ├── task_a_correlation_heatmap.png             ← correlation matrix post-cleaning
    ├── task_a_distributions_by_class.png          ← clinical feature distributions by outcome
    ├── task_a_statistical_tests.png               ← t-test, Chi-square, and ANOVA summary plots
    ├── task_b_specialty_distribution.png          ← top 10 clinical specialties in EHR cohort
    ├── task_b_text_lengths.png                    ← raw vs cleaned note word count distributions
    ├── task_b_top_clinical_terms.png              ← top cardiovascular/pulmonary clinical bigrams
    ├── task_c_chest_xray_samples.png              ← Normal vs Pneumonia radiograph comparison
    ├── task_c_intensity_histograms.png            ← pixel intensity distributions across pathology
    ├── task_c_augmented_samples.png               ← safe vs hazardous clinical image augmentations
    ├── task_d_ecg_raw_vs_filtered.png             ← time-domain raw vs Butterworth filtered ECG
    ├── task_d_ecg_psd_fft.png                     ← Welch PSD and FFT spectrum (0–80 Hz)
    └── task_d_ecg_rpeaks_hrv.png                  ← Pan-Tompkins R-peak overlay and HRV metrics
```

---

## How to Run

### 1. In Google Colab
1. Upload `lab_3/lab3_multimodal_analysis.ipynb` to Google Colab.
2. Ensure the `data/` folder is uploaded or mapped to the working directory.
3. Select **Runtime → Run all** (`Ctrl + F9`). The notebook is completely self-contained and executes cleanly offline.

### 2. Locally with Jupyter
```bash
cd lab_3
jupyter notebook lab3_multimodal_analysis.ipynb
```
Select **Kernel → Restart & Run All**. All figures and tables will automatically render inline and export to `output/`.

---

## Key Clinical & Statistical Results Summary

1. **Tabular Endocrinology (Pima Indians):**
   - Disguised missingness was identified in 5 clinical variables: Insulin ($48.70\%$), SkinThickness ($29.56\%$), BloodPressure ($4.56\%$), BMI ($1.43\%$), and Glucose ($0.65\%$).
   - Welch's t-test demonstrated that fasting plasma glucose is profoundly higher in diabetic patients ($142.32 \pm 29.54$ mg/dL) than non-diabetic controls ($110.64 \pm 24.78$ mg/dL), $t = 14.86, p = 2.44 \times 10^{-42}$ (Cohen's $d = 1.16$, large effect).
   - Chi-Square test confirmed that diabetes prevalence scales dramatically with age brackets ($p = 9.08 \times 10^{-13}$).
   - One-Way ANOVA revealed statistically significant BMI divergence across age cohorts ($F = 5.67, p = 0.0036$).
2. **Textual NLP (MTSamples):**
   - Successfully de-identified PHI across 18 HIPAA Safe Harbor categories without losing semantic clinical context.
   - Crucial clinical negations (`"no"`, `"not"`, `"denies"`, `"without"`) were preserved, protecting diagnostic fidelity.
3. **Medical Imaging (Chest Radiography):**
   - Normal lungs demonstrated characteristic aeration hyperlucency (pixel intensities $0-80$), whereas pneumonic lungs exhibited increased consolidation radiopacity ($100-200$).
   - Formatted into normalized 4D model-ready tensors: $(32, 1, 224, 224)$.
4. **Physiological Signal (MIT-BIH ECG):**
   - Zero-phase 3rd-order Butterworth bandpass filter ($0.5-40.0$ Hz) completely eliminated low-frequency respiration drift ($0.25$ Hz) and high-frequency 50 Hz powerline interference without phase delay.
   - Pan-Tompkins algorithm extracted 12 cardiac cycles, achieving a mean heart rate of $75.0$ BPM, with segmented 3D tensors: $(9, 720, 2)$.

---

## References

1. Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus*. In Proceedings of the Symposium on Computer Applications and Medical Care (p. 261).
2. Health Insurance Portability and Accountability Act (HIPAA) of 1996. *Privacy Rule: De-Identification of Protected Health Information (§ 164.514)*. U.S. Department of Health and Human Services.
3. Mooney, P. (2018). *Chest X-Ray Images (Pneumonia)*. Kaggle Datasets.
4. Pan, J., & Tompkins, W.J. (1985). *A real-time QRS detection algorithm*. IEEE Transactions on Biomedical Engineering, (3), 230-236.
5. Moody, G.B., & Mark, R.G. (2001). *The impact of the MIT-BIH Arrhythmia Database*. IEEE Engineering in Medicine and Biology Magazine, 20(3), 45-50.

---

© 2026 Bhavuk Agrawal · Bennett University · CSET343
