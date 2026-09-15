# Lab Assignment 3 - AI in Healthcare

## Objective
Perform data acquisition, cleaning, preprocessing, and analysis on Tabular, Textual, Image, and Signal medical health data.

## Dataset Requirements
Please download the following datasets and place them in the `data/` folder:

1. **Tabular:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) $\rightarrow$ `data/diabetes.csv`
2. **Textual:** [Medical Transcriptions](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) $\rightarrow$ `data/medical_transcriptions.csv`
3. **Image:** [Chest X-Ray (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) $\rightarrow$ `data/chest_xray/`
4. **Signal:** [MIT-BIH Arrhythmia Database (ECG)](https://physionet.org/content/mitdb/1.0.0/) $\rightarrow$ `data/mit-bih/`

## Project Structure
- `data/`: Raw and processed datasets.
- `notebooks/`: 
    - `tabular_analysis.ipynb`: Data cleaning, EDA, Hypothesis testing, Chi-square, ANOVA, and preprocessing for Pima Indians dataset.
    - `textual_analysis.ipynb`: PHI removal, tokenization, and feature extraction for medical transcriptions.
    - `image_analysis.ipynb`: Anonymization, normalization, and augmentation for Chest X-ray images.
    - `signal_analysis.ipynb`: Noise removal, windowing, and analysis for MIT-BIH ECG signals.
- `reports/`: Conceptual analysis of healthcare data rigor.

## Implementation Plan
1. **Tabular:** Focus on handling implausible zeros, performing statistical tests, and scaling.
2. **Textual:** Focus on privacy (PHI removal) and converting text to model-ready tensors.
3. **Image:** Focus on image preprocessing and augmentation for pneumonia detection.
4. **Signal:** Focus on digital signal processing (DSP) techniques for ECG.
5. **Conceptual:** Document the unique challenges of medical data.
