# Lab 1 — Multimodal Data Ingestion in Healthcare

**Course:** B.Tech — AI in Healthcare (CSET343)
**Faculty:** Dr. Amritesh Kumar
**Student:** Bhavuk Agrawal · E23CSEU1938
**University:** Bennett University
**Year / Semester:** 4th Year / Semester VII

---

## Objective

> Implementation of a program to read **tabular, textual, image, signal,
> and medical data** in different formats, and demonstrate a baseline
> analysis pipeline on a real clinical dataset.

## Datasets Used

| Modality | Dataset | Source |
|----------|---------|--------|
| Tabular  | UCI Cleveland Heart Disease | UCI ML Repository |
| Signal   | MIT-BIH Arrhythmia (record 100) | PhysioNet |
| Text     | Synthetic cardiology clinical note | self-authored |
| Image    | Synthetic chest X-ray (256×256) | self-authored |

## Files

```
lab_1/
├── README.md                       ← this file
├── .venv/                          ← Python virtual environment
└── multimodal_data_ingestion.ipynb ← Jupyter / Colab notebook
```

## How to Run

**Google Colab (recommended):**
1. Upload `multimodal_data_ingestion.ipynb` to Colab.
2. **Runtime → Run all.**

**Local Jupyter:**
```bash
cd lab_1
source .venv/bin/activate
jupyter notebook
```

The notebook auto-installs dependencies on first run, downloads the UCI
Heart Disease dataset, attempts the MIT-BIH record 100 (with safe offline
fallback to a synthetic ECG), and persists results to the same folder.

## Pipeline Overview

A modular loader per modality (`TabularLoader`, `TextLoader`,
`ImageLoader`, `SignalLoader`) returns a uniform `DatasetRecord` carrying
`data`, `metadata`, `checksum`, and `source`. Downstream validation,
preprocessing, and fusion operate on this uniform shape.

## References

1. UCI Machine Learning Repository — Heart Disease Dataset
2. PhysioNet — MIT-BIH Arrhythmia Database
3. wfdb-python documentation
4. Pillow (PIL) documentation

---

© 2026 Bhavuk Agrawal · Bennett University · CSET343