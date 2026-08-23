# CSET343 — AI in Healthcare

**Course:** B.Tech — AI in Healthcare (Specialization Elective)
**Course Code:** CSET343
**Year / Semester:** 4th Year / Semester VII
**Faculty:** Dr. Amritesh Kumar
**Student:** Bhavuk Agrawal
**University ID:** E23CSEU1938
**University:** Bennett University

---

## About

This repository contains all laboratory assignments for the **AI in
Healthcare** course (CSET343) under the guidance of **Dr. Amritesh Kumar**.
Each lab is self-contained, reproducible, and follows a consistent folder
structure so it can be added to or reviewed independently as the semester
progresses.

---

## Repository Layout

```
ai-healthcare-cset-343/
├── README.md          ← this file (course + faculty + author info + lab index)
├── LICENSE            ← MIT License
├── .gitignore         ← excludes .venv, caches, OS junk
└── lab_<n>/           ← one folder per lab assignment
    ├── README.md
    ├── .venv/         ← per-lab Python virtual environment (gitignored)
    └── *.ipynb        ← Jupyter / Colab notebook
```

Each new lab follows the same pattern — copy the template, fill in the
notebook, and update the lab index below.

---

## Lab Index

| Lab | Title | Status |
|----:|-------|:------:|
| 1   | Multimodal Data Ingestion in Healthcare | Submitted |
| 2   | _upcoming_ | Pending |

---

## How to Run

1. `cd lab_<n>`
2. `source .venv/bin/activate` (or skip if running in Google Colab)
3. `jupyter notebook` → open the `.ipynb` → **Kernel → Restart & Run All**

In Google Colab: **File → Upload Notebook** → **Runtime → Run all**.

---

## Adding a New Lab

```bash
mkdir -p lab_2
cd lab_2
python3 -m venv .venv
source .venv/bin/activate
pip install jupyter pandas numpy scikit-learn matplotlib
# copy your notebook here
```

Then update the **Lab Index** in this file.

---

## Author

**Bhavuk Agrawal**
B.Tech Computer Science & Engineering
Bennett University · E23CSEU1938
Course: AI in Healthcare (CSET343) · Semester VII
Faculty: Dr. Amritesh Kumar

---

(c) 2026 Bhavuk Agrawal · Bennett University · CSET343