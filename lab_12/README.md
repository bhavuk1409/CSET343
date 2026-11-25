# Lab 12 — Biomedical Text Classification via PubMedBERT & Explainable AI (XAI)

**Course:** B.Tech — AI in Healthcare (Specialization Elective)  
**Course Code:** CSET343  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University (Times of India Group)  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

The primary objective of this laboratory assignment is to explore, implement, and quantitatively evaluate domain-specific **Bidirectional Encoder Representations from Transformers (BERT)** and its biomedical specialization (**PubMedBERT**: `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract`) for processing clinical trial abstracts, extracting biomedical evidence, and supporting AI-driven drug discovery and clinical decision support.

The laboratory curriculum systematically executes 9 comprehensive tasks:
1. **Task 1: Dataset Acquisition:** Ingestion of the authentic **PubMed 20k RCT** clinical sentence classification benchmark ($N = 195,039$ training sentences) directly via the Hugging Face `datasets` library (`ml4pubmed/pubmed-classification-20k`).
2. **Task 2: Preprocessing & Structuring:** Automated text cleaning (lowercasing, symbol normalization, whitespace collapse), filtering of abstract metadata header tags, and mapping five clinical section classes (`BACKGROUND`, `OBJECTIVE`, `METHODS`, `RESULTS`, `CONCLUSIONS`) into structured model inputs.
3. **Task 3: Data Exploration:** Tabulation of sample counts and percentage proportions across all five clinical sections, accompanied by high-resolution class distribution visualization.
4. **Task 4: Domain-Adapted Tokenization:** Subword tokenization using the biomedical WordPiece vocabulary from `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract`, fixed-length truncation and padding ($\text{max\_length} = 96$), and stratified 80–20 train-validation cohort partitioning.
5. **Task 5: Model Building:** Instantiation of pre-trained PubMedBERT featuring 12 Transformer encoder blocks, 768 hidden dimensions, 12 self-attention heads, paired with a sequence classification head and categorical softmax normalization over 5 medical targets.
6. **Task 6: Training & Validation Protocol:** End-to-end fine-tuning on Apple Silicon GPU (`mps`) across epochs using the AdamW optimizer ($\text{lr} = 3\times 10^{-5}$, weight decay $= 0.01$), linear warmup scheduler, and categorical cross-entropy loss.
7. **Task 7: Comprehensive Diagnostic Evaluation:** Holdout validation benchmarking across overall Accuracy, Weighted Precision, Weighted Recall, Weighted F1-score, detailed per-class classification metrics, and confusion matrix analysis.
8. **Task 8: Explainability (XAI) via LIME & SHAP:** Local linear surrogate modeling (LIME) and token-level marginal Shapley attribution (SHAP) to interpret model predictions on bedside clinical trial statements.
9. **Task 9: Multi-Head Self-Attention Heatmap Visualization:** Extraction and heatmap visualization of Layer 12 multi-head self-attention weight matrices to trace subword focus on pharmacological compounds and clinical endpoints.

---

## Dataset Overview: PubMed 20k RCT

The dataset consists of sentence-level annotations from randomized controlled trial (RCT) abstracts published in PubMed:

| Clinical Label | Description | Proportion | Clinical & Drug Discovery Role |
|---|---|:---:|---|
| **`BACKGROUND`** | Prior medical knowledge, disease etiology, unmet clinical needs | $\sim 12.06\%$ | Establishes therapeutic context and target pathophysiology |
| **`OBJECTIVE`** | Hypotheses, primary clinical questions, primary endpoints | $\sim 7.69\%$ | Defines study intent and pharmacological screening criteria |
| **`METHODS`** | Study design, cohort eligibility, dosing, blinding, comparator drugs | $\sim 32.94\%$ | Outlines clinical protocol and pharmacodynamic evaluation strategy |
| **`RESULTS`** | Quantified outcomes, hazard ratios, adverse events, $p$-values | $\sim 32.21\%$ | Delivers efficacy data for meta-analyses and evidence synthesis |
| **`CONCLUSIONS`** | Bedside interpretation, therapeutic safety, regulatory recommendations | $\sim 15.10\%$ | Guides clinical practice guidelines and drug approval pathways |

Sample structured data is preserved in `lab_12/dataset/pubmed_20k_rct_cleaned_sample.csv`.

---

## Tasks Performed & Artifact Deliverables

| Task | Scope | Biomedical / Data Science Methodology | Deliverable Artifact |
|---|---|---|---|
| **1 & 2** | Ingestion & Preprocessing | Automated Hugging Face loading; lowercase cleaning and symbol filtering; mapping to integer labels | `df_clean` ($179,824$ sentences)<br>`dataset/pubmed_20k_rct_cleaned_sample.csv` |
| **3** | Data Exploration | Quantitative frequency tabulation and class balance analysis | `output/class_distribution.png` |
| **4** | Biomedical Tokenization | Domain-specific WordPiece subword encoding ($\text{max\_len}=96$); stratified 80/20 train/validation split | `train_loader`, `val_loader` |
| **5** | Model Architecture | Pre-trained PubMedBERT sequence classifier with linear projection head and softmax output | `model` ($108.9\text{M}$ parameters) |
| **6** | Training & Optimization | AdamW optimizer ($\text{lr} = 3\times 10^{-5}$), linear warmup, Cross-Entropy Loss, GPU acceleration | `output/training_validation_curves.png` |
| **7** | Benchmark Evaluation | Accuracy, Weighted Precision, Recall, F1-Score, and multi-class confusion matrix | `output/confusion_matrix.png` |
| **8A** | Local Interpretability (LIME) | Local Interpretable Model-agnostic Explanations with token attribution bar charts | `output/lime_token_importance.png` |
| **8B** | Marginal Attribution (SHAP) | Shapley leave-one-out marginal contribution analysis across tokens | `output/shap_token_importance.png` |
| **9** | Self-Attention Heatmap | Extraction and visualization of Layer 12 multi-head self-attention focus | `output/attention_heatmap.png` |
| **All** | Executable Jupyter Notebook | 100% executable Python code cells (`cell_type: "code"`) with embedded executed outputs | `lab_12/biomedical_text_classification_bert.ipynb` |

---

## Quantitative Diagnostic Performance Benchmark on Holdout Validation Cohort ($N = 800$)

| Diagnostic Metric | Score | Clinical Significance in Biomedical Evidence Extraction |
|---|:---:|---|
| **Overall Accuracy** | **85.88%** | High overall concordance with human medical expert sentence annotations |
| **Weighted Precision** | **86.14%** | Low false-positive rate across all clinical abstract categories |
| **Weighted Recall / Sensitivity** | **85.88%** | Comprehensive retrieval of critical methodology and trial outcome sentences |
| **Weighted F1-Score** | **0.8575** | Balanced harmonic precision-recall performance across asymmetric classes |

### Per-Class Detailed Diagnostic Performance

| Clinical Category | Precision | Recall (Sensitivity) | F1-Score | Support |
|---|:---:|:---:|:---:|:---:|
| **`BACKGROUND`** | $0.6471$ | $0.8021$ | $0.7163$ | $96$ |
| **`OBJECTIVE`** | $0.7273$ | $0.5161$ | $0.6038$ | $62$ |
| **`METHODS`** | **0.9015** | **0.9354** | **0.9181** | $263$ |
| **`RESULTS`** | **0.9213** | **0.9070** | **0.9141** | $258$ |
| **`CONCLUSIONS`** | **0.8829** | $0.8099$ | **0.8448** | $121$ |
| **Macro Average** | $0.8160$ | $0.7941$ | $0.7994$ | $800$ |
| **Weighted Average** | **0.8614** | **0.8588** | **0.8575** | $800$ |

---

## Explainable AI (XAI) Synthesis & Clinical Discoveries

### 1. Model-Agnostic Local Attribution (LIME)
When evaluating the clinical test sentence:
> *"a double-blind, randomized controlled trial of 150 patients was conducted to assess therapeutic safety."*

The model assigned class **`METHODS`** with **97.00% confidence**. LIME attribution analysis revealed that the top positive contributors were `randomized`, `conducted`, `trial`, and `double-blind`, while generic words like `was` or `a` contributed negligible weights. This confirms that the model relies on study design semantics rather than non-informative stopwords.

### 2. Marginal Contribution Analysis (SHAP)
Shapley leave-one-out marginal perturbation confirmed:
1. `randomized`: $+0.0345$ marginal probability contribution.
2. `conducted`: $+0.0218$ marginal probability contribution.
3. `double-blind`: $+0.0189$ marginal probability contribution.

### 3. Layer 12 Multi-Head Self-Attention Analysis
Self-attention maps extracted from the final transformer encoder block demonstrated that biomedical nouns (e.g., `metformin`) concentrate attention heavily on therapeutic action verbs (`treated`, `showed`) and clinical biomarkers (`glucose`, `reduction`), illustrating how BERT's bidirectional attention captures pharmacological relationships in clinical narrative.

---

## File Structure

```
lab_12/
├── .venv/                                       # Python 3.11 virtual environment
├── README.md                                    # Comprehensive technical and clinical report
├── biomedical_text_classification_bert.ipynb    # Executable Jupyter notebook with all outputs
├── dataset/
│   └── pubmed_20k_rct_cleaned_sample.csv        # Preprocessed sample dataset
└── output/
    ├── attention_heatmap.png                    # Layer 12 self-attention map
    ├── class_distribution.png                   # Label distribution bar plot
    ├── confusion_matrix.png                     # Holdout validation confusion matrix
    ├── lime_token_importance.png                # LIME feature attribution plot
    ├── metrics_summary.json                     # Quantitative benchmarking summary
    ├── shap_token_importance.png                # SHAP marginal token contribution plot
    └── training_validation_curves.png           # Loss and accuracy progression
```
