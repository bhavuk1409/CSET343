# Lab 8 — Natural Language Processing in Healthcare: Topic Modeling on Health-Related Headlines

**Course:** B.Tech — AI in Healthcare (Specialization Elective)  
**Course Code:** CSET343  
**Faculty:** Dr. Amritesh Kumar  
**Student:** Bhavuk Agrawal · E23CSEU1938  
**University:** Bennett University  
**Year / Semester:** 4th Year / Semester VII  

---

## Objective

The primary objective of this laboratory assignment is to design, implement, and quantitatively evaluate an end-to-end **Natural Language Processing (NLP)** and unsupervised **Topic Modeling** pipeline using **Latent Dirichlet Allocation (LDA)** on clinical and epidemiological headlines.

Using the **Adult Immunization Features Headlines Dataset** curated from prominent medical publications (CDC, Morbidity & Mortality Weekly Report, Medscape Internal Medicine, Medscape Infectious Diseases), this study explores:
1. Systematic text normalization, lowercasing, punctuation stripping, stopword removal, and morphological lemmatization.
2. Exploratory lexical frequency profiling, high-resolution word cloud generation, and multi-word clinical collocation (N-gram) analysis.
3. Probabilistic generative topic modeling via Latent Dirichlet Allocation (LDA) to extract latent clinical themes, evaluate perplexity across varying numbers of topics ($k \in [3, 8]$), assign dominant topics to clinical articles, and generate both static publication-grade visualizations and interactive web-based D3 visualizations via `pyLDAvis`.

---

## Dataset Overview

| Attribute | Details |
|---|---|
| **Dataset Name** | Adult Immunization Features Headlines Dataset |
| **Origin / Repository** | Health-Related Headlines Datasets for Natural Language Processing (Wuraola Oyewusi) |
| **Domain** | Clinical Epidemiology, Adult Immunization, Preventive Infectious Diseases |
| **Total Ingested Articles** | **366** verified medical articles / editorial features |
| **Data Attributes** | 4 columns: `Date`, `Source`, `Headlines`, `Teaser` |
| **Missing Values** | **0** missing values across all columns |
| **Primary Medical Sources** | Medscape Internal Medicine ($50$), Medscape Infectious Diseases ($48$), CDC Expert Commentary ($45$), Morbidity & Mortality Weekly Report ($43$), Medscape Family Medicine ($19$) |
| **Raw Corpus Tokens** | **10,214** total raw tokens (Mean: $27.9$ words/article) |
| **Cleaned Medical Tokens** | **5,885** filtered and lemmatized tokens (Mean: $16.1$ words/article, **42.38% noise reduction**) |
| **Vocabulary Size ($V$)** | **1,607** unique lemmatized clinical terms |

The dataset file is located locally at `lab_8/dataset/Adult_Immunization_Features_Headlines.csv`.

---

## Tasks Performed & Artifact Deliverables

| # | Task | NLP / Clinical Technique | Deliverable / Output Artifact |
|---|---|---|---|
| **Task 1** | **Data Preprocessing & Cleaning Pipeline** | | |
| 1.1 | Dataset Ingestion & Quality Audit | Ingestion of 366 articles; schema validation, zero-null verification, and editorial source distribution profiling | `df` summary logs |
| 1.2 | Text Concatenation | Unified medical corpus construction: `Headlines` + `Teaser` | Unified `Full_Text` series |
| 1.3 | Text Normalization & Cleaning | Case folding (lowercasing), URL/HTML removal, punctuation & non-alphabetical character stripping using regex | Normalized clinical strings |
| 1.4 | Tokenization & Lexicon Filtering | Word-level tokenization (`nltk.tokenize.word_tokenize`), stopword filtering (NLTK English + journalism boilerplate: *dr, said, review, also, mr, new*) | `Tokens` list |
| 1.5 | Morphological Lemmatization | Lemmatization using NLTK `WordNetLemmatizer` mapping plurals and verb inflections to root clinical lemmas | Cleaned lemmas series |
| 1.6 | Before-and-After Verification | Side-by-side comparison of 5 random sample articles showing exact token reduction and noise elimination | Preprocessing validation table |
| **Task 2** | **Exploratory Text Analysis & Word Visualization** | | |
| 2.1 | Frequency Distribution & Diversity | Word frequency counting (`collections.Counter`), total token audit ($5,885$), unique vocabulary ($1,607$), lexical diversity ($27.31\%$) | Term frequency rankings |
| 2.2 | Healthcare Word Cloud | High-resolution visual cloud ($1300 \times 650$) with `viridis` colormap highlighting dominant clinical concepts | `output/healthcare_wordcloud.png` |
| 2.3 | Top 20 Frequent Words Bar Plot | Horizontal bar chart with counts and relative percentages annotated for the 20 most prevalent clinical terms | `output/top_20_frequent_words.png` |
| 2.4 | N-Gram Collocation Analysis | Extraction of Top 12 Bigrams (*influenza vaccine, adult immunization, hepatitis b*) and Top 8 Trigrams (*human papillomavirus vaccine*) | `output/top_ngrams.png` |
| 2.5 | Source & Length Distributions | Visual distribution of top medical publishers and histograms comparing document lengths before vs. after cleaning | `output/source_and_length_distribution.png` |
| **Task 3** | **Topic Modeling using Latent Dirichlet Allocation (LDA)** | | |
| 3.1 | Bag-of-Words Vectorization | Sparse Document-Term Matrix (DTM) construction via `CountVectorizer` ($N=366, V=1,096$ unigrams & bigrams, $98.64\%$ sparsity) | `dtm` matrix |
| 3.2 | Hyperparameter Tuning (Perplexity) | Evaluation of perplexity across candidate topic numbers $k \in \{3, 4, 5, 6, 7, 8\}$; optimal elbow identified at $k=5$ | `output/lda_perplexity_elbow.png` |
| 3.3 | LDA Model Estimation | Batch variational Bayesian estimation of Latent Dirichlet Allocation with $k=5$ topics ($\alpha=0.1, \beta=0.01, \text{max\_iter}=35$) | `lda_model` |
| 3.4 | Topic Interpretation & Top Terms | Extraction and clinical labeling of Top 5 and Top 10 words per topic with Dirichlet component weights | Formatted topic tables |
| 3.5 | Multi-Panel Component Weight Charts | Multi-panel horizontal bar charts displaying term importances and component weights across all 5 health topics | `output/lda_topics_top_words.png` |
| 3.6 | Document-Topic Posterior Inference | Posterior topic inference $\theta_{d,k} = P(k \mid d)$, dominant topic assignment, corpus prevalence pie chart, and 15-document heatmap | `output/topic_prevalence_distribution.png` |
| 3.7 | Interactive pyLDAvis Visualization | Export of standalone interactive D3.js visualization featuring t-SNE intertopic distance map and dynamic relevance parameter ($\lambda$) | `output/lda_visualization.html` |

---

## Discovered Clinical Topics & Epidemiological Interpretation

The Latent Dirichlet Allocation model successfully identified five distinct, clinically coherent topics reflecting adult immunization priorities:

```
===================================================================================================================
TOPIC ID & CLINICAL TITLE                                TOP 5 TERMS (BY COMPONENT WEIGHT)   CLINICAL FOCUS
===================================================================================================================
Topic 1: Clinical Case Rounds & ID Briefings             patient, disease, week, news,       Dr. John Bartlett's editorial
                                                         provides, bartlett                  case rounds & clinical briefs
-------------------------------------------------------------------------------------------------------------------
Topic 2: Adult Immunization Schedules & ACIP Guidelines  vaccine, adult, immunization,       Dr. Sandra Fryhofer's updates on
                                                         recommendation, fryhofer            CDC/ACIP adult vaccine schedules
-------------------------------------------------------------------------------------------------------------------
Topic 3: Seasonal Influenza Campaigns & Formulations    vaccine, influenza, flu,            Annual flu vaccination campaigns,
                                                         influenza vaccine, vaccination      strains, efficacy & high-risk groups
-------------------------------------------------------------------------------------------------------------------
Topic 4: High-Risk Groups, Oncology & Emerging Pathogens influenza, vaccine, cancer,         Immunocompromised hosts (cancer, HIV),
                                                         hiv, antiviral                      antiviral therapy, and rabies control
-------------------------------------------------------------------------------------------------------------------
Topic 5: HPV Prevention & Chronic Disease Burden         vaccine, disease, hpv,              Human papillomavirus (HPV) prevention,
                                                         influenza, vaccination              cervical cancer, long-term disease burden
===================================================================================================================
```

---

## Directory Structure

```
lab_8/
├── README.md                                  # Complete academic report and experiment documentation
├── healthcare_nlp_topic_modelling.ipynb       # Fully executable Jupyter Notebook (100% code cells, 0 markdown cells)
├── dataset/
│   └── Adult_Immunization_Features_Headlines.csv # Ingested dataset (366 medical articles)
└── output/
    ├── healthcare_wordcloud.png               # High-res word cloud of frequent health terms
    ├── top_20_frequent_words.png              # Horizontal bar chart of top 20 terms with counts & percentages
    ├── top_ngrams.png                         # Top bigrams and trigrams visual comparison
    ├── source_and_length_distribution.png     # Medical source frequency & document length reduction histograms
    ├── lda_perplexity_elbow.png               # Perplexity vs. number of topics (k=3..8) elbow curve
    ├── lda_topics_top_words.png               # Multi-panel term importance bar charts for all 5 topics
    ├── topic_prevalence_distribution.png      # Corpus topic prevalence pie chart & document-topic heatmap
    └── lda_visualization.html                 # Interactive standalone pyLDAvis D3.js visualization
```

---

## How to Run & View Deliverables

### 1. View Interactive pyLDAvis Visualization
The interactive visualization is saved as a standalone, self-contained HTML document. Open it directly in your browser:
```bash
open lab_8/output/lda_visualization.html
# Alternatively, double-click lab_8/output/lda_visualization.html in Finder
```

### 2. Run the Jupyter Notebook
The Jupyter Notebook contains **strictly code cells** (zero markdown cells) with all clinical documentation provided via structured docstrings, comments, formatted output banners, and pre-rendered base64 diagnostic plots:
```bash
jupyter notebook lab_8/healthcare_nlp_topic_modelling.ipynb
```
All outputs are fully precomputed and immediately visible upon opening the notebook.
