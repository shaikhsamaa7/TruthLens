# Fake News Detector

A multi-signal misinformation checker. The user pastes a news text or claim, and the system returns a **Real / Fake prediction with a confidence score**, a **word-level explanation (LIME)**, a **source credibility rating** and **existing fact-check results**.

> **Note:** The classifier learns the *writing style* of its training sources. It is **not** a truth oracle. Results should be read together with the fact-check and credibility signals. See [Limitations](#limitations).

---

## Table of Contents

1. [Features](#features)
2. [System Architecture](#system-architecture)
3. [Models and Results](#models-and-results)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Team and Branching Workflow](#team-and-branching-workflow)
8. [Limitations](#limitations)
9. [Future Work](#future-work)

---

## Features

- **Style-based classification:** DistilBERT classifier returns REAL or FAKE with a confidence score.
- **Explainability:** LIME highlights the words that pushed the prediction toward FAKE or REAL.
- **Fact-check lookup:** Queries the Google Fact Check Tools API for claims already reviewed by fact-checkers, with ratings and source links.
- **Source credibility:** Rates the domain of a given URL against a curated list of reliable and unreliable sources.
- **Modular predictor interface:** The app depends only on `predict()` and `predict_proba()`, so the model can be swapped without changing the app.

## System Architecture

```
User input (text / claim / URL)
        │
        ├──► predictor_bert.py ──► Label + confidence   (DistilBERT, style-based)
        │         └──► LIME ─────► Word-level explanation
        ├──► factcheck.py ───────► Existing fact-checks (Google Fact Check API)
        ├──► credibility.py ─────► Domain trust rating
        │
        └──► app.py ─────────────► Combined result card
```

The app interacts with the model through one interface:

```python
from predictor_bert import predict, predict_proba

result = predict("Some news text")
# {'label': 'FAKE', 'confidence': 0.97, ...}
```

## Models and Results

**Datasets**

| Dataset | Content | Role |
|---|---|---|
| ISOT | Full-length news articles (real and fake) | Training and in-domain testing |
| LIAR | Short political statements | Cross-dataset evaluation (no retraining) |

**Models compared:** Logistic Regression, Linear SVM, Naive Bayes, Random Forest (TF-IDF features) and DistilBERT (fine-tuned).

**In-domain performance (ISOT test split):** all models reach 95% to 99% accuracy, with DistilBERT highest at **99.65%**.

**Cross-dataset performance (trained on ISOT, tested on LIAR):**

| Model | LIAR accuracy |
|---|---|
| Random Forest | 44.5% |
| Logistic Regression | 46.5% |
| Linear SVM | 48.1% |
| Naive Bayes | 51.0% |
| **DistilBERT** | **54.2%** (F1 = 0.59) |
| *Majority-class baseline* | *56.2%* |

**Key finding:** No model beats the majority-class baseline on LIAR. The classifiers learn stylistic patterns of the training sources rather than the truthfulness of claims. DistilBERT generalises best (F1 of 0.59 against 0.07 to 0.48 for the other models), but text-only classification does not transfer across domains. This is the reason the system adds fact-check and credibility signals.

Full results and plots are in `results/` (for example `results/final_comparison.png`).

## Project Structure

```
.
├── app.py                  # Web application (UI and signal combination)
├── credibility.py          # Domain credibility scoring
├── factcheck.py            # Google Fact Check Tools API client
├── predictor.py            # Baseline model interface (TF-IDF models)
├── predictor_bert.py       # DistilBERT interface: predict(), predict_proba()
├── train_baseline.py       # Trains the baseline models
├── evaluate_baseline.py    # Baseline evaluation and graphs
├── make_final_table.py     # Final comparison table and plot
├── results/                # Metrics, tables, figures
├── models/                 # Trained models (NOT in git, see Installation)
├── requirements.txt
└── README.md
```

## Installation

**Requirements:** Python 3.9 or later, `pip`, Git.

```bash
# 1. Clone the repository
git clone [REPO_URL]
cd [REPO_FOLDER]

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

**4. Download the trained model.** The model is too large for GitHub. Download `distilbert_fakenews` from [PASTE DRIVE LINK] and place it at:

```
models/distilbert_fakenews/
```

**5. Set the API key.** Create a `.env` file in the project root (never commit it):

```
GOOGLE_FACTCHECK_API_KEY=your_key_here
```

You can get a key from the Google Fact Check Tools API in Google Cloud Console.

## Usage

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, paste a news text or claim, and click **Analyze**.

For LIME explanations the app uses `num_samples=200`, which keeps response time reasonable with the DistilBERT model.

## Team and Branching Workflow

| Role | Responsibility | Branch | Files |
|---|---|---|---|
| Person A: ML | Data, training, evaluation, predictor interface | `ml-track` | `train_baseline.py`, `evaluate_baseline.py`, `make_final_table.py`, `predictor*.py`, `results/` |
| Person B: App | UI, LIME display, credibility, fact-check, deployment | `app-track` | `app.py`, `credibility.py`, `factcheck.py`, `README.md` |

Each member edits only their own files. Work is merged into `main` through pull requests, one at a time, after merging `origin/main` into the feature branch.

## Limitations

- **Style, not truth:** The model scores 95% to 99% on ISOT but only 54.2% on LIAR, which is below the 56.2% majority-class baseline. A true headline written in a sensational style may be labelled FAKE, and a false claim written in a neutral style may be labelled REAL.
- **Domain shift:** Training data is long-form news from specific sources. Short claims, opinions, satire and non-political topics are poorly covered.
- **Fact-check coverage:** The Google Fact Check API only returns claims that a fact-checker has already reviewed. No result does **not** mean a claim is true.
- **Credibility list:** Domain ratings come from a small curated list and are not exhaustive.
- **Language:** English text only.
- **Latency:** DistilBERT with LIME is slower than the baseline models.

## Future Work

- Retrieve live web evidence for a claim and compare it with the claim using natural language inference (supports / refutes / not enough info).
- Fine-tune on a mix of ISOT and LIAR to improve performance on short claims.
- Expand the credibility database and add multilingual support.
- Deploy the model on Hugging Face Hub and the app on Streamlit Community Cloud or Hugging Face Spaces.

## Acknowledgements

- ISOT Fake News Dataset (University of Victoria)
- LIAR dataset (Wang, 2017)
- Hugging Face Transformers, LIME, Google Fact Check Tools API
