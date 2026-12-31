# TruthLens — Evidence-First Misinformation Verification

A multi-signal misinformation checker. Paste a news headline, claim, or forwarded message, and TruthLens returns a clear **Likely True / Likely False** verdict backed by real sources — not a single AI model's guess.

> **How it decides:** Published fact-checks and credibility-weighted web evidence decide the verdict. An AI writing-style model is shown as a separate, clearly labeled signal and never drives the verdict on its own. See [Limitations](#limitations).

---

## Table of Contents

1. [Features](#features)
2. [System Architecture](#system-architecture)
3. [Verdict Logic](#verdict-logic)
4. [Models and Results](#models-and-results)
5. [Project Structure](#project-structure)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Limitations](#limitations)
9. [Future Work](#future-work)

---

## Features

- **Evidence-first verdict engine:** Cross-checks published fact-checks and credibility-weighted web evidence to classify a claim as Likely True, Likely False, Mixed/Disputed, or Unverified.
- **Published fact-check lookup:** Queries the Google Fact Check Tools API for claims already reviewed, with publisher names, ratings, and direct source links.
- **Credibility-weighted web evidence:** Searches the live web (Tavily API), measures how closely each result matches the claim, and weighs every source by domain reliability — unrated or low-trust sources can never tip a verdict on their own.
- **Source credibility scoring:** Rates any linked article's domain against a curated list of reliable and unreliable sources.
- **Writing-style indicator with LIME:** A fine-tuned DistilBERT model scores the text's style and highlights the exact words behind that score — shown as a transparent, secondary signal, separate from the verdict.
- **Cached, cost-aware architecture:** Repeated queries are cached for an hour to cut latency and protect against API rate limits.
- **Modular predictor interface:** The app depends only on `predict()` and `predict_proba()`, so the underlying model can be swapped without touching the app.

## System Architecture

```
User input (text / claim / URL)
        │
        ├──► factcheck.py ───────► Published fact-checks (Google Fact Check API)
        ├──► evidence.py ────────► Live web search, similarity + stance scoring (Tavily)
        ├──► credibility.py ─────► Domain trust rating (HIGH / LOW / unrated)
        │         └──► verdict.py ──► Combined Likely True / False / Unverified
        │
        ├──► predictor_bert.py ──► Writing-style label + confidence (secondary signal)
        │         └──► LIME ─────► Word-level explanation
        │
        └──► app.py ─────────────► Streamlit interface — verdict shown first,
                                    evidence panels, style signal shown separately
```

The app interacts with the model through one interface:

```python
from predictor_bert import predict, predict_proba

result = predict("Some news text")
# {'label': 'FAKE', 'confidence': 0.97, 'probs': {...}}
```

## Verdict Logic

`verdict.py` decides the outcome in priority order:

1. **Published fact-checks**, if any exist — these outrank every other signal.
2. **Credibility-weighted web evidence** — requires at least one genuinely reliable (HIGH-trust) source on a side before committing to Likely True or Likely False. Unrated sources (forums, blogs, code repositories, meme/parody pages) are shown in the Web Evidence panel for reference, but can never produce a verdict by themselves, however many of them appear.
3. **Unverified** — returned honestly when no fact-check and no sufficiently credible evidence is found either way.

The writing-style model's score is never an input to this logic — it is computed and displayed separately.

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

**Why evidence comes first:** A single text classifier can only judge how a claim is written, not whether it's true — the gap above is exactly why TruthLens combines fact-checks and credibility-weighted evidence instead of relying on the model alone. Full results and plots are in `results/` (for example `results/final_comparison.png`).

## Project Structure

```
.
├── app.py                  # Streamlit interface: verdict card, evidence panels, style signal
├── verdict.py               # Combines fact-checks + weighted evidence into one verdict
├── evidence.py              # Live web search, similarity matching, stance scoring (Tavily)
├── factcheck.py             # Google Fact Check Tools API client
├── credibility.py           # Domain credibility scoring (HIGH / LOW / unrated)
├── predictor.py              # Baseline model interface (TF-IDF models)
├── predictor_bert.py        # DistilBERT interface: predict(), predict_proba()
├── train_baseline.py        # Trains the baseline models
├── evaluate_baseline.py     # Baseline evaluation and graphs
├── make_final_table.py      # Final comparison table and plot
├── results/                  # Metrics, tables, figures
├── models/                   # Local model cache (optional, NOT in git — see Installation)
├── requirements.txt
└── README.md
```

## Installation

**Requirements:** Python 3.10 or later, `pip`, and an internet connection. Git is needed to clone the repository. The app downloads its DistilBERT, natural-language-inference, and sentence-embedding model weights from Hugging Face the first time it runs, so the machine hosting it must be able to reach Hugging Face.

```bash
# 1. Clone the repository and enter its folder
git clone <REPO_URL>
cd fake-news-detector

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate      # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

**4. Model weights.** By default, `predictor_bert.py` downloads the fine-tuned DistilBERT model from Hugging Face Hub (`shaikhsamaa7/truthlens-distilbert`). Set `MODEL_REPO` if you use a different compatible model repository. For local development, you can place the model folder at `models/distilbert_fakenews/`; that local folder takes precedence. The evidence models are also downloaded from Hugging Face when the app starts.

**5. Optional API keys.** Create a `.env` file in the project root for local development (never commit it):

```
GOOGLE_FACTCHECK_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

Without `TAVILY_API_KEY`, the app uses DuckDuckGo search through the `ddgs` package. Without `GOOGLE_FACTCHECK_API_KEY`, published fact-check lookup is unavailable, while the rest of the app can still run. To use these features, get a Google Fact Check Tools API key in Google Cloud Console and/or a Tavily key from tavily.com.

For Streamlit Community Cloud, add the keys you want to use in the app's **Settings → Secrets** as TOML values:

```toml
GOOGLE_FACTCHECK_API_KEY = "your_key_here"
TAVILY_API_KEY = "your_key_here"
```

The app checks environment variables first, then Streamlit Secrets. For local Streamlit Secrets, you can use the same TOML in `.streamlit/secrets.toml`; that file is ignored by Git. `MODEL_REPO` is optional and defaults to the model repository listed above.

## Usage

```bash
streamlit run app.py
```

The app's runtime packages are listed in `requirements.txt`. The baseline evaluation scripts and final comparison table are separate from the deployed app; their plotting dependencies are not installed for app runtime.

Open the local URL shown in the terminal, paste a headline or claim (and optionally a source link), and click **Check this text**. The verdict card appears first, followed by the web evidence, fact-check results, source credibility, and the writing-style signal.

For LIME explanations the app uses `num_samples=200` by default, which keeps response time reasonable with the DistilBERT model.

## Limitations

- **Evidence availability:** A claim with no fact-check and no credible web coverage returns Unverified — this reflects the available evidence, not a system failure.
- **Credibility list:** Domain ratings come from a small, manually curated list and are not exhaustive; an unlisted domain is treated as unrated, not untrustworthy.
- **Fact-check coverage:** The Google Fact Check API only returns claims a fact-checker has already reviewed. No result does not mean a claim is true.
- **Style model, not truth:** The DistilBERT classifier scores 95–99% on ISOT but only 54.2% on LIAR, learning writing style rather than truthfulness — this is exactly why it is kept separate from the verdict.
- **Language:** English text only.
- **Latency:** DistilBERT with LIME and live web search is slower than the baseline models alone.

## Future Work

- Expand the credibility database (reliable, low-trust, and non-news domain categories) using a larger, sourced reference list.
- Read full linked articles for evidence matching instead of short search snippets.
- Fine-tune the style model on a mix of ISOT and LIAR to improve performance on short claims.
- Add Hindi and Marathi support for the primary channel misinformation spreads through in India.
- Deploy the app on Streamlit Community Cloud or Hugging Face Spaces, with the model served from Hugging Face Hub.

## Acknowledgements

- ISOT Fake News Dataset (University of Victoria)
- LIAR dataset (Wang, 2017)
- Hugging Face Transformers, LIME, Google Fact Check Tools API, Tavily Search API
