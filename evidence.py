import os
import requests
import streamlit as st
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from credibility import check_credibility

load_dotenv()


def get_secret(name):
    val = os.getenv(name)
    if val:
        return val
    try:
        return st.secrets.get(name)
    except Exception:
        return None


TAVILY_KEY = get_secret("TAVILY_API_KEY")

_NLI = "cross-encoder/nli-distilroberta-base"
_tok = AutoTokenizer.from_pretrained(_NLI)
_nli = AutoModelForSequenceClassification.from_pretrained(_NLI).eval()
_labels = {int(k): str(v).lower() for k, v in _nli.config.id2label.items()}
_emb = SentenceTransformer("all-MiniLM-L6-v2")

RELATED_MIN = 0.35
CONTRADICT_MIN = 0.92
SOCIAL_DOMAINS = ("facebook.com", "instagram.com", "x.com", "twitter.com", "tiktok.com", "youtube.com")


def search_web(query, max_results=8, recent_only=True):
    """Return [{'title','url','snippet'}]. Tavily if a key is set, else DuckDuckGo."""
    if TAVILY_KEY:
        try:
            payload = {
                "query": query,
                "max_results": max_results,
                "topic": "news" if recent_only else "general",
            }
            if recent_only:
                payload["days"] = 14
            r = requests.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {TAVILY_KEY}"},
                json=payload,
                timeout=15,
            )
            r.raise_for_status()
            return [
                {
                    "title": x.get("title", ""),
                    "url": x.get("url", ""),
                    "snippet": x.get("content", ""),
                }
                for x in r.json().get("results", [])
            ]
        except requests.RequestException:
            pass
    try:
        from ddgs import DDGS
        return [
            {
                "title": x.get("title", ""),
                "url": x.get("href", ""),
                "snippet": x.get("body", ""),
            }
            for x in DDGS().text(query, max_results=max_results)
        ]
    except Exception:
        return []


def _similarity(a, b):
    e = _emb.encode([a, b], convert_to_tensor=True)
    return float(util.cos_sim(e[0], e[1]))


def _contradiction_score(premise, hypothesis):
    # Guard against trivial self-match false positives
    if premise.strip().lower() == hypothesis.strip().lower():
        return 0.0
    inputs = _tok(premise, hypothesis, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(_nli(**inputs).logits, dim=-1)[0]
    for idx, label_name in _labels.items():
        if "contradict" in label_name:
            return float(probs[idx])
    return 0.0


def gather_evidence(claim, recent_only=True):
    """Label each web result: supports, contradicts, or unclear."""
    out = []
    for h in search_web(claim, recent_only=recent_only):
        url = h.get("url", "")
        if not url:
            continue
        cred = check_credibility(url)
        domain = (cred.get("domain") or "").lower()
        if any(sd in domain for sd in SOCIAL_DOMAINS):
            continue

        text = f"{h.get('title', '')}. {h.get('snippet', '')}".strip(". ")
        sim = _similarity(text, claim)
        contra = _contradiction_score(text, claim) if sim >= RELATED_MIN else 0.0

        # Only label contradiction if topically close AND strongly contradicting
        if sim >= 0.50 and contra > CONTRADICT_MIN:
            stance = "contradicts"
        elif sim >= RELATED_MIN:
            stance = "supports"
        else:
            stance = "unclear"

        out.append({
            **h,
            "stance": stance,
            "similarity": round(sim, 2),
            "contradiction": round(contra, 2),
            "domain": cred.get("domain", domain),
            "cred": cred.get("rating", "Unknown"),
        })
    return out
