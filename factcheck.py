import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def get_secret(name):
    val = os.getenv(name)
    if val:
        return val
    try:
        return st.secrets.get(name)
    except Exception:
        return None


API_KEY = get_secret("GOOGLE_FACTCHECK_API_KEY")
URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def search_factchecks(claim, max_results=5):
    """Return existing fact-checks for a claim: {'error': str|None, 'results': [...]}."""
    if not API_KEY:
        return {"error": "API key not set", "results": []}
    try:
        r = requests.get(
            URL,
            params={"query": claim[:200], "key": API_KEY,
                    "languageCode": "en", "pageSize": max_results},
            timeout=10,
        )
        r.raise_for_status()
    except requests.RequestException as e:
        return {"error": str(e), "results": []}

    results = []
    for c in r.json().get("claims", []):
        for rev in c.get("claimReview", []):
            results.append({
                "claim": c.get("text"),
                "claimant": c.get("claimant"),
                "publisher": rev.get("publisher", {}).get("name"),
                "rating": rev.get("textualRating"),
                "title": rev.get("title"),
                "url": rev.get("url"),
            })
    return {"error": None, "results": results}
