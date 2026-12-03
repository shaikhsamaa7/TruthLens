import re, joblib

_model = joblib.load("models/Logistic_Regression.pkl")
_tfidf = joblib.load("models/tfidf.pkl")

def _clean(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def predict(text):
    """The ONE function the app uses. Returns label + confidence."""
    probs = _model.predict_proba(_tfidf.transform([_clean(text)]))[0]
    return {
        "label": "REAL" if probs[1] > 0.5 else "FAKE",
        "confidence": float(max(probs)),
        "probs": {"FAKE": float(probs[0]), "REAL": float(probs[1])},
    }

def predict_proba(texts):
    """For LIME. Takes a list of texts, returns an array of shape (n, 2): [fake, real]."""
    return _model.predict_proba(_tfidf.transform([_clean(t) for t in texts]))