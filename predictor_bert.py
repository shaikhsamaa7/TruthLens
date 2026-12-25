import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

_REPO = os.getenv("MODEL_REPO", "your-username/truthlens-distilbert")
_LOCAL = "models/distilbert_fakenews"
_PATH = _LOCAL if os.path.isdir(_LOCAL) else _REPO

_tok = AutoTokenizer.from_pretrained(_PATH)
_model = AutoModelForSequenceClassification.from_pretrained(_PATH)
_model.eval()

def predict_proba(texts, batch_size=16):
    out = []
    for i in range(0, len(texts), batch_size):
        batch = _tok([str(t) for t in texts[i:i + batch_size]],
                     truncation=True, padding=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = _model(**batch).logits
        out.append(torch.softmax(logits, dim=-1).numpy())
    return np.vstack(out)

def predict(text):
    probs = predict_proba([text])[0]
    return {"label": "REAL" if probs[1] > 0.5 else "FAKE",
            "confidence": float(max(probs)),
            "probs": {"FAKE": float(probs[0]), "REAL": float(probs[1])}}