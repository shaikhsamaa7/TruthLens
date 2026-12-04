"""
TruthLens - app.py
Task 2: text box -> style-based prediction (label + confidence).
Run from the project root:  streamlit run app.py
"""
import os
from pathlib import Path

import streamlit as st

# predictor_bert.py loads the model from the relative path
# "models/distilbert_fakenews", so always work from the folder this file is in.
os.chdir(Path(__file__).resolve().parent)

st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="centered")


@st.cache_resource(show_spinner="Loading the model (first run only)...")
def load_model():
    """Import Person A's predictor once. The model loads on import."""
    from predictor_bert import predict, predict_proba
    return predict, predict_proba


st.title("🔍 TruthLens")
st.caption("A fake-news *style* detector. It is NOT a fact checker.")

# ---- Load the model, or explain clearly why we can't -----------------------
try:
    predict, predict_proba = load_model()
except Exception as err:
    st.error(
        "The model could not be loaded. Make sure the folder "
        "`models/distilbert_fakenews/` is inside the project folder "
        "(next to app.py), then restart the app."
    )
    with st.expander("Technical details"):
        st.code(f"{type(err).__name__}: {err}")
    st.stop()

# ---- Input -----------------------------------------------------------------
text = st.text_area(
    "Paste a news article or headline",
    height=220,
    placeholder="Paste the news text here...",
)
analyze = st.button("Analyze", type="primary")

# ---- Result ----------------------------------------------------------------
if analyze:
    clean = text.strip()
    n_words = len(clean.split())

    if not clean:
        st.warning("Please paste some text first.")
    else:
        if n_words < 15:
            st.info("Very short text: the prediction will be unreliable.")
        if n_words > 100:
            st.info(
                "The model only reads roughly the first 100 words, "
                "so the rest of the text is ignored."
            )

        with st.spinner("Analysing..."):
            result = predict(clean)

        label = result["label"]            # "REAL" or "FAKE"
        confidence = result["confidence"]  # 0 to 1

        st.subheader("Style-based prediction")
        col1, col2 = st.columns(2)
        col1.metric("Writing style looks like", f"{label} news")
        col2.metric("Model confidence", f"{confidence * 100:.1f}%")
        st.progress(min(max(confidence, 0.0), 1.0))

        st.caption(
            "This only says whether the *writing style* resembles the fake or "
            "real articles the model was trained on. It does not check whether "
            "the claims are true."
        )