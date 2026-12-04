"""
TruthLens - app.py
Text box -> style-based prediction (label + confidence), with a dark neon UI.
Run from the project root:  python -m streamlit run app.py
"""
import os
from pathlib import Path

import streamlit as st

# predictor_bert.py loads the model from the relative path
# "models/distilbert_fakenews", so always work from the folder this file is in.
os.chdir(Path(__file__).resolve().parent)

st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="centered")

# =============================================================================
# LOOK AND FEEL (CSS only - nothing here changes how the model works)
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

:root {
    --bg1: #0b0720;
    --bg2: #140b33;
    --glass: rgba(255, 255, 255, 0.06);
    --glass-border: rgba(255, 255, 255, 0.14);
    --violet: #8b5cf6;
    --cyan: #22d3ee;
    --pink: #f472b6;
    --green: #34d399;
    --red: #fb7185;
    --text: #ece8ff;
    --muted: #a59fc4;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, textarea {
    font-family: 'Poppins', sans-serif !important;
    color: var(--text);
}

/* deep midnight background with soft colour glows */
.stApp {
    background:
        radial-gradient(900px 500px at 12% -5%, rgba(139, 92, 246, 0.28), transparent 60%),
        radial-gradient(800px 500px at 95% 10%, rgba(34, 211, 238, 0.16), transparent 60%),
        radial-gradient(700px 500px at 50% 110%, rgba(244, 114, 182, 0.14), transparent 60%),
        linear-gradient(180deg, var(--bg1), var(--bg2));
    background-attachment: fixed;
}

/* hide Streamlit's own menu / footer / header bar */
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { padding-top: 2rem; max-width: 760px; }

/* ---------- hero ---------- */
.tl-hero {
    text-align: center;
    padding: 30px 20px 24px;
    border-radius: 28px;
    background: var(--glass);
    border: 1px solid var(--glass-border);
    box-shadow: 0 0 40px rgba(139, 92, 246, 0.25), inset 0 1px 0 rgba(255,255,255,0.12);
    backdrop-filter: blur(14px);
    margin-bottom: 14px;
}
.tl-hero .tl-logo {
    font-size: 54px; line-height: 1;
    filter: drop-shadow(0 0 14px rgba(34, 211, 238, 0.7));
}
.tl-hero h1 {
    margin: 8px 0 0;
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: 1px;
    background: linear-gradient(90deg, var(--cyan), var(--violet), var(--pink));
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.tl-hero p { margin: 6px 0 0; color: var(--muted); font-weight: 500; }

.tl-chip-wrap { text-align: center; }
.tl-chip {
    display: inline-block;
    margin: 12px auto 8px;
    padding: 7px 18px;
    border-radius: 999px;
    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(139, 92, 246, 0.55);
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.25);
    color: var(--text);
    font-size: 0.83rem;
    font-weight: 600;
}

/* ---------- text box ---------- */
.stTextArea label p { font-weight: 700; color: var(--text); font-size: 1.02rem; }
.stTextArea textarea {
    border-radius: 20px !important;
    border: 1px solid var(--glass-border) !important;
    background: rgba(255, 255, 255, 0.05) !important;
    color: var(--text) !important;
    padding: 14px !important;
}
.stTextArea textarea::placeholder { color: var(--muted) !important; }
.stTextArea textarea:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.22), 0 0 24px rgba(34, 211, 238, 0.25) !important;
}
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] {
    border-radius: 20px !important;
    background: transparent !important;
}

/* ---------- button ---------- */
.stButton > button {
    width: 100%;
    border: none;
    border-radius: 999px;
    padding: 0.75rem 1.5rem;
    font-weight: 700;
    font-size: 1.05rem;
    color: #ffffff;
    background: linear-gradient(90deg, var(--violet), var(--pink), var(--cyan));
    background-size: 200% 100%;
    box-shadow: 0 0 24px rgba(139, 92, 246, 0.55);
    transition: transform 0.15s ease, box-shadow 0.2s ease, background-position 0.5s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    background-position: 100% 0;
    box-shadow: 0 0 34px rgba(34, 211, 238, 0.6);
    color: #ffffff;
    border: none;
}
.stButton > button:active { transform: scale(0.98); color: #ffffff; }

/* ---------- result card ---------- */
.tl-result {
    margin-top: 18px;
    padding: 28px 22px 24px;
    border-radius: 28px;
    text-align: center;
    background: var(--glass);
    backdrop-filter: blur(14px);
}
.tl-real {
    border: 1px solid rgba(52, 211, 153, 0.6);
    box-shadow: 0 0 40px rgba(52, 211, 153, 0.25), inset 0 0 40px rgba(52, 211, 153, 0.06);
}
.tl-fake {
    border: 1px solid rgba(251, 113, 133, 0.6);
    box-shadow: 0 0 40px rgba(251, 113, 133, 0.25), inset 0 0 40px rgba(251, 113, 133, 0.06);
}
.tl-emoji { font-size: 56px; line-height: 1.1; }
.tl-real .tl-emoji { filter: drop-shadow(0 0 14px rgba(52, 211, 153, 0.8)); }
.tl-fake .tl-emoji { filter: drop-shadow(0 0 14px rgba(251, 113, 133, 0.8)); }
.tl-small { color: var(--muted); font-weight: 500; margin-top: 6px; }
.tl-verdict { font-size: 2.1rem; font-weight: 800; margin: 2px 0 16px; }
.tl-real .tl-verdict { color: var(--green); text-shadow: 0 0 18px rgba(52, 211, 153, 0.55); }
.tl-fake .tl-verdict { color: var(--red); text-shadow: 0 0 18px rgba(251, 113, 133, 0.55); }
.tl-conf-row {
    display: flex; justify-content: space-between; align-items: baseline;
    font-weight: 500; color: var(--muted);
    margin: 0 4px 8px;
}
.tl-conf-row b { color: var(--text); font-size: 1.15rem; font-weight: 700; }
.tl-bar {
    height: 14px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.09);
    overflow: hidden;
}
.tl-fill { height: 100%; border-radius: 999px; }
.tl-real .tl-fill {
    background: linear-gradient(90deg, #059669, #34d399, #22d3ee);
    box-shadow: 0 0 16px rgba(52, 211, 153, 0.8);
}
.tl-fake .tl-fill {
    background: linear-gradient(90deg, #be123c, #fb7185, #f472b6);
    box-shadow: 0 0 16px rgba(251, 113, 133, 0.8);
}

.tl-note {
    margin-top: 16px;
    padding: 14px 18px;
    border-radius: 18px;
    background: var(--glass);
    border: 1px solid var(--glass-border);
    border-left: 4px solid var(--violet);
    color: var(--muted);
    font-size: 0.9rem;
    font-weight: 500;
}

/* ---------- native messages (info / warning / error) ---------- */
[data-testid="stAlert"] { border-radius: 18px; }
</style>
"""

HERO_HTML = (
    '<div class="tl-hero">'
    '<div class="tl-logo">🔍</div>'
    "<h1>TruthLens</h1>"
    "<p>Peek behind the headline ✨</p>"
    "</div>"
    '<div class="tl-chip-wrap">'
    '<span class="tl-chip">💡 A fake-news <i>style</i> detector - NOT a fact checker</span>'
    "</div>"
)


def result_card(label, confidence):
    """Build the glowing result card (HTML on ONE line so Markdown keeps it as HTML)."""
    pct = min(max(confidence, 0.0), 1.0) * 100
    if label == "REAL":
        theme, emoji = "real", "🌿"
    else:
        theme, emoji = "fake", "🚩"
    return (
        f'<div class="tl-result tl-{theme}">'
        f'<div class="tl-emoji">{emoji}</div>'
        '<div class="tl-small">Writing style looks like</div>'
        f'<div class="tl-verdict">{label} news</div>'
        '<div class="tl-conf-row"><span>Model confidence</span>'
        f"<b>{pct:.1f}%</b></div>"
        f'<div class="tl-bar"><div class="tl-fill" style="width:{pct:.1f}%"></div></div>'
        "</div>"
    )


NOTE_HTML = (
    '<div class="tl-note">🧸 This only says whether the <i>writing style</i> '
    "resembles the fake or real articles the model was trained on. "
    "It does not check whether the claims are true.</div>"
)

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model (first run only)...")
def load_model():
    """Import Person A's predictor once. The model loads on import."""
    from predictor_bert import predict, predict_proba
    return predict, predict_proba


st.markdown(HERO_HTML, unsafe_allow_html=True)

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
    "📝 Paste a news article or headline",
    height=220,
    placeholder="Paste the news text here...",
)
analyze = st.button("✨ Analyze", type="primary")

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

        st.markdown(result_card(label, confidence), unsafe_allow_html=True)
        st.markdown(NOTE_HTML, unsafe_allow_html=True)
