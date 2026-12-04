"""
TruthLens - combines web evidence, fact-checks, source credibility,
a writing-style indicator and LIME explanations.
Run from the project root:  python -m streamlit run app.py
"""
import os
import re
import html
from pathlib import Path

import streamlit as st

os.chdir(Path(__file__).resolve().parent)

from ui_style import apply_style, render_hero, verdict_card, style_card, note_box
from factcheck import search_factchecks
from credibility import check_credibility
from evidence import gather_evidence

st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="centered")
apply_style()


@st.cache_resource(show_spinner="Loading the model (first run only)...")
def load_model():
    from predictor_bert import predict, predict_proba
    return predict, predict_proba


FALSE_WORDS = ("false", "fake", "pants on fire", "misleading", "incorrect",
               "satire", "fabricated", "scam", "hoax", "not true")
TRUE_WORDS = ("true", "correct", "accurate", "legit")


def classify_rating(rating):
    r = (rating or "").lower()
    if any(w in r for w in FALSE_WORDS):
        return "FALSE"
    if any(w in r for w in TRUE_WORDS):
        return "TRUE"
    return "MIXED"


def clean_text(text):
    """Fix glued camel/PascalCase tokens like 'CrisisSpiceJet' and collapse whitespace."""
    fixed = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return re.sub(r"\s+", " ", fixed).strip()


def first_claim(text):
    """Extract the headline or first sentence, capped cleanly for search & NLI."""
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    first = re.split(r"(?<=[.!?])\s+", first)[0] if first else ""
    return clean_text(first)[:160]


def lime_highlight(text, predict_proba):
    """Return (highlighted_html, top_words). Positive weight = pushes toward FAKE."""
    from lime.lime_text import LimeTextExplainer
    exp = LimeTextExplainer(class_names=["FAKE", "REAL"]).explain_instance(
        text, predict_proba, num_features=12, num_samples=200, labels=(0,)
    )
    weights = dict(exp.as_list(label=0))
    top = sorted(weights.items(), key=lambda kv: -abs(kv[1]))[:8]
    biggest = max((abs(w) for w in weights.values()), default=1) or 1
    parts = []
    for tok in re.split(r"(\W+)", text):
        w = weights.get(tok)
        if w is None:
            parts.append(html.escape(tok))
            continue
        alpha = 0.28 + 0.55 * abs(w) / biggest
        colour = f"rgba(251,113,133,{alpha:.2f})" if w > 0 else f"rgba(52,211,153,{alpha:.2f})"
        parts.append(
            f'<span style="background:{colour};padding:2px 5px;border-radius:6px">'
            f"{html.escape(tok)}</span>"
        )
    return "".join(parts), top


def combine(fc_results, evidence, recent_only=False):
    """Verdict from fact-checks first, then web corroboration. Style never decides."""
    ratings = [classify_rating(r.get("rating", "")) for r in (fc_results or [])]
    if "FALSE" in ratings and "TRUE" not in ratings:
        return "LIKELY FALSE", "Fact-checkers have rated this claim false or misleading."
    if "TRUE" in ratings and "FALSE" not in ratings:
        return "LIKELY TRUE", "Fact-checkers have rated this claim true."
    if ratings:
        return "MIXED / DISPUTED", "Fact-checkers gave mixed or conflicting ratings."

    def is_high(cred_val):
        return str(cred_val).upper() == "HIGH"

    def is_not_low(cred_val):
        return str(cred_val).upper() != "LOW"

    sup = {e["domain"] for e in evidence if e.get("stance") == "supports" and is_not_low(e.get("cred"))}
    sup_high = {e["domain"] for e in evidence if e.get("stance") == "supports" and is_high(e.get("cred"))}
    con = {e["domain"] for e in evidence if e.get("stance") == "contradicts" and is_not_low(e.get("cred"))}
    con_high = {e["domain"] for e in evidence if e.get("stance") == "contradicts" and is_high(e.get("cred"))}

    if len(con_high) >= 2 and len(con) > len(sup):
        return "LIKELY FALSE", f"Strongly contradicted by {len(con_high)} reliable sources."

    if sup_high and len(sup) >= 2:
        return "LIKELY TRUE", f"Widely reported by {len(sup)} independent sources, including a reliable one."

    if recent_only and sup_high:
        return "PARTIALLY CORROBORATED", (
            f"Reported by {', '.join(sorted(sup_high))}, though fewer than two "
            "independent outlets matched in recent results."
        )

    return "UNVERIFIED", "Not enough reliable corroborating coverage was found."


# ---------------------------------------------------------------- UI
render_hero()

try:
    predict, predict_proba = load_model()
except Exception as err:
    st.error("The model could not be loaded. Put `models/distilbert_fakenews/` "
             "next to app.py and restart.")
    with st.expander("Technical details"):
        st.code(f"{type(err).__name__}: {err}")
    st.stop()

st.markdown(
    note_box("💡 <b>Tip:</b> Put the headline on the first line (or leave a blank line before the body) for best search accuracy."),
    unsafe_allow_html=True,
)
st.write("")

text = st.text_area(
    "📝 Paste a news article or headline",
    height=210,
    placeholder="Paste headline on line 1, then optional article body...",
)
url = st.text_input("🔗 Source URL (optional)", placeholder="https://example.com/article")

col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    recent_only = st.checkbox("Prioritize recent / breaking news", value=False)
with col_opt2:
    show_scores = st.checkbox("Show similarity & NLI scores (demo)", value=False)

if st.button("✨ Analyze", type="primary"):
    clean = clean_text(text)
    claim = first_claim(text)

    if not clean:
        st.warning("Please paste some text first.")
        st.stop()

    if len(clean.split()) < 15:
        st.info("Very short text: the style indicator will be unreliable.")
    if len(clean.split()) > 100:
        st.info("The style model reads only roughly the first 100 words.")

    with st.spinner("Analysing and searching the web..."):
        pred = predict(clean)
        fc = search_factchecks(claim)
        cred = check_credibility(url)
        try:
            evidence = gather_evidence(claim, recent_only=recent_only)
        except TypeError:
            evidence = gather_evidence(claim)

    # 1. Writing-style indicator (1st) + LIME
    st.markdown(style_card(pred["label"], pred["confidence"]), unsafe_allow_html=True)

    with st.spinner("Computing word highlights..."):
        words100 = " ".join(clean.split()[:100])
        highlighted, top = lime_highlight(words100, predict_proba)

    st.markdown(
        f'<div class="tl-card">'
        f'<div class="tl-card-title">🔎 Word-Level Style Influence (LIME)</div>'
        f'<div class="tl-lime-box">{highlighted}</div>'
        f'<div style="color:var(--muted);font-size:0.84rem;margin-top:10px">'
        f'Pink/red highlights pushed the style score toward <b>FAKE</b>; green highlights pushed toward <b>REAL</b>.'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # 2. Web evidence (2nd)
    labels = {
        "supports": "✅ Reports the same story",
        "contradicts": "❌ Strongly contradicts",
        "unrelated": "➖ Not about this claim",
        "unclear": "➖ Unclear match",
    }
    if not evidence:
        ev_body = '<div style="color:var(--muted)">No web results found, or search is unavailable.</div>'
    else:
        ev_items = []
        for e in evidence:
            stance = e.get("stance", "unclear")
            extra = ""
            if show_scores:
                sim_val = html.escape(str(e.get("similarity", "n/a")))
                contra_val = html.escape(str(e.get("contradiction", "n/a")))
                extra = f' <span style="color:var(--muted)"><i>(sim: {sim_val}, contra: {contra_val})</i></span>'
            title = html.escape(str(e.get("title") or e.get("url") or "Link"))
            link = html.escape(str(e.get("url") or "#"), quote=True)
            domain = html.escape(str(e.get("domain", "unknown")))
            cred_lbl = html.escape(str(e.get("cred", "unknown")).title())
            ev_items.append(
                f'<div class="tl-item">{labels.get(stance, "➖")} · <b>{domain}</b> '
                f'({cred_lbl}): <a href="{link}" target="_blank">{title}</a>{extra}</div>'
            )
        ev_body = "".join(ev_items)

    st.markdown(
        f'<div class="tl-card"><div class="tl-card-title">2. 🌐 Web Evidence</div>{ev_body}</div>',
        unsafe_allow_html=True,
    )

    # 3. Source credibility (3rd)
    if cred is None:
        cred_body = '<div style="color:var(--muted)">No URL given.</div>'
    else:
        c_dom = html.escape(str(cred.get("domain", "")))
        c_rat = html.escape(str(cred.get("rating", "")))
        c_note = html.escape(str(cred.get("note", "")))
        cred_body = f'<div><b>{c_dom}</b>: {c_rat}. <span style="color:var(--muted)">{c_note}</span></div>'

    st.markdown(
        f'<div class="tl-card"><div class="tl-card-title">3. 🛡️ Source Credibility</div>{cred_body}</div>',
        unsafe_allow_html=True,
    )

    # 4. Fact-check results — ONLY show when matching fact-checks exist
    fc_results = fc.get("results") or []
    if fc_results:
        fc_items = []
        for r in fc_results:
            rating = html.escape(str(r.get("rating") or "No rating"))
            pub = html.escape(str(r.get("publisher") or "Unknown"))
            r_title = html.escape(str(r.get("title") or r.get("url") or "Link"))
            r_url = html.escape(str(r.get("url") or "#"), quote=True)
            fc_items.append(
                f'<div class="tl-item">• <b>{rating}</b> by {pub}: '
                f'<a href="{r_url}" target="_blank">{r_title}</a></div>'
            )
        st.markdown(
            f'<div class="tl-card"><div class="tl-card-title">4. Fact-Check Results</div>{"".join(fc_items)}</div>',
            unsafe_allow_html=True,
        )

    # 5. Evidence & Fact-Check Verdict — ONLY show when verified / corroborated / disputed (hide when UNVERIFIED)
    verdict, why = combine(fc_results, evidence, recent_only=recent_only)
    if verdict != "UNVERIFIED":
        st.markdown(verdict_card(html.escape(verdict), html.escape(why)), unsafe_allow_html=True)

    st.markdown(
        note_box(
            "🧸 <b>Limitations:</b> The style model scored 95–99% on ISOT but only about 54% "
            "on LIAR short claims, and it does not affect the evidence verdict. Several outlets "
            "repeating a claim is not proof that it is true."
        ),
        unsafe_allow_html=True,
    )
