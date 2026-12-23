import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Prata&display=swap');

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
    --amber: #fbbf24;
    --text: #ece8ff;
    --muted: #a59fc4;
    --font-serif: 'Prata', Georgia, serif;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, textarea, input {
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
    font-family: var(--font-serif);
    font-size: 2.6rem;
    font-weight: 400;
    letter-spacing: 0.5px;
    background: linear-gradient(90deg, var(--cyan), var(--violet), var(--pink));
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.tl-hero p { margin: 6px 0 0; color: var(--muted); font-weight: 500; }

.tl-chip-wrap { text-align: center; margin-bottom: 12px; }
.tl-chip {
    display: inline-block;
    margin: 10px auto 6px;
    padding: 7px 18px;
    border-radius: 999px;
    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(139, 92, 246, 0.55);
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.25);
    color: var(--text);
    font-size: 0.83rem;
    font-weight: 600;
}

/* ---------- text box & text input ---------- */
.stTextArea label p, .stTextInput label p {
    font-weight: 700;
    color: var(--text);
    font-size: 1.02rem;
}
.stTextArea textarea, .stTextInput input {
    border-radius: 20px !important;
    border: 1px solid var(--glass-border) !important;
    background: rgba(255, 255, 255, 0.05) !important;
    color: var(--text) !important;
    padding: 14px !important;
}
.stTextArea textarea::placeholder, .stTextInput input::placeholder {
    color: var(--muted) !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.22), 0 0 24px rgba(34, 211, 238, 0.25) !important;
}
.stTextArea [data-baseweb="textarea"],
.stTextArea [data-baseweb="base-input"],
.stTextInput [data-baseweb="input"],
.stTextInput [data-baseweb="base-input"] {
    border-radius: 20px !important;
    background: transparent !important;
}

/* ---------- checkboxes ---------- */
.stCheckbox label span {
    color: var(--muted) !important;
    font-weight: 500;
    font-size: 0.92rem;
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
    margin-top: 6px;
}
.stButton > button:hover {
    transform: translateY(-2px);
    background-position: 100% 0;
    box-shadow: 0 0 34px rgba(34, 211, 238, 0.6);
    color: #ffffff;
    border: none;
}
.stButton > button:active { transform: scale(0.98); color: #ffffff; }

/* ---------- result & verdict cards ---------- */
.tl-result {
    margin-top: 18px;
    padding: 26px 22px 22px;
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
.tl-warn {
    border: 1px solid rgba(251, 191, 36, 0.6);
    box-shadow: 0 0 40px rgba(251, 191, 36, 0.22), inset 0 0 40px rgba(251, 191, 36, 0.06);
}
.tl-emoji { font-size: 52px; line-height: 1.1; }
.tl-real .tl-emoji { filter: drop-shadow(0 0 14px rgba(52, 211, 153, 0.8)); }
.tl-fake .tl-emoji { filter: drop-shadow(0 0 14px rgba(251, 113, 133, 0.8)); }
.tl-warn .tl-emoji { filter: drop-shadow(0 0 14px rgba(251, 191, 36, 0.8)); }
.tl-small { color: var(--muted); font-weight: 500; margin-top: 6px; font-size: 0.92rem; }
.tl-verdict { font-size: 2rem; font-weight: 800; margin: 2px 0 10px; }
.tl-real .tl-verdict { color: var(--green); text-shadow: 0 0 18px rgba(52, 211, 153, 0.55); }
.tl-fake .tl-verdict { color: var(--red); text-shadow: 0 0 18px rgba(251, 113, 133, 0.55); }
.tl-warn .tl-verdict { color: var(--amber); text-shadow: 0 0 18px rgba(251, 191, 36, 0.5); }
.tl-why { color: var(--text); font-size: 0.98rem; font-weight: 500; margin-top: 4px; }

.tl-conf-row {
    display: flex; justify-content: space-between; align-items: baseline;
    font-weight: 500; color: var(--muted);
    margin: 10px 4px 8px;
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

/* ---------- glass section cards ---------- */
.tl-card {
    margin-top: 16px;
    padding: 18px 20px;
    border-radius: 22px;
    background: var(--glass);
    border: 1px solid var(--glass-border);
    backdrop-filter: blur(14px);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.22);
}
.tl-card-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--cyan);
    margin-bottom: 10px;
    letter-spacing: 0.2px;
}
.tl-lime-box {
    padding: 14px 16px;
    border-radius: 16px;
    background: rgba(11, 7, 32, 0.55);
    border: 1px solid var(--glass-border);
    line-height: 1.75;
    font-size: 0.95rem;
}
.tl-item {
    padding: 8px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    font-size: 0.93rem;
}
.tl-item:last-child { border-bottom: none; padding-bottom: 0; }
.tl-item a { color: var(--cyan) !important; text-decoration: none; font-weight: 600; }
.tl-item a:hover { text-decoration: underline; color: var(--pink) !important; }

.tl-note {
    margin-top: 16px;
    padding: 14px 18px;
    border-radius: 18px;
    background: var(--glass);
    border: 1px solid var(--glass-border);
    border-left: 4px solid var(--violet);
    color: var(--muted);
    font-size: 0.88rem;
    font-weight: 500;
    line-height: 1.55;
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
    '<span class="tl-chip">💡 Web evidence + fact-check lookup + source credibility + writing style</span>'
    "</div>"
)


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def render_hero():
    st.markdown(HERO_HTML, unsafe_allow_html=True)


def verdict_card(verdict, why):
    """Glowing top verdict card combining fact-checks and web corroboration."""
    if verdict == "LIKELY TRUE":
        theme, emoji = "real", "✅"
    elif verdict == "LIKELY FALSE":
        theme, emoji = "fake", "🚨"
    else:
        theme, emoji = "warn", "⚠️"
    return (
        f'<div class="tl-result tl-{theme}">'
        f'<div class="tl-emoji">{emoji}</div>'
        '<div class="tl-small">Evidence &amp; Fact-Check Verdict</div>'
        f'<div class="tl-verdict">{verdict}</div>'
        f'<div class="tl-why">{why}</div>'
        "</div>"
    )


def style_card(label, confidence):
    """Partner's glowing writing-style card (kept on one line for Markdown HTML safety)."""
    pct = min(max(confidence, 0.0), 1.0) * 100
    if label == "REAL":
        theme, emoji = "real", "🌿"
    else:
        theme, emoji = "fake", "🚩"
    return (
        f'<div class="tl-result tl-{theme}">'
        f'<div class="tl-emoji">{emoji}</div>'
        '<div class="tl-small">1. Writing-style indicator (weak signal) — style looks like</div>'
        f'<div class="tl-verdict">{label} news</div>'
        '<div class="tl-conf-row"><span>Model confidence</span>'
        f"<b>{pct:.1f}%</b></div>"
        f'<div class="tl-bar"><div class="tl-fill" style="width:{pct:.1f}%"></div></div>'
        "</div>"
    )


def note_box(text):
    return f'<div class="tl-note">{text}</div>'