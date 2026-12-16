"""TruthLens - Streamlit front end.

Uses the shared interface from predictor_bert.py (DistilBERT) and falls back
to predictor.py (Logistic Regression) if the BERT model folder is missing.
"""
import html
import re
import textwrap

import streamlit as st
import streamlit.components.v1 as components
from lime.lime_text import LimeTextExplainer

try:
    from predictor_bert import predict, predict_proba
    MODEL = "DistilBERT"
except Exception:
    from predictor import predict, predict_proba
    MODEL = "Logistic Regression"

try:
    from credibility import check_credibility, get_domain
except Exception:
    check_credibility = None
    get_domain = lambda u: u


# ISOT accuracy, LIAR (unseen data) accuracy - from our own evaluation
STATS = {"DistilBERT": ("99.65%", "54.2%"),
         "Logistic Regression": ("98.3%", "46.5%")}

st.set_page_config(page_title="TruthLens", page_icon="🔎", layout="wide")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Hind:wght@300;400;500;600&display=swap');

:root{
  --ink:#070d1a; --deep:#0c1830; --paper:#efe4cf; --mist:#9fb0cf;
  --fake:#ef5b52; --real:#3fc1a5;
  --glass:rgba(255,255,255,.06); --line:rgba(255,255,255,.13);
}
html, body, [class*="css"], .stApp { font-family:'Hind',sans-serif; color:#e8edf8; }
.stApp { background:var(--ink); }
.stApp::before{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background:
    radial-gradient(55% 45% at 15% 10%, rgba(52,92,200,.38), transparent 65%),
    radial-gradient(45% 40% at 90% 18%, rgba(239,91,82,.16), transparent 65%),
    radial-gradient(60% 50% at 70% 100%, rgba(63,193,165,.16), transparent 65%);
}
#MainMenu, footer { visibility:hidden; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { position:relative; z-index:1; max-width:1080px; padding-top:1.4rem; }
section[data-testid="stSidebar"]{
  background:rgba(8,14,32,.82); backdrop-filter:blur(16px);
  border-right:1px solid var(--line);
}

/* top pill */
.nav{ display:flex; justify-content:center; margin:.2rem 0 2.4rem; }
.pill{
  display:flex; align-items:center; gap:.3rem; padding:.4rem .45rem .4rem 1.3rem;
  border-radius:999px; background:var(--glass); border:1px solid var(--line);
  backdrop-filter:blur(14px);
}
.logo{ font-family:'Bebas Neue'; font-size:1.3rem; letter-spacing:.1em; margin-right:1.1rem; }
.logo b{ font-weight:400; color:var(--paper); }
.pill a, .pill span{
  font-size:.86rem; color:#c8d3ee; padding:.45rem 1rem; border-radius:999px; text-decoration:none;
}
.pill span{ background:var(--paper); color:#1c1708; font-weight:600; }

/* hero */
.hero{
  font-family:'Bebas Neue'; text-align:center; font-weight:400;
  font-size:clamp(2.9rem,8.4vw,6.4rem); line-height:.94; letter-spacing:.015em;
  margin:0 0 1rem; animation:rise .9s ease both;
}
.hero i{ font-style:normal; color:var(--paper); }
.sub{ text-align:center; max-width:610px; margin:0 auto 1rem; color:var(--mist); line-height:1.65; }

/* text box + buttons */
.stTextArea textarea{
  background:rgba(255,255,255,.05)!important; color:#fff!important;
  border:1px solid var(--line)!important; border-radius:18px!important;
  padding:1rem 1.15rem!important; font-size:1.02rem!important; line-height:1.6!important;
  transition:border-color .25s, box-shadow .25s;
}
.stTextArea textarea:focus{
  border-color:var(--paper)!important; box-shadow:0 0 0 4px rgba(239,228,207,.14)!important;
}
.stButton > button{
  border-radius:999px; border:1px solid var(--line); background:var(--glass); color:#e8edf8;
  padding:.5rem 1.2rem; transition:transform .2s, border-color .2s, background .2s;
}
.stButton > button:hover{ transform:translateY(-2px); border-color:var(--paper); color:#fff; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"]{
  background:var(--paper); color:#1c1708; border:none; font-weight:600; padding:.6rem 1.8rem;
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover{
  background:#f8eed9; color:#1c1708;
}
.hint{ color:var(--mist); font-size:.9rem; margin:.4rem 0 .5rem; }

/* result */
@property --num{ syntax:'<integer>'; initial-value:0; inherits:false; }
@keyframes rise{ from{ opacity:0; transform:translateY(18px);} to{ opacity:1; transform:none;} }
@keyframes fill{ to{ stroke-dashoffset:var(--off); } }
@keyframes count{ to{ --num:var(--target); } }
@keyframes grow{ to{ width:var(--w); } }

.result{
  display:grid; grid-template-columns:160px 1fr; gap:1.8rem; align-items:center;
  padding:1.7rem 2rem; margin-top:1.2rem; border-radius:26px;
  background:var(--glass); border:1px solid var(--line); backdrop-filter:blur(14px);
  animation:rise .6s ease both;
}
.dial{ position:relative; width:150px; height:150px; }
.dial svg{ transform:rotate(-90deg); }
.dial circle{ fill:none; stroke-width:9; }
.dial .trk{ stroke:rgba(255,255,255,.1); }
.dial .bar{ stroke-linecap:round; stroke-dasharray:339.3; stroke-dashoffset:339.3;
  animation:fill 1.3s .15s cubic-bezier(.2,.8,.2,1) forwards; }
.result.fake .bar{ stroke:var(--fake); } .result.real .bar{ stroke:var(--real); }
.count{
  position:absolute; inset:0; display:grid; place-items:center;
  font-family:'Bebas Neue'; font-size:2.5rem;
  counter-reset:num var(--num); animation:count 1.3s .15s cubic-bezier(.2,.8,.2,1) forwards;
}
.count::after{ content:counter(num) "%"; }
.verdict{ font-family:'Bebas Neue'; font-size:3.8rem; line-height:1; letter-spacing:.04em; }
.result.fake .verdict{ color:var(--fake); } .result.real .verdict{ color:var(--real); }
.note{ margin:.3rem 0 1rem; color:var(--mist); }
.row{ display:flex; justify-content:space-between; font-size:.88rem; color:#c8d3ee; }
.meter{ height:7px; border-radius:99px; background:rgba(255,255,255,.08); overflow:hidden; margin:.3rem 0 .8rem; }
.meter i{ display:block; height:100%; width:0; border-radius:99px; animation:grow 1.1s .25s ease-out forwards; }
.meter .f{ background:var(--fake); } .meter .r{ background:var(--real); }

/* explanation */
.section{ font-family:'Bebas Neue'; font-size:1.9rem; letter-spacing:.04em; margin:2rem 0 .2rem; }
.legend{ color:var(--mist); font-size:.9rem; margin-bottom:.8rem; }
.legend b{ padding:.05rem .5rem; border-radius:6px; font-weight:500; color:#fff; }
.legend .f{ background:rgba(239,91,82,.55); } .legend .r{ background:rgba(63,193,165,.5); }
.mark{
  padding:1.1rem 1.3rem; border-radius:18px; line-height:2.05; font-size:1.05rem;
  background:rgba(255,255,255,.04); border:1px solid var(--line);
}
.mark mark{ color:#fff; border-radius:6px; padding:0 .2em; }
.chips{ display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.9rem; }
.chip{ font-size:.85rem; padding:.28rem .8rem; border-radius:999px; border:1px solid var(--line); }
.chip.f{ background:rgba(239,91,82,.16); } .chip.r{ background:rgba(63,193,165,.15); }

/* sidebar */
.side-h{ font-family:'Bebas Neue'; font-size:1.5rem; letter-spacing:.05em; margin:.2rem 0 .6rem; }
.facts{ border:1px solid var(--line); border-radius:16px; padding:.9rem 1rem; background:var(--glass); margin:1rem 0; }
.facts p{ margin:.2rem 0; font-size:.9rem; color:#c8d3ee; }
.facts strong{ color:var(--paper); }
.hist{ font-size:.85rem; color:#c8d3ee; padding:.45rem .1rem; border-bottom:1px solid var(--line); }
.hist b.fake{ color:var(--fake); } .hist b.real{ color:var(--real); }

/* how it works */
.how{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:.6rem; }
.step{ padding:1.1rem 1.2rem; border-radius:18px; background:var(--glass); border:1px solid var(--line); }
.step b{ font-family:'Bebas Neue'; font-size:2rem; color:var(--paper); font-weight:400; }
.step p{ margin:.2rem 0 0; color:#c8d3ee; font-size:.95rem; line-height:1.55; }
.foot{ margin:2.2rem 0 1rem; text-align:center; color:var(--mist); font-size:.85rem; }


/* tabs */
.stTabs [data-baseweb="tab-list"]{ gap:.45rem; border-bottom:none; margin-top:.6rem; }
.stTabs button[data-baseweb="tab"]{
  border-radius:999px; background:var(--glass); border:1px solid var(--line);
  padding:.45rem 1.3rem; color:#c8d3ee; height:auto;
}
.stTabs button[aria-selected="true"]{ background:var(--paper); color:#1c1708; font-weight:600; }
.stTabs div[data-baseweb="tab-highlight"], .stTabs div[data-baseweb="tab-border"]{ display:none; }

/* three signals strip */
.signals{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:1.4rem; animation:rise .6s ease both; }
.sig{ padding:1.1rem 1.3rem; border-radius:20px; background:var(--glass); border:1px solid var(--line); backdrop-filter:blur(14px); }
.sig-h{ color:var(--mist); font-size:.9rem; }
.sig-v{ font-family:'Bebas Neue'; font-size:2.5rem; line-height:1.1; letter-spacing:.04em; }
.sig-s{ color:#c8d3ee; font-size:.9rem; }
.good{ color:var(--real); } .bad{ color:var(--fake); } .mid{ color:#e0b457; } .off{ color:#7f8cab; }
.agree{ margin-top:.9rem; color:var(--mist); font-size:.92rem; text-align:center; }

/* web evidence */
.evsum{ display:flex; gap:.6rem; flex-wrap:wrap; margin:.9rem 0 .4rem; }
.ev{ padding:1.1rem 1.3rem; border-radius:20px; background:var(--glass); border:1px solid var(--line);
     border-left:4px solid #7f8cab; margin-bottom:.8rem; }
.ev.sup{ border-left-color:var(--real); } .ev.con{ border-left-color:var(--fake); }
.ev-top{ display:flex; justify-content:space-between; gap:.6rem; flex-wrap:wrap; margin-bottom:.4rem; }
.stance{ font-size:.8rem; font-weight:600; padding:.15rem .7rem; border-radius:999px; background:rgba(255,255,255,.08); }
.stance.sup{ background:rgba(63,193,165,.2); color:var(--real); }
.stance.con{ background:rgba(239,91,82,.2); color:var(--fake); }
.trust{ font-size:.8rem; color:var(--mist); }
.trust.HIGH{ color:var(--real); } .trust.LOW{ color:var(--fake); }
.ev-title{ font-size:1.08rem; font-weight:600; color:#fff!important; text-decoration:none; line-height:1.4; }
.ev-title:hover{ text-decoration:underline; }
.ev-url{ font-size:.8rem; color:var(--mist); margin:.15rem 0 .4rem; word-break:break-all; }
.ev-snip{ margin:0; color:#c8d3ee; font-size:.93rem; line-height:1.6; }
.empty{ padding:1.4rem 1.5rem; border-radius:20px; border:1px dashed var(--line); color:var(--mist); line-height:1.6; margin-top:.9rem; }

/* source credibility */
.srcbox{ padding:1.8rem 2rem; margin-top:.9rem; border-radius:26px; background:var(--glass); border:1px solid var(--line);
         backdrop-filter:blur(14px); animation:rise .6s ease both; }
.domain{ color:var(--mist); font-size:1rem; word-break:break-all; }
.rating{ font-family:'Bebas Neue'; font-size:3.6rem; line-height:1.05; letter-spacing:.04em; margin:.1rem 0 1rem; }
.scale{ position:relative; height:8px; border-radius:99px; background:linear-gradient(90deg,var(--fake),#7f8cab,var(--real)); }
.scale .dot{ position:absolute; top:50%; left:50%; width:20px; height:20px; border-radius:50%; background:#fff;
             border:4px solid var(--ink); transform:translate(-50%,-50%); animation:slide 1s .2s cubic-bezier(.2,.8,.2,1) forwards; }
@keyframes slide{ to{ left:var(--pos); } }
.scale-lbl{ display:flex; justify-content:space-between; color:var(--mist); font-size:.82rem; margin:.5rem 0 1rem; }
.srcbox p{ margin:0; color:#c8d3ee; line-height:1.6; }

@media (max-width:760px){ .signals{ grid-template-columns:1fr; } }

@media (max-width:760px){
  .result{ grid-template-columns:1fr; justify-items:center; text-align:center; }
  .how{ grid-template-columns:1fr; }
  .pill a{ display:none; }
}
@media (prefers-reduced-motion:reduce){
  *{ animation-duration:.01ms!important; animation-delay:0s!important; }
}
</style>
"""

CAROUSEL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hind:wght@400;500;600&display=swap');
html,body{ margin:0; background:transparent; overflow:hidden; font-family:'Hind',sans-serif; }
.scene{
  height:340px; display:flex; align-items:center; justify-content:center; perspective:1500px;
  -webkit-mask-image:linear-gradient(90deg,transparent,#000 14%,#000 86%,transparent);
          mask-image:linear-gradient(90deg,transparent,#000 14%,#000 86%,transparent);
}
.ring{
  position:relative; width:230px; height:262px; transform-style:preserve-3d;
  animation:spin 42s linear infinite;
}
.scene:hover .ring{ animation-play-state:paused; }
@keyframes spin{ to{ transform:rotateY(-360deg); } }
.card{
  position:absolute; inset:0; padding:20px 20px 18px; border-radius:22px; color:#fff;
  display:flex; flex-direction:column; justify-content:space-between;
  border:1px solid rgba(255,255,255,.2); box-shadow:0 26px 50px rgba(0,0,0,.5);
  backface-visibility:hidden;
  transform:rotateY(calc(var(--i) * 60deg)) translateZ(290px);
}
.tag{ font-size:.74rem; color:rgba(255,255,255,.72); font-style:italic; }
.head{ font-size:1.18rem; line-height:1.4; font-weight:600; }
.src{ font-size:.78rem; color:rgba(255,255,255,.6); border-top:1px solid rgba(255,255,255,.18); padding-top:.6rem; }
@media (prefers-reduced-motion:reduce){ .ring{ animation:none; } }
</style>
"""

CARDS = [
    ("Forwarded many times", "Doctors hate this one trick that cures everything overnight", "Health message",
     "linear-gradient(160deg,#7a2a35,#1b0d16)"),
    ("Newswire", "Central bank keeps interest rates unchanged, officials say", "Economy report",
     "linear-gradient(160deg,#1f4f8f,#0b1630)"),
    ("Forwarded many times", "Secret order will cancel the next election, insiders reveal", "Politics message",
     "linear-gradient(160deg,#5b2d6e,#150e24)"),
    ("Newswire", "Government announces new budget for rural roads", "Policy report",
     "linear-gradient(160deg,#1b6a66,#0a1d24)"),
    ("Forwarded many times", "Scientists confirm the earth is flat, governments hiding it", "Science message",
     "linear-gradient(160deg,#8a5a1f,#1d130a)"),
    ("Newswire", "Health ministry issues advisory ahead of the flu season", "Health report",
     "linear-gradient(160deg,#2c5aa0,#0c1a38)"),
]

EXAMPLES = {
    "Clickbait claim": "SHOCKING: Doctors hate this one trick that cures everything overnight!",
    "Wire-style report": "The central bank kept interest rates unchanged on Wednesday, officials said.",
    "Conspiracy claim": "Obama signs secret order to cancel the next election, insiders reveal",
    "Policy news": "Government announces new budget for rural roads and village connectivity.",
}


def md(markup):
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def load_example(text):
    st.session_state.text = text


def safe_url(u):
    u = str(u or "").strip()
    return u if u.lower().startswith(("http://", "https://")) else ""


def one_line(x, n=240):
    x = " ".join(str(x or "").split())
    return x if len(x) <= n else x[:n].rstrip() + "..."


# ---------- connecting evidence.py and factcheck.py ----------
def stance_of(raw):
    """evidence.py gives 'supports' / 'contradicts' / 'unclear'."""
    r = str(raw or "").lower()
    if "contradict" in r:
        return "CONTRADICTS"
    if "support" in r:
        return "SUPPORTS"
    return "UNCLEAR"


def rating_stance(rating):
    """Turns a fact-checker's rating ('False', 'Half true'...) into a colour."""
    r = str(rating or "").lower()
    if any(k in r for k in ("mixed", "mixture", "partly", "half", "unproven", "unclear",
                            "context", "outdated", "unverified")):
        return "UNCLEAR"
    if any(k in r for k in ("false", "fake", "not true", "incorrect", "hoax", "misleading", "pants",
                            "fabricat", "scam", "satire", "no evidence", "wrong", "unsupported")):
        return "CONTRADICTS"
    if any(k in r for k in ("true", "correct", "accurate")):
        return "SUPPORTS"
    return "UNCLEAR"


def normalize_news(raw):
    items = []
    for it in raw or []:
        url = safe_url(it.get("url"))
        cred = str(it.get("cred") or "").upper()
        items.append({
            "url": url,
            "title": one_line(it.get("title") or url or "Untitled source", 160),
            "source": one_line(it.get("domain") or (get_domain(url) if url else ""), 60),
            "stance": stance_of(it.get("stance")),
            "snippet": one_line(it.get("snippet")),
            "trust": cred if cred in ("HIGH", "LOW") else "",
            "sim": it.get("similarity"),
        })
    return items


def normalize_factchecks(raw):
    items = []
    for it in raw or []:
        items.append({
            "url": safe_url(it.get("url")),
            "title": one_line(it.get("title") or "Fact-check", 160),
            "publisher": one_line(it.get("publisher") or "Fact-checker", 60),
            "rating": one_line(it.get("rating") or "No rating", 40),
            "claim": one_line(it.get("claim"), 200),
            "claimant": one_line(it.get("claimant"), 60),
            "stance": rating_stance(it.get("rating")),
        })
    return items


def run_checks(text, url, use_lime, n_words, n_samples, use_evidence, recent_only):
    """Runs the checks and returns one dict that is kept in session_state."""
    out = {"text": text, "url": url}
    with st.spinner("Reading the wording..."):
        res = predict(text)
    out.update(label=res["label"], conf=res["confidence"],
               fake_p=res["probs"]["FAKE"], real_p=res["probs"]["REAL"])

    out["lime"] = None
    if use_lime:
        with st.spinner("Finding the words that mattered..."):
            exp = LimeTextExplainer(class_names=["FAKE", "REAL"]).explain_instance(
                text, predict_proba, num_features=n_words, num_samples=n_samples)
        # LIME explains class 1 (REAL): positive weight = pushes toward REAL
        out["lime"] = exp.as_list()

    out["news"] = {"status": "off", "items": [], "error": ""}
    out["fc"] = {"status": "off", "items": [], "error": ""}
    if use_evidence:
        # news coverage (evidence.py loads two small models the first time)
        try:
            with st.spinner("Loading the evidence models (the first time takes a minute)..."):
                import evidence
        except Exception as e:
            out["news"] = {"status": "missing", "items": [], "error": repr(e)}
        else:
            try:
                with st.spinner("Searching the news..."):
                    items = normalize_news(evidence.gather_evidence(text, recent_only=recent_only))
                out["news"] = {"status": "ok", "items": items, "error": ""}
            except Exception as e:
                out["news"] = {"status": "error", "items": [], "error": repr(e)}
        # published fact-checks (Google Fact Check Tools)
        try:
            import factcheck
        except Exception as e:
            out["fc"] = {"status": "missing", "items": [], "error": repr(e)}
        else:
            with st.spinner("Looking for published fact-checks..."):
                try:
                    resp = factcheck.search_factchecks(text)
                    if resp.get("error"):
                        key_missing = "key" in str(resp["error"]).lower() and "not set" in str(resp["error"]).lower()
                        out["fc"] = {"status": "nokey" if key_missing else "error", "items": [],
                                     "error": str(resp["error"])}
                    else:
                        out["fc"] = {"status": "ok", "items": normalize_factchecks(resp.get("results")),
                                     "error": ""}
                except Exception as e:
                    out["fc"] = {"status": "error", "items": [], "error": repr(e)}

    out["cred"] = check_credibility(url) if (url and check_credibility) else None
    return out


# ---------- renderers ----------
def render_signals(r):
    label, pct = r["label"], round(r["conf"] * 100)
    w_cls = "bad" if label == "FAKE" else "good"
    news, fc = r["news"], r["fc"]
    n_items = news["items"] if news["status"] == "ok" else []
    f_items = fc["items"] if fc["status"] == "ok" else []
    if news["status"] == "off":
        e_val, e_cls, e_sub = "Not checked", "off", "switched off in settings"
    elif not n_items and not f_items:
        if news["status"] in ("missing", "error") and fc["status"] in ("missing", "error", "nokey"):
            e_val, e_cls, e_sub = "Not checked", "off", "the search did not run"
        else:
            e_val, e_cls, e_sub = "No sources", "off", "nothing matched this text"
    else:
        sup = sum(i["stance"] == "SUPPORTS" for i in n_items + f_items)
        con = sum(i["stance"] == "CONTRADICTS" for i in n_items + f_items)
        e_val = f"{sup} for, {con} against"
        e_cls = "good" if sup > con else "bad" if con > sup else "mid"
        e_sub = f"{len(n_items)} articles, {len(f_items)} fact-checks"
    c = r["cred"]
    if c:
        s_val = {"HIGH": "Reliable", "LOW": "Unreliable", "UNKNOWN": "Not listed"}[c["rating"]]
        s_cls = {"HIGH": "good", "LOW": "bad", "UNKNOWN": "mid"}[c["rating"]]
        s_sub = html.escape(c["domain"])
    else:
        s_val, s_cls, s_sub = "No link", "off", "paste the article link to check"
    md(f"""
    <div class="signals">
    <div class="sig"><div class="sig-h">Wording check</div><div class="sig-v {w_cls}">{label}</div><div class="sig-s">{pct}% confident</div></div>
    <div class="sig"><div class="sig-h">Web evidence</div><div class="sig-v {e_cls}">{e_val}</div><div class="sig-s">{e_sub}</div></div>
    <div class="sig"><div class="sig-h">Source check</div><div class="sig-v {s_cls}">{s_val}</div><div class="sig-s">{s_sub}</div></div>
    </div>
    <div class="agree">The three checks can disagree. Read each tab before you decide.</div>
    """)


def render_wording(r):
    label, conf = r["label"], r["conf"]
    fake_p, real_p = r["fake_p"], r["real_p"]
    pct, off = round(conf * 100), 339.3 * (1 - conf)
    if conf < 0.65:
        note = "Low confidence. The wording is mixed, so treat this as a weak signal."
    elif label == "FAKE":
        note = "The wording matches patterns often seen in fake news."
    else:
        note = "The wording matches patterns often seen in real news reporting."
    md(f"""
    <div class="result {label.lower()}">
    <div class="dial">
    <svg viewBox="0 0 120 120" width="150" height="150">
    <circle class="trk" cx="60" cy="60" r="54"/>
    <circle class="bar" cx="60" cy="60" r="54" style="--off:{off:.1f}"/>
    </svg>
    <div class="count" style="--target:{pct}"></div>
    </div>
    <div class="read">
    <div class="verdict">{label}</div>
    <p class="note">{note}</p>
    <div class="row"><span>Fake</span><span>{fake_p:.0%}</span></div>
    <div class="meter"><i class="f" style="--w:{fake_p * 100:.1f}%"></i></div>
    <div class="row"><span>Real</span><span>{real_p:.0%}</span></div>
    <div class="meter"><i class="r" style="--w:{real_p * 100:.1f}%"></i></div>
    </div>
    </div>
    """)
    if r["lime"] is None:
        return
    pairs = r["lime"]
    weights = {w.lower(): v for w, v in pairs}
    top = max((abs(v) for v in weights.values()), default=1) or 1
    parts = []
    for piece in re.split(r"(\W+)", r["text"]):
        v = weights.get(piece.lower())
        if v is None:
            parts.append(html.escape(piece))
        else:
            rgb = "63,193,165" if v > 0 else "239,91,82"
            parts.append(f'<mark style="background:rgba({rgb},{0.22 + 0.55 * abs(v) / top:.2f})">'
                         f'{html.escape(piece)}</mark>')
    body = "".join(parts).replace("\n", "<br>")
    chips = "".join(
        f'<span class="chip {"r" if v > 0 else "f"}">{html.escape(w)} {"+" if v > 0 else "-"}{abs(v):.2f}</span>'
        for w, v in sorted(pairs, key=lambda x: -abs(x[1])))
    md(f"""
    <div class="section">Words that tipped the call</div>
    <div class="legend"><b class="f">red</b> pushes toward fake, <b class="r">green</b> pushes toward real</div>
    <div class="mark">{body}</div>
    <div class="chips">{chips}</div>
    """)


def note_box(text):
    md(f'<div class="empty">{text}</div>')


def render_evidence(r):
    news, fc = r["news"], r["fc"]
    if news["status"] == "off":
        note_box("Web evidence is switched off. Turn it on in the settings and check again.")
        return

    # ---- published fact-checks ----
    md('<div class="section">Published fact-checks</div>')
    if fc["status"] == "ok" and fc["items"]:
        md('<div class="legend">Professional fact-checkers have already reviewed a similar claim. '
           'Read the claim they reviewed, because it may not be exactly your text.</div>')
        for it in fc["items"]:
            cls = {"SUPPORTS": "sup", "CONTRADICTS": "con", "UNCLEAR": "unc"}[it["stance"]]
            title = html.escape(it["title"])
            link = (f'<a class="ev-title" href="{html.escape(it["url"])}" target="_blank" '
                    f'rel="noopener noreferrer">{title}</a>' if it["url"] else f'<span class="ev-title">{title}</span>')
            url_line = f'<div class="ev-url">{html.escape(it["url"])}</div>' if it["url"] else ""
            by = f' (said by {html.escape(it["claimant"])})' if it["claimant"] else ""
            claim = f'<p class="ev-snip">Claim reviewed: {html.escape(it["claim"])}{by}</p>' if it["claim"] else ""
            md(f'<div class="ev {cls}"><div class="ev-top"><span class="stance {cls}">Rated {html.escape(it["rating"])}</span>'
               f'<span class="trust">{html.escape(it["publisher"])}</span></div>{link}{url_line}{claim}</div>')
    elif fc["status"] == "ok":
        note_box("No published fact-check matches this text yet. That alone does not mean the claim is true.")
    elif fc["status"] == "nokey":
        note_box("Fact-check lookup needs a GOOGLE_FACTCHECK_API_KEY in your .env file.")
    else:
        note_box("The fact-check lookup did not run. Check your internet connection and API key, then try again.")
        if fc["error"]:
            with st.expander("Fact-check error details"):
                st.code(fc["error"])

    # ---- news coverage ----
    md('<div class="section">News coverage</div>')
    if news["status"] == "missing":
        note_box("The evidence models could not load, so the news search did not run. "
                 "Install the evidence requirements (see the notes) and restart the app.")
        with st.expander("Error details"):
            st.code(news["error"])
        return
    if news["status"] == "error":
        note_box("The news search failed. Check your internet connection and API keys, then check again.")
        with st.expander("Error details"):
            st.code(news["error"])
        return
    items = news["items"]
    if not items:
        note_box("No matching coverage was found. That alone does not mean the claim is false. "
                 "It may be too new or too local. You can also turn off 'Recent news only' in the settings.")
        return
    names = {"SUPPORTS": ("sup", "Supports"), "CONTRADICTS": ("con", "Contradicts"), "UNCLEAR": ("unc", "Unclear")}
    n = {k: sum(i["stance"] == k for i in items) for k in names}
    md(f"""
    <div class="legend">Supports means a closely related report that does not contradict the text.
    Unclear means the topic is too different to compare. Stances are judged automatically and can be wrong,
    so open the links and read them.</div>
    <div class="evsum">
    <span class="chip r">{n["SUPPORTS"]} support</span>
    <span class="chip f">{n["CONTRADICTS"]} contradict</span>
    <span class="chip">{n["UNCLEAR"]} unclear</span>
    </div>
    """)
    pick = st.radio("Show", ["All", "Supports", "Contradicts", "Unclear"], horizontal=True,
                    key="ev_filter", label_visibility="collapsed")
    trust_txt = {"HIGH": "Reliable source", "LOW": "Unreliable source"}
    for it in items:
        cls, word = names[it["stance"]]
        if pick != "All" and pick != word:
            continue
        title = html.escape(it["title"])
        link = (f'<a class="ev-title" href="{html.escape(it["url"])}" target="_blank" rel="noopener noreferrer">{title}</a>'
                if it["url"] else f'<span class="ev-title">{title}</span>')
        url_line = f'<div class="ev-url">{html.escape(it["url"])}</div>' if it["url"] else ""
        trust = (f'<span class="trust {it["trust"]}">{trust_txt[it["trust"]]}</span>'
                 if it["trust"] in trust_txt else f'<span class="trust">{html.escape(it["source"])}</span>')
        snip = f'<p class="ev-snip">{html.escape(it["snippet"])}</p>' if it["snippet"] else ""
        md(f'<div class="ev {cls}"><div class="ev-top"><span class="stance {cls}">{word}</span>{trust}</div>'
           f'{link}{url_line}{snip}</div>')


def render_source(r):
    c = r["cred"]
    if not r["url"]:
        note_box("Paste the link of the article or post above and check again. "
                 "TruthLens will compare its website with a list of reliable and unreliable sources.")
        return
    if not c:
        note_box("That link could not be checked. Make sure it looks like https://example.com/story.")
        return
    word = {"HIGH": "Reliable", "LOW": "Unreliable", "UNKNOWN": "Not listed"}[c["rating"]]
    cls = {"HIGH": "good", "LOW": "bad", "UNKNOWN": "mid"}[c["rating"]]
    pos = {"HIGH": 90, "LOW": 10, "UNKNOWN": 50}[c["rating"]]
    md(f"""
    <div class="srcbox">
    <div class="domain">{html.escape(c["domain"])}</div>
    <div class="rating {cls}">{word}</div>
    <div class="scale"><i class="dot" style="--pos:{pos}%"></i></div>
    <div class="scale-lbl"><span>Unreliable</span><span>Not listed</span><span>Reliable</span></div>
    <p>{html.escape(c["note"])}</p>
    </div>
    """)
    md('<div class="legend" style="margin-top:.8rem">This is a short hand-made list. Even a reliable '
       'outlet can publish a mistake, so it is a hint and not a verdict.</div>')


# ---------------- state ----------------
for k, v in (("text", ""), ("url", ""), ("history", []), ("result", None)):
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown(STYLE, unsafe_allow_html=True)

# ---------------- sidebar ----------------
with st.sidebar:
    md('<div class="side-h">Settings</div>')
    show_lime = st.toggle("Highlight the words that tipped the call", value=True)
    use_evidence = st.toggle("Search the web for evidence", value=True)
    recent_only = st.toggle("Recent news only (last 14 days)", value=True)
    n_words = st.slider("Words to highlight", 5, 15, 10)
    n_samples = st.select_slider("Explanation depth (higher is slower)",
                                 options=[100, 200, 300, 500], value=200)
    isot, liar = STATS[MODEL]
    md(f"""
    <div class="facts">
    <p>Model: <strong>{MODEL}</strong></p>
    <p>Accuracy on ISOT news: <strong>{isot}</strong></p>
    <p>Accuracy on unseen LIAR claims: <strong>{liar}</strong></p>
    <p>Evidence: <strong>news search + Google Fact Check</strong></p>
    <p>The drop on new data is why you should treat a result as a hint, not a verdict.</p>
    </div>
    """)
    history_slot = st.container()

# ---------------- hero ----------------
md("""
<div class="nav"><div class="pill">
<div class="logo">TRUTH<b>LENS</b></div>
<a href="#how">How it works</a>
<span>Three checks, not a verdict</span>
</div></div>
<div class="hero">Check it before<br><i>you forward it</i></div>
<p class="sub">Paste a headline or a forwarded message. TruthLens reads its wording, looks for coverage
on the web and checks where it came from, so you can see all three signals in one place.</p>
""")

carousel_html = (
    CAROUSEL_CSS
    + '<div class="scene"><div class="ring">'
    + "".join(
        f'<div class="card" style="--i:{i};background:{bg}">'
        f'<div class="tag">{tag}</div><div class="head">{html.escape(head)}</div>'
        f'<div class="src">{src}</div></div>'
        for i, (tag, head, src, bg) in enumerate(CARDS)
    )
    + "</div></div>"
)
if hasattr(st, "iframe"):          # newer Streamlit
    st.iframe(carousel_html, height=350)
else:                              # older Streamlit
    components.html(carousel_html, height=350)

# ---------------- input ----------------
md('<p class="hint">Not sure what to paste? Load an example.</p>')
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, key=f"ex_{label}", on_click=load_example, args=(text,),
               use_container_width=True)

st.text_area("Headline or article", key="text", height=170, label_visibility="collapsed",
             placeholder="Paste a headline or an article here...")
st.text_input("Article link (optional)", key="url", label_visibility="collapsed",
              placeholder="Link to the article or post (optional, used for the source check)")
go = st.button("Check this text", type="primary")

if go:
    text = st.session_state.text.strip()
    if len(text) < 15:
        st.warning("Paste at least a full headline (15 characters or more) so there is something to read.")
    else:
        r = run_checks(text, st.session_state.url.strip(), show_lime, n_words, n_samples,
                       use_evidence, recent_only)
        st.session_state.result = r
        st.session_state.history.insert(0, (" ".join(text.split())[:55], r["label"], round(r["conf"] * 100)))
        st.session_state.history = st.session_state.history[:6]

# ---------------- results (kept on screen when settings change) ----------------
r = st.session_state.result
if r:
    render_signals(r)
    t1, t2, t3 = st.tabs(["Wording check", "Web evidence", "Source check"])
    with t1:
        render_wording(r)
    with t2:
        render_evidence(r)
    with t3:
        render_source(r)

# ---------------- how it works + footer ----------------
md("""
<div class="section" id="how">How it works</div>
<div class="how">
<div class="step"><b>1</b><p>Paste a headline or a forwarded message. Add the link if you have it.</p></div>
<div class="step"><b>2</b><p>The model scores the wording, a web search finds sources that support or contradict it, and the link is checked against a list of known outlets.</p></div>
<div class="step"><b>3</b><p>Compare the three signals and open the sources yourself before you share.</p></div>
</div>
<div class="foot">TruthLens detects patterns and gathers evidence. It cannot confirm whether a claim is true,
so check important claims with a fact-checking source.</div>
""")

with history_slot:
    if st.session_state.history:
        md('<div class="side-h">Recent checks</div>')
        for snippet, lab, pc in st.session_state.history:
            md(f'<div class="hist"><b class="{lab.lower()}">{lab}</b> {pc}% - {html.escape(snippet)}</div>')