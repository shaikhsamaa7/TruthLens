"""TruthLens - Streamlit front end.

Uses the shared interface from predictor_bert.py (DistilBERT) and falls back
to predictor.py (Logistic Regression) if the BERT model folder is missing.
Needs a recent Streamlit (container keys): pip install -U streamlit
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

st.set_page_config(page_title="TruthLens", page_icon="🔎", layout="wide",
                   initial_sidebar_state="collapsed")

# ======================================================================
# HERO (runs inside its own iframe so the video, fonts and scripts work)
# ======================================================================
HERO_HEIGHT = 760

HERO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>TruthLens</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;800&display=block" rel="stylesheet">
<style>
:root{
  --u: min(calc(100vw / 1280), calc(100dvh / 760));
  --ink:#ffffff; --ink-muted:#ededed; --panel:#181818; --white-btn:#fdfdfd; --btn-ink:#050505;
  --glass-fill:rgba(0,0,0,.78); --glass-line:rgba(255,255,255,.09);
  --dx:8.5; --dy:13.1;
  --e-reveal:cubic-bezier(.16,1,.3,1); --e-soft:cubic-bezier(.25,.8,.3,1);
}
@supports not (height:100dvh){ :root{ --u:min(calc(100vw / 1280), calc(100vh / 760)); } }
*{box-sizing:border-box}
html,body{height:100%;margin:0;padding:0;overflow:hidden;background:#000}
body{font-family:'Plus Jakarta Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  -webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;
  text-rendering:geometricPrecision;color:var(--ink)}

.hero{position:relative;width:100vw;height:100dvh;overflow:hidden;background:#000}
@supports not (height:100dvh){ .hero{height:100vh} }

.bg{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
  width:max(100vw, calc(100dvh * 1.6));height:max(62.5vw, 100dvh);background-color:#000}
@supports not (height:100dvh){ .bg{width:max(100vw, calc(100vh * 1.6));height:max(62.5vw, 100vh)} }
.bg-video{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;
  object-position:51% 8%;display:block;background-color:#000;pointer-events:none;
  opacity:0;transition:opacity .9s linear}
.bg-video.is-active{opacity:1}

.nav{position:absolute;top:0;left:0;right:0;height:calc(67 * var(--u));display:flex;align-items:center;
  padding-left:calc(24.5 * var(--u));padding-right:calc(50.7 * var(--u));z-index:3}
.logo{font-weight:800;font-size:calc(26 * var(--u));letter-spacing:calc(0.45 * var(--u));
  transform:translateY(calc(-2.4 * var(--u)));line-height:1;color:var(--ink);
  text-decoration:none;white-space:nowrap}
.nav-links{position:absolute;left:50%;top:50%;
  transform:translate(-50%,-50%) translateX(calc(-23 * var(--u)));
  display:flex;align-items:center;gap:calc(24.3 * var(--u));white-space:nowrap}
.nav-links a{color:var(--ink-muted);text-decoration:none;font-size:calc(11.5 * var(--u));
  font-weight:500;letter-spacing:calc(-0.15 * var(--u));line-height:1;transition:color .18s ease}
.nav-links a:hover{color:#fff}
.nav-actions{margin-left:auto;display:flex;align-items:center;gap:calc(6.8 * var(--u))}
.btn{display:inline-flex;align-items:center;justify-content:center;font-family:inherit;
  text-decoration:none;white-space:nowrap;border:0;cursor:pointer}
.btn-login{height:calc(28 * var(--u));padding:0 calc(12.9 * var(--u));border-radius:calc(14 * var(--u));
  background:var(--panel);color:#e8e8e8;font-size:calc(11.5 * var(--u));font-weight:500;
  letter-spacing:calc(-0.15 * var(--u));transition:background .18s ease,color .18s ease}
.btn-login:hover{background:#232323;color:#fff}
.btn-nav-start{height:calc(28 * var(--u));padding-left:calc(13.5 * var(--u));padding-right:calc(14.5 * var(--u));
  border-radius:calc(14 * var(--u));background:var(--white-btn);color:var(--btn-ink);
  font-size:calc(11.1 * var(--u));font-weight:500;letter-spacing:0;gap:calc(7 * var(--u));
  transition:background .18s ease}
.btn-nav-start:hover{background:#fff}
.btn-nav-start .arw{width:calc(11.5 * var(--u));height:calc(9.6 * var(--u))}
.burger{display:none;margin-left:auto;width:calc(40 * var(--u));height:calc(28 * var(--u));
  align-items:center;justify-content:center;background:var(--panel);border-radius:calc(14 * var(--u));
  border:0;cursor:pointer;padding:0}
.burger span{display:block;width:16px;height:1.5px;background:#ededed;border-radius:2px;position:relative}
.burger span::before,.burger span::after{content:"";position:absolute;left:0;width:16px;height:1.5px;
  background:#ededed;border-radius:2px}
.burger span::before{top:-5px}
.burger span::after{top:5px}
.arw{flex:0 0 auto;display:block}

.hero-inner{position:absolute;left:50%;top:50%;
  transform:translate(-50%,-50%) translate(calc(var(--dx) * var(--u)), calc(var(--dy) * var(--u)));
  width:max-content;text-align:center;z-index:2}
h1{margin:0;font-weight:500;font-size:calc(89 * var(--u));line-height:calc(90 * var(--u));
  letter-spacing:calc(-1 * var(--u));color:var(--ink)}
.ln{display:block}
.ln-i{display:block}
.sub{margin:calc(16.1 * var(--u)) 0 0;font-weight:300;font-size:calc(17.4 * var(--u));
  line-height:calc(27 * var(--u));letter-spacing:calc(-0.30 * var(--u));color:#f6f6f6}
.ctas{margin-top:calc(21.8 * var(--u));display:flex;align-items:center;justify-content:center;
  transform:translateX(calc(-0.75 * var(--u)));gap:calc(7 * var(--u))}
.btn-lg{height:calc(39 * var(--u));border-radius:calc(19.5 * var(--u));font-size:calc(13.3 * var(--u));
  font-weight:500;letter-spacing:calc(-0.3 * var(--u));gap:calc(9 * var(--u))}
.btn-primary{background:var(--white-btn);color:var(--btn-ink);padding-left:calc(18.2 * var(--u));
  padding-right:calc(19.2 * var(--u));transition:background .18s ease,transform .18s ease}
.btn-primary:hover{background:#fff}
.btn-ghost{background:var(--glass-fill);color:#d9d9d9;padding:0 calc(17.4 * var(--u));
  border:1px solid var(--glass-line);-webkit-backdrop-filter:blur(2px);backdrop-filter:blur(2px);
  transition:background .18s ease,border-color .18s ease}
.btn-ghost:hover{background:rgba(0,0,0,.66);border-color:rgba(255,255,255,.16)}
.btn-lg .arw{width:calc(13 * var(--u));height:calc(10.8 * var(--u))}
a:focus-visible,button:focus-visible{outline:2px solid #a78bfa;outline-offset:3px;border-radius:99px}

.menu{display:none}
@keyframes menuIn{from{opacity:0;transform:translateY(-6px) scale(.985)}to{opacity:1;transform:none}}

@media (max-width:1160px){
  :root{ --u:min(max(0.9px, min(calc(100vw / 1280), calc(100dvh / 760))), calc((100vw - 72px) / 575), calc(100dvh / 620)); }
  .nav{height:max(58px, calc(67 * var(--u)));padding-left:max(24px, calc(28 * var(--u)));padding-right:max(24px, calc(28 * var(--u)))}
  .nav-links,.nav-actions{display:none}
  .burger{display:flex;width:max(46px, calc(48 * var(--u)));height:max(38px, calc(34 * var(--u)));border-radius:999px}
  .hero-inner{max-width:calc(100vw - 48px)}
  .sub{font-size:max(16px, calc(17.4 * var(--u)));line-height:max(25px, calc(27 * var(--u)))}
  .ctas{margin-top:max(26px, calc(21.8 * var(--u)));gap:max(10px, calc(7 * var(--u)))}
  .btn-lg{height:max(44px, calc(39 * var(--u)));border-radius:max(22px, calc(19.5 * var(--u)));
    font-size:max(15px, calc(13.3 * var(--u)));gap:max(10px, calc(9 * var(--u)))}
  .btn-primary{padding-left:max(21px, calc(18.2 * var(--u)));padding-right:max(22px, calc(19.2 * var(--u)))}
  .btn-ghost{padding-left:max(20px, calc(17.4 * var(--u)));padding-right:max(21px, calc(18.4 * var(--u)))}
  .btn-lg .arw{width:max(14px, calc(13 * var(--u)));height:max(11.6px, calc(10.8 * var(--u)))}
  .menu{position:absolute;top:calc(max(58px, calc(67 * var(--u))) - 6px);right:max(24px, calc(28 * var(--u)));
    width:min(320px, calc(100vw - 48px));background:rgba(10,10,12,.86);-webkit-backdrop-filter:blur(22px);
    backdrop-filter:blur(22px);border:1px solid rgba(255,255,255,.09);border-radius:20px;
    padding:10px 8px 12px;flex-direction:column;box-shadow:0 24px 60px rgba(0,0,0,.55);
    transform-origin:top right;z-index:5}
  .menu.open{display:flex;animation:menuIn .18s ease both}
  .menu a{color:var(--ink-muted);text-decoration:none;font-size:15px;font-weight:500;
    letter-spacing:calc(-0.15 * var(--u));padding:12px 14px;border-radius:12px;
    transition:background .18s ease,color .18s ease}
  .menu a:hover{background:rgba(255,255,255,.06);color:#fff}
  .menu .divider{height:1px;background:rgba(255,255,255,.08);margin:8px 14px}
  .menu .m-start{display:flex;align-items:center;justify-content:center;gap:9px;background:var(--white-btn);
    color:var(--btn-ink);margin:6px 8px 0;padding:13px 16px;border-radius:14px;font-weight:600}
  .menu .m-start:hover{background:#fff;color:var(--btn-ink)}
  .menu .m-start .arw{width:13px;height:11px}
}
@media (max-width:552px){
  :root{--u:1px}
  .nav{height:56px;padding:0 20px}
  .logo{font-size:22px;letter-spacing:-.4px}
  .burger{width:42px;height:36px}
  .hero-inner{position:absolute;left:0;right:0;top:50%;width:auto;max-width:none;padding:0 20px;
    transform:translateY(-47%)}
  h1{font-size:min(74px, calc((100vw - 44px) / 6.9));line-height:1.04;letter-spacing:-.02em}
  .sub{margin-top:16px;font-size:clamp(15.5px, 4vw, 16.5px);line-height:1.6;letter-spacing:0;
    max-width:42ch;margin-left:auto;margin-right:auto}
  .sub br{display:none}
  .ctas{margin-top:24px;gap:10px;transform:none;flex-wrap:wrap}
  .btn-lg{height:46px;border-radius:23px;font-size:15px;gap:9px}
  .btn-primary{padding-left:20px;padding-right:21px}
  .btn-ghost{padding-left:19px;padding-right:20px}
  .btn-lg .arw{width:13px;height:11px}
  .menu{top:50px;left:16px;right:16px;width:auto}
  .menu a{font-size:15.5px;padding:13px 14px}
  .menu .m-start{padding:14px 16px}
}
@media (max-width:353px){
  .ctas{flex-direction:column;align-items:center}
  .btn-lg{width:min(100%,272px)}
}
@media (max-width:552px) and (max-height:460px){
  h1{font-size:min(44px, calc((100vw - 44px) / 6.9))}
  .sub{margin-top:12px;font-size:15px;line-height:1.5}
  .ctas{margin-top:18px}
  .hero-inner{transform:translateY(-44%)}
}

/* entrance sequence */
html.anim .ln{overflow:hidden;padding-top:.26em;margin-top:-.26em}
html.anim .ln-i{transform:translateY(100%)}
html.anim .logo, html.anim .nav-links a, html.anim .nav-actions .btn,
html.anim .burger, html.anim .sub, html.anim .ctas .btn{opacity:0}
.ln-i,.logo,.nav-links a,.nav-actions .btn,.sub,.ctas .btn{will-change:transform,opacity}
@keyframes lineRise{from{transform:translateY(100%)}to{transform:translateY(0)}}
@keyframes subIn{from{opacity:0;transform:translateY(calc(14 * var(--u)));filter:blur(4px)}to{opacity:1;transform:none;filter:blur(0)}}
@keyframes subInFlat{from{opacity:0;transform:translateY(calc(12 * var(--u)))}to{opacity:1;transform:none}}
@keyframes pillIn{from{opacity:0;transform:translateY(calc(8 * var(--u))) scale(.972)}to{opacity:1;transform:none}}
@keyframes liftIn{from{opacity:0;transform:translateY(calc(9 * var(--u)))}to{opacity:1;transform:none}}
@keyframes logoIn{from{opacity:0;transform:translateY(calc(-2.4 * var(--u))) translateY(calc(9 * var(--u)))}
  to{opacity:1;transform:translateY(calc(-2.4 * var(--u)))}}
html.anim.go .ln-i{animation:lineRise 1.05s var(--e-reveal) both}
html.anim.go .ln:nth-child(1) .ln-i{animation-delay:.12s}
html.anim.go .ln:nth-child(2) .ln-i{animation-delay:.22s}
html.anim.go .logo{animation:logoIn .62s var(--e-soft) .46s both}
html.anim.go .nav-links a{animation:liftIn .55s var(--e-soft) both}
html.anim.go .nav-links a:nth-child(1){animation-delay:.540s}
html.anim.go .nav-links a:nth-child(2){animation-delay:.585s}
html.anim.go .nav-links a:nth-child(3){animation-delay:.630s}
html.anim.go .nav-links a:nth-child(4){animation-delay:.675s}
html.anim.go .nav-links a:nth-child(5){animation-delay:.720s}
html.anim.go .sub{animation:subIn .85s var(--e-reveal) .58s both}
html.anim.go .btn-login{animation:pillIn .55s var(--e-soft) .68s both}
html.anim.go .burger{animation:pillIn .55s var(--e-soft) .68s both}
html.anim.go .btn-nav-start{animation:pillIn .55s var(--e-soft) .73s both}
html.anim.go .ctas .btn-primary{animation:pillIn .70s var(--e-reveal) .90s both}
html.anim.go .ctas .btn-ghost{animation:pillIn .70s var(--e-reveal) .97s both}
@media (max-width:552px){
  html.anim.go .sub{animation-name:subInFlat}
  html.anim.go .ln-i{animation-duration:.92s}
  html.anim.go .ctas .btn-primary{animation-delay:.84s}
  html.anim.go .ctas .btn-ghost{animation-delay:.90s}
}
@media (prefers-reduced-motion:reduce){
  html.anim .ln{overflow:visible;padding-top:0;margin-top:0}
  html.anim .ln-i{transform:none}
  html.anim .logo, html.anim .nav-links a, html.anim .nav-actions .btn,
  html.anim .burger, html.anim .sub, html.anim .ctas .btn{opacity:1}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>

<script>
/* A) ENTRANCE - arms synchronously, detaches itself when finished */
(function(){
  var mq = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)');
  if (mq && mq.matches) return;
  var root = document.documentElement;
  root.classList.add('anim');
  var started = false, bootTimer = null, safety = null, cleaned = false;
  function clean(){
    if (cleaned) return; cleaned = true;
    clearTimeout(safety);
    document.removeEventListener('animationend', onEnd, true);
    root.classList.remove('anim'); root.classList.remove('go');
  }
  function onEnd(e){
    if (e.animationName === 'pillIn' && e.target.classList && e.target.classList.contains('btn-ghost')) clean();
  }
  function start(){
    if (started) return; started = true;
    clearTimeout(bootTimer);
    document.addEventListener('animationend', onEnd, true);
    safety = setTimeout(clean, 2600);
    root.classList.add('go');
  }
  function boot(){
    bootTimer = setTimeout(start, 900);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(start, start);
    else start();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
</script>
</head>

<body>
<main class="hero">
  <div class="bg" role="img" aria-label="A violet dot-matrix globe of Earth slowly rotating against a starfield">
    <video class="bg-video is-active" id="bgVideoA" autoplay muted loop playsinline preload="auto"
           disablepictureinpicture aria-hidden="true"
           poster="https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/82e7eb75-c65f-490a-99b5-f3d1cad54200.webp">
      <source src="https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260912_104036_bd6924f6-3c8e-417e-8465-6d03c8c2e9e6.mp4" type="video/mp4">
    </video>
    <video class="bg-video" id="bgVideoB" muted loop playsinline preload="auto"
           disablepictureinpicture aria-hidden="true"
           poster="https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/82e7eb75-c65f-490a-99b5-f3d1cad54200.webp">
      <source src="https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260912_104036_bd6924f6-3c8e-417e-8465-6d03c8c2e9e6.mp4" type="video/mp4">
    </video>
  </div>

  <header class="nav">
    <a class="logo" href="#" data-go=".st-key-app">TruthLens</a>
    <nav class="nav-links" aria-label="Primary">
      <a href="#" data-go="#how">How it works</a>
      <a href="#" data-go="#how">Wording</a>
      <a href="#" data-go="#how">Evidence</a>
      <a href="#" data-go="#how">Sources</a>
      <a href="#" data-go="#limits">Limitations</a>
    </nav>
    <div class="nav-actions">
      <a class="btn btn-login" href="#" data-go=".st-key-app">Examples</a>
      <a class="btn btn-nav-start" href="#" data-go=".st-key-app">Check a claim <!--ARW--></a>
    </div>
    <button class="burger" id="burger" aria-label="Open menu" aria-expanded="false" aria-controls="menu"><span></span></button>
  </header>

  <nav class="menu" id="menu" aria-label="Mobile">
    <a href="#" data-go="#how">How it works</a>
    <a href="#" data-go="#how">Wording</a>
    <a href="#" data-go="#how">Evidence</a>
    <a href="#" data-go="#how">Sources</a>
    <a href="#" data-go="#limits">Limitations</a>
    <div class="divider"></div>
    <a href="#" data-go=".st-key-app">Examples</a>
    <a class="m-start" href="#" data-go=".st-key-app">Check a claim <!--ARW--></a>
  </nav>

  <div class="hero-inner">
    <h1><span class="ln"><span class="ln-i">Check before</span></span>
        <span class="ln"><span class="ln-i">you forward</span></span></h1>
    <p class="sub">Paste a headline or a forwarded message. TruthLens reads the wording,<br>
      searches the web for coverage and checks the source,<br>
      so you can weigh every signal before you share.</p>
    <div class="ctas">
      <a class="btn btn-lg btn-primary" href="#" data-go=".st-key-app">Check a claim <!--ARW--></a>
      <a class="btn btn-lg btn-ghost" href="#" data-go="#how">How it works <!--ARW--></a>
    </div>
  </div>
</main>

<script>
/* B) BURGER */
(function(){
  var b = document.getElementById('burger'), m = document.getElementById('menu');
  if (!b || !m) return;
  function set(o){
    m.classList.toggle('open', o);
    b.setAttribute('aria-expanded', o ? 'true' : 'false');
    b.setAttribute('aria-label', o ? 'Close menu' : 'Open menu');
  }
  b.addEventListener('click', function(e){ e.stopPropagation(); set(!m.classList.contains('open')); });
  m.addEventListener('click', function(e){ if (e.target.closest('a')) set(false); });
  document.addEventListener('click', function(e){
    if (m.classList.contains('open') && !m.contains(e.target) && !b.contains(e.target)) set(false);
  });
  document.addEventListener('keydown', function(e){
    if (e.key === 'Escape' && m.classList.contains('open')){ set(false); b.focus(); }
  });
})();
</script>

<script>
/* SCROLL LINKS - scroll the Streamlit page behind this frame (silently skipped if blocked) */
(function(){
  function go(sel){
    try{
      var el = window.parent.document.querySelector(sel);
      if (el) el.scrollIntoView({behavior:'smooth', block:'start'});
    }catch(e){}
  }
  var links = document.querySelectorAll('[data-go]');
  for (var i = 0; i < links.length; i++){
    (function(a){
      a.addEventListener('click', function(e){ e.preventDefault(); go(a.getAttribute('data-go')); });
    })(links[i]);
  }
})();
</script>

<script>
/* C) BACKGROUND VIDEO - cross-fade at the loop point */
(function(){
  var A = document.getElementById('bgVideoA'), B = document.getElementById('bgVideoB');
  if (!A || !B) return;
  var mq = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)');
  if (mq && mq.matches){
    A.removeAttribute('autoplay'); A.pause(); B.pause();
    try{ A.currentTime = 0; }catch(e){}
    return;
  }
  var FADE = 0.9, cur = A, nxt = B, swapping = false;
  function play(v){ var p = v.play(); if (p && p.catch) p.catch(function(){}); }
  play(A);
  function tick(){
    if (swapping || !cur.duration) return;
    if (cur.duration - cur.currentTime > FADE) return;
    swapping = true;
    var out = cur;
    nxt.currentTime = 0; play(nxt);
    nxt.classList.add('is-active'); out.classList.remove('is-active');
    cur = nxt; nxt = out;
    setTimeout(function(){ out.pause(); out.currentTime = 0; swapping = false; }, FADE * 1000 + 100);
  }
  A.addEventListener('timeupdate', tick);
  B.addEventListener('timeupdate', tick);
})();
</script>
</body>
</html>
"""

ARROW = ('<svg class="arw" viewBox="0 0 12 10" fill="none" aria-hidden="true">'
         '<path d="M0.8 5h10M7.1 1.4 10.9 5l-3.8 3.6" stroke="currentColor" stroke-width="1.35" '
         'stroke-linecap="round" stroke-linejoin="round"/></svg>')
HERO_HTML = HERO_HTML.replace("<!--ARW-->", ARROW)


def show_html(markup, height):
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(markup, height=height)
    else:                              # older Streamlit
        components.html(markup, height=height)


# ======================================================================
# PAGE STYLE (matches the hero: black, one violet accent, hairlines)
# ======================================================================
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;800&display=swap');

:root{
  --bg:#000; --panel:#0e0e11; --panel-2:#16161a;
  --line:rgba(255,255,255,.09); --line-2:rgba(255,255,255,.18);
  --ink:#fff; --ink-2:#ededed; --muted:#9a9aa8; --accent:#a78bfa;
  --fake:#ff6b6b; --real:#4fe0a6; --warn:#f3c969;
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp textarea, .stApp input, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp summary{
  font-family:'Plus Jakarta Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
}
.stApp{ background:var(--bg); color:var(--ink); -webkit-font-smoothing:antialiased; text-rendering:geometricPrecision; }
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{ display:none!important; }
.stMainBlockContainer, .block-container{ padding:0!important; max-width:100%!important; }
.stMainBlockContainer [data-testid="stVerticalBlock"]{ gap:.9rem; }
iframe{ border:0; display:block; width:100%; }
.st-key-app{ max-width:1040px; margin:0 auto; padding:4rem 1.5rem 3rem; }
a:focus-visible, button:focus-visible{ outline:2px solid var(--accent); outline-offset:3px; }

/* type */
.eyebrow{ font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.h2{ font-size:clamp(1.8rem,3.4vw,2.6rem); font-weight:500; letter-spacing:-.03em; line-height:1.08; margin:.5rem 0 .6rem; }
.lede{ color:var(--muted); font-weight:300; font-size:1.02rem; line-height:1.7; max-width:58ch; margin:0 0 1rem; }
.hint{ color:var(--muted); font-size:.88rem; margin:.4rem 0 .2rem; }
.section{ font-size:1.15rem; font-weight:600; letter-spacing:-.02em; margin:1.8rem 0 .3rem; }
.legend{ color:var(--muted); font-size:.88rem; margin-bottom:.8rem; line-height:1.6; }
.legend b{ padding:.05rem .5rem; border-radius:6px; font-weight:500; color:#fff; }
.legend .f{ background:rgba(255,107,107,.5); } .legend .r{ background:rgba(79,224,166,.45); }

/* inputs */
.stTextArea div[data-baseweb="textarea"], .stTextInput div[data-baseweb="input"]{
  background:var(--panel)!important; border:1px solid var(--line)!important; border-radius:20px!important;
  transition:border-color .2s, box-shadow .2s;
}
.stTextArea div[data-baseweb="textarea"]:focus-within, .stTextInput div[data-baseweb="input"]:focus-within{
  border-color:var(--accent)!important; box-shadow:0 0 0 4px rgba(167,139,250,.16)!important;
}
.stTextArea textarea, .stTextInput input{
  background:transparent!important; color:#fff!important; font-size:1rem!important;
  line-height:1.6!important; padding:1rem 1.2rem!important; font-weight:400;
}
.stTextInput div[data-baseweb="input"]{ border-radius:16px!important; }
.stTextArea textarea::placeholder, .stTextInput input::placeholder{ color:#6d6d7a!important; }

/* buttons: ghost by default, white pill for the main action */
.stButton > button{
  height:auto; border-radius:999px; background:rgba(0,0,0,.78); color:#d9d9d9;
  border:1px solid var(--line); padding:.5rem 1.1rem; font-weight:500; letter-spacing:-.01em;
  transition:background .18s, border-color .18s, color .18s;
}
.stButton > button p{ color:inherit; font-size:.86rem; }
.stButton > button:hover{ border-color:var(--line-2); color:#fff; background:#15151a; }
button[data-testid="stBaseButton-primary"]{
  background:#fdfdfd; color:#050505; border:0; font-weight:600; padding:.75rem 1.7rem;
}
button[data-testid="stBaseButton-primary"] p{ color:#050505; font-size:.95rem; }
button[data-testid="stBaseButton-primary"]:hover{ background:#fff; color:#050505; }

/* settings expander */
[data-testid="stExpander"]{ border:1px solid var(--line); border-radius:18px; background:var(--panel); }
[data-testid="stExpander"] summary{ color:var(--ink-2); font-weight:500; }

/* tabs: plain underline */
.stTabs [data-baseweb="tab-list"]{ gap:1.6rem; border-bottom:1px solid var(--line); margin-top:1rem; }
.stTabs button[data-baseweb="tab"]{
  background:none; border:0; padding:.7rem 0; height:auto; color:var(--muted); font-weight:500; border-radius:0;
}
.stTabs button[aria-selected="true"]{ color:#fff; }
.stTabs div[data-baseweb="tab-highlight"]{ background:#fff; height:2px; }
.stTabs div[data-baseweb="tab-border"]{ background:transparent; }

/* animations */
@property --num{ syntax:'<integer>'; initial-value:0; inherits:false; }
@keyframes rise{ from{ opacity:0; transform:translateY(14px);} to{ opacity:1; transform:none;} }
@keyframes fill{ to{ stroke-dashoffset:var(--off); } }
@keyframes count{ to{ --num:var(--target); } }
@keyframes grow{ to{ width:var(--w); } }
@keyframes slide{ to{ left:var(--pos); } }

/* three signals strip */
.signals{ display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; margin-top:1.4rem; animation:rise .5s ease both; }
.sig{ padding:1.15rem 1.3rem; border-radius:18px; background:var(--panel); border:1px solid var(--line); }
.sig-h{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.sig-h i{ font-style:normal; color:var(--accent); margin-right:.6rem; }
.sig-v{ font-size:1.7rem; font-weight:600; letter-spacing:-.03em; line-height:1.15; margin:.55rem 0 .15rem; }
.sig-s{ color:var(--muted); font-size:.88rem; }
.good{ color:var(--real); } .bad{ color:var(--fake); } .mid{ color:var(--warn); } .off{ color:#70707e; }
.agree{ margin-top:.8rem; color:var(--muted); font-size:.88rem; }

/* wording result */
.result{ display:grid; grid-template-columns:160px 1fr; gap:2rem; align-items:center; padding:1.8rem 2rem;
  margin-top:1rem; border-radius:22px; background:var(--panel); border:1px solid var(--line); animation:rise .5s ease both; }
.dial{ position:relative; width:150px; height:150px; }
.dial svg{ transform:rotate(-90deg); }
.dial circle{ fill:none; stroke-width:8; }
.dial .trk{ stroke:rgba(255,255,255,.09); }
.dial .bar{ stroke-linecap:round; stroke-dasharray:339.3; stroke-dashoffset:339.3;
  animation:fill 1.3s .15s cubic-bezier(.16,1,.3,1) forwards; }
.result.fake .bar{ stroke:var(--fake); } .result.real .bar{ stroke:var(--real); }
.count{ position:absolute; inset:0; display:grid; place-items:center; font-size:2.1rem; font-weight:600;
  letter-spacing:-.03em; counter-reset:num var(--num); animation:count 1.3s .15s cubic-bezier(.16,1,.3,1) forwards; }
.count::after{ content:counter(num) "%"; }
.verdict{ font-size:2.8rem; font-weight:500; line-height:1; letter-spacing:-.035em; }
.result.fake .verdict{ color:var(--fake); } .result.real .verdict{ color:var(--real); }
.note{ margin:.5rem 0 1.1rem; color:var(--muted); font-weight:300; }
.row{ display:flex; justify-content:space-between; font-size:.85rem; color:var(--ink-2); }
.meter{ height:5px; border-radius:99px; background:rgba(255,255,255,.08); overflow:hidden; margin:.3rem 0 .8rem; }
.meter i{ display:block; height:100%; width:0; border-radius:99px; animation:grow 1.1s .25s ease-out forwards; }
.meter .f{ background:var(--fake); } .meter .r{ background:var(--real); }

/* word highlights */
.mark{ padding:1.1rem 1.3rem; border-radius:16px; line-height:2.05; font-size:1.02rem;
  background:var(--panel); border:1px solid var(--line); }
.mark mark{ color:#fff; border-radius:5px; padding:0 .2em; }
.chips{ display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.9rem; }
.chip{ font-size:.82rem; padding:.28rem .8rem; border-radius:999px; border:1px solid var(--line); color:var(--ink-2); }
.chip.f{ background:rgba(255,107,107,.12); border-color:rgba(255,107,107,.3); }
.chip.r{ background:rgba(79,224,166,.1); border-color:rgba(79,224,166,.28); }

/* evidence */
.evsum{ display:flex; gap:.5rem; flex-wrap:wrap; margin:.9rem 0 .4rem; }
.ev{ padding:1.1rem 1.3rem; border-radius:16px; background:var(--panel); border:1px solid var(--line);
  box-shadow:inset 3px 0 0 #5c5c68; margin-bottom:.7rem; }
.ev.sup{ box-shadow:inset 3px 0 0 var(--real); } .ev.con{ box-shadow:inset 3px 0 0 var(--fake); }
.ev-top{ display:flex; justify-content:space-between; gap:.6rem; flex-wrap:wrap; margin-bottom:.45rem; }
.stance{ font-size:.74rem; font-weight:600; padding:.15rem .7rem; border-radius:999px; background:rgba(255,255,255,.08); }
.stance.sup{ background:rgba(79,224,166,.16); color:var(--real); }
.stance.con{ background:rgba(255,107,107,.16); color:var(--fake); }
.trust{ font-size:.78rem; color:var(--muted); }
.trust.HIGH{ color:var(--real); } .trust.LOW{ color:var(--fake); }
.ev-title{ font-size:1.04rem; font-weight:600; color:#fff!important; text-decoration:none; line-height:1.4; letter-spacing:-.01em; }
.ev-title:hover{ text-decoration:underline; }
.ev-url{ font-size:.78rem; color:#6d6d7a; margin:.15rem 0 .4rem; word-break:break-all; }
.ev-snip{ margin:0; color:var(--muted); font-size:.92rem; line-height:1.65; font-weight:300; }
.empty{ padding:1.3rem 1.5rem; border-radius:16px; border:1px dashed var(--line-2); color:var(--muted);
  line-height:1.65; margin-top:.8rem; font-weight:300; }

/* source credibility */
.srcbox{ padding:1.8rem 2rem; margin-top:1rem; border-radius:22px; background:var(--panel);
  border:1px solid var(--line); animation:rise .5s ease both; }
.domain{ color:var(--muted); font-size:.95rem; word-break:break-all; }
.rating{ font-size:2.8rem; font-weight:500; line-height:1.05; letter-spacing:-.035em; margin:.3rem 0 1.1rem; }
.scale{ position:relative; height:6px; border-radius:99px; background:linear-gradient(90deg,var(--fake),#5c5c68,var(--real)); }
.scale .dot{ position:absolute; top:50%; left:50%; width:18px; height:18px; border-radius:50%; background:#fff;
  border:4px solid #000; transform:translate(-50%,-50%); animation:slide 1s .2s cubic-bezier(.16,1,.3,1) forwards; }
.scale-lbl{ display:flex; justify-content:space-between; color:var(--muted); font-size:.8rem; margin:.55rem 0 1rem; }
.srcbox p{ margin:0; color:var(--ink-2); line-height:1.65; font-weight:300; }

/* how it works + limitations */
.how{ display:grid; grid-template-columns:repeat(3,1fr); gap:2rem; margin-top:1.4rem; }
.step{ padding-top:1rem; border-top:1px solid var(--line-2); }
.step i{ font-style:normal; font-size:.78rem; color:var(--accent); font-weight:600; letter-spacing:.1em; }
.step b{ display:block; font-size:1.2rem; font-weight:600; letter-spacing:-.02em; margin:.5rem 0 .4rem; }
.step p{ margin:0; color:var(--muted); font-size:.95rem; line-height:1.65; font-weight:300; }
.limits{ margin-top:3.2rem; padding:1.6rem 1.8rem; border-radius:20px; background:var(--panel); border:1px solid var(--line); }
.limits p{ color:var(--ink-2); line-height:1.7; font-weight:300; margin:.5rem 0; }
.facts{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:1.1rem; padding-top:1.1rem; border-top:1px solid var(--line); }
.facts div span{ display:block; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.facts div b{ display:block; font-size:1.5rem; font-weight:600; letter-spacing:-.03em; margin-top:.25rem; }
.hist{ font-size:.86rem; color:var(--ink-2); padding:.55rem 0; border-bottom:1px solid var(--line); }
.hist b.fake{ color:var(--fake); } .hist b.real{ color:var(--real); }
.foot{ margin:2.4rem 0 .5rem; color:#6d6d7a; font-size:.82rem; line-height:1.6; }

@media (max-width:760px){
  .signals, .how, .facts{ grid-template-columns:1fr; }
  .result{ grid-template-columns:1fr; justify-items:center; text-align:center; }
  .st-key-app{ padding-top:2.5rem; }
}
@media (prefers-reduced-motion:reduce){
  *{ animation-duration:.01ms!important; animation-delay:0s!important; }
}
</style>
"""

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
    <div class="sig"><div class="sig-h"><i>01</i>Wording</div><div class="sig-v {w_cls}">{label}</div><div class="sig-s">{pct}% confident</div></div>
    <div class="sig"><div class="sig-h"><i>02</i>Evidence</div><div class="sig-v {e_cls}">{e_val}</div><div class="sig-s">{e_sub}</div></div>
    <div class="sig"><div class="sig-h"><i>03</i>Source</div><div class="sig-v {s_cls}">{s_val}</div><div class="sig-s">{s_sub}</div></div>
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
            rgb = "79,224,166" if v > 0 else "255,107,107"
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

# ---------------- hero ----------------
show_html(HERO_HTML, HERO_HEIGHT)

# ---------------- app ----------------
with st.container(key="app"):
    md("""
    <div class="eyebrow">Check a claim</div>
    <div class="h2">Paste it. See what we find.</div>
    <p class="lede">Add the article link too if you have it. TruthLens runs three separate checks
    and shows them side by side, so you can judge for yourself.</p>
    <p class="hint">Not sure what to paste? Load an example.</p>
    """)
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        col.button(label, key=f"ex_{label}", on_click=load_example, args=(text,),
                   use_container_width=True)

    st.text_area("Headline or article", key="text", height=170, label_visibility="collapsed",
                 placeholder="Paste a headline or an article here...")
    st.text_input("Article link (optional)", key="url", label_visibility="collapsed",
                  placeholder="Link to the article or post (optional, used for the source check)")

    with st.expander("Settings"):
        c1, c2 = st.columns(2)
        with c1:
            show_lime = st.toggle("Highlight the words that tipped the call", value=True)
            use_evidence = st.toggle("Search the web for evidence", value=True)
            recent_only = st.toggle("Recent news only (last 14 days)", value=True)
        with c2:
            n_words = st.slider("Words to highlight", 5, 15, 10)
            n_samples = st.select_slider("Explanation depth (higher is slower)",
                                         options=[100, 200, 300, 500], value=200)

    go = st.button("Check this text  →", type="primary")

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

    # ---------- results (kept on screen when settings change) ----------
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

    # ---------- how it works + limitations ----------
    isot, liar = STATS[MODEL]
    md(f"""
    <div style="height:3rem"></div>
    <div class="eyebrow">Method</div>
    <div class="h2" id="how">Three checks, side by side</div>
    <div class="how">
    <div class="step"><i>01</i><b>Wording</b><p>A {MODEL} model scores how much the text reads like the fake or real articles it learned from, and highlights the words that tipped it.</p></div>
    <div class="step"><i>02</i><b>Evidence</b><p>A web search finds articles and published fact-checks on the same claim, and marks which ones support or contradict it.</p></div>
    <div class="step"><i>03</i><b>Source</b><p>The link is compared with a short list of reliable and unreliable outlets. It is a hint, not a verdict.</p></div>
    </div>
    <div class="limits" id="limits">
    <div class="eyebrow">Limitations</div>
    <p>The wording model learns the style of its training sources, not whether a claim is true.
    It scores very high on the news it was trained on and much lower on claims it has never seen,
    so treat its result as a weak hint and read the evidence yourself.</p>
    <div class="facts">
    <div><span>Model</span><b>{MODEL}</b></div>
    <div><span>Accuracy on ISOT news</span><b>{isot}</b></div>
    <div><span>Accuracy on unseen LIAR claims</span><b>{liar}</b></div>
    </div>
    </div>
    """)

    if st.session_state.history:
        md('<div class="section">Recent checks</div>')
        for snippet, lab, pc in st.session_state.history:
            md(f'<div class="hist"><b class="{lab.lower()}">{lab}</b> {pc}% - {html.escape(snippet)}</div>')

    md("""
    <div class="foot">TruthLens detects patterns and gathers evidence. It cannot confirm whether a claim is true,
    so check important claims with a fact-checking source.</div>
    """)