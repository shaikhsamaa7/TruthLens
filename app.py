"""TruthLens - Streamlit front end with the globe/earth hero.

Verdict priority: fact-checks > weighted web evidence > writing style.
The writing-style model NEVER decides the verdict - it is shown
separately, clearly labeled, as a weak signal.
"""
import html
import re
import textwrap

import streamlit as st
import streamlit.components.v1 as components
from lime.lime_text import LimeTextExplainer

from verdict import compute_verdict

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

STATS = {"DistilBERT": ("99.65%", "54.2%"),
         "Logistic Regression": ("98.3%", "46.5%")}

st.set_page_config(page_title="TruthLens", page_icon="🔎", layout="wide",
                   initial_sidebar_state="collapsed")

# ======================================================================
# HERO (globe video unchanged; heading now a serif italic)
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
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;800&family=Playfair+Display:ital,wght@1,500;1,600&display=block" rel="stylesheet">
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
h1{margin:0;font-family:'Playfair Display',Georgia,serif;font-style:italic;font-weight:500;
  font-size:calc(89 * var(--u));line-height:calc(96 * var(--u));
  letter-spacing:calc(-0.2 * var(--u));color:var(--ink)}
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
  h1{font-size:min(74px, calc((100vw - 44px) / 6.9));line-height:1.08;letter-spacing:-.01em}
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
      <a href="#" data-go="#how">Verdict</a>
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
    <a href="#" data-go="#how">Verdict</a>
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
    <p class="sub">Paste a headline or a forwarded message. TruthLens checks fact-checkers<br>
      and independent web coverage first, and only says "true" or "false"<br>
      when the evidence actually backs it up.</p>
    <div class="ctas">
      <a class="btn btn-lg btn-primary" href="#" data-go=".st-key-app">Check a claim <!--ARW--></a>
      <a class="btn btn-lg btn-ghost" href="#" data-go="#how">How it works <!--ARW--></a>
    </div>
  </div>
</main>

<script>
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
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:
        components.html(markup, height=height)


# ======================================================================
# PAGE STYLE - body font sizes increased, panel order now controlled below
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

div[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--panel)!important;
  border:1px solid var(--line)!important;
  border-radius:18px!important;
  padding:1.3rem 1.5rem!important;
}

.eyebrow{ font-size:.74rem; letter-spacing:.16em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.h2{ font-size:clamp(1.8rem,3.4vw,2.6rem); font-weight:500; letter-spacing:-.03em; line-height:1.08; margin:.5rem 0 .6rem; }
.lede{ color:var(--muted); font-weight:300; font-size:1.15rem; line-height:1.75; max-width:58ch; margin:0 0 1rem; }
.hint{ color:var(--muted); font-size:1rem; margin:.4rem 0 .2rem; }
.section{ font-size:1.15rem; font-weight:600; letter-spacing:-.02em; margin:1.8rem 0 .3rem; }
.legend{ color:var(--muted); font-size:1rem; margin-bottom:.8rem; line-height:1.65; }
.legend b{ padding:.05rem .5rem; border-radius:6px; font-weight:500; color:#fff; }
.legend .f{ background:rgba(255,107,107,.5); } .legend .r{ background:rgba(79,224,166,.45); }

.stTextArea div[data-baseweb="textarea"], .stTextInput div[data-baseweb="input"]{
  background:var(--panel)!important; border:1px solid var(--line)!important; border-radius:20px!important;
  transition:border-color .2s, box-shadow .2s;
}
.stTextArea div[data-baseweb="textarea"]:focus-within, .stTextInput div[data-baseweb="input"]:focus-within{
  border-color:var(--accent)!important; box-shadow:0 0 0 4px rgba(167,139,250,.16)!important;
}
.stTextArea textarea, .stTextInput input{
  background:transparent!important; color:#fff!important; font-size:1.1rem!important;
  line-height:1.65!important; padding:1rem 1.2rem!important; font-weight:400;
}
.stTextInput div[data-baseweb="input"]{ border-radius:16px!important; }
.stTextArea textarea::placeholder, .stTextInput input::placeholder{ color:#6d6d7a!important; }

.stButton > button{
  height:auto; border-radius:999px; background:rgba(0,0,0,.78); color:#d9d9d9;
  border:1px solid var(--line); padding:.5rem 1.1rem; font-weight:500; letter-spacing:-.01em;
  transition:background .18s, border-color .18s, color .18s;
}
.stButton > button p{ color:inherit; font-size:.95rem; }
.stButton > button:hover{ border-color:var(--line-2); color:#fff; background:#15151a; }
button[data-testid="stBaseButton-primary"]{
  background:#fdfdfd; color:#050505; border:0; font-weight:600; padding:.75rem 1.7rem;
}
button[data-testid="stBaseButton-primary"] p{ color:#050505; font-size:1.05rem; }
button[data-testid="stBaseButton-primary"]:hover{ background:#fff; color:#050505; }

[data-testid="stExpander"]{ border:1px solid var(--line); border-radius:18px; background:var(--panel); }
[data-testid="stExpander"] summary{ color:var(--ink-2); font-weight:500; font-size:1.02rem; }

@keyframes rise{ from{ opacity:0; transform:translateY(14px);} to{ opacity:1; transform:none;} }
@keyframes fill{ to{ stroke-dashoffset:var(--off); } }
@keyframes count{ to{ --num:var(--target); } }
@keyframes grow{ to{ width:var(--w); } }
@property --num{ syntax:'<integer>'; initial-value:0; inherits:false; }

/* ---------- THE MAIN VERDICT CARD (always first) ---------- */
.verdict-card{
  padding:2.1rem 2.3rem; border-radius:24px; margin-top:0;
  border:1px solid var(--line); background:var(--panel); animation:rise .5s ease both;
}
.verdict-card.true{ border-color:rgba(79,224,166,.45); background:linear-gradient(175deg, rgba(79,224,166,.09), var(--panel) 65%); }
.verdict-card.false{ border-color:rgba(255,107,107,.45); background:linear-gradient(175deg, rgba(255,107,107,.09), var(--panel) 65%); }
.verdict-card.mixed{ border-color:rgba(243,201,105,.45); background:linear-gradient(175deg, rgba(243,201,105,.09), var(--panel) 65%); }
.verdict-card.unverified{ border-color:var(--line-2); }
.verdict-eyebrow{ font-size:.76rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.verdict-label{ font-size:clamp(1.9rem,3.6vw,2.5rem); font-weight:600; letter-spacing:-.03em; margin:.5rem 0 .6rem; }
.verdict-card.true .verdict-label{ color:var(--real); }
.verdict-card.false .verdict-label{ color:var(--fake); }
.verdict-card.mixed .verdict-label{ color:var(--warn); }
.verdict-card.unverified .verdict-label{ color:#c9c9d4; }
.verdict-why{ color:var(--ink-2); font-weight:300; line-height:1.7; margin:0; font-size:1.15rem; max-width:62ch; }

/* ---------- stacked evidence panels ---------- */
.panel{ padding:1.4rem 1.6rem; border-radius:18px; background:var(--panel); border:1px solid var(--line); margin-top:.9rem; }
.panel-title{ font-size:1.05rem; font-weight:600; color:var(--ink-2); margin-bottom:.8rem; letter-spacing:-.01em; }
.weak-tag{ display:inline-block; margin-left:.6rem; font-size:.74rem; letter-spacing:.08em; text-transform:uppercase;
  color:var(--muted); font-weight:500; vertical-align:middle; }
.ev-item, .fc-item{ padding:.8rem 0; border-bottom:1px solid var(--line); font-size:1.05rem; line-height:1.65; color:var(--ink-2); }
.ev-item:last-child, .fc-item:last-child{ border-bottom:none; padding-bottom:0; }
.ev-item a, .fc-item a{ color:#fff; text-decoration:none; font-weight:600; }
.ev-item a:hover, .fc-item a:hover{ text-decoration:underline; }
.tag-sup{ color:var(--real); font-weight:600; } .tag-con{ color:var(--fake); font-weight:600; } .tag-unc{ color:var(--muted); font-weight:600; }
.trust-tag{ font-size:.9rem; color:var(--muted); }
.trust-tag.HIGH{ color:var(--real); } .trust-tag.LOW{ color:var(--fake); }
.empty{ padding:1.1rem 1.3rem; border-radius:14px; border:1px dashed var(--line-2); color:var(--muted);
  line-height:1.65; font-weight:300; font-size:1.02rem; }

/* ---------- source credibility ---------- */
.src-domain{ color:var(--muted); font-size:1.02rem; }
.src-rating{ font-size:1.9rem; font-weight:500; letter-spacing:-.03em; margin:.3rem 0 .5rem; }
.src-rating.good{ color:var(--real); } .src-rating.bad{ color:var(--fake); } .src-rating.mid{ color:var(--warn); }

/* ---------- writing-style card (always visible, demoted visually not functionally) ---------- */
.result{ display:grid; grid-template-columns:140px 1fr; gap:1.6rem; align-items:center; padding:1.4rem 1.6rem;
  border-radius:18px; background:var(--panel-2); border:1px solid var(--line); margin-top:.9rem; }
.dial{ position:relative; width:120px; height:120px; }
.dial svg{ transform:rotate(-90deg); }
.dial circle{ fill:none; stroke-width:8; }
.dial .trk{ stroke:rgba(255,255,255,.09); }
.dial .bar{ stroke-linecap:round; stroke-dasharray:339.3; stroke-dashoffset:339.3;
  animation:fill 1.3s .15s cubic-bezier(.16,1,.3,1) forwards; }
.result.fake .bar{ stroke:var(--fake); } .result.real .bar{ stroke:var(--real); }
.count{ position:absolute; inset:0; display:grid; place-items:center; font-size:1.7rem; font-weight:600;
  letter-spacing:-.03em; counter-reset:num var(--num); animation:count 1.3s .15s cubic-bezier(.16,1,.3,1) forwards; }
.count::after{ content:counter(num) "%"; }
.verdict-mini{ font-size:1.8rem; font-weight:500; line-height:1; letter-spacing:-.03em; }
.result.fake .verdict-mini{ color:var(--fake); } .result.real .verdict-mini{ color:var(--real); }
.note{ margin:.4rem 0 0; color:var(--muted); font-weight:300; font-size:1.02rem; }

.mark{ padding:1rem 1.2rem; border-radius:14px; line-height:2; font-size:1.05rem;
  background:var(--panel-2); border:1px solid var(--line); margin-top:.9rem; }
.mark mark{ color:#fff; border-radius:5px; padding:0 .2em; }

.how{ display:grid; grid-template-columns:repeat(3,1fr); gap:2rem; margin-top:1.4rem; }
.step{ padding-top:1rem; border-top:1px solid var(--line-2); }
.step i{ font-style:normal; font-size:.78rem; color:var(--accent); font-weight:600; letter-spacing:.1em; }
.step b{ display:block; font-size:1.2rem; font-weight:600; letter-spacing:-.02em; margin:.5rem 0 .4rem; }
.step p{ margin:0; color:var(--muted); font-size:1.05rem; line-height:1.68; font-weight:300; }
.limits{ margin-top:3.2rem; padding:1.6rem 1.8rem; border-radius:20px; background:var(--panel); border:1px solid var(--line); }
.limits p{ color:var(--ink-2); line-height:1.7; font-weight:300; margin:.5rem 0; font-size:1.1rem; }
.facts{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:1.1rem; padding-top:1.1rem; border-top:1px solid var(--line); }
.facts div span{ display:block; font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.facts div b{ display:block; font-size:1.5rem; font-weight:600; letter-spacing:-.03em; margin-top:.25rem; }
.foot{ margin:2.4rem 0 .5rem; color:#6d6d7a; font-size:.92rem; line-height:1.65; }

@media (max-width:760px){
  .how, .facts{ grid-template-columns:1fr; }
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

VERDICT_CSS_CLASS = {
    "LIKELY TRUE": "true", "LIKELY FALSE": "false",
    "MIXED / DISPUTED": "mixed", "UNVERIFIED": "unverified",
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


def stance_of(raw):
    r = str(raw or "").lower()
    if "contradict" in r:
        return "CONTRADICTS"
    if "support" in r:
        return "SUPPORTS"
    return "UNCLEAR"


def rating_stance(rating):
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


@st.cache_data(show_spinner=False, ttl=3600)
def cached_factcheck(claim):
    import factcheck
    return factcheck.search_factchecks(claim)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_evidence(claim, recent_only):
    import evidence
    return evidence.gather_evidence(claim, recent_only=recent_only)


def run_checks(text, url, use_lime, n_words, n_samples, use_evidence, recent_only):
    out = {"text": text, "url": url}
    try:
        with st.spinner("Reading the wording..."):
            res = predict(text)
        out.update(label=res["label"], conf=res["confidence"],
                   fake_p=res["probs"]["FAKE"], real_p=res["probs"]["REAL"])
    except Exception as e:
        out.update(label="UNKNOWN", conf=0.0, fake_p=0.0, real_p=0.0, style_error=repr(e))

    out["lime"] = None
    if use_lime and out["label"] != "UNKNOWN":
        try:
            with st.spinner("Finding the words that mattered..."):
                exp = LimeTextExplainer(class_names=["FAKE", "REAL"]).explain_instance(
                    text, predict_proba, num_features=n_words, num_samples=n_samples)
            out["lime"] = exp.as_list()
        except Exception:
            out["lime"] = None

    out["news"] = {"status": "off", "items": [], "error": ""}
    out["fc"] = {"status": "off", "items": [], "error": ""}
    if use_evidence:
        try:
            with st.spinner("Searching the web..."):
                items = normalize_news(cached_evidence(text, recent_only))
            out["news"] = {"status": "ok", "items": items, "error": ""}
        except Exception as e:
            out["news"] = {"status": "error", "items": [], "error": repr(e)}

        try:
            with st.spinner("Looking for published fact-checks..."):
                resp = cached_factcheck(text)
            if resp.get("error"):
                key_missing = "key" in str(resp["error"]).lower() and "not set" in str(resp["error"]).lower()
                out["fc"] = {"status": "nokey" if key_missing else "error", "items": [],
                             "error": str(resp["error"])}
            else:
                out["fc"] = {"status": "ok", "items": normalize_factchecks(resp.get("results")), "error": ""}
        except Exception as e:
            out["fc"] = {"status": "error", "items": [], "error": repr(e)}

    try:
        out["cred"] = check_credibility(url) if (url and check_credibility) else None
    except Exception:
        out["cred"] = None
    return out


def render_verdict_card(verdict):
    cls = VERDICT_CSS_CLASS.get(verdict["label"], "unverified")
    md(f"""
    <div class="verdict-card {cls}">
    <div class="verdict-eyebrow">Evidence &amp; fact-check verdict</div>
    <div class="verdict-label">{html.escape(verdict["label"])}</div>
    <p class="verdict-why">{html.escape(verdict["why"])}</p>
    </div>
    """)


def render_evidence(news):
    md('<div class="panel-title">Web evidence</div>')
    if news["status"] == "error":
        md('<div class="empty">The web search did not respond. Try again in a moment.</div>')
        return
    items = news["items"]
    if not items:
        md('<div class="empty">No matching web coverage was found. This does not mean the claim is false — '
           'it may be too new, too local, or not indexed yet.</div>')
        return
    icon = {"SUPPORTS": "✅", "CONTRADICTS": "❌", "UNCLEAR": "➖"}
    trust_word = {"HIGH": "Reliable source", "LOW": "Unreliable source"}
    rows = []
    for it in items:
        link = (f'<a href="{html.escape(it["url"])}" target="_blank" rel="noopener noreferrer">'
                f'{html.escape(it["title"])}</a>' if it["url"] else html.escape(it["title"]))
        trust = trust_word.get(it["trust"], "Not in our list")
        rows.append(f'<div class="ev-item">{icon[it["stance"]]} <b>{html.escape(it["source"])}</b> '
                    f'<span class="trust-tag {it["trust"]}">({trust})</span> — {link}</div>')
    md("".join(rows))


def render_factchecks(fc):
    md('<div class="panel-title">Published fact-checks</div>')
    if fc["status"] == "nokey":
        md('<div class="empty">Fact-check lookup needs a Google Fact Check API key to be configured.</div>')
        return
    if fc["status"] == "error":
        md('<div class="empty">The fact-check lookup did not respond. The verdict above is based on web evidence only.</div>')
        return
    items = fc["items"]
    if not items:
        md('<div class="empty">No published fact-check matches this claim yet. '
           'That alone does not mean it is true.</div>')
        return
    rows = []
    tag = {"SUPPORTS": ("tag-sup", "Rated True"), "CONTRADICTS": ("tag-con", "Rated False / Misleading"),
           "UNCLEAR": ("tag-unc", "Rated Mixed")}
    for it in items:
        cls, word = tag[it["stance"]]
        link = (f'<a href="{html.escape(it["url"])}" target="_blank" rel="noopener noreferrer">'
                f'{html.escape(it["title"])}</a>' if it["url"] else html.escape(it["title"]))
        rows.append(f'<div class="fc-item"><span class="{cls}">{word}</span> — '
                    f'{html.escape(it["publisher"])}: {link}</div>')
    md("".join(rows))


def render_source(cred, url):
    md('<div class="panel-title">Source credibility</div>')
    if not url:
        md('<div class="empty">Paste the article\'s link above to check its source.</div>')
        return
    if not cred:
        md('<div class="empty">That link could not be checked.</div>')
        return
    word = {"HIGH": "Reliable", "LOW": "Unreliable", "UNKNOWN": "Not in our list"}[cred["rating"]]
    cls = {"HIGH": "good", "LOW": "bad", "UNKNOWN": "mid"}[cred["rating"]]
    md(f"""
    <div class="src-domain">{html.escape(cred["domain"])}</div>
    <div class="src-rating {cls}">{word}</div>
    <p style="color:var(--ink-2);font-weight:300;line-height:1.65;font-size:1.05rem;margin:0">{html.escape(cred["note"])}</p>
    """)


def render_style_signal(r, n_words):
    if r["label"] == "UNKNOWN":
        md(f'<div class="empty">The style model could not run: {html.escape(r.get("style_error",""))}</div>')
        return
    label, conf = r["label"], r["conf"]
    pct, off = round(conf * 100), 339.3 * (1 - conf)
    note = ("Low confidence — the wording is mixed." if conf < 0.65 else
            f"The wording matches patterns often seen in {label.lower()} news.")
    md(f"""
    <div class="result {label.lower()}">
    <div class="dial">
    <svg viewBox="0 0 120 120" width="120" height="120">
    <circle class="trk" cx="60" cy="60" r="54"/>
    <circle class="bar" cx="60" cy="60" r="54" style="--off:{off:.1f}"/>
    </svg>
    <div class="count" style="--target:{pct}"></div>
    </div>
    <div>
    <div class="verdict-mini">{label}</div>
    <p class="note">{note}</p>
    </div>
    </div>
    """)
    if r["lime"]:
        pairs = r["lime"]
        weights = {w.lower(): v for w, v in pairs}
        top = max((abs(v) for v in weights.values()), default=1) or 1
        words100 = " ".join(r["text"].split()[:100])
        parts = []
        for piece in re.split(r"(\W+)", words100):
            v = weights.get(piece.lower())
            if v is None:
                parts.append(html.escape(piece))
            else:
                rgb = "79,224,166" if v > 0 else "255,107,107"
                parts.append(f'<mark style="background:rgba({rgb},{0.22 + 0.55 * abs(v) / top:.2f})">'
                             f'{html.escape(piece)}</mark>')
        md(f'<div class="mark">{"".join(parts)}</div>')
        md('<div class="legend" style="margin-top:.6rem"><b class="f">red</b> pushes toward fake, '
           '<b class="r">green</b> pushes toward real</div>')
    isot, liar = STATS[MODEL]
    md(f'<div class="empty" style="margin-top:.9rem">On our own tests, {MODEL} scored {isot} on news '
       f'it was trained on, but only {liar} on short claims it had never seen — barely above a coin flip. '
       f'That is why this score never decides the verdict above.</div>')


# ================================ page ================================
for k, v in (("text", ""), ("url", ""), ("result", None)):
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown(STYLE, unsafe_allow_html=True)
show_html(HERO_HTML, HERO_HEIGHT)

with st.container(key="app"):
    md("""
    <div class="eyebrow">Check a claim</div>
    <div class="h2">Paste it. See what the evidence says.</div>
    <p class="lede">Add the article link too if you have it. TruthLens checks fact-checkers and
    independent web coverage first — the verdict below is never decided by writing style alone.</p>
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
            show_lime = st.toggle("Highlight the words that tipped the style model", value=True)
            use_evidence = st.toggle("Search the web for evidence", value=True)
            recent_only = st.toggle("Recent news only (last 14 days)", value=False)
        with c2:
            n_words = st.slider("Words to highlight", 5, 15, 10)
            n_samples = st.select_slider("Explanation depth (higher is slower)",
                                         options=[100, 200, 300, 500], value=200)

    go = st.button("Check this text  →", type="primary")

    if go:
        text = st.session_state.text.strip()
        if len(text) < 15:
            st.warning("Paste at least a full headline (15 characters or more) so there is something to check.")
        else:
            st.session_state.result = run_checks(text, st.session_state.url.strip(), show_lime,
                                                 n_words, n_samples, use_evidence, recent_only)

    r = st.session_state.result
    if r:
        verdict = compute_verdict(
            r["news"]["items"] if r["news"]["status"] == "ok" else [],
            r["fc"]["items"] if r["fc"]["status"] == "ok" else [],
        )
        # 1. Final verdict
        render_verdict_card(verdict)

        if r["news"]["status"] == "off":
            md('<div class="empty" style="margin-top:.9rem">Web evidence was switched off for this check. '
               'Turn it on in Settings for a real verdict.</div>')
        else:
            # 2. Web evidence
            with st.container(border=True):
                render_evidence(r["news"])
            # 3. Published fact-checks
            with st.container(border=True):
                render_factchecks(r["fc"])
            # Source credibility (kept with the other evidence panels)
            with st.container(border=True):
                render_source(r["cred"], r["url"])

        # 4. Writing-style signal - always visible, no dropdown
        with st.container(border=True):
            md('<div class="panel-title">Writing-style signal<span class="weak-tag">weak signal — not used in the verdict above</span></div>')
            render_style_signal(r, n_words)

    # ---------- how it works + limitations ----------
    isot, liar = STATS[MODEL]
    md(f"""
    <div style="height:3rem"></div>
    <div class="eyebrow">Method</div>
    <div class="h2" id="how">Verdict first, evidence always visible</div>
    <div class="how">
    <div class="step"><i>01</i><b>Fact-checks</b><p>Published fact-checks from professional fact-checking organisations are checked first — they outrank every other signal.</p></div>
    <div class="step"><i>02</i><b>Web evidence</b><p>If no fact-check exists, we weigh independent web sources by domain credibility — a hoax on five spam sites never counts as "corroborated".</p></div>
    <div class="step"><i>03</i><b>Writing style</b><p>A {MODEL} model's style score is shown separately and never decides the verdict — see why below.</p></div>
    </div>
    <div class="limits" id="limits">
    <div class="eyebrow">Limitations</div>
    <p>When evidence is thin, the verdict says UNVERIFIED rather than guessing. That is not a failure —
    it means we could not confirm the claim either way, and you should treat it with caution.</p>
    <div class="facts">
    <div><span>Style model</span><b>{MODEL}</b></div>
    <div><span>Accuracy on ISOT news</span><b>{isot}</b></div>
    <div><span>Accuracy on unseen claims</span><b>{liar}</b></div>
    </div>
    </div>
    <div class="foot">TruthLens gathers evidence and reports what it found. It cannot guarantee a claim
    is true or false, so always check important claims yourself before you share them.</div>
    """)
