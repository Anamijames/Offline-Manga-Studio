"""
Kawaii Ink & Screentone: Streamlit front-end for manga_translator.py

Run:  streamlit run app.py

Everything is offline. OCR runs in-process (RapidOCR / ONNX), translation goes to your local
Ollama server, and the page uses system fonts only (no Google Fonts, CDNs or remote assets).
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import manga_translator as mt

HERE = Path(__file__).resolve().parent
FONT_PATH = HERE / "animeace2_reg.ttf"
DEMO_BEFORE = HERE / "demo" / "sample_before.jpg"
DEMO_AFTER = HERE / "demo" / "sample_after.jpg"
LANGS = {"Chinese": "zh", "Japanese": "ja", "Korean": "ko"}
LOG_LINE = re.compile(r"^\s*\[\s*(\d+)\]\s+(bubble|raw)\s+(.*?)\s+-->\s+(.*)$")

st.set_page_config(page_title="Manga Translator", page_icon="🌸", layout="wide",
                   initial_sidebar_state="expanded")


# ------------------------------------------------------------------------------------------
# Theme: palettes from DESIGN.md (dark = Midnight Studio, light = Cream Paper)
# ------------------------------------------------------------------------------------------
PALETTE_DARK = """
:root{
  --ink:#121326; --panel:#1c1e3b; --panel-soft:#23264a; --line:#35386b;
  --paper:#f7f6ff; --muted:#b2b6db; --sidebar:#0e0f20;
  --sakura:#ff7eb6; --mint:#5ef2d6; --yuzu:#ffd166; --bad:#ff6b8b;
  --on-accent:#121326; --shadow:rgba(8,9,22,.45); --dot:rgba(255,126,182,.45);
  --hero:radial-gradient(circle at 85% 20%, rgba(255,126,182,.18), transparent 48%),
         radial-gradient(circle at 12% 85%, rgba(94,242,214,.14), transparent 48%),
         linear-gradient(135deg,#1b1d3d 0%,#121326 80%);
}
"""

PALETTE_LIGHT = """
:root{
  --ink:#fff9f5; --panel:#ffffff; --panel-soft:#fff0f6; --line:#f3c6db;
  --paper:#241c35; --muted:#6e6387; --sidebar:#fff2f8;
  --sakura:#ff5c9d; --mint:#00a383; --yuzu:#e08e0b; --bad:#e84362;
  --on-accent:#ffffff; --shadow:rgba(255,92,157,.16); --dot:rgba(255,92,157,.28);
  --hero:radial-gradient(circle at 85% 20%, rgba(255,92,157,.16), transparent 48%),
         radial-gradient(circle at 12% 85%, rgba(0,184,148,.12), transparent 48%),
         linear-gradient(135deg,#ffffff 0%,#fff2f8 100%);
}
"""

CSS = """
:root{ --spring:cubic-bezier(0.34,1.56,0.64,1); }
html, body, [class*="css"], .stApp{
  font-family:"Hiragino Maru Gothic ProN","Quicksand","Nunito","Segoe UI Rounded","Avenir Next",system-ui,sans-serif;
  color:var(--paper);
}
.stApp{ background:var(--ink); overflow-x:hidden; }
/* hide Streamlit chrome, but keep the button that re-opens the sidebar */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"]{ visibility:hidden; }
[data-testid="stHeader"]{ background:transparent; }
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"]{ visibility:visible !important; color:var(--sakura) !important; z-index:999; }
[data-testid="stSidebarCollapsedControl"] button, [data-testid="stExpandSidebarButton"]{ color:var(--sakura) !important; }
.block-container{ padding-top:1.6rem; max-width:1180px; position:relative; z-index:2; }

/* native widgets follow the palette, so light mode stays readable */
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"]{ color:var(--paper); }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"], textarea{
  background:var(--panel) !important; color:var(--paper) !important; border-color:var(--line) !important; }
[data-baseweb="input"] input, [data-baseweb="select"] div{ color:var(--paper) !important; }
[data-testid="stSidebar"]{ background:var(--sidebar); border-right:1.5px solid var(--line); }
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span{ color:var(--muted); }

/* keyframes */
@keyframes driftDots{ from{ background-position:0 0; } to{ background-position:28px 28px; } }
@keyframes floatSlow{ 0%,100%{ transform:translateY(0) rotate(-2deg); } 50%{ transform:translateY(-8px) rotate(2deg); } }
@keyframes floatKanji{
  0%,100%{ transform:translateY(0) rotate(0deg); opacity:.14; }
  50%{ transform:translateY(-22px) rotate(8deg); opacity:.28; } }
@keyframes fadeSlideUp{ from{ opacity:0; transform:translateY(16px) scale(.97); } to{ opacity:1; transform:none; } }
@keyframes pulseGlow{
  0%,100%{ box-shadow:0 0 0 0 color-mix(in srgb, var(--mint) 45%, transparent); }
  50%{ box-shadow:0 0 0 7px color-mix(in srgb, var(--mint) 0%, transparent); } }
@keyframes sfxWiggle{ 0%,100%{ transform:rotate(-4deg) scale(1); } 50%{ transform:rotate(4deg) scale(1.08); } }
@keyframes typingBounce{ 0%,60%,100%{ transform:translateY(0); } 30%{ transform:translateY(-7px); } }
@keyframes penScribble{ 0%,100%{ transform:rotate(-14deg) translateX(0); } 50%{ transform:rotate(10deg) translateX(5px); } }
@keyframes dropPulse{
  0%,100%{ border-color:var(--line); }
  50%{ border-color:var(--sakura); } }

/* floating CJK characters */
.cjk-bg{ position:fixed; inset:0; pointer-events:none; z-index:0; overflow:hidden; }
.cjk-char{ position:absolute; font-weight:900; color:var(--sakura); user-select:none; animation:floatKanji 7s ease-in-out infinite; }
.cjk-char:nth-child(1){ top:8%;  left:6%;   font-size:2.6rem; }
.cjk-char:nth-child(2){ top:22%; right:8%;  font-size:3.2rem; color:var(--mint);  animation-delay:1.2s; }
.cjk-char:nth-child(3){ top:54%; left:4%;   font-size:2.4rem; color:var(--yuzu);  animation-delay:2.4s; }
.cjk-char:nth-child(4){ top:68%; right:5%;  font-size:2.9rem; animation-delay:.8s; }
.cjk-char:nth-child(5){ top:84%; left:14%;  font-size:2.2rem; color:var(--mint);  animation-delay:3.1s; }
.cjk-char:nth-child(6){ top:12%; left:48%;  font-size:2rem;   color:var(--yuzu);  animation-delay:1.9s; }
.cjk-char:nth-child(7){ top:42%; right:14%; font-size:2.1rem; animation-delay:2.7s; }

/* hero */
.hero{ position:relative; overflow:hidden; border:2px solid var(--line); border-radius:28px;
  padding:2.5rem 2.4rem 2.1rem; margin-bottom:1.5rem; background:var(--hero);
  box-shadow:0 14px 35px var(--shadow); animation:fadeSlideUp .6s var(--spring) both; }
.hero .tone{ position:absolute; inset:0; opacity:.55;
  background-image:radial-gradient(var(--dot) 1.5px, transparent 1.5px); background-size:14px 14px;
  animation:driftDots 4s linear infinite;
  -webkit-mask-image:linear-gradient(110deg, transparent 20%, #000 100%);
          mask-image:linear-gradient(110deg, transparent 20%, #000 100%); }
.hero .bubble-deco{ position:absolute; border:2px solid var(--sakura); border-radius:50% 50% 50% 8%;
  opacity:.3; animation:floatSlow 5s ease-in-out infinite; }
.hero .bubble-deco.a{ width:54px; height:42px; right:12%; top:18%; }
.hero .bubble-deco.b{ width:34px; height:26px; right:26%; bottom:14%; border-color:var(--mint); animation-delay:1.4s; }
.hero-top{ position:relative; display:flex; align-items:center; justify-content:space-between;
  flex-wrap:wrap; gap:.6rem; margin-bottom:.8rem; }
.hero-badge{ display:inline-block; background:var(--panel-soft); border:1.5px solid var(--sakura); color:var(--sakura);
  padding:.25rem .9rem; border-radius:999px; font-size:.82rem; font-weight:800; animation:floatSlow 3.5s ease-in-out infinite; }
.sfx-stamp{ display:inline-block; background:var(--yuzu); color:#181526; border:2px solid #181526; border-radius:12px;
  padding:.18rem .65rem; font-size:.78rem; font-weight:900; letter-spacing:.04em; box-shadow:3px 3px 0 #181526;
  animation:sfxWiggle 2.8s ease-in-out infinite; }
.hero h1{ position:relative; margin:0 0 .6rem; font-size:clamp(1.9rem,4vw,2.95rem); line-height:1.1;
  letter-spacing:-.02em; font-weight:800; color:var(--paper); max-width:16em; }
.hero p{ position:relative; margin:0 0 1.3rem; color:var(--muted); font-size:1.04rem; max-width:38em; line-height:1.55; }
.chips{ position:relative; display:flex; flex-wrap:wrap; gap:.55rem; }
.chip{ border:1.5px solid var(--line); background:var(--panel); color:var(--paper); border-radius:999px;
  padding:.32rem .9rem; font-size:.85rem; font-weight:700; transition:transform .3s var(--spring), border-color .25s; }
.chip:hover{ transform:translateY(-3px) scale(1.05); border-color:var(--sakura); }
.chip.ok{ border-color:var(--mint); color:var(--mint); animation:pulseGlow 2.4s ease-in-out infinite; }
.chip.warn{ border-color:var(--yuzu); color:var(--yuzu); }
.chip.bad{ border-color:var(--bad); color:var(--bad); }
.dot{ display:inline-block; width:.52rem; height:.52rem; border-radius:50%; margin-right:.45rem; background:currentColor; }

/* speech-bubble toast */
.speech-toast{ position:relative; display:inline-flex; align-items:center; gap:.65rem; background:var(--panel);
  border:2px solid var(--sakura); border-radius:20px; padding:.75rem 1.2rem; margin:.4rem 0 1.4rem;
  box-shadow:4px 4px 0 var(--sakura); animation:fadeSlideUp .5s var(--spring) both; }
.speech-toast::after{ content:""; position:absolute; bottom:-10px; left:24px; border-width:10px 10px 0; border-style:solid;
  border-color:var(--sakura) transparent transparent transparent; }
.speech-toast .sfx{ background:var(--sakura); color:var(--on-accent); font-weight:900; font-size:.75rem;
  padding:.15rem .55rem; border-radius:999px; letter-spacing:.05em; }
.speech-toast span.msg{ font-weight:700; color:var(--paper); font-size:.95rem; }

.page-header{ display:flex; align-items:center; gap:.7rem; margin:.8rem 0; animation:fadeSlideUp .5s var(--spring) both; }
.page-header h4{ margin:0; color:var(--paper); font-weight:800; }
.sfx-pill{ background:var(--panel-soft); border:1.5px solid var(--mint); color:var(--mint);
  font-size:.74rem; font-weight:800; padding:.15rem .6rem; border-radius:999px; }

/* loading: a speech bubble that "types" while the pen scribbles */
.work{ display:flex; align-items:center; gap:1.1rem; border:2px solid var(--sakura); border-radius:22px;
  padding:1rem 1.4rem; background:var(--panel); box-shadow:0 8px 24px var(--shadow); animation:fadeSlideUp .4s var(--spring) both; }
.work .pen{ font-size:1.7rem; display:inline-block; animation:penScribble 1s ease-in-out infinite; transform-origin:bottom left; }
.ink-bubble{ position:relative; display:inline-flex; gap:6px; align-items:center; padding:.65rem .9rem;
  background:var(--panel-soft); border:2px solid var(--mint); border-radius:18px 18px 18px 4px; }
.ink-bubble i{ width:8px; height:8px; border-radius:50%; background:var(--mint); display:inline-block;
  animation:typingBounce 1s ease-in-out infinite; }
.ink-bubble i:nth-child(2){ background:var(--sakura); animation-delay:.15s; }
.ink-bubble i:nth-child(3){ background:var(--yuzu);   animation-delay:.3s; }
.work b{ color:var(--sakura); font-size:1.05rem; }
.work .sub{ color:var(--muted); font-size:.9rem; }

/* controls */
.stButton > button[kind="primary"]{ background:linear-gradient(135deg,var(--sakura),#ff9a8b); color:var(--on-accent);
  border:0; border-radius:999px; font-weight:800; padding:.7rem 1.6rem; box-shadow:0 6px 18px rgba(255,126,182,.35);
  transition:transform .3s var(--spring), box-shadow .3s ease; }
.stButton > button[kind="primary"]:hover{ transform:translateY(-3px) scale(1.03); box-shadow:0 10px 24px rgba(255,126,182,.5); }
.stButton > button[kind="primary"]:active{ transform:translateY(0) scale(.97); }
.stButton > button[kind="primary"]:disabled{ filter:grayscale(.85); opacity:.6; box-shadow:none; }
.stButton > button:not([kind="primary"]), .stDownloadButton > button{ border-radius:999px !important; font-weight:700 !important;
  border:1.5px solid var(--sakura) !important; background:var(--panel) !important; color:var(--paper) !important;
  transition:transform .3s var(--spring) !important; }
.stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover{ transform:translateY(-2px) scale(1.03) !important; }
.stButton > button:active, .stDownloadButton > button:active{ transform:scale(.97) !important; }

[data-testid="stFileUploader"] section{ border:2px dashed var(--line); border-radius:22px; background:var(--panel);
  animation:dropPulse 3.2s ease-in-out infinite; transition:transform .3s var(--spring), background .3s; }
[data-testid="stFileUploader"] section:hover{ border-color:var(--sakura); background:var(--panel-soft);
  transform:scale(1.012); animation:none; }

/* results: staggered entrance + hover lift */
[data-testid="stMetric"]{ background:var(--panel); border:1.5px solid var(--line); border-radius:18px; padding:.9rem 1.1rem;
  transition:transform .3s var(--spring), border-color .25s, box-shadow .25s; animation:fadeSlideUp .5s var(--spring) both; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"]{ animation-delay:.12s; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"]{ animation-delay:.24s; }
[data-testid="stMetric"]:hover{ transform:translateY(-4px); border-color:var(--mint); box-shadow:0 0 18px color-mix(in srgb, var(--mint) 35%, transparent); }
[data-testid="stMetric"] label, [data-testid="stMetricValue"]{ color:var(--paper); }
.stTabs [data-baseweb="tab"]{ font-weight:700; border-radius:12px 12px 0 0; color:var(--paper); }
.stTabs [data-baseweb="tab-panel"]{ animation:fadeSlideUp .45s var(--spring) both; }
.note{ color:var(--muted); font-size:.94rem; padding-top:.5rem; }

@media (prefers-reduced-motion: reduce){
  *, *::before, *::after{ animation:none !important; transition:none !important; }
}
"""

# Before/after viewer: runs inside an iframe, so it carries its own styles.
COMPARE = """
<style>
  html,body{ margin:0; padding:0; background:transparent; overflow-x:hidden;
    font-family:"Hiragino Maru Gothic ProN","Quicksand","Nunito","Segoe UI Rounded",system-ui,sans-serif; }
  .stage{ perspective:1100px; width:100%; max-width:720px; margin:0 auto; padding:16px 0; }
  .cmp{ --p:50%; --mx:50%; --my:50%; --rx:0deg; --ry:0deg;
    position:relative; width:100%; aspect-ratio:__ASPECT__; border-radius:18px; overflow:hidden;
    border:2px solid __BORDER__; user-select:none; background:#0b0c18; box-shadow:0 18px 40px rgba(0,0,0,.32);
    transform:rotateX(var(--rx)) rotateY(var(--ry)); transition:transform .14s ease-out, box-shadow .25s ease; will-change:transform; }
  .cmp:hover{ box-shadow:0 24px 52px rgba(255,126,182,.28); }
  .cmp img{ position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block; }
  .cmp .before{ clip-path:inset(0 50% 0 0); }
  .spot{ position:absolute; inset:0; pointer-events:none; opacity:0; transition:opacity .25s ease; mix-blend-mode:soft-light;
    background:radial-gradient(circle 220px at var(--mx) var(--my), rgba(255,255,255,.28), transparent 75%); }
  .cmp:hover .spot{ opacity:1; }
  .bar{ position:absolute; top:0; bottom:0; left:var(--p); width:3px; margin-left:-1.5px;
    background:linear-gradient(#ff7eb6,#5ef2d6); box-shadow:0 0 14px rgba(255,126,182,.85); }
  .grip{ position:absolute; top:50%; left:var(--p); width:42px; height:42px; margin:-21px 0 0 -21px; border-radius:50%;
    background:#121326; border:2.5px solid #ff7eb6; display:grid; place-items:center; color:#ff7eb6; font-size:16px; font-weight:800;
    box-shadow:0 4px 14px rgba(0,0,0,.45); transition:transform .25s cubic-bezier(0.34,1.56,0.64,1); }
  .cmp:hover .grip{ transform:scale(1.12); }
  .tag{ position:absolute; top:12px; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:800;
    background:rgba(18,19,38,.86); color:#f7f6ff; border:1.5px solid #ff7eb6; backdrop-filter:blur(4px); }
  .tag.l{ left:12px; } .tag.r{ right:12px; border-color:#5ef2d6; color:#5ef2d6; }
  .cmp input{ position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:ew-resize; margin:0; z-index:5; }
  .cmp input:focus-visible ~ .grip{ outline:2px solid #f7f6ff; outline-offset:2px; }
</style>
<div class="stage">
  <div class="cmp" id="c">
    <img src="__AFTER__" alt="Translated page">
    <img class="before" id="b" src="__BEFORE__" alt="Original page">
    <div class="spot"></div>
    <span class="tag l">Original · 原文</span><span class="tag r">English · 翻訳 ✨</span>
    <div class="bar"></div><div class="grip">&#8596;</div>
    <input id="r" type="range" min="0" max="100" step="0.1" value="100" aria-label="Compare original and translated page">
  </div>
</div>
<script>
  const c = document.getElementById('c'), r = document.getElementById('r'), b = document.getElementById('b');
  function setP(v){ c.style.setProperty('--p', v + '%'); b.style.clipPath = 'inset(0 ' + (100 - v) + '% 0 0)'; }
  r.addEventListener('input', function(){ setP(r.value); });
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) { r.value = 50; setP(50); }
  else {
    c.addEventListener('mousemove', function(e){
      const rect = c.getBoundingClientRect();
      const x = e.clientX - rect.left, y = e.clientY - rect.top;
      c.style.setProperty('--mx', x + 'px');
      c.style.setProperty('--my', y + 'px');
      c.style.setProperty('--rx', (-(y / rect.height - 0.5) * 6).toFixed(2) + 'deg');
      c.style.setProperty('--ry', ((x / rect.width - 0.5) * 6).toFixed(2) + 'deg');
    });
    c.addEventListener('mouseleave', function(){
      c.style.setProperty('--rx', '0deg'); c.style.setProperty('--ry', '0deg');
    });
    let t0 = null; setP(100);
    function step(ts){
      if (t0 === null) t0 = ts;
      const k = Math.min(1, (ts - t0) / 1200), e = 1 - Math.pow(1 - k, 3), v = 100 - 50 * e;
      setP(v); r.value = v;
      if (k < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }
</script>
"""


def build_css(light: bool) -> str:
    return "<style>" + (PALETTE_LIGHT if light else PALETTE_DARK) + CSS + "</style>"


def html(block: str) -> str:
    """Strip indentation so Markdown never turns the HTML into a code block."""
    return "\n".join(line.strip() for line in block.strip().splitlines() if line.strip())


# ------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------
@st.cache_data(ttl=8, show_spinner=False)
def ollama_models(host: str):
    """Installed model names, or None if the server can't be reached."""
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=3) as resp:
            return sorted(m["name"] for m in json.loads(resp.read().decode()).get("models", []))
    except (urllib.error.URLError, OSError, ValueError):
        return None


@st.cache_resource(show_spinner="Loading OCR models…")
def get_ocr(src: str, size: str):
    return mt.load_ocr(src, size)


@st.cache_data(show_spinner=False, max_entries=64)
def data_uri(raw: bytes, width: int):
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = arr.shape[:2]
    new_h = int(round(h * width / w))
    arr = cv2.resize(arr, (width, new_h), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode(), new_h


def render_compare(before: bytes, after: bytes, light: bool):
    width = 900
    b_uri, h = data_uri(before, width)
    a_uri, _ = data_uri(after, width)
    page = (COMPARE.replace("__ASPECT__", f"{width}/{h}").replace("__BORDER__", "#f3c6db" if light else "#35386b")
            .replace("__AFTER__", a_uri).replace("__BEFORE__", b_uri))
    components.html(page, height=min(int(720 * h / width) + 40, 1020), scrolling=True)


def zip_results(results) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for r in results:
            if r["after"]:
                z.writestr(f"{Path(r['name']).stem}_translated.png", r["after"])
    return buf.getvalue()


def parse_log(text: str):
    rows = []
    for line in text.splitlines():
        m = LOG_LINE.match(line)
        if m:
            rows.append({"#": int(m.group(1)),
                         "Type": "💬 Speech bubble" if m.group(2) == "bubble" else "💥 Text on art",
                         "Original": m.group(3), "English": m.group(4)})
    return rows


def progress_card(i: int, n: int, name: str) -> str:
    return html(f"""
    <div class="work">
      <span class="pen">✒️</span>
      <div class="ink-bubble"><i></i><i></i><i></i></div>
      <div><b>Inking page {i} of {n}</b><br><span class="sub">{name}</span></div>
    </div>""")


def run_batch(files, cfg):
    translator = mt.OllamaTranslator(cfg["model"], cfg["host"], cfg["src"], cfg["glossary"])
    ctx = mt.Context(get_ocr(cfg["src"], cfg["ocr_size"]), translator, str(FONT_PATH),
                     cfg["src"], cfg["raw"], rtl=cfg["rtl"], model_dir=str(HERE))
    results, status = [], st.empty()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i, f in enumerate(files, 1):
            status.markdown(progress_card(i, len(files), f.name), unsafe_allow_html=True)
            src_path = tmp / f"{i:03d}_{Path(f.name).name}"
            src_path.write_bytes(f.getvalue())
            out_path = tmp / f"{i:03d}_out.png"
            log, error, started = io.StringIO(), None, time.time()
            try:
                with contextlib.redirect_stdout(log):
                    mt.translate_image(src_path, out_path, ctx, cfg["debug"])
                if not out_path.exists():
                    error = "The image could not be read."
            except Exception as exc:                       # keep going: one bad page shouldn't lose the batch
                error = f"{type(exc).__name__}: {exc}"
            dbg = out_path.with_name(out_path.stem + "_debug.png")
            results.append({
                "name": f.name, "before": f.getvalue(),
                "after": out_path.read_bytes() if out_path.exists() else None,
                "debug": dbg.read_bytes() if dbg.exists() else None,
                "rows": parse_log(log.getvalue()), "log": log.getvalue(),
                "seconds": time.time() - started, "error": error,
            })
    status.empty()
    return results


def render_results(results, light: bool):
    done = [r for r in results if r["after"]]
    total_blocks = sum(len(r["rows"]) for r in results)
    plural = "s" if len(done) != 1 else ""
    st.markdown(html(f"""
    <div class="speech-toast"><span class="sfx">TA-DA!</span>
    <span class="msg">Finished {len(done)} page{plural} · {total_blocks} text blocks typeset ✨</span></div>"""),
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("📖 Pages translated", f"{len(done)} / {len(results)}")
    c2.metric("💬 Text blocks", total_blocks)
    c3.metric("⚡ Total time", f"{sum(r['seconds'] for r in results):.1f} s")
    if len(done) > 1:
        st.download_button("🎁 Download all pages (.zip)", zip_results(results), "translated_pages.zip",
                           mime="application/zip")

    for idx, r in enumerate(results):
        st.markdown(html(f"""
        <div class="page-header"><h4>📄 {r['name']}</h4>
        <span class="sfx-pill">✨ {len(r['rows'])} lines · {r['seconds']:.1f}s</span></div>"""),
                    unsafe_allow_html=True)
        if r["error"] or not r["after"]:
            st.error(r["error"] or "Nothing was produced for this page.")
            continue
        tabs = st.tabs(["✨ Compare", "💬 Dialogue", "🎯 Detection", "📜 Log"])
        with tabs[0]:
            render_compare(r["before"], r["after"], light)
            st.download_button("💾 Download this page", r["after"], f"{Path(r['name']).stem}_translated.png",
                               mime="image/png", key=f"dl_{idx}")
        with tabs[1]:
            if r["rows"]:
                st.dataframe(r["rows"], hide_index=True)
            else:
                st.info("No source-language text was found on this page. Check the source language in the sidebar.")
        with tabs[2]:
            if r["debug"]:
                st.image(r["debug"], caption="Green = speech bubble, orange = text on art, blue = OCR line boxes")
            else:
                st.info("Turn on “Save detection overlay” in the sidebar and run again.")
        with tabs[3]:
            st.code(r["log"] or "(empty)", language="text")
        st.divider()


def render_demo(host: str, light: bool):
    """Shown instead of the uploader when no Ollama server can be reached (e.g. on Streamlit Cloud)."""
    st.markdown(html("""
    <div class="speech-toast"><span class="sfx">DEMO</span>
    <span class="msg">No Ollama server found, so here is a pre-translated sample.</span></div>"""),
                unsafe_allow_html=True)
    if DEMO_BEFORE.exists() and DEMO_AFTER.exists():
        render_compare(DEMO_BEFORE.read_bytes(), DEMO_AFTER.read_bytes(), light)
    else:
        st.info("Add demo/sample_before.jpg and demo/sample_after.jpg to show the before/after slider here.")
    st.markdown("#### Run it on your own machine")
    st.code("ollama pull qwen3.5:4b\npip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.caption(f"Already running Ollama? Start it (`ollama serve`) and reload. The app is looking at {host}. "
               "Or use Docker: `docker compose up`.")


# ------------------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌸 Studio settings")
    light_mode = st.toggle("☀️ Light mode (cream paper)", value=False)
    st.divider()
    host = st.text_input("Ollama address", os.environ.get("OLLAMA_URL", mt.OLLAMA_URL))
    models = ollama_models(host)
    if models:
        default = next((i for i, m in enumerate(models) if m.split(":")[0] == mt.DEFAULT_MODEL.split(":")[0]), 0)
        model = st.selectbox("Translation model", models, index=default)
    else:
        model = st.text_input("Translation model", mt.DEFAULT_MODEL)
    lang_label = st.selectbox("Source language", list(LANGS))
    direction = st.radio("Reading direction", ["Right to left (manga)", "Left to right (manhua, manhwa)"])
    raw = st.radio("Text outside speech bubbles", ["Translate it", "Leave it alone"],
                   help="Sound effects and narration printed directly on the artwork.")
    ocr_size = st.radio("OCR accuracy", ["small", "medium"], horizontal=True,
                        help="Medium is more accurate and downloads a larger model on first use.")
    glossary_file = st.file_uploader("Glossary (optional)", type=["txt"],
                                     help="One entry per line, for example:  贵水 = Kisui")
    debug = st.toggle("Save detection overlay", value=False)

st.markdown(build_css(light_mode), unsafe_allow_html=True)
st.markdown(html("""
<div class="cjk-bg"><span class="cjk-char">話</span><span class="cjk-char">한</span><span class="cjk-char">訳</span>
<span class="cjk-char">あ</span><span class="cjk-char">字</span><span class="cjk-char">読</span><span class="cjk-char">✦</span></div>"""),
            unsafe_allow_html=True)

cfg = {"host": host, "model": model, "src": LANGS[lang_label], "rtl": direction.startswith("Right"),
       "raw": "translate" if raw.startswith("Translate") else "skip", "ocr_size": ocr_size, "debug": debug,
       "glossary": None}

# ------------------------------------------------------------------------------------------
# Page
# ------------------------------------------------------------------------------------------
installed = bool(models) and (model in models or f"{model}:latest" in models)
if models is None:
    chip = '<span class="chip warn"><span class="dot"></span>Demo mode · Ollama not reachable</span>'
elif not installed:
    chip = f'<span class="chip warn"><span class="dot"></span>{model} is not installed</span>'
else:
    chip = f'<span class="chip ok"><span class="dot"></span>Ollama ready · {model}</span>'

st.markdown(html(f"""
<div class="hero"><div class="tone"></div><div class="bubble-deco a"></div><div class="bubble-deco b"></div>
<div class="hero-top"><span class="hero-badge">🌸 Offline manga studio · local AI</span>
<span class="sfx-stamp">SWOOSH! ✦ 100% LOCAL</span></div>
<h1>Translate manga without it leaving your computer</h1>
<p>Drop in Chinese, Japanese or Korean pages. The text is read, translated and typeset back into the
speech bubbles using models that run on your own machine.</p>
<div class="chips">{chip}<span class="chip">🔍 RapidOCR</span><span class="chip">🦙 Ollama</span>
<span class="chip">🔒 No account, no upload</span></div></div>"""), unsafe_allow_html=True)

if models is None:
    render_demo(host, light_mode)
    st.stop()                      # nothing below (uploader, translate button) can work without Ollama
elif not installed:
    st.warning(f"Install the model with `ollama pull {model}`, or pick another one in the sidebar.")
if not FONT_PATH.exists():
    st.error(f"Font not found: {FONT_PATH.name}. Put it next to app.py.")

files = st.file_uploader("Manga pages", type=["jpg", "jpeg", "png", "webp", "bmp"],
                         accept_multiple_files=True, label_visibility="collapsed")
if files:
    files = sorted(files, key=lambda f: mt.natural_key(Path(f.name)))

ready = bool(files) and installed and FONT_PATH.exists()
left, right = st.columns([1, 4])
go = left.button("✨ Translate pages", type="primary", disabled=not ready)
if not files:
    right.markdown('<p class="note">📥 Upload one or more pages. Numbered file names are translated in order, '
                   'and each page remembers the last few lines of the previous one.</p>', unsafe_allow_html=True)

if go:
    if glossary_file is not None:
        gl = Path(tempfile.gettempdir()) / "manga_glossary.txt"
        gl.write_bytes(glossary_file.getvalue())
        cfg["glossary"] = str(gl)
    st.session_state["results"] = run_batch(files, cfg)
    st.toast("Translation complete!", icon="🌸")

if st.session_state.get("results"):
    render_results(st.session_state["results"], light_mode)
    if st.button("🧹 Clear results"):
        st.session_state.pop("results")
        st.rerun()