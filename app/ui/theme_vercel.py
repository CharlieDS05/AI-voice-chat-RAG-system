"""Geist-flavoured Gradio theme and page furniture.

The Vercel look is only ~30% colour tokens. The rest is structure:
a sticky nav, a hero with very large tightly-tracked type, dot-grid
sections, hairline-divided panel rows, and diagrams. This module
supplies all of it as plain HTML/SVG that Gradio renders via gr.HTML.

Sources: vercel.com/geist/colors (gray-400 borders, gray-900 secondary
text, gray-1000 primary), vercel.com/geist/materials (6px small / 12px
card radii), vercel.com/font (Geist Sans + Geist Mono on Google Fonts).

Exports THEME and CSS under the names app/api/server.py imports, plus
nav_html(), hero_html(), steps_html(), workspace_head_html(),
data_notice_html(), flow_html(), monitoring_html(), footer_html().
"""

from html import escape as esc

import gradio as gr

REPO_URL = "https://github.com/CharlieDS05/AI-voice-chat-RAG-system"

# --- Geist dark scale -------------------------------------------------------
BG_100 = "#0a0a0a"
BG_200 = "#000000"
GRAY_100 = "#1a1a1a"
GRAY_200 = "#1f1f1f"
GRAY_300 = "#292929"
GRAY_400 = "#2e2e2e"
GRAY_500 = "#454545"
GRAY_700 = "#8f8f8f"
GRAY_900 = "#a1a1a1"
GRAY_1000 = "#ededed"
BLUE_600 = "#0090ff"
FOCUS = "#0072f5"

GEIST = gr.themes.Color(
    name="geist",
    c50=GRAY_1000,
    c100=GRAY_900,
    c200=GRAY_700,
    c300="#878787",
    c400=GRAY_500,
    c500=GRAY_400,
    c600=GRAY_300,
    c700=GRAY_200,
    c800=GRAY_100,
    c900=BG_100,
    c950=BG_200,
)

THEME = gr.themes.Base(
    primary_hue=GEIST,
    neutral_hue=GEIST,
    font=[gr.themes.GoogleFont("Geist"), "system-ui", "-apple-system", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill=BG_200,
    body_text_color=GRAY_1000,
    body_text_color_subdued=GRAY_900,
    background_fill_primary=BG_100,
    background_fill_secondary=BG_200,
    border_color_primary=GRAY_400,
    block_background_fill=BG_100,
    block_border_color=GRAY_400,
    block_label_background_fill=BG_100,
    block_label_text_color=GRAY_900,
    block_title_text_color=GRAY_1000,
    input_background_fill=BG_200,
    input_border_color=GRAY_400,
    input_border_color_focus=FOCUS,
    input_placeholder_color=GRAY_700,
    button_primary_background_fill=GRAY_1000,
    button_primary_background_fill_hover="#ffffff",
    button_primary_text_color=BG_100,
    button_secondary_background_fill="transparent",
    button_secondary_background_fill_hover=GRAY_100,
    button_secondary_text_color=GRAY_1000,
    color_accent_soft=GRAY_100,
    shadow_drop="none",
    shadow_drop_lg="none",
)

# Plain string, not an f-string: CSS braces stay readable and un-escaped.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@300..700&family=Geist+Mono:wght@300..600&display=swap');

/* ====== canvas =========================================================== */
:root { color-scheme: dark; }  /* native scrollbars and form controls match the page */
body, .gradio-container { background: #000 !important; overflow-x: hidden; }
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 0 24px 0 24px !important;
    font-family: 'Geist', system-ui, -apple-system, sans-serif !important;
}
/* gr.HTML blocks must be invisible wrappers, not cards */
.vx-raw, .vx-raw > .html-container, .vx-raw .html-container, .vx-raw > div {
    padding: 0 !important; margin: 0 !important; border: none !important;
    background: transparent !important; box-shadow: none !important; overflow: visible !important;
}

.gradio-container .html-container,
.gradio-container div:has(> .vx-nav),
.gradio-container div:has(> .vx-hero) {
    padding: 0 !important; border: none !important;
    background: transparent !important; box-shadow: none !important;
}
.vx-fullbleed {
    margin-left: calc(50% - 50vw); margin-right: calc(50% - 50vw);
    padding-left: calc(50vw - 50%); padding-right: calc(50vw - 50%);
}

/* The rule above strips padding, margins and borders from every top-level block
   so Gradio's own chrome disappears. These restore the spacing the page's own
   sections are designed with (same selector depth plus one class, so they win). */
.vx-raw > .vx-hero { padding-top: 72px !important; padding-bottom: 64px !important; }
.vx-raw > .vx-section {
    padding: 64px 0 !important; border-top: 1px solid #1f1f1f !important;
}
.vx-raw > #vx-chat { padding-bottom: 0 !important; }
.vx-raw > .vx-setup {
    border: 1px solid #2e2e2e !important; background: #0a0a0a !important;
    overflow: hidden !important;
}

/* ====== nav ============================================================== */
.vx-nav {
    position: sticky; top: 0; z-index: 60;
    display: flex; align-items: center; gap: 28px; height: 60px;
    border-bottom: 1px solid #1f1f1f;
    background: rgba(0,0,0,0.78); backdrop-filter: saturate(180%) blur(12px);
}
.vx-mark { display: flex; align-items: center; gap: 9px; text-decoration: none; }
.vx-mark span {
    font-size: 0.9375rem; font-weight: 600; letter-spacing: -0.02em; color: #ededed;
}
.vx-nav-links { display: flex; gap: 22px; margin-right: auto; }
.vx-nav-links a {
    font-size: 0.875rem; color: #a1a1a1; text-decoration: none;
    letter-spacing: -0.01em; transition: color .15s;
}
.vx-nav-links a:hover { color: #ededed; }
.vx-nav-actions { display: flex; gap: 8px; }

/* ====== buttons: marketing surfaces use pills ============================ */
.vx-btn {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 0.875rem; font-weight: 500; letter-spacing: -0.01em;
    padding: 8px 16px; border-radius: 9999px; text-decoration: none;
    border: 1px solid #2e2e2e; color: #ededed; background: #0a0a0a;
    transition: background .15s, border-color .15s;
}
.vx-btn:hover { background: #1a1a1a; border-color: #454545; text-decoration: none; }
.vx-btn-primary { background: #ededed; color: #000; border-color: #ededed; }
.vx-btn-primary:hover { background: #fff; border-color: #fff; }

/* ====== hero ============================================================= */
.vx-hero {
    padding-top: 72px;
    padding-bottom: 64px;
    background-image: radial-gradient(circle at 1px 1px, rgba(255,255,255,0.065) 1px, transparent 0);
    background-size: 22px 22px;
    background-position: -1px -1px;
}
.vx-hero h1 {
    font-size: clamp(2.6rem, 5.6vw, 4.1rem);
    font-weight: 600;
    letter-spacing: -0.055em;      /* Geist display tracking is very tight */
    line-height: 0.98;
    color: #ededed; margin: 0 0 22px 0; max-width: 16ch;
}
.vx-chip {                          /* the outlined-word treatment */
    display: inline-block; border: 2px solid #ededed; border-radius: 9999px;
    padding: 0 0.3em 0.06em 0.3em; line-height: 1;
}
.vx-hero p.vx-lede {
    font-size: 1.125rem; line-height: 1.55; letter-spacing: -0.014em;
    color: #a1a1a1; margin: 0 0 30px 0; max-width: 46ch;
}
.vx-hero-actions { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 30px; }

/* status pills */
.vx-pills { display: flex; gap: 8px; flex-wrap: wrap; }
.vx-pill {
    display: inline-flex; align-items: center; gap: 7px;
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.75rem; color: #a1a1a1;
    background: #0a0a0a; border: 1px solid #2e2e2e;
    border-radius: 9999px; padding: 4px 11px;
}
.vx-pill b { color: #ededed; font-weight: 500; }
.vx-pill.live::before {
    content: ""; width: 6px; height: 6px; border-radius: 9999px;
    background: #45d483; box-shadow: 0 0 0 3px rgba(69,212,131,0.16);
}

/* ====== sections ========================================================= */
.vx-section { padding: 64px 0; border-top: 1px solid #1f1f1f; }
.vx-section-dots {
    background-image: radial-gradient(circle at 1px 1px, rgba(255,255,255,0.05) 1px, transparent 0);
    background-size: 22px 22px;
}
.vx-sec-head {
    display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 48px;
    align-items: end; margin-bottom: 44px;
}
.vx-sec-head h2 {
    font-size: clamp(1.9rem, 3.4vw, 2.75rem); font-weight: 600;
    letter-spacing: -0.045em; line-height: 1.02; color: #ededed; margin: 0;
}
.vx-sec-head p {
    font-size: 1rem; line-height: 1.55; letter-spacing: -0.012em;
    color: #a1a1a1; margin: 0;
}
.vx-eyebrow {
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.75rem; color: #8f8f8f; margin: 0 0 14px 0;
}

/* ====== numbered steps: hairline-divided row ============================= */
.vx-steps {
    display: grid; grid-template-columns: repeat(3, 1fr);
    border: 1px solid #1f1f1f; border-radius: 12px; overflow: hidden;
    background: #0a0a0a;
}
.vx-step { padding: 28px 26px 30px 26px; border-left: 1px solid #1f1f1f; }
.vx-step:first-child { border-left: none; }
.vx-step .vx-num {
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.8125rem; color: #8f8f8f; display: block; margin-bottom: 14px;
}
.vx-step h3 {
    font-size: 1.0625rem; font-weight: 600; letter-spacing: -0.02em;
    color: #ededed; margin: 0 0 8px 0;
}
.vx-step p {
    font-size: 0.875rem; line-height: 1.55; color: #a1a1a1; margin: 0;
}
.vx-step code {
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.8125rem; color: #ededed;
    background: #1a1a1a; border: 1px solid #2e2e2e;
    border-radius: 6px; padding: 1px 6px;
}

/* guide: one labelled row of steps per way of using it */
.vx-track + .vx-track { margin-top: 28px; }
.vx-track-head { display: flex; align-items: baseline; gap: 12px; margin: 0 0 12px 2px; }
.vx-track-head h3 {
    font-size: 1.0625rem; font-weight: 600; letter-spacing: -0.02em; color: #ededed; margin: 0;
}
.vx-track-head p {
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.75rem; color: #8f8f8f; margin: 0;
}

/* ====== local setup: numbered rows with copyable commands ================ */
.vx-setup {
    border: 1px solid #2e2e2e; border-radius: 12px; background: #0a0a0a; overflow: hidden;
    contain: inline-size;  /* long commands scroll inside their box, never widen the page */
}
.vx-setup-row {
    display: grid; grid-template-columns: 44px minmax(0, 1fr); gap: 8px;
    padding: 24px 26px; border-top: 1px solid #1f1f1f;
}
.vx-setup-row:first-child { border-top: none; }
.vx-setup .vx-num {
    font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.8125rem;
    color: #8f8f8f; padding-top: 3px;
}
.vx-setup h3 {
    font-size: 1.0625rem; font-weight: 600; letter-spacing: -0.02em;
    color: #ededed; margin: 0 0 8px 0;
}
.vx-setup p {
    font-size: 0.875rem; line-height: 1.6; color: #a1a1a1; margin: 0; max-width: 68ch;
}
.vx-setup pre {
    font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.8125rem;
    line-height: 1.7; color: #ededed; background: #000;
    border: 1px solid #2e2e2e; border-radius: 6px;
    padding: 12px 14px; margin: 10px 0; overflow-x: auto; white-space: pre;
}
.vx-setup a { padding: 0 !important; margin: 0 !important; }  /* inline, no prose gaps */
.vx-setup code {
    font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.8125rem;
    color: #ededed; background: #1a1a1a; border: 1px solid #2e2e2e;
    border-radius: 6px; padding: 1px 6px;
}

/* ====== diagram ========================================================== */
.vx-diagram { width: 100%; height: auto; display: block; }
.vx-legend {
    display: flex; gap: 22px; flex-wrap: wrap; margin-top: 26px;
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.75rem; color: #8f8f8f;
}
.vx-legend i { font-style: normal; color: #ededed; }
.vx-legend {
  display: grid;
  grid-template-columns: auto auto;   /* Deterministic | Swappable */
  justify-content: center;
  column-gap: 40px;
  row-gap: 12px;
}

.vx-legend span:last-child {
  grid-column: 1 / -1;                 /* Measured spans both columns… */
  justify-self: center;                /* …and sits in the middle */
}

.vx-legend i {
  font-style: normal;
  font-weight: 700;                    /* the highlight */
}

@media (max-width: 720px) {
  .vx-legend { grid-template-columns: 1fr; }   /* stack on phones */
}

/* ====== footer =========================================================== */
.vx-footer {
    border-top: 1px solid #1f1f1f; margin-top: 64px; padding: 32px 0 48px 0;
    display: flex; justify-content: space-between; align-items: center; gap: 20px;
    font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.75rem; color: #8f8f8f; flex-wrap: wrap;
}
.vx-footer a { color: #a1a1a1; text-decoration: none; }
.vx-footer a:hover { color: #ededed; }

/* ====== diagram marks (kept here so the SVG markup has no style braces) == */
.vx-diagram .n  { fill: #0a0a0a; stroke: #2e2e2e; }
.vx-diagram .n.gate { stroke: #454545; }
.vx-diagram .t  { fill: #ededed; font-family: 'Geist', system-ui, sans-serif; font-size: 14px;
                  font-weight: 500; letter-spacing: -0.02em; }
.vx-diagram .s  { fill: #8f8f8f; font-family: 'Geist Mono', ui-monospace, monospace; font-size: 11px; }
.vx-diagram .e  { stroke: #454545; stroke-width: 1.25; fill: none; }
.vx-diagram .ed { stroke: #454545; stroke-width: 1.25; fill: none; stroke-dasharray: 4 4; }
.vx-diagram .lp { fill: #1a1a1a; stroke: #2e2e2e; }
.vx-diagram .lt { fill: #a1a1a1; font-family: 'Geist Mono', ui-monospace, monospace; font-size: 10px; }

/* ====== disclosure strip ================================================= */
.vx-notice {
    display: grid; grid-template-columns: repeat(3, 1fr);
    border: 1px solid #1f1f1f; border-radius: 12px; overflow: hidden; background: #0a0a0a;
}
.vx-notice > div { padding: 18px 20px; border-left: 1px solid #1f1f1f; }
.vx-notice > div:first-child { border-left: none; }
.vx-notice h4 {
    display: flex; align-items: center; gap: 9px; margin: 0 0 6px 0;
    font-size: 0.875rem; font-weight: 600; letter-spacing: -0.01em; color: #ededed;
}
.vx-notice p { margin: 0; font-size: 0.8125rem; line-height: 1.55; color: #a1a1a1; }
.vx-notice code, .vx-mcard code {
    font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.75rem; color: #ededed;
    background: #1a1a1a; border: 1px solid #2e2e2e; border-radius: 6px; padding: 0 5px;
    white-space: nowrap;  /* model ids must not split mid-token */
}
.vx-dot {
    width: 6px; height: 6px; border-radius: 9999px; flex: none;
    background: #45d483; box-shadow: 0 0 0 3px rgba(69,212,131,0.16);
}
.vx-dot.amber { background: #f5a524; box-shadow: 0 0 0 3px rgba(245,165,36,0.16); }
.vx-dot.gray  { background: #8f8f8f; box-shadow: none; }
.vx-attrib {
    font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.6875rem;
    line-height: 1.6; color: #8f8f8f; margin: 12px 0 20px 0;
}

/* ====== monitoring: span tree + explainer cards ========================== */
.vx-mon { display: grid; grid-template-columns: 1.3fr 0.7fr; gap: 16px; align-items: start; }
.vx-trace { border: 1px solid #2e2e2e; border-radius: 12px; background: #0a0a0a; overflow: hidden; }
.vx-trace-bar, .vx-trace-foot {
    display: flex; justify-content: space-between; gap: 12px; padding: 12px 16px;
    font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.75rem; color: #8f8f8f;
}
.vx-mon-head { margin-bottom: 40px; }
.vx-mon-head h2 { margin-bottom: 20px; }

.vx-mon-intro {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 32px;
}
.vx-mon-intro p { margin: 0; max-width: 60ch; }   /* readable line length */
.vx-mon-intro .vx-pills { flex-shrink: 0; }        /* labels never get squeezed */

@media (max-width: 860px) {
  .vx-mon-intro { flex-direction: column; align-items: flex-start; }  /* stack on phones */
}
.vx-trace-bar { border-bottom: 1px solid #1f1f1f; flex-wrap: wrap; }
.vx-trace-foot { border-top: 1px solid #1f1f1f; justify-content: flex-start; flex-wrap: wrap; }
.vx-trace-bar b, .vx-trace-foot b { color: #ededed; font-weight: 500; }
.vx-row {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 12px 16px; border-bottom: 1px solid #141414;
}
.vx-row:last-of-type { border-bottom: none; }
.vx-row.alt { background: repeating-linear-gradient(135deg, transparent 0 6px, rgba(255,255,255,0.018) 6px 12px); }
.vx-row.alt .nm { color: #a1a1a1; }
.vx-span { display: flex; align-items: baseline; gap: 12px; min-width: 0; }
.vx-span .tw { font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.8125rem; color: #454545; white-space: pre; }
.vx-span .nm { font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.8125rem; color: #ededed; white-space: nowrap; }
.vx-span .ds { font-size: 0.8125rem; color: #8f8f8f; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.vx-kind {
    flex: none; font-family: 'Geist Mono', ui-monospace, monospace; font-size: 0.6875rem;
    color: #a1a1a1; border: 1px solid #2e2e2e; border-radius: 9999px; padding: 2px 9px;
}
.vx-kind.llm { color: #ededed; border-color: #454545; background: #1a1a1a; }
.vx-mcards { display: flex; flex-direction: column; gap: 12px; }
.vx-mcard { border: 1px solid #1f1f1f; border-radius: 12px; background: #0a0a0a; padding: 18px 20px; }
.vx-mcard h4 { margin: 0 0 6px 0; font-size: 0.9375rem; font-weight: 600; letter-spacing: -0.02em; color: #ededed; }
.vx-mcard p { margin: 0; font-size: 0.8125rem; line-height: 1.55; color: #a1a1a1; }

/* chat suggestions rendered inside the chatbot */
#chat-panel .examples button, #chat-panel button.example {
    background: #0a0a0a !important; border: 1px solid #2e2e2e !important;
    border-radius: 12px !important; color: #ededed !important; text-align: left !important;
    box-shadow: none !important;
}
#chat-panel .examples button:hover, #chat-panel button.example:hover {
    background: #1a1a1a !important; border-color: #454545 !important;
}

@media (max-width: 860px) {
    .vx-notice, .vx-mon { grid-template-columns: 1fr; }
    .vx-notice > div { border-left: none; border-top: 1px solid #1f1f1f; }
    .vx-notice > div:first-child { border-top: none; }
    .vx-span .ds { display: none; }
}

/* ====== Gradio surfaces ================================================== */
/* one border per card: kill the nested block chrome Gradio adds inside groups */
#corpus-panel, #voice-panel, #provider-panel, #mode-panel {
    border: 1px solid #2e2e2e !important; border-radius: 12px !important;
    background: #0a0a0a !important; box-shadow: none !important;
    padding: 18px !important;
}
/* Gradio 6 repeats the elem_id on an inner wrapper: only the outer one is the card */
#corpus-panel #corpus-panel, #provider-panel #provider-panel, #voice-panel #voice-panel,
#mode-panel #mode-panel {
    border: none !important; padding: 0 !important; background: transparent !important;
}
#corpus-panel .styler, #provider-panel .styler, #voice-panel .styler, #mode-panel .styler {
    background: transparent !important;
}
/* the model id in the disclosure: same chip as inline code elsewhere, readable contrast */
#provider-panel code {
    background: #1a1a1a !important; color: #ededed !important;
    border: 1px solid #2e2e2e; border-radius: 4px; padding: 1px 5px;
}
#corpus-panel .block, #provider-panel .block, #voice-panel .block, #mode-panel .block,
#corpus-panel .form, #provider-panel .form, #voice-panel .form, #mode-panel .form {
    border: none !important; background: transparent !important;
    box-shadow: none !important;
}
.gradio-container .gap { gap: 16px !important; }
span[data-testid="block-info"], .block-title, label > span {
    font-size: 0.8125rem !important; color: #a1a1a1 !important;
    letter-spacing: -0.01em !important;
}

/* upload zone: compact, not a void */
#file-box { min-height: 0 !important; }
#file-box .wrap { font-size: 0.875rem !important; color: #8f8f8f !important; padding: 26px 0 !important; }
#file-box .or { color: #454545 !important; }
#file-box .file-preview, #file-box .file-preview td,
#file-box .file-preview span, #file-box .file-preview p {
    color: #ededed !important; background: transparent !important;
}
#file-box a { color: #ededed !important; text-decoration: underline;
    text-decoration-color: #454545; text-underline-offset: 2px; }
#file-box .file-preview tr { background: #1a1a1a !important; border-color: #2e2e2e !important; }

#status-box textarea, #heard-box textarea {
    font-family: 'Geist Mono', ui-monospace, monospace !important;
    font-size: 0.8125rem !important; background: #000 !important;
    border-radius: 6px !important; border-color: #2e2e2e !important;
}
textarea, input[type="text"] { border-radius: 6px !important; }
::placeholder { color: #8f8f8f !important; }

button.primary, .primary > button {
    border-radius: 6px !important; border: 1px solid #ededed !important;
    font-weight: 500 !important; letter-spacing: -0.01em;
}
button.secondary, .secondary > button {
    border-radius: 6px !important; border: 1px solid #2e2e2e !important;
    background: transparent !important; color: #ededed !important; font-weight: 500 !important;
}
button.secondary:hover, .secondary > button:hover { background: #1a1a1a !important; border-color: #454545 !important; }

/* chat */
#chat-panel { margin-top: 0; }
.message-wrap .bot, .message-wrap .user { border-radius: 12px !important; }
.message.user, .message-wrap .user, div[class*="user"] .message {
    background: #1a1a1a !important; color: #ededed !important; border: 1px solid #2e2e2e !important;
}
.message.bot, .message-wrap .bot {
    background: #0a0a0a !important; color: #ededed !important; border: 1px solid #292929 !important;
}
.message.user *, .message.bot * { color: #ededed; }
.message.bot strong, .message-wrap .bot strong {
    color: #a1a1a1; font-family: 'Geist Mono', ui-monospace, monospace;
    font-size: 0.75rem; font-weight: 400;
}

a { color: #0090ff; text-decoration: none; }
a:hover { text-decoration: underline; }
:focus-visible { outline: none !important; box-shadow: 0 0 0 2px #000, 0 0 0 4px #0072f5 !important; }
[id^="vx-"] { scroll-margin-top: 80px; }  /* clears the sticky nav (60px) */
footer { display: none !important; }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
@media (max-width: 860px) {
    .vx-steps { grid-template-columns: 1fr; }
    .vx-setup-row { grid-template-columns: minmax(0, 1fr); padding: 20px; }
    .vx-step { border-left: none; border-top: 1px solid #1f1f1f; }
    .vx-step:first-child { border-top: none; }
    .vx-sec-head { grid-template-columns: 1fr; gap: 18px; align-items: start; }
    .vx-nav-links { display: none; }
    .vx-nav { gap: 12px; }
    .vx-nav-actions { margin-left: auto; }
    .vx-mark span, .vx-nav-actions .vx-btn { white-space: nowrap; }
}
@media (max-width: 480px) {
    /* phones: keep GitHub in the bar; the hero right below has "Ask a question" */
    .vx-nav-actions .vx-btn-primary { display: none; }
}
"""


# --------------------------------------------------------------------------
# Page furniture
# --------------------------------------------------------------------------
_MARK = (
    '<svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">'
    '<rect x="1.25" y="1.25" width="17.5" height="17.5" rx="5" stroke="#ededed" '
    'stroke-width="1.5"/><path d="M5.5 13.2 14.5 6.8" stroke="#ededed" stroke-width="1.5" '
    'stroke-linecap="round"/><circle cx="6.1" cy="6.6" r="1.5" fill="#ededed"/>'
    '<circle cx="13.9" cy="13.4" r="1.5" fill="#ededed"/></svg>'
)


def _thr(threshold: float) -> str:
    return f"{threshold:.1f}"


def nav_html() -> str:
    """Sticky top bar: the page's single navigation."""
    return f"""
    <div class="vx-nav vx-fullbleed">
      <a class="vx-mark" href="#vx-top">{_MARK}<span>rag-voice-chat</span></a>
      <div class="vx-nav-links">
        <a href="#vx-steps">Guide</a>
        <a href="#vx-how">Architecture</a>
        <a href="#vx-mon">Monitoring</a>
      </div>
      <div class="vx-nav-actions">
        <a class="vx-btn" href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a>
        <a class="vx-btn vx-btn-primary" href="#vx-chat">Start asking</a>
      </div>
    </div>
    """


def hero_html(
    tagline: str,
    corpus_pill: str,
    model: str,
    provider_name: str,
    threshold: float,
    traced: bool,
) -> str:
    """Oversized headline, lede, two pill CTAs, status pills built from live settings."""
    traced_pill = '<span class="vx-pill live">Traced <b>LangSmith</b></span>' if traced else ""
    return f"""
    <div id="vx-top" class="vx-hero vx-fullbleed">
      <h1>INTELLIGENT DOCUMENT <span class="vx-chip">RETRIEVAL</span></h1>
      <p class="vx-lede">{esc(tagline)} Hybrid retrieval, cross-encoder reranking,
      and a refusal gate that declines when there is not enough evidence.</p>
      <div class="vx-hero-actions">
        <a class="vx-btn vx-btn-primary" href="#vx-chat">Ask a question</a>
        <a class="vx-btn" href="#vx-mon">See how it is monitored</a>
      </div>
      <div class="vx-pills">
        <span class="vx-pill live">Corpus <b>{esc(corpus_pill)}</b></span>
        <span class="vx-pill">Model <b>{esc(model)}</b></span>
        <span class="vx-pill">Provider <b>{esc(provider_name)}</b></span>
        <span class="vx-pill">Refusal gate <b>{_thr(threshold)}</b></span>
        {traced_pill}
      </div>
    </div>
    """


def _step_cells(steps: list[tuple[str, str]]) -> str:
    return "".join(
        f'<div class="vx-step"><span class="vx-num">0{i}</span><h3>{title}</h3><p>{body}</p></div>'
        for i, (title, body) in enumerate(steps, start=1)
    )


def steps_html(demo: bool, threshold: float) -> str:
    """The guide. The public demo shows both ways to use the system, side by side."""
    if demo:
        hosted = [
            (
                "Pick a question",
                "Choose <b>Hosted</b> in the workspace, then start from a suggestion or "
                "write your own question about the framework.",
            ),
            (
                "Check the citation",
                "Every answer lists the document and page of each excerpt shown to "
                "the model. Open the PDF at that page and verify the claim.",
            ),
            (
                "Probe the edges",
                "Ask something the framework does not cover. When the best reranked "
                f"excerpt scores below <code>{_thr(threshold)}</code>, the answering "
                "model is never called and the system says so instead of guessing.",
            ),
        ]
        local = [
            (
                "Clone and install",
                "Choose <b>Local</b> in the workspace for the exact commands. You need "
                "Python 3.10+ and <code>Ollama</code> for the local model.",
            ),
            (
                "Start it on your machine",
                "One command opens the same interface on <code>127.0.0.1</code>. The "
                "local engine is the default, so nothing leaves your computer.",
            ),
            (
                "Ask your own documents",
                "Upload your PDFs and ask. Answers cite their pages, and the same "
                "refusal gate declines what your documents don't support.",
            ),
        ]
        return f"""
    <div id="vx-steps" class="vx-section">
      <div class="vx-sec-head">
        <div>
          <p class="vx-eyebrow">Guide</p>
          <h2>Two ways to use it</h2>
        </div>
        <p><b>Hosted</b>: ask the preloaded framework right here, nothing to install.
        <b>Local</b>: run it on your own machine and ask your own documents.</p>
      </div>
      <div class="vx-track">
        <div class="vx-track-head"><h3>Hosted</h3><p>Try it here &middot; no setup</p></div>
        <div class="vx-steps">{_step_cells(hosted)}</div>
      </div>
      <div class="vx-track">
        <div class="vx-track-head"><h3>Local</h3><p>Your machine &middot; your documents</p></div>
        <div class="vx-steps">{_step_cells(local)}</div>
      </div>
    </div>
    """

    steps = [
        (
            "Add a document",
            "Drop a PDF below. It is chunked, embedded with <code>fastembed</code>, and "
            "written to the Chroma index on this machine; the BM25 index rebuilds on "
            "every upload so both searches stay in sync.",
        ),
        (
            "Choose an answer engine",
            "<code>local</code> keeps documents, embeddings and answers on this machine. "
            "<code>hosted</code> sends your question and the retrieved excerpts to the "
            "configured API. The disclosure updates as you switch.",
        ),
        (
            "Ask, then check the evidence",
            "Each answer lists the source and page it used. When the reranked score "
            f"falls below <code>{_thr(threshold)}</code> the system declines instead "
            "of guessing.",
        ),
    ]
    return f"""
    <div id="vx-steps" class="vx-section">
      <div class="vx-sec-head">
        <div>
          <p class="vx-eyebrow">Guide</p>
          <h2>Using it takes three steps</h2>
        </div>
        <p>Your documents are indexed on this machine, and every answer points back
        at the page it came from.</p>
      </div>
      <div class="vx-steps">{_step_cells(steps)}</div>
    </div>
    """


def workspace_head_html(demo: bool, corpus_name: str) -> str:
    if demo:
        title = "Ask the framework"
        body = (
            f"<b>Hosted</b> answers from {esc(corpus_name)} right here; one suggestion "
            "sits deliberately outside the document &mdash; try it to watch the gate "
            "decline. <b>Local</b> shows how to run it on your own documents."
        )
    else:
        title = "Try it on your own document"
        body = (
            "Upload a PDF, choose where the answer is generated, and ask. "
            "Uploaded PDFs are stored in the index on this machine."
        )
    return f"""
    <div id="vx-chat" class="vx-section" style="padding-bottom:0;">
      <div class="vx-sec-head" style="margin-bottom:24px;">
        <div><p class="vx-eyebrow">Workspace</p><h2>{title}</h2></div>
        <p>{body}</p>
      </div>
    </div>
    """


def local_setup_html() -> str:
    """What a visitor sees after choosing Local: how to run the system themselves."""
    readme = f"{REPO_URL}#quickstart--native-full-voice"
    return f"""
    <div class="vx-setup">
      <div class="vx-setup-row">
        <span class="vx-num">01</span>
        <div>
          <h3>Install the prerequisites</h3>
          <p>Python 3.10+, about 8 GB of RAM and 5 GB of disk. Install
          <a href="https://ollama.com" target="_blank" rel="noopener">Ollama</a>, which runs
          the model on your computer, then download the model:</p>
          <pre>ollama pull llama3.2:3b</pre>
        </div>
      </div>
      <div class="vx-setup-row">
        <span class="vx-num">02</span>
        <div>
          <h3>Clone and install</h3>
          <pre>git clone {REPO_URL}.git
cd AI-voice-chat-RAG-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env</pre>
          <p>The defaults in <code>.env</code> are local and private.</p>
        </div>
      </div>
      <div class="vx-setup-row">
        <span class="vx-num">03</span>
        <div>
          <h3>Start it</h3>
          <pre>python -m scripts.run_ui</pre>
          <p>Open <code>http://127.0.0.1:7860</code>. The first run downloads the embedding
          and reranker models (about 160 MB) and can take a few minutes.</p>
        </div>
      </div>
      <div class="vx-setup-row">
        <span class="vx-num">04</span>
        <div>
          <h3>Ask your own documents</h3>
          <p>Upload a PDF in the workspace and ask. With the <code>local</code> engine,
          documents, embeddings and answers stay on your computer. Voice needs an
          Apple Silicon Mac; the <a href="{readme}" target="_blank" rel="noopener">README
          quickstart</a> covers it and the optional hosted engine.</p>
        </div>
      </div>
    </div>
    """


def data_notice_html(
    corpus_name: str,
    hosted: bool,
    provider_name: str,
    model: str,
    traced: bool,
    retention_days: int,
    attribution: str,
) -> str:
    """Three-cell disclosure: what the corpus is, where text goes, what is recorded."""
    if hosted:
        engine = (
            '<div><h4><span class="vx-dot amber"></span>Hosted model</h4>'
            f"<p>Your question and the retrieved excerpts are sent to "
            f"{esc(provider_name)} to generate the answer with "
            f"<code>{esc(model)}</code>.</p></div>"
        )
    else:
        engine = (
            '<div><h4><span class="vx-dot"></span>Local model</h4>'
            f"<p>Answers are generated on this server by <code>{esc(model)}</code>. "
            "Nothing is sent to a third-party model API.</p></div>"
        )
    if traced:
        mon = (
            '<div><h4><span class="vx-dot"></span>Monitored</h4>'
            "<p>Each question, its retrieved excerpts and the answer are recorded "
            f"in LangSmith and kept for {retention_days} days. Please don't enter "
            "personal information.</p></div>"
        )
    else:
        mon = (
            '<div><h4><span class="vx-dot gray"></span>Not monitored</h4>'
            "<p>Tracing is off in this environment; requests are not recorded.</p></div>"
        )
    return f"""
    <div class="vx-notice">
      <div><h4><span class="vx-dot"></span>Read-only corpus</h4>
        <p>This public demo answers from {esc(corpus_name)} only. Uploads are
        disabled, so every visitor queries the same document.</p></div>
      {engine}
      {mon}
    </div>
    <p class="vx-attrib">{esc(attribution)}</p>
    """


def flow_html(llm_short: str, threshold: float, agent: str = "") -> str:
    """System flow as inline SVG: nodes, curved edges, edge labels. `agent` is the
    search agent's model name when it is on: the page must describe what really runs."""
    if agent:
        lede = f"""A small model ({esc(agent)}) plans several searches and reads pages.
        Each search runs lexical and dense retrieval, fuses the two rankings and reorders
        them with a cross-encoder. Then everything found is scored against your original
        question, and a deterministic threshold decides whether the answering model is
        called at all."""
        searches = "<span><i>Agentic search:</i> &nbsp;the model searches, the gate decides</span>"
    else:
        lede = """A question runs through lexical and dense search in parallel, the two
        rankings are fused, a cross-encoder reorders what survives, and a
        deterministic threshold decides whether the answering model is called at all."""
        searches = ""
    return f"""
    <div id="vx-how" class="vx-section vx-section-dots">
      <div class="vx-sec-head">
        <div>
          <p class="vx-eyebrow">Architecture</p>
          <h2>Two retrievers, one gate, every claim traceable</h2>
        </div>
        <p>{lede}</p>
      </div>

      <svg class="vx-diagram" viewBox="0 0 1120 330" xmlns="http://www.w3.org/2000/svg"
           role="img" aria-label="Flow: question, hybrid retrieval, fusion, reranking, refusal gate, cited answer or refusal">
        <defs>
          <marker id="vxarrow" viewBox="0 0 10 10" refX="9" refY="5"
                  markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#454545"/>
          </marker>
        </defs>

        <path class="e" d="M100 163 C 126 163 126 101 152 101" marker-end="url(#vxarrow)"/>
        <path class="e" d="M100 167 C 126 167 126 223 152 223" marker-end="url(#vxarrow)"/>
        <path class="e" d="M284 101 C 318 101 318 163 350 163" marker-end="url(#vxarrow)"/>
        <path class="e" d="M284 223 C 318 223 318 167 350 167" marker-end="url(#vxarrow)"/>
        <path class="e" d="M458 165 L 526 165" marker-end="url(#vxarrow)"/>
        <path class="e" d="M674 165 L 736 165" marker-end="url(#vxarrow)"/>
        <path class="e" d="M868 163 C 912 163 912 100 956 100" marker-end="url(#vxarrow)"/>
        <path class="ed" d="M868 167 C 912 167 912 236 956 236" marker-end="url(#vxarrow)"/>

        <rect class="n" x="2" y="141" width="120" height="48" rx="10"/>
        <text class="t" x="62" y="162" text-anchor="middle">Question</text>
        <text class="s" x="62" y="178" text-anchor="middle">ui · voice · api</text>

        <rect class="n" x="152" y="77" width="132" height="48" rx="10"/>
        <text class="t" x="218" y="98" text-anchor="middle">BM25</text>
        <text class="s" x="218" y="114" text-anchor="middle">lexical overlap</text>

        <rect class="n" x="152" y="199" width="132" height="48" rx="10"/>
        <text class="t" x="218" y="220" text-anchor="middle">Vector search</text>
        <text class="s" x="218" y="236" text-anchor="middle">fastembed / ONNX</text>

        <rect class="n" x="350" y="139" width="108" height="52" rx="10"/>
        <text class="t" x="404" y="161" text-anchor="middle">RRF fuse</text>
        <text class="s" x="404" y="177" text-anchor="middle">rank, not score</text>

        <rect class="n" x="526" y="139" width="148" height="52" rx="10"/>
        <text class="t" x="600" y="161" text-anchor="middle">Cross-encoder</text>
        <text class="s" x="600" y="177" text-anchor="middle">MiniLM rerank</text>

        <rect class="n gate" x="736" y="139" width="132" height="52" rx="10"/>
        <text class="t" x="802" y="161" text-anchor="middle">Refusal gate</text>
        <text class="s" x="802" y="177" text-anchor="middle">score vs {_thr(threshold)}</text>

        <rect class="n" x="956" y="74" width="160" height="52" rx="10"/>
        <text class="t" x="1036" y="96" text-anchor="middle">Cited answer</text>
        <text class="s" x="1036" y="112" text-anchor="middle">{esc(llm_short)} LLM</text>

        <rect class="n" x="956" y="210" width="160" height="52" rx="10"/>
        <text class="t" x="1036" y="232" text-anchor="middle">Declines</text>
        <text class="s" x="1036" y="248" text-anchor="middle">no answer is written</text>

        <rect class="lp" x="468" y="152" width="48" height="20" rx="10"/>
        <text class="lt" x="492" y="166" text-anchor="middle">top-k</text>
        <rect class="lp" x="884" y="106" width="44" height="20" rx="10"/>
        <text class="lt" x="906" y="120" text-anchor="middle">pass</text>
        <rect class="lp" x="880" y="192" width="52" height="20" rx="10"/>
        <text class="lt" x="906" y="206" text-anchor="middle">below</text>
      </svg>

      <div class="vx-legend">
        <span><i>Deterministic:</i> &nbsp;the gate is a numeric threshold, not an LLM decision</span>
        {searches}
        <span><i>Swappable:</i> &nbsp;local Ollama or a hosted API, switched at request time</span>
        <span><i>Measured:</i> &nbsp;Ragas faithfulness runs as a CI quality gate</span>
      </div>
    </div>
    """


def monitoring_html(
    traced: bool, retention_days: int, rerank_top_k: int, threshold: float, agent: bool = False
) -> str:
    """How a request appears in LangSmith: span tree plus what each label is for."""
    status = (
        '<span class="vx-pill live">Live <b>LangSmith</b></span>'
        if traced
        else '<span class="vx-pill">Tracing <b>off in this environment</b></span>'
    )

    def row(depth: int, glyph: str, name: str, desc: str, kind: str, alt: bool = False) -> str:
        pad = "&nbsp;&nbsp;&nbsp;" * max(depth - 1, 0)
        tw = f'<span class="tw">{pad}{glyph}</span>' if depth else ""
        cls = "vx-row alt" if alt else "vx-row"
        return (
            f'<div class="{cls}"><div class="vx-span">{tw}'
            f'<span class="nm">{name}</span><span class="ds">{desc}</span></div>'
            f'<span class="vx-kind {kind}">{kind}</span></div>'
        )

    if agent:
        find = [
            row(1, "├─", "agent", "a small model picks the next search", "llm"),
            row(1, "├─", "tools", "search or read_page &middot; repeats, at most 5 calls", "chain"),
            row(1, "├─", "gate", "scores all evidence against the original question", "chain"),
        ]
    else:
        keeps = f"BM25 + vector &rarr; RRF &rarr; rerank, keeps top {rerank_top_k}"
        find = [row(1, "├─", "retrieve", keeps, "chain")]

    rows = "".join(
        [
            row(0, "", "rag-question", "root run &middot; tagged ui | voice | api", "chain"),
            *find,
            row(1, "├─", "generate", "grounded prompt with labelled excerpts", "chain"),
            row(2, "└─", "ChatOpenAI", "prompt, completion, token usage, latency", "llm"),
            row(
                1,
                "└─",
                "refuse",
                f"replaces generate when top score &lt; {_thr(threshold)}",
                "chain",
                alt=True,
            ),
        ]
    )

    return f"""
    <div id="vx-mon" class="vx-section">
      <div class="vx-mon-head">
        <p class="vx-eyebrow">Observability</p>
        <h2>Every question leaves a trace</h2>

        <div class="vx-mon-intro">
          <p>Each request becomes one LangSmith trace. LangGraph records every
          node as a child span, and the OpenAI-compatible client is wrapped, so
          model calls appear with their prompt, tokens and latency.</p>
          <div class="vx-pills">{status}
            <span class="vx-pill">Retention <b>{retention_days} days</b></span></div>
        </div>
      </div>

      <div class="vx-mon">
        <div class="vx-trace">
          <div class="vx-trace-bar"><span>trace &middot; <b>rag-question</b></span>
            <span>span structure &middot; illustrative</span></div>
          {rows}
          <div class="vx-trace-foot">metadata &nbsp;<b>channel</b> &middot;
            <b>app_version</b> &nbsp;&middot;&nbsp; captured per span &nbsp;inputs,
            outputs, latency, errors</div>
        </div>

        <div class="vx-mcards">
          <div class="vx-mcard"><h4>Tagged by channel</h4>
            <p>Runs carry a <code>ui</code>, <code>voice</code> or <code>api</code> tag.
            Synthetic traffic adds <code>smoke-test</code> or <code>benchmark</code>,
            so live metrics keep real visitors separate.</p></div>
          <div class="vx-mcard"><h4>Pinned to a build</h4>
            <p>Every trace records <code>app_version</code>, the git commit of the
            image that served it, so a quality drop maps to the deploy that caused it.</p></div>
          <div class="vx-mcard"><h4>Refusals are auditable</h4>
            <p>A question refused by the gate has no <code>generate</code> span.
            The gate's decision is visible in the trace, not inferred from the answer.</p></div>
        </div>
      </div>
    </div>
    """


def footer_html() -> str:
    return f"""
    <div class="vx-footer">
      <span>rag-voice-chat &middot; hybrid retrieval with an evaluation harness</span>
      <span><a href="{REPO_URL}" target="_blank" rel="noopener">github.com/CharlieDS05</a></span>
    </div>
    """
