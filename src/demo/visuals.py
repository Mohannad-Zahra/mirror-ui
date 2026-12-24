"""
Warm editorial HTML/SVG visual components for the Mirror-UI Gradio demo.

Matches the Mirror-UI presentation design system:
  - Warm ivory canvas (#FAF7F4), charcoal ink (#262522), muted ink (#5E5B55)
  - Terracotta accent (#C85A31), soft blush (#FCF1EE), warm sand (#F3EEE7)
  - Hairline dividers (#E4DED4), Montserrat headings + Roboto body
  - Open-canvas diagrams with minimal nested borders
"""

from __future__ import annotations

import base64
import html
import io
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

try:
    from PIL import Image
except Exception:  # pragma: no cover - Pillow is a core repo dependency
    Image = None  # type: ignore[assignment]

# Exact Mirror-UI circular emblem with vertical terracotta mirror axis.
MIRROR_LOGO_SVG = """
<svg class="mui-logo" viewBox="0 0 120 120" width="46" height="46" role="img" aria-label="Mirror-UI emblem">
  <circle cx="60" cy="60" r="56" fill="#FCF1EE" stroke="#E4DED4" stroke-width="1.5"/>
  <!-- Left wireframe INPUT -->
  <rect x="18" y="30" width="32" height="54" rx="4" fill="none" stroke="#5E5B55" stroke-width="1.5" stroke-dasharray="3.5 2.5"/>
  <line x1="23" y1="38" x2="36" y2="38" stroke="#5E5B55" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="40" y1="38" x2="45" y2="38" stroke="#5E5B55" stroke-width="1.8" stroke-linecap="round"/>
  <rect x="23" y="44" width="22" height="12" rx="2" fill="none" stroke="#5E5B55" stroke-width="1.2"/>
  <line x1="26" y1="48" x2="38" y2="48" stroke="#5E5B55" stroke-width="1.3" stroke-linecap="round"/>
  <line x1="26" y1="52" x2="34" y2="52" stroke="#C5BEB3" stroke-width="1.2" stroke-linecap="round"/>
  <rect x="23" y="60" width="6" height="8" rx="1.5" fill="none" stroke="#5E5B55" stroke-width="1.1"/>
  <rect x="31" y="60" width="6" height="8" rx="1.5" fill="none" stroke="#5E5B55" stroke-width="1.1"/>
  <rect x="39" y="60" width="6" height="8" rx="1.5" fill="none" stroke="#5E5B55" stroke-width="1.1"/>
  <rect x="23" y="72" width="14" height="6" rx="1.5" fill="none" stroke="#5E5B55" stroke-width="1.2"/>
  <!-- Right rendered REACT UI -->
  <rect x="70" y="30" width="32" height="54" rx="4" fill="#FFFFFF" stroke="#E4DED4" stroke-width="1.2"/>
  <path d="M70 34a4 4 0 0 1 4-4h24a4 4 0 0 1 4 4v7H70z" fill="#262522"/>
  <circle cx="75" cy="35.5" r="1.5" fill="#C85A31"/>
  <rect x="89" y="33.5" width="9" height="4" rx="1.2" fill="#C85A31"/>
  <rect x="74" y="45" width="24" height="11" rx="2" fill="#FCF1EE"/>
  <line x1="77" y1="49" x2="90" y2="49" stroke="#262522" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="77" y1="53" x2="86" y2="53" stroke="#9B958C" stroke-width="1.3" stroke-linecap="round"/>
  <rect x="74" y="60" width="6.8" height="8" rx="1.5" fill="#F3EEE7"/>
  <rect x="82.6" y="60" width="6.8" height="8" rx="1.5" fill="#F3EEE7"/>
  <rect x="91.2" y="60" width="6.8" height="8" rx="1.5" fill="#F3EEE7"/>
  <rect x="74" y="72" width="15" height="6" rx="1.5" fill="#C85A31"/>
  <!-- Vertical terracotta mirror axis -->
  <line x1="60" y1="18" x2="60" y2="102" stroke="#C85A31" stroke-width="2"/>
  <polygon points="60,12 64,18 60,24 56,18" fill="#C85A31"/>
  <polygon points="60,96 64,102 60,108 56,102" fill="#C85A31"/>
  <circle cx="60" cy="60" r="4.5" fill="#FAF7F4" stroke="#C85A31" stroke-width="2"/>
</svg>
""".strip()

EDITORIAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@500;600;700;800&family=Roboto:wght@400;500;700&display=swap');

:root, .gradio-container {
    --mui-canvas: #FAF7F4;
    --mui-surface: #FFFFFF;
    --mui-sand: #F3EEE7;
    --mui-blush: #FCF1EE;
    --mui-ink: #262522;
    --mui-muted: #5E5B55;
    --mui-subtle: #8C867D;
    --mui-border: #E4DED4;
    --mui-accent: #C85A31;
    --mui-accent-hover: #AD4925;
    --mui-accent-soft: #F7DCD2;
    --mui-font-display: 'Montserrat', 'Segoe UI', system-ui, sans-serif;
    --mui-font-body: 'Roboto', 'Segoe UI', system-ui, sans-serif;
    --mui-font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;

    background-color: var(--mui-canvas) !important;
    color: var(--mui-ink) !important;
    font-family: var(--mui-font-body) !important;
    max-width: 1440px !important;
    margin: 0 auto !important;
}

body {
    background-color: var(--mui-canvas) !important;
    color: var(--mui-ink) !important;
}

/* Remove heavy Gradio container boxes while keeping clean hairline frames on interactive surfaces */
.gradio-container .panel,
.gradio-container .form,
.gradio-container .gr-box,
.gradio-container .gr-panel,
.gradio-container .styler {
    background: transparent !important;
    border-color: transparent !important;
    box-shadow: none !important;
}
.gradio-container .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.gradio-container footer {
    display: none !important;
}

/* Subtle clean surfaces for empty/active Gradio File, Image, JSON, and Dropdown controls */
.gradio-container .file-preview,
.gradio-container .upload-container,
.gradio-container [data-testid="file-upload"],
.gradio-container .image-container,
.gradio-container .json-holder {
    background: var(--mui-surface) !important;
    border: 1px solid var(--mui-border) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
.gradio-container .image-container .empty,
.gradio-container [data-testid="file-upload"] .empty {
    min-height: 110px !important;
}
.gradio-container .block-label,
.gradio-container span[data-testid="block-info"] {
    font-family: var(--mui-font-display) !important;
    font-size: 0.66rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
    color: var(--mui-muted) !important;
    background: transparent !important;
    border: none !important;
    margin-bottom: 0.3rem !important;
    padding: 0 !important;
}

/* Header */
.mui-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.5rem;
    padding: 0.75rem 0 0.85rem 0;
    border-bottom: 1px solid var(--mui-border);
    margin-bottom: 0.5rem;
}
.mui-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.mui-logo {
    flex: 0 0 auto;
    display: block;
}
.mui-wordmark {
    font-family: var(--mui-font-display);
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--mui-ink);
    line-height: 1.1;
}
.mui-tagline {
    font-family: var(--mui-font-body);
    font-size: 0.78rem;
    color: var(--mui-muted);
    margin-top: 0.15rem;
}
.mui-backend-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: var(--mui-font-display);
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--mui-muted);
    padding: 0.35rem 0.75rem;
    border-bottom: 1px solid var(--mui-border);
    white-space: nowrap;
}
.mui-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex: 0 0 auto;
}
.mui-dot--live { background: var(--mui-accent); }
.mui-dot--local { background: var(--mui-ink); }
.mui-dot--muted { background: #B8B0A4; }

/* Primary 2-page underline tabs */
.mui-top-tabs > .tab-nav,
.mui-top-tabs > [role="tablist"],
.mui-sub-tabs > .tab-nav,
.mui-sub-tabs > [role="tablist"] {
    border-bottom: 1px solid var(--mui-border) !important;
    background: transparent !important;
    gap: 1.75rem !important;
    padding: 0 !important;
    margin-bottom: 1rem !important;
}
.mui-top-tabs > .tab-nav button,
.mui-top-tabs > [role="tablist"] button[role="tab"] {
    font-family: var(--mui-font-display) !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    color: var(--mui-muted) !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.65rem 0.15rem !important;
    opacity: 1 !important;
    transition: color 0.15s ease, border-color 0.15s ease;
}
.mui-top-tabs > .tab-nav button:hover,
.mui-top-tabs > [role="tablist"] button[role="tab"]:hover {
    color: var(--mui-ink) !important;
}
.mui-top-tabs > .tab-nav button.selected,
.mui-top-tabs > [role="tablist"] button[role="tab"][aria-selected="true"] {
    color: var(--mui-ink) !important;
    font-weight: 700 !important;
    border-bottom: 2px solid var(--mui-accent) !important;
}
.mui-top-tabs > .tabitem,
.mui-sub-tabs > .tabitem {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

/* Sub-tabs (quiet bottom links aesthetic) */
.mui-sub-tabs {
    margin-top: 1.25rem;
    padding-top: 0.5rem;
    border-top: 1px solid var(--mui-border);
}
.mui-sub-tabs > .tab-nav,
.mui-sub-tabs > [role="tablist"] {
    border-bottom: 1px solid var(--mui-border) !important;
    gap: 1.4rem !important;
    margin-bottom: 0.85rem !important;
}
.mui-sub-tabs > .tab-nav button,
.mui-sub-tabs > [role="tablist"] button[role="tab"] {
    font-family: var(--mui-font-display) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: var(--mui-muted) !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.5rem 0.1rem !important;
    opacity: 1 !important;
}
.mui-sub-tabs > .tab-nav button.selected,
.mui-sub-tabs > [role="tablist"] button[role="tab"][aria-selected="true"] {
    color: var(--mui-accent) !important;
    border-bottom: 2px solid var(--mui-accent) !important;
}

/* Slim editorial control strip */
.mui-control-strip {
    display: flex;
    align-items: center !important;
    gap: 1rem !important;
    padding: 0.25rem 0 0.85rem 0 !important;
    border-bottom: 1px solid var(--mui-border) !important;
    margin-bottom: 1.05rem !important;
}
.mui-control-strip label span,
.mui-control-strip .block label > span {
    font-family: var(--mui-font-display) !important;
    font-size: 0.65rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: var(--mui-muted) !important;
}
.mui-control-strip input[type="text"],
.mui-control-strip select,
.mui-control-strip .wrap-inner,
.mui-control-strip .secondary-wrap {
    background: var(--mui-surface) !important;
    border: 1px solid var(--mui-border) !important;
    border-radius: 6px !important;
    color: var(--mui-ink) !important;
}
.mui-control-strip .upload-button,
.mui-control-strip .file-preview,
.mui-control-strip .upload-container {
    background: var(--mui-surface) !important;
    border: 1px dashed #C8BEB0 !important;
    border-radius: 6px !important;
    color: var(--mui-ink) !important;
    min-height: 46px !important;
    max-height: 76px !important;
}
.mui-control-strip .upload-container .wrap,
.mui-control-strip .center.boundedheight {
    min-height: 52px !important;
    height: auto !important;
    padding: 1.15rem 0.5rem 0.35rem 0.5rem !important;
    font-size: 0.76rem !important;
}
.mui-control-strip [data-testid="file-upload"] .upload-text,
.mui-control-strip [data-testid="file-upload"] .wrap > span {
    line-height: 1.25 !important;
}
.mui-control-strip input[type="checkbox"] {
    -webkit-appearance: none !important;
    appearance: none !important;
    width: 16px !important;
    height: 16px !important;
    border: 1.5px solid var(--mui-ink) !important;
    border-radius: 4px !important;
    background: var(--mui-surface) !important;
    cursor: pointer !important;
    position: relative !important;
    flex: 0 0 auto !important;
    margin: 0 !important;
}
.mui-control-strip input[type="checkbox"]:checked {
    background: var(--mui-accent) !important;
    border-color: var(--mui-accent) !important;
}
.mui-control-strip input[type="checkbox"]:checked::after {
    content: "";
    position: absolute;
    left: 4.5px;
    top: 1.5px;
    width: 4.5px;
    height: 8.5px;
    border: solid #FFFFFF;
    border-width: 0 2px 2px 0;
    transform: rotate(45deg);
}
.mui-control-strip .mui-cb-wrap label {
    display: inline-flex !important;
    align-items: center !important;
    gap: 0.5rem !important;
    padding-top: 1.15rem !important;
    cursor: pointer !important;
}
button.primary, .gradio-container button.primary {
    background-color: var(--mui-accent) !important;
    border: 1px solid var(--mui-accent) !important;
    color: #FFFFFF !important;
    font-family: var(--mui-font-display) !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    border-radius: 6px !important;
    box-shadow: none !important;
    padding: 0.65rem 1.25rem !important;
    margin-top: 0.85rem !important;
    transition: background-color 0.15s ease;
}
button.primary:hover, .gradio-container button.primary:hover {
    background-color: var(--mui-accent-hover) !important;
    border-color: var(--mui-accent-hover) !important;
}

/* Section eyebrows */
.mui-eyebrow {
    font-family: var(--mui-font-display);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--mui-accent);
    margin: 0;
}
.mui-eyebrow--ink {
    color: var(--mui-ink);
}
.mui-h2 {
    font-family: var(--mui-font-display);
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--mui-ink);
    margin: 0.2rem 0 0 0;
}

/* Pipeline Execution Ribbon */
.mui-ribbon-wrap {
    padding: 0.4rem 0 1.25rem 0;
    border-bottom: 1px solid var(--mui-border);
    margin-bottom: 0.5rem;
}
.mui-ribbon-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 1.15rem;
}
.mui-legend {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 1.15rem;
    font-family: var(--mui-font-body);
    font-size: 0.76rem;
    color: var(--mui-muted);
}
.mui-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}
.mui-legend-swatch {
    width: 14px;
    height: 2.5px;
    display: inline-block;
    border-radius: 2px;
}
.mui-legend-swatch--det { background: var(--mui-ink); }
.mui-legend-swatch--ai { background: var(--mui-accent); }
.mui-legend-swatch--dash {
    background: transparent;
    border-top: 2px dashed var(--mui-accent);
    height: 0;
    border-radius: 0;
}
.mui-legend-ring {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    border: 2px solid var(--mui-accent);
    display: inline-block;
}
.mui-ribbon-svg {
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
}

/* Active pulse ring — opt-in for motion preference */
.mui-pulse-ring {
    opacity: 0.35;
}
@media (prefers-reduced-motion: no-preference) {
    .mui-pulse-ring {
        transform-box: fill-box;
        transform-origin: center;
        animation: mui-pulse 2.2s ease-out infinite;
    }
}
@keyframes mui-pulse {
    0% { opacity: 0.55; transform: scale(1); }
    75% { opacity: 0; transform: scale(1.42); }
    100% { opacity: 0; transform: scale(1.42); }
}

/* Main 2-column Live Output Split */
.mui-stage-split {
    gap: 2.25rem !important;
    padding: 0.75rem 0 0.5rem 0 !important;
    align-items: flex-start !important;
}

/* Interactive Diamond-Axis Mirror Compare Slider */
.mui-mirror-section {
    width: 100%;
}
.mui-mirror-labels {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.55rem;
}
.mui-mirror-side {
    font-family: var(--mui-font-display);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--mui-muted);
}
.mui-mirror-side--right {
    color: var(--mui-accent);
}
.mui-mirror {
    --pos: 50%;
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    background: var(--mui-surface);
    border: 1px solid var(--mui-border);
    border-radius: 6px;
    overflow: hidden;
    user-select: none;
}
.mui-mirror-layer {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    background: #FFFFFF;
    pointer-events: none;
}
.mui-mirror-right {
    clip-path: inset(0 0 0 var(--pos));
}
.mui-mirror-placeholder {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 1.5rem;
    background: var(--mui-sand);
    color: var(--mui-muted);
    font-family: var(--mui-font-body);
    font-size: 0.84rem;
    gap: 0.45rem;
}
.mui-mirror-placeholder--right {
    left: var(--pos);
    right: 0;
    width: auto;
    clip-path: none !important;
    padding: 1.25rem 1.1rem;
    border-left: none;
}
.mui-mirror-placeholder strong {
    font-family: var(--mui-font-display);
    font-size: 0.82rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--mui-ink);
}
.mui-mirror-axis {
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--pos);
    width: 2px;
    background: var(--mui-accent);
    transform: translateX(-50%);
    pointer-events: none;
    z-index: 3;
}
.mui-mirror-axis::before,
.mui-mirror-axis::after {
    content: "";
    position: absolute;
    left: 50%;
    width: 10px;
    height: 10px;
    background: var(--mui-accent);
    transform: translate(-50%, 0) rotate(45deg);
}
.mui-mirror-axis::before { top: 6px; }
.mui-mirror-axis::after { bottom: 6px; }
.mui-mirror-knob {
    position: absolute;
    top: 50%;
    left: 50%;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--mui-canvas);
    border: 2.5px solid var(--mui-accent);
    transform: translate(-50%, -50%);
}
.mui-mirror-range {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    margin: 0;
    opacity: 0;
    cursor: ew-resize;
    z-index: 4;
}
.mui-mirror-range:focus-visible ~ .mui-mirror-axis .mui-mirror-knob {
    outline: 2px solid var(--mui-accent);
    outline-offset: 4px;
}
.mui-mirror-caption {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 0.5rem;
    font-size: 0.76rem;
    color: var(--mui-muted);
}

/* Score Progression Inline Chart & KPIs */
.mui-score-panel {
    width: 100%;
    padding-top: 0.1rem;
}
.mui-chart-svg {
    width: 100%;
    height: auto;
    display: block;
    margin-top: 0.55rem;
}
.mui-kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-top: 1.1rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--mui-border);
}
.mui-kpi-val {
    font-family: var(--mui-font-display);
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--mui-accent);
    line-height: 1.05;
}
.mui-kpi-val--ink {
    color: var(--mui-ink);
}
.mui-kpi-label {
    font-family: var(--mui-font-display);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--mui-muted);
    margin-top: 0.25rem;
}
.mui-kpi-sub {
    font-size: 0.74rem;
    color: var(--mui-subtle);
    margin-top: 0.75rem;
}

/* Code viewer — warm sand editorial light surface (never a black terminal box) */
.mui-code-viewer .cm-editor,
.mui-code-viewer .cm-scroller,
.mui-code-viewer textarea,
.mui-code-viewer pre {
    background-color: var(--mui-sand) !important;
    color: var(--mui-ink) !important;
    font-family: var(--mui-font-mono) !important;
    font-size: 0.82rem !important;
    border: 1px solid var(--mui-border) !important;
    border-radius: 6px !important;
}

/* Quiet activity timeline (replaces dark monospace box) */
.mui-timeline {
    display: flex;
    flex-direction: column;
    gap: 0;
    border-top: 1px solid var(--mui-border);
}
.mui-timeline-row {
    display: grid;
    grid-template-columns: 76px 1fr;
    gap: 1rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid var(--mui-border);
    font-size: 0.82rem;
    color: var(--mui-ink);
}
.mui-timeline-time {
    font-family: var(--mui-font-mono);
    font-size: 0.76rem;
    color: var(--mui-accent);
}
.mui-timeline-msg {
    font-family: var(--mui-font-body);
    color: var(--mui-ink);
}

/* Visual UIR Tree (dot connectors, zero nested boxes) */
.mui-tree {
    font-family: var(--mui-font-body);
    font-size: 0.83rem;
    line-height: 1.5;
    padding: 0.5rem 0;
}
.mui-tree ul {
    list-style: none;
    margin: 0.15rem 0 0.15rem 1.25rem;
    padding: 0 0 0 0.85rem;
    border-left: 1px solid var(--mui-border);
}
.mui-tree > ul {
    margin-left: 0;
    padding-left: 0;
    border-left: none;
}
.mui-tree li {
    position: relative;
    padding: 0.22rem 0;
}
.mui-tree-node {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}
.mui-tree-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--mui-ink);
    flex: 0 0 auto;
}
.mui-tree-dot--pattern {
    background: var(--mui-accent);
}
.mui-tree-dot--root {
    width: 10px;
    height: 10px;
    background: var(--mui-accent);
}
.mui-tree-type {
    font-family: var(--mui-font-display);
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--mui-ink);
}
.mui-tree-text {
    color: var(--mui-muted);
    font-size: 0.78rem;
}
.mui-tree-tag {
    font-family: var(--mui-font-display);
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--mui-accent);
    background: var(--mui-blush);
    padding: 0.08rem 0.4rem;
    border-radius: 3px;
}

/* Page 2: Architecture & Live X-Ray */
.mui-arch-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 0.25rem 0 1rem 0;
}
.mui-arch-svg {
    width: 100%;
    height: auto;
    display: block;
}
.mui-pillars {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 2rem;
    margin-top: 1.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid var(--mui-border);
}
.mui-pillar-title {
    font-family: var(--mui-font-display);
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--mui-ink);
    margin: 0 0 0.35rem 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.mui-pillar-num {
    color: var(--mui-accent);
    margin-right: 0.35rem;
}
.mui-pillar-desc {
    font-size: 0.82rem;
    line-height: 1.48;
    color: var(--mui-muted);
    margin: 0;
}
.mui-arch-live-note {
    margin-top: 1.15rem;
    padding: 0.65rem 0.9rem;
    background: var(--mui-blush);
    border-left: 3px solid var(--mui-accent);
    font-size: 0.8rem;
    color: var(--mui-ink);
}

/* Downloads & general Gradio labels */
.mui-downloads label span,
.gradio-container label > span,
.prose, .markdown-text {
    color: var(--mui-ink) !important;
}
.mui-downloads {
    margin-top: 1rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--mui-border);
}
.mui-downloads .file-preview {
    background: var(--mui-surface) !important;
    border: 1px solid var(--mui-border) !important;
    border-radius: 6px !important;
}

@media (max-width: 900px) {
    .mui-pillars {
        grid-template-columns: repeat(2, 1fr);
        gap: 1.25rem;
    }
    .mui-header {
        flex-direction: column;
        align-items: flex-start;
    }
}
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_score(val: Any, digits: int = 2) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}"
    return "-"


def _image_to_data_uri(path_str: Optional[str], max_width: int = 1280) -> Optional[str]:
    """Encode a local image file as a compact data URI for reliable Gradio HTML rendering."""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        if Image is not None and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            with Image.open(p) as img:
                img = img.convert("RGB")
                if img.width > max_width:
                    ratio = max_width / float(img.width)
                    img = img.resize((max_width, max(1, int(img.height * ratio))))
                buf = io.BytesIO()
                img.save(buf, format="PNG", optimize=True)
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/png;base64,{encoded}"
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        encoded = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    except Exception:
        return None


def _backend_status_badge(mock_llm: bool = False) -> str:
    if mock_llm:
        return '<span class="mui-backend-pill"><span class="mui-dot mui-dot--muted"></span>Mock Mode</span>'
    remote_url = (os.environ.get("MIRROR_UI_REMOTE_URL") or "").strip()
    llm_url = (os.environ.get("MIRROR_UI_LLM_BASE_URL") or "").strip()
    if remote_url or llm_url:
        return (
            '<span class="mui-backend-pill">'
            '<span class="mui-dot mui-dot--live"></span>'
            'Remote GPU Connected'
            "</span>"
        )
    return (
        '<span class="mui-backend-pill">'
        '<span class="mui-dot mui-dot--local"></span>'
        'Local / Configured Profile'
        "</span>"
    )


def render_header_html(*, mock_llm: bool = False) -> str:
    return (
        '<header class="mui-header">'
        '  <div class="mui-brand">'
        f"    {MIRROR_LOGO_SVG}"
        '    <div>'
        '      <div class="mui-wordmark">Mirror-UI</div>'
        '      <div class="mui-tagline">Screenshot-to-React via Meta-Harness Evolution</div>'
        '    </div>'
        '  </div>'
        f"  {_backend_status_badge(mock_llm=mock_llm)}"
        "</header>"
    )


def default_stage_meta() -> Dict[str, Any]:
    return {
        "active_stage": None,
        "completed": [],
        "modality": "Ready",
        "size": "",
        "vlm_elements": None,
        "ocr_regions": None,
        "cv_added": None,
        "cv_relabeled": None,
        "cv_snapped": None,
        "uir_nodes": None,
        "schema_valid": None,
        "components_count": None,
        "use_rag": None,
        "validation_status": None,
        "files_generated": None,
        "syntax_repairs": None,
        "render_ok": None,
        "iterations": None,
        "max_iters": 3,
        "composite": None,
        "ssim": None,
        "cw_ssim": None,
        "clip": None,
        "elapsed_s": None,
        "input_name": "",
        "done": False,
        "error": None,
        "profile_name": "laptop",
    }


def _stage_state(stage_id: str, meta: Mapping[str, Any]) -> str:
    completed = set(meta.get("completed") or ())
    if meta.get("done") and stage_id in completed:
        return "done"
    if meta.get("active_stage") == stage_id and not meta.get("done"):
        return "active"
    if stage_id in completed:
        return "done"
    return "pending"


def render_pipeline_ribbon(meta: Optional[Mapping[str, Any]] = None) -> str:
    m = dict(default_stage_meta())
    if meta:
        m.update(meta)

    s1 = _stage_state("s1", m)
    s2 = _stage_state("s2", m)
    s3 = _stage_state("s3", m)
    s4 = _stage_state("s4", m)
    s5 = _stage_state("s5", m)
    s6 = _stage_state("s6", m)

    # Dynamic concise micro-labels from live events
    sub1 = f"{m['modality']}" + (f" · {m['size']}" if m.get("size") else "")
    if m.get("vlm_elements") is not None:
        snap = f" · +{m['cv_snapped']} snap" if m.get("cv_snapped") else ""
        sub2 = f"{m['vlm_elements']} VLM · {m.get('ocr_regions', 0)} OCR{snap}"
    else:
        sub2 = "Deterministic + VLM"
    if m.get("uir_nodes") is not None:
        ok = "valid" if m.get("schema_valid") else "checked"
        sub3 = f"{m['uir_nodes']} nodes · {ok}"
    else:
        sub3 = "Frozen Contract"
    if m.get("components_count") is not None:
        rag_lbl = "RAG on" if m.get("use_rag") else "no RAG"
        sub4 = f"{m['components_count']} comp · {rag_lbl}"
    else:
        sub4 = "qwen3-0.6b + SLM"
    if m.get("validation_status"):
        files_n = m.get("files_generated") or 0
        sub5 = f"{m['validation_status']} · {files_n} files"
    else:
        sub5 = "AST · Chromium"
    if m.get("iterations") is not None:
        sub6 = f"Iter {m['iterations']} / {m.get('max_iters', 3)} · Best kept"
    elif s6 == "active":
        sub6 = "Comparing & refining..."
    else:
        sub6 = "Bounded <= 3 iters"

    def bar_attrs(kind: str, st: str) -> tuple[str, float]:
        if st == "pending":
            return "#E4DED4", 2.5
        if kind == "det":
            return "#262522", 3.5
        if kind == "ai":
            return "#C85A31", 3.5
        return "#C85A31", 3.5

    def text_color(st: str, kind: str) -> str:
        if st == "active":
            return "#C85A31"
        if st == "done":
            return "#262522"
        return "#8C867D"

    def num_color(st: str) -> str:
        if st == "active":
            return "#C85A31"
        if st == "done":
            return "#262522"
        return "#9A9389"

    def pulse(cx: float, cy: float, st: str) -> str:
        if st != "active":
            return ""
        return (
            f'<circle cx="{cx}" cy="{cy}" r="14" fill="none" stroke="#C85A31" stroke-width="1.8" class="mui-pulse-ring"/>'
            f'<circle cx="{cx}" cy="{cy}" r="14" fill="#FCF1EE" stroke="#C85A31" stroke-width="1.2"/>'
        )

    b1_c, b1_w = bar_attrs("det", s1)
    b3_c, b3_w = bar_attrs("ai", s3)
    b4_c, b4_w = bar_attrs("ai", s4)
    b5_c, b5_w = bar_attrs("det", s5)
    b6_c, b6_w = bar_attrs("ai", s6)

    # Split bar for stage 02 (Deterministic OCR/CV + Probabilistic VLM)
    s2_left_c = "#262522" if s2 != "pending" else "#E4DED4"
    s2_right_c = "#C85A31" if s2 != "pending" else "#E4DED4"
    s2_h = 3.5 if s2 != "pending" else 2.5

    stage_status_text = "READY TO RUN"
    if m.get("error"):
        stage_status_text = "ERROR REPORTED"
    elif m.get("done"):
        el = f" · {m['elapsed_s']:.1f}s" if isinstance(m.get("elapsed_s"), (int, float)) else ""
        stage_status_text = f"COMPLETE{el}"
    elif m.get("active_stage"):
        idx_map = {"s1": "01", "s2": "02", "s3": "03", "s4": "04", "s5": "05", "s6": "06"}
        stage_status_text = f"STAGE {idx_map.get(m['active_stage'], '--')} OF 06"

    svg = f"""
    <svg class="mui-ribbon-svg" viewBox="0 0 1200 205" role="img" aria-label="Mirror-UI six-stage execution pipeline">
      <defs>
        <marker id="mui-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 1 1 L 8 5 L 1 9" fill="none" stroke="#8C867D" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        </marker>
        <marker id="mui-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 1 1 L 8 5 L 1 9" fill="none" stroke="#C85A31" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
        </marker>
      </defs>

      <!-- AI Harness Dashed Boundary around stages 04-06 -->
      <rect x="598" y="18" width="586" height="122" rx="14" fill="none" stroke="#C85A31" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="5 4"/>
      <rect x="780" y="8" width="224" height="20" rx="10" fill="#FAF7F4"/>
      <text x="892" y="22" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="10" font-weight="700" letter-spacing="0.09em" fill="#5E5B55">AI HARNESS · FROZEN WEIGHTS</text>

      <!-- UIR v1.0.0 Blush Highlight -->
      <rect x="394" y="34" width="166" height="90" rx="10" fill="#FCF1EE" stroke="#EBCBC0" stroke-width="1.2"/>

      <!-- Stage 01: Input (Deterministic) -->
      {pulse(148, 56, s1)}
      <text x="22" y="64" font-family="Montserrat, sans-serif" font-size="25" font-weight="700" fill="{num_color(s1)}">01</text>
      <g transform="translate(138, 46)" stroke="{text_color(s1, 'det')}" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round">
        <rect x="0" y="2" width="19" height="15" rx="2"/>
        <circle cx="6" cy="7.5" r="1.5"/>
        <path d="M2 15l5-4.5 3.5 3 3-2.5 3.5 4"/>
      </g>
      <text x="22" y="90" font-family="Montserrat, sans-serif" font-size="14" font-weight="700" fill="{text_color(s1, 'det')}">Input</text>
      <text x="22" y="109" font-family="Roboto, sans-serif" font-size="11.5" fill="#5E5B55">{_esc(sub1[:24])}</text>
      <line x1="22" y1="124" x2="160" y2="124" stroke="{b1_c}" stroke-width="{b1_w}" stroke-linecap="round"/>

      <!-- Arrow 01 -> 02 -->
      <line x1="172" y1="80" x2="194" y2="80" stroke="#8C867D" stroke-width="1.4" marker-end="url(#mui-arr)"/>

      <!-- Stage 02: Vision + CV (Split Deterministic + VLM) -->
      {pulse(340, 56, s2)}
      <text x="208" y="64" font-family="Montserrat, sans-serif" font-size="25" font-weight="700" fill="{num_color(s2)}">02</text>
      <g transform="translate(330, 45)" stroke="{text_color(s2, 'ai')}" stroke-width="1.6" fill="none" stroke-linecap="round">
        <circle cx="3" cy="10" r="2.2"/>
        <circle cx="15" cy="4" r="2.2"/>
        <circle cx="15" cy="16" r="2.2"/>
        <path d="M5.2 9.2L12.8 4.8M5.2 10.8L12.8 15.2"/>
      </g>
      <text x="208" y="90" font-family="Montserrat, sans-serif" font-size="14" font-weight="700" fill="{text_color(s2, 'det')}">Vision + CV</text>
      <text x="208" y="109" font-family="Roboto, sans-serif" font-size="11.5" fill="#5E5B55">{_esc(sub2[:26])}</text>
      <line x1="208" y1="124" x2="282" y2="124" stroke="{s2_left_c}" stroke-width="{s2_h}" stroke-linecap="round"/>
      <line x1="286" y1="124" x2="354" y2="124" stroke="{s2_right_c}" stroke-width="{s2_h}" stroke-linecap="round"/>

      <!-- Arrow 02 -> 03 -->
      <line x1="366" y1="80" x2="388" y2="80" stroke="#8C867D" stroke-width="1.4" marker-end="url(#mui-arr)"/>

      <!-- Stage 03: UIR v1.0.0 (Frozen Contract) -->
      {pulse(534, 56, s3)}
      <text x="410" y="64" font-family="Montserrat, sans-serif" font-size="25" font-weight="700" fill="{num_color(s3)}">03</text>
      <g transform="translate(524, 46)" stroke="#C85A31" stroke-width="1.6" fill="none" stroke-linejoin="round">
        <rect x="0" y="2" width="18" height="15" rx="2"/>
        <line x1="0" y1="7" x2="18" y2="7"/>
        <line x1="7" y1="7" x2="7" y2="17"/>
      </g>
      <text x="410" y="90" font-family="Montserrat, sans-serif" font-size="14" font-weight="700" fill="#262522">UIR v1.0.0</text>
      <text x="410" y="109" font-family="Roboto, sans-serif" font-size="11.5" fill="#5E5B55">{_esc(sub3[:30])}</text>
      <line x1="410" y1="124" x2="544" y2="124" stroke="{b3_c}" stroke-width="{b3_w}" stroke-linecap="round"/>

      <!-- Arrow 03 -> 04 -->
      <line x1="566" y1="80" x2="606" y2="80" stroke="#C85A31" stroke-width="1.5" marker-end="url(#mui-arr-acc)"/>

      <!-- Stage 04: Agent + RAG + SLM -->
      {pulse(750, 56, s4)}
      <text x="618" y="64" font-family="Montserrat, sans-serif" font-size="25" font-weight="700" fill="{num_color(s4)}">04</text>
      <g transform="translate(740, 46)" stroke="{text_color(s4, 'ai')}" stroke-width="1.6" fill="none" stroke-linejoin="round">
        <polygon points="9,1 18,5.5 9,10 0,5.5"/>
        <polyline points="0,10 9,14.5 18,10"/>
        <polyline points="0,14 9,18.5 18,14"/>
      </g>
      <text x="618" y="90" font-family="Montserrat, sans-serif" font-size="14" font-weight="700" fill="{text_color(s4, 'ai')}">Agent + RAG</text>
      <text x="618" y="109" font-family="Roboto, sans-serif" font-size="11.5" fill="#5E5B55">{_esc(sub4[:24])}</text>
      <line x1="618" y1="124" x2="762" y2="124" stroke="{b4_c}" stroke-width="{b4_w}" stroke-linecap="round"/>

      <!-- Arrow 04 -> 05 -->
      <line x1="774" y1="80" x2="796" y2="80" stroke="#8C867D" stroke-width="1.4" marker-end="url(#mui-arr)"/>

      <!-- Stage 05: Gate & Render -->
      {pulse(944, 56, s5)}
      <text x="812" y="64" font-family="Montserrat, sans-serif" font-size="25" font-weight="700" fill="{num_color(s5)}">05</text>
      <g transform="translate(934, 46)" stroke="{text_color(s5, 'det')}" stroke-width="1.6" fill="none" stroke-linejoin="round">
        <rect x="0" y="2" width="19" height="15" rx="2"/>
        <line x1="0" y1="6.5" x2="19" y2="6.5"/>
        <circle cx="3.5" cy="4.2" r="0.7" fill="#5E5B55" stroke="none"/>
        <circle cx="6.5" cy="4.2" r="0.7" fill="#5E5B55" stroke="none"/>
      </g>
      <text x="812" y="90" font-family="Montserrat, sans-serif" font-size="14" font-weight="700" fill="{text_color(s5, 'det')}">Gate &amp; Render</text>
      <text x="812" y="109" font-family="Roboto, sans-serif" font-size="11.5" fill="#5E5B55">{_esc(sub5[:25])}</text>
      <line x1="812" y1="124" x2="956" y2="124" stroke="{b5_c}" stroke-width="{b5_w}" stroke-linecap="round"/>

      <!-- Arrow 05 -> 06 -->
      <line x1="968" y1="80" x2="990" y2="80" stroke="#8C867D" stroke-width="1.4" marker-end="url(#mui-arr)"/>

      <!-- Stage 06: Self-Correct Loop -->
      {pulse(1140, 56, s6)}
      <text x="1006" y="64" font-family="Montserrat, sans-serif" font-size="25" font-weight="700" fill="{num_color(s6)}">06</text>
      <g transform="translate(1131, 46)" stroke="{text_color(s6, 'ai')}" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round">
        <path d="M16 8a7 7 0 1 0-1.8 5.2"/>
        <polyline points="16,3.5 16,8.2 11.4,8.2"/>
      </g>
      <text x="1006" y="90" font-family="Montserrat, sans-serif" font-size="14" font-weight="700" fill="{text_color(s6, 'ai')}">Self-Correct</text>
      <text x="1006" y="109" font-family="Roboto, sans-serif" font-size="11.5" fill="#5E5B55">{_esc(sub6[:25])}</text>
      <line x1="1006" y1="124" x2="1152" y2="124" stroke="{b6_c}" stroke-width="{b6_w}" stroke-linecap="round"/>

      <!-- Dashed Self-Correction Feedback Arc -->
      <path d="M 1082 138 Q 890 198 696 139" fill="none" stroke="#C85A31" stroke-opacity="0.7" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#mui-arr-acc)"/>
      <rect x="794" y="162" width="196" height="22" rx="11" fill="#FCF1EE" stroke="#EBCBC0" stroke-width="1"/>
      <text x="892" y="177" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="#C85A31">BOUNDED LOOP &lt;= 3 ITERS</text>
    </svg>
    """

    return (
        '<section class="mui-ribbon-wrap">'
        '  <div class="mui-ribbon-top">'
        f'    <p class="mui-eyebrow mui-eyebrow--ink">PIPELINE EXECUTION · {_esc(stage_status_text)}</p>'
        '    <div class="mui-legend">'
        '      <span class="mui-legend-item"><span class="mui-legend-swatch mui-legend-swatch--det"></span>Deterministic</span>'
        '      <span class="mui-legend-item"><span class="mui-legend-swatch mui-legend-swatch--ai"></span>SLM / RAG / Agent</span>'
        '      <span class="mui-legend-item"><span class="mui-legend-swatch mui-legend-swatch--dash"></span>AI Harness</span>'
        '      <span class="mui-legend-item"><span class="mui-legend-ring"></span>Self-Correction Loop</span>'
        '    </div>'
        '  </div>'
        f"  {svg}"
        "</section>"
    )


def render_mirror_compare_html(
    input_image_path: Optional[str] = None,
    render_image_path: Optional[str] = None,
    *,
    meta: Optional[Mapping[str, Any]] = None,
) -> str:
    """Interactive before/after comparison using the terracotta diamond mirror axis."""
    in_uri = _image_to_data_uri(input_image_path)
    out_uri = _image_to_data_uri(render_image_path)
    m = meta or {}
    in_name = _esc(m.get("input_name") or (Path(input_image_path).name if input_image_path else "No image uploaded"))

    if not in_uri and not out_uri:
        body = (
            '<div class="mui-mirror-placeholder">'
            '  <strong>Mirror Comparison Ready</strong>'
            '  <span>Upload a UI screenshot, wireframe, or sketch — or choose a sample fixture — and click Run Pipeline.</span>'
            '</div>'
        )
    elif in_uri and not out_uri:
        wait_note = (
            "Pipeline running — Playwright Chromium render will appear on the right."
            if m.get("active_stage") and not m.get("done")
            else "Run the pipeline with Playwright enabled to compare the live rendered React output."
        )
        body = (
            f'<img class="mui-mirror-layer" src="{in_uri}" alt="Uploaded input UI screenshot" />'
            '<div class="mui-mirror-placeholder mui-mirror-placeholder--right">'
            '  <strong>Awaiting React UI Render</strong>'
            f'  <span>{_esc(wait_note)}</span>'
            '</div>'
        )
    else:
        left_img = f'<img class="mui-mirror-layer" src="{in_uri}" alt="Uploaded input UI screenshot" />' if in_uri else ""
        right_img = f'<img class="mui-mirror-layer mui-mirror-right" src="{out_uri}" alt="Playwright rendered React output" />' if out_uri else ""
        body = f"{left_img}{right_img}"

    slider_ctrl = (
        '<input class="mui-mirror-range" type="range" min="0" max="100" value="50" '
        'aria-label="Drag to compare input screenshot and rendered React output" '
        'oninput="const m=this.closest(\'.mui-mirror\');m.style.setProperty(\'--pos\',this.value+\'%\');'
        'const lbl=this.closest(\'.mui-mirror-section\').querySelector(\'.mui-split-pct\');'
        'if(lbl)lbl.textContent=this.value+\'% / \'+(100-Number(this.value))+\'%\';" />'
        '<div class="mui-mirror-axis" aria-hidden="true"><div class="mui-mirror-knob"></div></div>'
    )

    return (
        '<section class="mui-mirror-section">'
        '  <div class="mui-eyebrow mui-eyebrow--ink" style="margin-bottom:0.55rem;">REAL-TIME MIRROR COMPARISON</div>'
        '  <div class="mui-mirror-labels">'
        '    <span class="mui-mirror-side">Input</span>'
        '    <span class="mui-mirror-side mui-mirror-side--right">React UI</span>'
        '  </div>'
        f'  <div class="mui-mirror" style="--pos:50%;">{body}{slider_ctrl}</div>'
        '  <div class="mui-mirror-caption">'
        f'    <span>{in_name}</span>'
        '    <span class="mui-split-pct">50% / 50%</span>'
        '  </div>'
        '</section>'
    )


def render_score_chart_html(
    score_rows: Optional[Sequence[Sequence[Any]]] = None,
    *,
    meta: Optional[Mapping[str, Any]] = None,
) -> str:
    """Airy inline SVG score progression chart directly on the warm ivory canvas."""
    rows = list(score_rows or ())
    m = meta or {}

    comp_pts: List[tuple[int, float]] = []
    ssim_pts: List[tuple[int, float]] = []
    last_comp: Optional[float] = m.get("composite")
    last_ssim: Optional[float] = m.get("ssim")
    last_clip: Optional[float] = m.get("clip")
    last_cw: Optional[float] = m.get("cw_ssim")

    for idx, r in enumerate(rows, start=1):
        if len(r) < 5:
            continue
        it = int(r[0]) if isinstance(r[0], (int, float)) else idx
        if isinstance(r[1], (int, float)):
            ssim_pts.append((it, float(r[1])))
            last_ssim = float(r[1])
        if isinstance(r[2], (int, float)):
            last_cw = float(r[2])
        if isinstance(r[3], (int, float)):
            last_clip = float(r[3])
        if isinstance(r[4], (int, float)):
            comp_pts.append((it, float(r[4])))
            last_comp = float(r[4])

    W, H = 440, 185
    pad_l, pad_r, pad_t, pad_b = 38, 22, 18, 28
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    grid_lines = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - tick)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" stroke="#E4DED4" stroke-width="1" stroke-dasharray="3 3"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="Roboto, sans-serif" font-size="10.5" fill="#8C867D">{tick:.2f}</text>'
        )

    def map_pts(pts: List[tuple[int, float]]) -> List[tuple[float, float, int, float]]:
        if not pts:
            return []
        if len(pts) == 1:
            it, v = pts[0]
            return [(pad_l + plot_w * 0.5, pad_t + plot_h * (1.0 - max(0.0, min(1.0, v))), it, v)]
        max_n = len(pts) - 1
        out = []
        for i, (it, v) in enumerate(pts):
            x = pad_l + plot_w * (i / max_n)
            y = pad_t + plot_h * (1.0 - max(0.0, min(1.0, v)))
            out.append((x, y, it, v))
        return out

    series_svg = ""
    if comp_pts:
        mapped_ssim = map_pts(ssim_pts)
        if len(mapped_ssim) >= 2:
            d_s = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _, _) in enumerate(mapped_ssim))
            series_svg += f'<path d="{d_s}" fill="none" stroke="#262522" stroke-opacity="0.45" stroke-width="1.6" stroke-dasharray="4 3"/>'

        mapped = map_pts(comp_pts)
        if len(mapped) >= 2:
            d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _, _) in enumerate(mapped))
            area = f"{d} L{mapped[-1][0]:.1f},{pad_t + plot_h:.1f} L{mapped[0][0]:.1f},{pad_t + plot_h:.1f} Z"
            series_svg += f'<path d="{area}" fill="#C85A31" fill-opacity="0.08"/>'
            series_svg += f'<path d="{d}" fill="none" stroke="#C85A31" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        for x, y, it, val in mapped:
            series_svg += (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#C85A31" stroke="#FAF7F4" stroke-width="2"/>'
                f'<text x="{x:.1f}" y="{max(12, y - 10):.1f}" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11" font-weight="700" fill="#C85A31">{val:.2f}</text>'
                f'<text x="{x:.1f}" y="{H - 8}" text-anchor="middle" font-family="Roboto, sans-serif" font-size="11" fill="#5E5B55">Iter {it}</text>'
            )
    else:
        series_svg = (
            f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
            'font-family="Roboto, sans-serif" font-size="12" fill="#8C867D">'
            'Live scores plot here after render &amp; comparison'
            "</text>"
        )

    cw_note = f"CW-SSIM: {_fmt_score(last_cw, 4)}" if isinstance(last_cw, (int, float)) else "CW-SSIM: Pending"

    return (
        '<section class="mui-score-panel">'
        '  <div class="mui-eyebrow mui-eyebrow--ink">LIVE SCORE PROGRESSION</div>'
        f'  <svg class="mui-chart-svg" viewBox="0 0 {W} {H}" role="img" aria-label="Composite visual score progression by iteration">'
        f'    {"".join(grid_lines)}'
        f'    {series_svg}'
        '  </svg>'
        '  <div class="mui-kpi-row">'
        f'    <div><div class="mui-kpi-val">{_fmt_score(last_comp, 2)}</div><div class="mui-kpi-label">Composite</div></div>'
        f'    <div><div class="mui-kpi-val mui-kpi-val--ink">{_fmt_score(last_ssim, 2)}</div><div class="mui-kpi-label">SSIM</div></div>'
        f'    <div><div class="mui-kpi-val mui-kpi-val--ink">{_fmt_score(last_clip, 2)}</div><div class="mui-kpi-label">CLIP</div></div>'
        '  </div>'
        f'  <div class="mui-kpi-sub">{_esc(cw_note)} · Solid line = Composite · Dashed = SSIM</div>'
        '</section>'
    )


def render_uir_tree_html(uir_tree: Optional[Mapping[str, Any]]) -> str:
    """Minimal dot-connector visual hierarchy tree for ui_tree.json."""
    if not uir_tree or not isinstance(uir_tree, Mapping):
        return (
            '<div class="mui-tree" style="color:#5E5B55;padding:1rem 0;">'
            "Run the pipeline to inspect the frozen UIR v1.0.0 element hierarchy."
            "</div>"
        )

    root = uir_tree.get("root")
    if not isinstance(root, Mapping):
        return '<div class="mui-tree" style="color:#5E5B55;">UIR document has no root node.</div>'

    max_nodes = 140
    counter = [0]

    def build_node(node: Mapping[str, Any], is_root: bool = False) -> str:
        if counter[0] >= max_nodes:
            return ""
        counter[0] += 1
        ntype = str(node.get("type") or "node")
        label = str(node.get("text") or node.get("id") or "")
        if len(label) > 42:
            label = label[:39] + "..."
        is_pattern = bool(node.get("repeated_pattern") or node.get("pattern_group"))
        dot_cls = "mui-tree-dot mui-tree-dot--root" if is_root else (
            "mui-tree-dot mui-tree-dot--pattern" if is_pattern else "mui-tree-dot"
        )
        tag = '<span class="mui-tree-tag">repeated pattern</span>' if is_pattern else ""
        layout = node.get("layout") if isinstance(node.get("layout"), Mapping) else {}
        direction = layout.get("direction") or layout.get("display")
        layout_tag = f'<span class="mui-tree-text">[{_esc(direction)}]</span>' if direction else ""

        children = node.get("children") or []
        child_html = ""
        if isinstance(children, list) and children:
            items = "".join(build_node(c) for c in children if isinstance(c, Mapping))
            if items:
                child_html = f"<ul>{items}</ul>"

        return (
            "<li>"
            '  <div class="mui-tree-node">'
            f'    <span class="{dot_cls}"></span>'
            f'    <span class="mui-tree-type">{_esc(ntype)}</span>'
            f'    {layout_tag}'
            f'    <span class="mui-tree-text">{_esc(label)}</span>'
            f"    {tag}"
            "  </div>"
            f"  {child_html}"
            "</li>"
        )

    modality = uir_tree.get("modality") or "unknown"
    dims = uir_tree.get("image_dimensions") or {}
    dims_txt = f"{dims.get('width', '?')}x{dims.get('height', '?')}" if isinstance(dims, Mapping) else ""
    header = (
        '<div class="mui-eyebrow" style="margin-bottom:0.55rem;">'
        f'FROZEN UIR v1.0.0 · {_esc(modality)} · {_esc(dims_txt)}'
        "</div>"
    )
    return f'{header}<div class="mui-tree"><ul>{build_node(root, is_root=True)}</ul></div>'


def render_activity_timeline_html(feed_text: str) -> str:
    """Clean editorial timeline replacing the dark monospace textarea."""
    if not feed_text or not feed_text.strip():
        return (
            '<div class="mui-timeline">'
            '  <div class="mui-timeline-row">'
            '    <span class="mui-timeline-time">0.00s</span>'
            '    <span class="mui-timeline-msg">Ready — upload an image or pick a sample fixture to start.</span>'
            '  </div>'
            '</div>'
        )
    rows: List[str] = []
    for line in feed_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and "]" in line:
            ts, msg = line[1:].split("]", 1)
            rows.append(
                '<div class="mui-timeline-row">'
                f'  <span class="mui-timeline-time">{_esc(ts.strip())}</span>'
                f'  <span class="mui-timeline-msg">{_esc(msg.strip())}</span>'
                "</div>"
            )
        else:
            rows.append(
                '<div class="mui-timeline-row">'
                '  <span class="mui-timeline-time">info</span>'
                f'  <span class="mui-timeline-msg">{_esc(line)}</span>'
                "</div>"
            )
    return f'<div class="mui-timeline">{"".join(rows)}</div>'


def render_architecture_xray_html(meta: Optional[Mapping[str, Any]] = None) -> str:
    """Page 2 centerpiece: open-canvas visual diagram highlighting all 6 project pillars."""
    m = dict(default_stage_meta())
    if meta:
        m.update(meta)

    snap_label = f"+{m['cv_snapped']} snapped" if m.get("cv_snapped") is not None else "snap &amp; relabel"
    uir_label = f"{m['uir_nodes']} nodes" if m.get("uir_nodes") is not None else "Frozen Contract"
    rag_label = f"{m['components_count']} comp" if m.get("components_count") is not None else "qwen3-0.6b · CPU"
    loop_label = (
        f"Iter {m['iterations']}/{m.get('max_iters', 3)} kept"
        if m.get("iterations") is not None
        else "&lt;= 3 ITERS"
    )
    comp_score_txt = _fmt_score(m.get("composite"), 2) if m.get("composite") is not None else "Pending"

    active = m.get("active_stage")
    done = set(m.get("completed") or ())

    def ring_fill(stage_id: str, base_stroke: str) -> str:
        if active == stage_id and not m.get("done"):
            return f'fill="#FCF1EE" stroke="#C85A31" stroke-width="2.5"'
        if stage_id in done:
            return f'fill="#FCF1EE" stroke="{base_stroke}" stroke-width="2"'
        return f'fill="#FAF7F4" stroke="{base_stroke}" stroke-width="1.8"'

    live_banner = ""
    if m.get("done") and not m.get("error"):
        live_banner = (
            '<div class="mui-arch-live-note">'
            f'<strong>Latest run telemetry:</strong> {_esc(m.get("modality"))} input · '
            f'{_esc(m.get("vlm_elements") or 0)} VLM boxes / {_esc(m.get("ocr_regions") or 0)} OCR regions · '
            f'{_esc(m.get("uir_nodes") or 0)} UIR nodes · '
            f'Validation: {_esc(m.get("validation_status") or "n/a")} · '
            f'Composite: {_esc(comp_score_txt)}'
            "</div>"
        )

    svg = f"""
    <svg class="mui-arch-svg" viewBox="0 0 1200 420" role="img" aria-label="Mirror-UI architecture highlighting Deterministic Flows, UIR Contract, AI Harness, Agent Orchestration, Hierarchical RAG, Frozen SLM, and Self-Correction Loop">
      <defs>
        <marker id="ax-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 1 1 L 8 5 L 1 9" fill="none" stroke="#5E5B55" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        </marker>
        <marker id="ax-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 1 1 L 8 5 L 1 9" fill="none" stroke="#C85A31" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        </marker>
      </defs>

      <!-- Left Zone Label: Deterministic Vision Flow -->
      <text x="16" y="34" font-family="Montserrat, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.09em" fill="#C85A31">DETERMINISTIC VISION FLOW</text>
      <line x1="16" y1="44" x2="438" y2="44" stroke="#E4DED4" stroke-width="1.2"/>

      <!-- Input Screenshot -->
      <g transform="translate(18, 168)">
        <rect x="6" y="0" width="38" height="28" rx="3" fill="#FFFFFF" stroke="#262522" stroke-width="1.5"/>
        <rect x="6" y="0" width="38" height="7" rx="2" fill="#262522"/>
        <rect x="11" y="12" width="12" height="10" rx="1.5" fill="#F3EEE7"/>
        <rect x="26" y="12" width="13" height="4" rx="1" fill="#E4DED4"/>
        <rect x="26" y="18" width="9" height="4" rx="1" fill="#E4DED4"/>
        <text x="25" y="48" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">Input</text>
        <text x="25" y="63" text-anchor="middle" font-family="Roboto, sans-serif" font-size="10.5" fill="#5E5B55">Screenshot</text>
      </g>

      <!-- Parallel Fork Lines -->
      <path d="M 76 182 Q 100 182 100 132 L 122 132" fill="none" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>
      <path d="M 76 182 Q 100 182 100 232 L 122 232" fill="none" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>

      <!-- ScreenVLM (Probabilistic AI) -->
      <circle cx="164" cy="116" r="6" fill="#C85A31"/>
      <text x="164" y="139" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">ScreenVLM</text>
      <text x="164" y="153" text-anchor="middle" font-family="Roboto, sans-serif" font-size="10" fill="#5E5B55">Semantic boxes</text>

      <!-- EasyOCR (Deterministic) -->
      <circle cx="164" cy="216" r="6" fill="#262522"/>
      <text x="164" y="239" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">EasyOCR</text>
      <text x="164" y="253" text-anchor="middle" font-family="Roboto, sans-serif" font-size="10" fill="#5E5B55">Exact text strings</text>

      <!-- Converge into CV Refine -->
      <path d="M 206 132 Q 226 132 226 182 L 244 182" fill="none" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>
      <path d="M 206 232 Q 226 232 226 182" fill="none" stroke="#5E5B55" stroke-width="1.4"/>

      <!-- CV Refine Snap Visual -->
      <g transform="translate(250, 160)">
        <rect x="4" y="4" width="24" height="22" rx="2" fill="none" stroke="#C85A31" stroke-width="1.3" stroke-dasharray="3 2" transform="rotate(-7 16 15)"/>
        <rect x="10" y="7" width="24" height="22" rx="2" fill="#FFFFFF" stroke="#262522" stroke-width="1.5"/>
        <text x="22" y="48" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">CV Refine</text>
        <text x="22" y="63" text-anchor="middle" font-family="Roboto, sans-serif" font-size="10.5" fill="#5E5B55">{snap_label}</text>
      </g>

      <line x1="298" y1="182" x2="326" y2="182" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>

      <!-- Stages 3-7 Deterministic Layout & Hash -->
      <g transform="translate(332, 166)">
        <text x="50" y="14" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">Stages 3-7</text>
        <text x="50" y="30" text-anchor="middle" font-family="Roboto, sans-serif" font-size="10.5" fill="#5E5B55">Layout &amp; Hash</text>
        <line x1="12" y1="40" x2="88" y2="40" stroke="#262522" stroke-width="2.6" stroke-linecap="round"/>
      </g>

      <!-- Arrow -> Frozen UIR Contract -->
      <line x1="432" y1="182" x2="458" y2="182" stroke="#C85A31" stroke-width="1.6" marker-end="url(#ax-arr-acc)"/>

      <!-- Center Pillar: UIR v1.0.0 Frozen Contract -->
      <rect x="466" y="72" width="118" height="256" rx="12" fill="#FCF1EE" stroke="#EBCBC0" stroke-width="1.3"/>
      <text x="525" y="192" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="13.5" font-weight="700" fill="#262522">UIR v1.0.0</text>
      <text x="525" y="210" text-anchor="middle" font-family="Roboto, sans-serif" font-size="10.5" fill="#5E5B55">{uir_label}</text>
      <text x="525" y="226" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9.5" fill="#8C867D">Bounds · Text · Colors</text>

      <!-- Arrow UIR -> Meta-Harness -->
      <line x1="584" y1="182" x2="618" y2="182" stroke="#C85A31" stroke-width="1.6" marker-end="url(#ax-arr-acc)"/>

      <!-- Right Zone: Single Dashed Meta-Harness Enclosure -->
      <rect x="626" y="54" width="556" height="310" rx="16" fill="none" stroke="#C85A31" stroke-width="1.4" stroke-dasharray="6 4"/>
      <rect x="748" y="44" width="312" height="22" rx="11" fill="#FAF7F4"/>
      <text x="904" y="59" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.09em" fill="#C85A31">META-HARNESS · FROZEN WEIGHTS · ROLLBACK</text>

      <!-- Sub-heading: Agent Orchestration -->
      <text x="904" y="96" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="10" font-weight="700" letter-spacing="0.08em" fill="#5E5B55">AGENT ORCHESTRATION</text>

      <!-- Agent Node 1: Componentize -->
      <circle cx="684" cy="134" r="14" {ring_fill('s4', '#262522')}/>
      <text x="684" y="168" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11.5" font-weight="700" fill="#262522">Componentize</text>
      <line x1="704" y1="134" x2="778" y2="134" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>

      <!-- Agent Node 2: CodeGen Agent -->
      <circle cx="818" cy="134" r="14" {ring_fill('s4', '#C85A31')}/>
      <text x="818" y="168" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11.5" font-weight="700" fill="#262522">CodeGen Agent</text>
      <line x1="838" y1="134" x2="928" y2="134" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>

      <!-- Agent Node 3: Syntax & Import Gate (Shield) -->
      <g transform="translate(954, 118)">
        <path d="M12 1l11 4.5v8.2c0 6.8-4.7 12.2-11 14.3-6.3-2.1-11-7.5-11-14.3V5.5L12 1z" fill="#FAF7F4" stroke="#262522" stroke-width="1.8"/>
      </g>
      <text x="966" y="168" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11.5" font-weight="700" fill="#262522">Syntax &amp; Import</text>
      <text x="966" y="182" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11.5" font-weight="700" fill="#262522">Gate</text>
      <line x1="990" y1="134" x2="1072" y2="134" stroke="#5E5B55" stroke-width="1.4" marker-end="url(#ax-arr)"/>

      <!-- Agent Node 4: Playwright Render -->
      <g transform="translate(1082, 120)">
        <rect x="0" y="0" width="32" height="24" rx="3" fill="#FAF7F4" stroke="#262522" stroke-width="1.7"/>
        <line x1="0" y1="7" x2="32" y2="7" stroke="#262522" stroke-width="1.4"/>
        <circle cx="5" cy="3.5" r="1" fill="#C85A31"/>
        <circle cx="9.5" cy="3.5" r="1" fill="#8C867D"/>
      </g>
      <text x="1098" y="168" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11.5" font-weight="700" fill="#262522">Playwright</text>
      <text x="1098" y="182" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="11.5" font-weight="700" fill="#262522">Render</text>

      <!-- Feeders UP into CodeGen Agent -->
      <!-- Hierarchical RAG -->
      <text x="724" y="246" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="#5E5B55">HIERARCHICAL RAG</text>
      <rect x="676" y="256" width="96" height="17" rx="3" fill="#F3EEE7" stroke="#E4DED4"/>
      <text x="724" y="268" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9.5" fill="#5E5B55">Shell</text>
      <rect x="676" y="276" width="96" height="17" rx="3" fill="#FCF1EE" stroke="#EBCBC0"/>
      <text x="724" y="288" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9.5" fill="#5E5B55">Section</text>
      <rect x="676" y="296" width="96" height="17" rx="3" fill="#F3EEE7" stroke="#C85A31" stroke-opacity="0.6"/>
      <text x="724" y="308" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9.5" fill="#262522">Component</text>
      <text x="724" y="328" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9.5" fill="#8C867D">{rag_label}</text>
      <path d="M 724 230 L 724 202 Q 724 190 738 190 L 798 190 Q 810 190 810 176" fill="none" stroke="#C85A31" stroke-width="1.5" marker-end="url(#ax-arr-acc)"/>

      <!-- Frozen SLM -->
      <text x="866" y="246" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="#5E5B55">FROZEN SLM</text>
      <text x="866" y="274" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">Qwen2.5-Coder</text>
      <text x="866" y="290" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="12" font-weight="700" fill="#262522">3B / 7B-AWQ</text>
      <line x1="818" y1="302" x2="914" y2="302" stroke="#C85A31" stroke-width="2.5" stroke-linecap="round"/>
      <text x="866" y="320" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9.5" fill="#8C867D">No 1B-4B Fine-Tuning</text>
      <path d="M 866 230 L 866 202 Q 866 190 852 190 L 836 190 Q 826 190 826 176" fill="none" stroke="#C85A31" stroke-width="1.5" marker-end="url(#ax-arr-acc)"/>

      <!-- Self-Correction Loop Arc -->
      <path d="M 1098 192 Q 1098 258 1034 258 Q 966 258 966 196" fill="none" stroke="#C85A31" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#ax-arr-acc)"/>
      <text x="1032" y="210" text-anchor="middle" font-family="Montserrat, sans-serif" font-size="8.8" font-weight="700" letter-spacing="0.05em" fill="#C85A31">SELF-CORRECTION LOOP</text>
      <text x="1032" y="223" text-anchor="middle" font-family="Roboto, sans-serif" font-size="8.8" fill="#5E5B55">({loop_label})</text>
      <circle cx="1076" cy="242" r="4" fill="#FAF7F4" stroke="#C85A31" stroke-width="1.6"/>
      <text x="1096" y="264" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9" fill="#5E5B55">Visual Compare</text>
      <circle cx="1032" cy="258" r="4.5" fill="#C85A31"/>
      <text x="1032" y="282" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9" font-weight="500" fill="#262522">Plan &amp; Targeted Edit</text>
      <circle cx="984" cy="242" r="4" fill="#FAF7F4" stroke="#C85A31" stroke-width="1.6"/>
      <text x="954" y="266" text-anchor="middle" font-family="Roboto, sans-serif" font-size="9" fill="#5E5B55">Monotonic Best</text>
      <!-- Frozen SLM feeds Targeted Edit -->
      <path d="M 866 326 L 866 340 L 1032 340 L 1032 290" fill="none" stroke="#C85A31" stroke-opacity="0.7" stroke-width="1.2" marker-end="url(#ax-arr-acc)"/>
    </svg>
    """

    pillars = """
    <div class="mui-pillars">
      <div>
        <h3 class="mui-pillar-title"><span><span class="mui-pillar-num">01 ·</span>Deterministic Core</span></h3>
        <p class="mui-pillar-desc">Preprocessing, OCR text, CV Refine box snapping, spatial layout hashing, and AST/import gates never hallucinate.</p>
      </div>
      <div>
        <h3 class="mui-pillar-title"><span><span class="mui-pillar-num">02 ·</span>Hierarchical RAG</span></h3>
        <p class="mui-pillar-desc">Retrieves verified React + Tailwind patterns across shell, section, and component scopes via qwen3-0.6b on CPU.</p>
      </div>
      <div>
        <h3 class="mui-pillar-title"><span><span class="mui-pillar-num">03 ·</span>Frozen SLM</span></h3>
        <p class="mui-pillar-desc">Uses the exact same frozen Qwen2.5-Coder weights across iterations; quality lifts come from the harness, not retraining.</p>
      </div>
      <div>
        <h3 class="mui-pillar-title"><span><span class="mui-pillar-num">04 ·</span>Bounded Loop</span></h3>
        <p class="mui-pillar-desc">Renders in headless Chromium, scores geometry and perception, keeps improvements, and rolls back regressions.</p>
      </div>
    </div>
    """

    return (
        '<section>'
        '  <div class="mui-arch-header">'
        '    <div>'
        '      <p class="mui-eyebrow">SYSTEM ARCHITECTURE · LIVE X-RAY</p>'
        '      <h2 class="mui-h2">How Mirror-UI turns pixels into verified React</h2>'
        '    </div>'
        '    <div class="mui-legend">'
        '      <span class="mui-legend-item"><span class="mui-legend-swatch mui-legend-swatch--det"></span>Deterministic</span>'
        '      <span class="mui-legend-item"><span class="mui-legend-swatch mui-legend-swatch--ai"></span>AI / SLM / RAG</span>'
        '      <span class="mui-legend-item"><span class="mui-legend-ring"></span>Agent</span>'
        '      <span class="mui-legend-item"><span class="mui-legend-swatch mui-legend-swatch--dash"></span>AI Harness</span>'
        '    </div>'
        '  </div>'
        f"  {svg}"
        f"  {live_banner}"
        f"  {pillars}"
        "</section>"
    )
