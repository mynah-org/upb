#!/usr/bin/env python3
"""UPB Project Overview v3 (internal research report, December 2026).

Generator: HTML + inline SVG -> Chrome print-to-PDF -> PyMuPDF header/footer stamp.
Visual style matches UPB_project_overview_v2.pdf (A4, navy/teal, Arial/Helvetica).

Usage:
  python3 build_overview_v3.py html
      writes UPB_project_overview_v3.html next to this script (figures/sources inline)
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
      --disable-gpu --no-sandbox --print-to-pdf-no-header \
      --print-to-pdf=UPB_project_overview_v3_raw.pdf UPB_project_overview_v3.html
      (run escalated outside the sandbox; Chrome cannot run sandboxed on this Mac)
  python3 build_overview_v3.py stamp
      stamps running header/footer + page numbers onto the raw PDF ->
      UPB_project_overview_v3.pdf, then renders pages_v3/pNN.png for visual QA

Every quantitative claim is copied from a receipt named in the Source list
(section "Sources and receipt map") and in RECEIPT.md. Conceptual diagrams are
labelled as such; measured charts state panel, seed and estimand.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML_OUT = HERE / "UPB_project_overview_v3.html"
RAW_PDF = HERE / "UPB_project_overview_v3_raw.pdf"
FINAL_PDF = HERE / "UPB_project_overview_v3.pdf"

NAVY = "#16324f"
TEAL = "#0e7c7b"
SLATE = "#7d8ea3"
AMBER = "#b97a1a"
RED = "#b3261e"
GREEN = "#1b7f3b"
GRID = "#d5dee8"
INK = "#18222e"

CSS = """
@page { size: A4; margin: 22mm 16mm 18mm 16mm; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Helvetica Neue", Helvetica, Arial, "Noto Sans", sans-serif;
       font-size: 10.2pt; line-height: 1.42; color: #18222e; margin: 0; }
p { margin: 0 0 7px 0; text-align: justify; }
ul, ol { margin: 2px 0 9px 0; padding-left: 18px; }
li { margin-bottom: 3px; text-align: justify; }
h2 { font-size: 14.5pt; color: #16324f; margin: 16px 0 8px 0; padding-bottom: 3px;
     border-bottom: 1.6px solid #0e7c7b; page-break-after: avoid; }
h2 .n { color: #0e7c7b; }
h3 { font-size: 11.3pt; color: #16324f; margin: 12px 0 4px 0; page-break-after: avoid; }
.kicker { color: #0e7c7b; font-size: 9.5pt; font-weight: bold; letter-spacing: 1.2px;
          margin: 0 0 4px 0; }
.title { font-size: 30pt; line-height: 1.12; color: #16324f; font-weight: bold; margin: 0 0 8px 0; }
.subtitle { font-size: 13pt; line-height: 1.35; color: #33475e; margin: 0 0 10px 0; text-align: left; }
table { border-collapse: collapse; width: 100%; font-size: 9.1pt; margin: 6px 0 8px 0; }
th { background: #16324f; color: #ffffff; text-align: left; padding: 4px 6px; font-size: 9.2pt; }
td { border: 1px solid #c9d4e0; padding: 4px 6px; vertical-align: top; }
tr:nth-child(even) td { background: #f2f6fa; }
tr { page-break-inside: avoid; }
.caption { font-size: 8.6pt; color: #5b6b7d; font-style: italic; margin: 2px 0 10px 0; text-align: left; }
.src { font-size: 8.2pt; color: #5b6b7d; margin: -4px 0 10px 0; }
.callout { border: 1px solid #0e7c7b; background: #eef6f5; padding: 8px 12px; margin: 8px 0 12px 0; }
.warn { border: 1px solid #b97a1a; background: #fdf6ea; padding: 8px 12px; margin: 8px 0 12px 0; }
.callout p, .warn p { margin-bottom: 4px; }
.statstrip { width: 100%; border-collapse: collapse; margin: 10px 0 12px 0; }
.statstrip td { background: #eef3f8; border: 1px solid #c9d4e0; padding: 7px 9px; width: 25%;
                font-size: 9.3pt; vertical-align: top; }
.statstrip b { color: #16324f; }
.fig { page-break-inside: avoid; margin: 8px 0 2px 0; }
.fig svg { width: 100%; height: auto; }
.twocol { width: 100%; border-collapse: collapse; }
.twocol td { border: none; padding: 0 10px 0 0; vertical-align: top; }
.twocol td:last-child { padding-right: 0; }
tr:nth-child(even) .twocol td { background: transparent; }
a { color: #0e7c7b; text-decoration: underline; }
.pass { color: #1b7f3b; font-weight: bold; }
.fail { color: #b3261e; font-weight: bold; }
.incon { color: #b97a1a; font-weight: bold; }
.small { font-size: 9pt; }
.refs { font-size: 9pt; }
.refs li { margin-bottom: 4px; }
sup { font-size: 7.5pt; color: #0e7c7b; }
"""


def svg_open(w, h):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'font-family="Helvetica,Arial,sans-serif">')


def _box(x, y, w, h, title, sub="", fill="#eef3f8", stroke=NAVY, tsize=13):
    s = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" '
         f'stroke="{stroke}" stroke-width="1.4"/>'
         f'<text x="{x + w / 2}" y="{y + h / 2 - 2}" text-anchor="middle" font-size="{tsize}" '
         f'font-weight="bold" fill="{NAVY}">{title}</text>')
    if sub:
        s += (f'<text x="{x + w / 2}" y="{y + h / 2 + 16}" text-anchor="middle" font-size="10.5" '
              f'fill="#33475e">{sub}</text>')
    return s


def _arrow(x1, y1, x2, y2, color="#34506b"):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.6" '
            f'marker-end="url(#arr)"/>')


_ARROW_DEF = ('<defs><marker id="arr" markerWidth="9" markerHeight="9" refX="7" refY="4.5" '
              'orient="auto"><path d="M0,0 L8,4.5 L0,9 z" fill="#34506b"/></marker></defs>')


def fig_architecture():
    """Conceptual diagram (not measured data): inference path, as in v2 Fig. 2."""
    w, h = 760, 196
    bw, gap, y, bh = 128, 22, 34, 74
    xs = [8 + i * (bw + gap) for i in range(5)]
    parts = [_ARROW_DEF]
    steps = [("Frontend", "orthography \u2192 IPA", "#eef3f8"),
             ("Segments", "/s/  /\u0283/  /\u03b8/  /a\u0303/  /s\u02e4/", "#eef3f8"),
             ("Phonetic encoder", "core + modifier lanes", "#e6f3f1"),
             ("FlowLM backbone", "flow matching", "#eef3f8"),
             ("Speech", "waveform", "#e9f4ec")]
    for i, (t, s, f) in enumerate(steps):
        parts.append(_box(xs[i], y, bw, bh, t, s, fill=f, tsize=12.5))
        if i < 4:
            parts.append(_arrow(xs[i] + bw + 2, y + bh / 2, xs[i + 1] - gap + 4, y + bh / 2))
    parts.append(f'<line x1="{xs[2] + bw / 2}" y1="{y + bh}" x2="{xs[2] + bw / 2}" y2="{y + bh + 22}" '
                 f'stroke="{TEAL}" stroke-width="1.6"/>')
    parts.append(f'<text x="{xs[2] + bw / 2 + 8}" y="{y + bh + 38}" font-size="10.5" fill="{TEAL}">'
                 f'consented voice prompt \u00b7 encoder runs once \u00b7 no extra module</text>')
    parts.append(f'<text x="8" y="{h - 6}" font-size="11.5" font-style="italic" fill="#5b6b7d">'
                 f'Conceptual diagram. Text reaches the model only as IPA segments; the encoder decomposes '
                 f'each segment into shared features.</text>')
    return svg_open(w, h) + "".join(parts) + "</svg>"


def fig_genealogy():
    """Verified parentage diagram (checkpoint identities from docs/MODEL_REGISTRY.md)."""
    w, h = 760, 384
    p = [_ARROW_DEF]
    p.append(_box(230, 6, 300, 44, "Pocket TTS English (Kyutai)", "open 24-layer foundation",
                  fill="#eef3f8", tsize=13))
    # historical line (left); boxes y: 80,128,176,224 (h40) -> ends 264
    hy = 80
    hist = [("Historical multilingual line", "EU14 \u00b7 AFR7 separate fine-tunes", "#eef3f8"),
            ("Mixed21 mixed-pool training", "EU model continued; 70% African samples", "#eef3f8"),
            ("Continued training \u2192 Mixed23", "+ Xhosa/Shona rows; published weights", "#eef3f8"),
            ("G0 encoders (v0.1.0)", "over frozen Mixed23 \u00b7 public preview", "#eef3f8")]
    for i, (t, s, f) in enumerate(hist):
        p.append(_box(16, hy + i * 48, 300, 40, t, s, fill=f, tsize=12))
        if i < 3:
            p.append(_arrow(166, hy + i * 48 + 40, 166, hy + (i + 1) * 48))
    p.append(_arrow(300, 50, 200, hy))
    # UPB-native line (right)
    p.append(_box(444, hy, 300, 40, "UPB-native line \u2014 G1 / W2-HYBRID anchor",
                  "shared encoder inside the model (7 languages)", fill="#e6f3f1", tsize=12))
    p.append(_arrow(460, 50, 580, hy))
    p.append(_box(444, hy + 48, 300, 40, "A0 / A1 derivatives \u2192 G1.1 (main root)",
                  "public preview; frontend consolidation", fill="#e6f3f1", tsize=12))
    p.append(_arrow(594, hy + 40, 594, hy + 48))
    # cumulative research chain (bottom, diagnostic, not promoted); heading 284, boxes 292..336
    cy = hy + 212
    p.append(f'<text x="16" y="{cy - 8}" font-size="12" font-weight="bold" fill="{NAVY}">'
             f'Cumulative research chain (experimental \u2014 no promotion; Arabic step-4 diagnostic only)</text>')
    chain = [("W2 anchor", "G1"), ("+ DE", "500 steps"), ("+ ES", "step 2"),
             ("+ PT \u2014 TRIM25P", "step 3 gates"), ("+ AR \u2014 D3a-3000", "EOS gate FAILS")]
    cw, cgap = 136, 18
    for i, (t, s) in enumerate(chain):
        x = 16 + i * (cw + cgap)
        fill = "#fdf6ea" if i == 4 else "#eef3f8"
        stroke = AMBER if i == 4 else NAVY
        p.append(_box(x, cy, cw, 44, t, s, fill=fill, stroke=stroke, tsize=11.5))
        if i < 4:
            p.append(_arrow(x + cw + 2, cy + 22, x + cw + cgap - 2, cy + 22))
    p.append(f'<text x="16" y="{h - 8}" font-size="11.5" font-style="italic" fill="#5b6b7d">'
             f'Verified parentage (docs/MODEL_REGISTRY.md; docs/SUPERVISED_TRACK.md \u00a7\u00a734, \u00a749\u2013\u00a762). '
             f'Mixed23 is not a parent of G1; the cumulative chain is research, not a release.</text>')
    return svg_open(w, h) + "".join(p) + "</svg>"


def _bars(title, rows, ymax, ylabel_fmt="{:.3f}", w=560, h=250):
    """rows: [(label, value, color, value_label)]."""
    L, R, T, B = 52, 12, 30, 46
    pw, ph = w - L - R, h - T - B
    y = lambda v: T + ph * (1 - v / ymax)
    p = [f'<text x="{w / 2}" y="17" text-anchor="middle" font-size="13" font-weight="bold" '
         f'fill="{NAVY}">{title}</text>']
    for i in range(5):
        v = ymax * i / 4
        p.append(f'<line x1="{L}" x2="{w - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{L - 5}" y="{y(v) + 4:.1f}" text-anchor="end" font-size="10" '
                 f'fill="#5b6b7d">{ylabel_fmt.format(v)}</text>')
    gw = pw / len(rows)
    bw = min(74, gw * 0.55)
    for gi, (label, v, color, vlab) in enumerate(rows):
        x = L + gi * gw + (gw - bw) / 2
        p.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bw}" height="{y(0) - y(v):.1f}" fill="{color}"/>')
        p.append(f'<text x="{x + bw / 2:.1f}" y="{y(v) - 4:.1f}" text-anchor="middle" font-size="11.5" '
                 f'font-weight="bold" fill="{NAVY}">{vlab}</text>')
        p.append(f'<text x="{x + bw / 2:.1f}" y="{h - B + 16}" text-anchor="middle" font-size="11" '
                 f'fill="{INK}">{label}</text>')
    p.append(f'<line x1="{L}" x2="{w - R}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="#8fa3b8"/>')
    return svg_open(w, h) + "".join(p) + "</svg>"


def fig_french():
    """Measured: FX3 EMA continuation, seed 11, frozen 100-item French panel (v2 values)."""
    return _bars("French continuation \u2014 phone error by dose (lower is better)",
                 [("500 steps", 0.104, NAVY, "0.104"), ("2,000 steps", 0.109, NAVY, "0.109"),
                  ("4,000 steps", 0.144, TEAL, "0.144")],
                 0.20, ylabel_fmt="{:.2f}")


def fig_s62():
    """Measured: S62 enlarged panel, 213 marked / 81 speakers (D3_REPORT.md)."""
    rows = [("parent", 0.042, SLATE, ".042"), ("B3b @2000", 0.343, "#34506b", ".343"),
            ("D3a @3000", 0.446, NAVY, ".446"), ("D3b @3000", 0.502, TEAL, ".502"),
            ("R1 s11 @2000", 0.343, "#34506b", ".343")]
    return _bars("Arabic /q/ recall on the enlarged \u00a762 panel (213 marked, 81 speakers)",
                 rows, 0.60, ylabel_fmt="{:.2f}", w=740, h=262)


def fig_dose():
    """Measured: 54-item panel judged recall vs steps, D3 arms (D3_REPORT.md table)."""
    w, h = 560, 262
    L, R, T, B = 52, 14, 32, 48
    pw, ph = w - L - R, h - T - B
    xs = [500, 1000, 2000, 2500, 3000]
    a = [0.167, 0.222, 0.407, 0.500, 0.556]
    b = [0.130, 0.204, 0.370, 0.500, 0.519]
    X = lambda s: L + pw * (s - 400) / 2800
    Y = lambda v: T + ph * (1 - v / 0.65)
    p = [f'<text x="{w / 2}" y="17" text-anchor="middle" font-size="13" font-weight="bold" '
         f'fill="{NAVY}">Arabic /q/ dose curve \u2014 54-item panel, judged recall (seed 23)</text>']
    for i in range(5):
        v = 0.65 * i / 4
        p.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{L - 5}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="10" '
                 f'fill="#5b6b7d">{v:.2f}</text>')
    for s in xs:
        p.append(f'<text x="{X(s):.1f}" y="{h - B + 16}" text-anchor="middle" font-size="11" '
                 f'fill="{INK}">{s:,}</text>')
    p.append(f'<text x="{L + pw / 2}" y="{h - 8}" text-anchor="middle" font-size="10.5" fill="#5b6b7d">'
             f'training steps</text>')
    for vals, color, lab in ((a, NAVY, "D3a natural dose"), (b, TEAL, "D3b PT-context replay")):
        pts = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in zip(xs, vals))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for s, v in zip(xs, vals):
            p.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="4" fill="{color}"/>')
        dy = -14 if lab.startswith("D3a") else 28
        p.append(f'<text x="{X(3000) - 6:.1f}" y="{Y(vals[-1]) + dy:.1f}" '
                 f'text-anchor="end" font-size="11" font-weight="bold" fill="{color}" '
                 f'style="paint-order:stroke;stroke:#ffffff;stroke-width:3.5">{lab}</text>')
    p.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#8fa3b8"/>')
    return svg_open(w, h) + "".join(p) + "</svg>"


def fig_eos():
    """Measured: EOS diagnose estimand on D3A lineage + parent (D3_REPORT.md)."""
    w, h = 560, 252
    L, R, T, B = 52, 14, 32, 48
    pw, ph = w - L - R, h - T - B
    steps = [0, 1000, 2000, 3000]
    pv = [0.500, 0.474, 0.441, 0.424]
    pt = [0.174, 0.318, 0.238, 0.280]
    X = lambda s: L + pw * s / 3000
    Y = lambda v: T + ph * (1 - v / 0.55)
    p = [f'<text x="{w / 2}" y="17" text-anchor="middle" font-size="13" font-weight="bold" '
         f'fill="{NAVY}">Stopping pathology persists at every dose (D3a lineage, seed 23)</text>']
    for i in range(5):
        v = 0.55 * i / 4
        p.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{L - 5}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="10" '
                 f'fill="#5b6b7d">{v:.2f}</text>')
    for s in steps:
        p.append(f'<text x="{X(s):.1f}" y="{h - B + 16}" text-anchor="middle" font-size="11" '
                 f'fill="{INK}">{"parent" if s == 0 else f"{s:,}"}</text>')
    for vals, color, lab, dy in ((pv, NAVY, "PV late-stop (inherited)", -12),
                                 (pt, AMBER, "PT premature-stop (from step 1,000)", 28)):
        pts = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in zip(steps, vals))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for s, v in zip(steps, vals):
            p.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="4" fill="{color}"/>')
        p.append(f'<text x="{X(3000) - 6:.1f}" y="{Y(vals[-1]) + dy:.1f}" text-anchor="end" '
                 f'font-size="11" font-weight="bold" fill="{color}" '
                 f'style="paint-order:stroke;stroke:#ffffff;stroke-width:3.5">{lab}</text>')
    p.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#8fa3b8"/>')
    return svg_open(w, h) + "".join(p) + "</svg>"


def fig_budget():
    """Measured: guard total 196.0/380 GPU-h (STATE.md, S61/S62 close)."""
    w, h = 740, 150
    L, R, T = 12, 12, 52
    pw = w - L - R
    used, total, soft = 196.0, 380.0, 180.0
    p = [f'<text x="{w / 2}" y="20" text-anchor="middle" font-size="13" font-weight="bold" '
         f'fill="{NAVY}">Authorised GPU budget \u2014 used vs remaining (guard, end-to-end read)</text>']
    bh = 34
    p.append(f'<rect x="{L}" y="{T}" width="{pw}" height="{bh}" fill="#eef3f8" stroke="#8fa3b8"/>')
    p.append(f'<rect x="{L}" y="{T}" width="{pw * used / total:.1f}" height="{bh}" fill="{NAVY}"/>')
    p.append(f'<text x="{L + 10}" y="{T + bh / 2 + 5}" font-size="12.5" font-weight="bold" fill="#ffffff">'
             f'used 196.0 GPU-h</text>')
    p.append(f'<text x="{L + pw * used / total + 10:.1f}" y="{T + bh / 2 + 5}" font-size="12.5" '
             f'fill="{NAVY}">remaining 184.0 GPU-h</text>')
    sx = L + pw * soft / total
    p.append(f'<line x1="{sx:.1f}" y1="{T - 8}" x2="{sx:.1f}" y2="{T + bh + 8}" stroke="{AMBER}" '
             f'stroke-width="2.2"/>')
    p.append(f'<text x="{sx:.1f}" y="{T + bh + 26}" text-anchor="middle" font-size="11" fill="{AMBER}">'
             f'180 GPU-h soft checkpoint (crossed)</text>')
    p.append(f'<text x="{L + pw}" y="{T + bh + 26}" text-anchor="end" font-size="11" fill="#5b6b7d">'
             f'ceiling 380 GPU-h</text>')
    return svg_open(w, h) + "".join(p) + "</svg>"


def build_html():
    I = lambda s: f'<i>{s}</i>'  # noqa: E731 - IPA segments print upright in v2 style; helper kept minimal
    del I
    h = []
    h.append(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>UPB Project Overview v3 — one backbone, many sounds</title><style>{CSS}</style></head><body>""")
    # ---------- cover ----------
    h.append("""
<p class="kicker">UNIVERSAL PHONETIC BACKBONE &middot; TEXT-TO-SPEECH RESEARCH &middot; INTERNAL OVERVIEW v3</p>
<p class="title">UPB: one backbone,<br>many sounds.</p>
<p class="subtitle">UPB studies whether a single compact speech-synthesis backbone can learn <b>reusable phonetic
structure</b> from a few carefully chosen languages &mdash; acquiring new sounds economically from small
amounts of real speech, retaining earlier abilities, and reusing what is learned across languages and
speakers &mdash; without per-language models or extra modules at inference. Version 3 adds the completed
cumulative chain DE &rarr; ES &rarr; PT, the diagnostic Arabic step, its dose evidence, and the stopping
pathology that currently halts promotion.</p>
<table class="statstrip"><tr>
<td><b>7 languages</b><br>11,412 rows (&asymp;22 h)</td>
<td><b>&asymp;317M parameters</b><br>0.86M phonetic encoder</td>
<td><b>Chain DE &rarr; ES &rarr; PT demonstrated</b><br>Arabic step-4 diagnostic; promotion <b>HALTED</b> (EOS)</td>
<td><b>196.0 / 380 GPU-h</b><br>authorised budget used (guard read)</td>
</tr></table>
<h3 style="margin-top:4px">The project in brief</h3>
<ul>
<li><b>Problem.</b> Multilingual speech synthesis usually scales by adding languages and data. UPB asks whether
phonetic knowledge can instead be learned <b>once</b> from representative languages and reused across languages
and speakers.</li>
<li><b>Approach.</b> A shared, feature-indexed phonetic encoder over a flow-matching backbone. Languages are
chosen for <b>phonetic coverage</b> &mdash; features, contrasts and combinations &mdash; not for count. New languages
enter by measured short continuations with balanced replay, judged by pre-registered gates.</li>
<li><b>Status.</b> The UPB-native <b>G1</b> anchor is trained and publicly previewed (G1.1 at the repository root is
the recommended starting point). Sequential acquisition <b>W2 &rarr; DE &rarr; ES &rarr; PT</b> is demonstrated under
gates in two of three step-3 seeds completely. Arabic (step 4) acquires the new place /q/ by natural dose to
3,000 steps on an enlarged panel &mdash; but stopping (EOS) pathology at every dose <b>halts promotion</b>.</li>
<li><b>What changed since v2.</b> The DE/ES/PT chain with retention and caps gates; scalable trimmed replay at
25% of the pool; the Arabic dose curve and enlarged-panel (&sect;62) result; EOS mechanism evidence locating the
defect in the backbone state trajectory; and the fail-closed EOS repair and exposure-contract instruments.
Negative and retracted results are reported with the same precision (Sections 12 and 15).</li>
</ul>
<table style="margin-top:10px"><tr>
<td style="text-align:center"><b>/s/ + pharyngealisation</b><br>/s&#736;/</td>
<td style="text-align:center"><b>/a/ + nasalisation</b><br>/&#593;&#771;/</td>
<td style="text-align:center"><b>/&#952;/ &middot; /&#643;/</b><br>place &amp; manner</td>
<td style="text-align:center"><b>/&#720;/ length</b><br>/t&#601;.m&#593;&#720;.to&#650;/ syllables</td>
</tr></table>
<p class="caption">One representation, many realisations: base identity, secondary articulations (&#736;),
nasalisation (&#593;&#771;), length (&#720;) and syllable structure are all part of the phonetic input &mdash;
shared across languages instead of re-learned per language.</p>
<div style="page-break-inside:avoid"><table><tr><th style="width:38%">Contents</th><th>How to read the evidence</th></tr>
<tr><td>1 Mission and original hypothesis<br>2 Architecture and phonetic representations<br>
3 Verified checkpoint genealogy<br>4 Public releases vs experimental lineages<br>
5 Economical language acquisition<br>6 Acquisition and retention curves<br>
7 The cumulative chain DE &rarr; ES &rarr; PT &rarr; AR<br>8 Scalable replay and marginal cost<br>
9 Capability matrix and phonetic coverage<br>10 Generalisation and compositionality<br>
11 Causal control evidence<br>12 Stopping (EOS): stability, prevention, repair<br>
13 Prosody and temporal representations<br>14 Scientific instruments and maturity<br>
15 Negative results and retracted conclusions<br>16 Provenance, licences and reproducibility<br>
17 GPU budget and acquisition costs<br>18 Limits, open questions and roadmap<br>References &middot; Sources and receipt map</td>
<td>Every capability claim is tied to a matched comparison: the same parent, recipe and evaluation panel,
scored against the recogniser&rsquo;s real-speech floor and paired twin controls (target recall <i>and</i> false
alarm). Where an evaluator cannot judge a language, the overview says so and bounds the claim. Panels,
seeds and estimands are labelled on every chart; numbers from different panels are never placed on one axis
without saying so. <b>MEASURED</b> means read from a completed, provenance-checked readout within the stated
scope; <b>PROVISIONAL</b> means measured once, on few seeds, or on an exploratory measure; <b>INCONCLUSIVE</b>
means the interval does not decide; <b>NEGATIVE</b> refutes the tested form only. Conceptual diagrams are
labelled as diagrams, not data.</td></tr></table></div>
<p class="small">Start from the public release: <a href="https://huggingface.co/gabrione/pocket-tts-upb">huggingface.co/gabrione/pocket-tts-upb</a>
(G1.1 at the repository root) and the code at <a href="https://github.com/mynah-org/upb">github.com/mynah-org/upb</a>.
Section 16 documents foundations, datasets, licences and reproducibility in full. Section 4 separates public
releases from experimental lineages: <b>no candidate below is presented as a release</b>.</p>
<table><tr><th style="width:26%">At a glance: public releases</th><th style="width:22%">Line</th><th>Starting point</th></tr>
<tr><td><b>G1.1</b> (main root)</td><td>UPB-native (current)</td>
<td>Recommended: A0 weights + declared MIT/historical frontend. Research preview.</td></tr>
<tr><td><b>G1</b> v0.2.0-preview.1</td><td>UPB-native anchor</td>
<td>Immutable 7-language parent trained from the English foundation.</td></tr>
<tr><td><b>A0 / A1</b> v0.2.0-preview.2-rev3</td><td>UPB-native derivatives</td>
<td>Prosody pair: conservative default (A0) and typed-boundary variant (A1).</td></tr>
<tr><td><b>G0</b> v0.1.0</td><td>Historical</td><td>Encoders over frozen Mixed23 &mdash; historical line.</td></tr></table>
""")
    # ---------- 1 mission ----------
    h.append("""
<h2><span class="n">1</span>&nbsp; Mission and original hypothesis</h2>
<p>The scientific objective, fixed by the owner on 13 December 2026 and binding on every experiment, is
<b>one universal backbone</b> that learns <b>shared, controllable and compositional phonetic representations</b>
from a <b>small number of languages chosen for phonetic representativeness</b>, and generalises to unseen
languages, unseen phones, unseen feature combinations and unseen phonotactic contexts &mdash; with as little
data, compute and language-specific fine-tuning as possible (<i>PLAN.md</i> &sect;0). Implementation, recipe,
representations and architecture may all be questioned; the problem may not be replaced by an easier one.
Concretely, a many-language model with a phonetic encoder on top, per-language adapters as the research
result, or inventory coverage offered as evidence of capability are all ruled out as substitutes for the
objective. Coverage statistics choose training languages and stratify tests; they never prove that a sound
is realised in a new language, context or voice.</p>
<p>The original hypothesis is that the English Pocket TTS foundation already holds most acoustic primitives,
so that a backbone whose text conditioning is replaced by <b>articulatory features</b> &mdash; place, manner,
voicing, vowel height and backness, length, tone, stress and secondary modifiers &mdash; can acquire a missing
sound or language from a little real speech, retain earlier abilities under balanced replay, and reuse the
result across languages and speakers, with <b>no per-language models and no extra modules at inference</b>.
Two tracks are judged apart. <b>Track S</b> (supervised evolution) promotes generation by generation one shared
checkpoint that adds languages from real speech with the ordinary flow-matching objective; zero-shot
composition is not a prerequisite for promoting a supervised improvement. <b>Track C</b> (compositionality and
mechanisms) asks whether a sound never heard can be produced from its features, and what carries that
effect; it is re-tested on each promoted generation. The first scientific priority inside Track C is causal:
do the articulatory features act causally, or is each phone an opaque code to the backbone (<i>PLAN.md</i> &sect;0,
&sect;11&ndash;13; evidence in Section 11).</p>
<div class="callout"><p><b>UPB is</b> one shared backbone; phonetic features instead of per-language symbol tables;
measured small-budget acquisition with retention checks; public, reproducible releases.</p>
<p><b>UPB is not</b> a per-language model zoo; a longer language list for its own sake; inference-time adapters
per language; or a claim that one recogniser score proves universal control.</p></div>
""")
    # ---------- 2 architecture ----------
    h.append(f"""
<h2><span class="n">2</span>&nbsp; Architecture and phonetic representations</h2>
<p>Pocket TTS provides a 24-layer flow-matching backbone (FlowLM with the Mimi codec; Orsini et al. 2025).
UPB replaces text conditioning with a <b>shared phonetic encoder</b>: IPA input is segmented, each segment is
described by articulatory features &mdash; place, manner, voicing, vowel height and backness, length, tone,
stress and secondary modifiers &mdash; and a small contextual encoder writes those features into the embeddings
the backbone expects. The encoder is factorised: a <b>core lane</b> carries identity (place, manner, voice),
a <b>gated modifier lane</b> carries secondary articulations, and a low-rank interaction couples them. One
modifier bit, for example, turns plain /s/ into pharyngealised /s&#736;/ without a new symbol row. The front
end is 0.86M parameters inside a &asymp;317M-parameter model (backbone 316.0M: transformer 302.1M, flow net
9.8M, conditioner 4.1M) and runs once per utterance. The backbone prefills the text once into its KV cache;
there is no per-step text token &mdash; an instrumentation fact verified in source, with consequences for
causal patching in Section 11.</p>
<div class="fig">{fig_architecture()}</div>
<p class="caption">Figure 1 &mdash; Inference path (conceptual diagram). Text reaches the model only as IPA
segments; the encoder decomposes each segment into shared features, and the backbone synthesises speech
conditioned on those features and a consented voice prompt. No extra inference module is added per language.</p>
<table><tr><th style="width:18%">Shared part</th><th style="width:30%">Example</th><th>Why sharing matters</th></tr>
<tr><td>Core identity</td><td>/s/, /&#643;/, /&#952;/ &mdash; place &amp; manner</td>
<td>The same core serves every language that uses the sound.</td></tr>
<tr><td>Modifier</td><td>/s/ &rarr; /s&#736;/; /a/ &rarr; /&#593;&#771;/</td>
<td>Measured held-out case: Kabyle emphatic marking (Section 10). Nasal vowels enter via
seen French/Portuguese training, not held-out transfer.</td></tr>
<tr><td>Prosodic shape</td><td>length /&#720;/; syllables /t&#601;.m&#593;&#720;.to&#650;/</td>
<td>Duration and structure ride on the same representation as identity (Section 13).</td></tr></table>
<p class="src">Model size and lane structure: <i>docs/MODEL_CAPABILITY.md</i> &sect;1; encoder schema
<i>upbn/schema_v3.py</i>; prefill fact: <i>reviews/20261220_trackc</i> (FINDINGS.md, &sect;61 Track C geometry).</p>
<p>Neither encoder variant has a per-symbol learned row: both are nearly additive maps of the features
(MEASURED, <i>PLAN.md</i> &sect;13.1). If a shortcut exists, it is in the <b>backbone</b>, which receives one vector
per phone and may treat it as an identifier. That is precisely what the causal tests of Section 11 probe.
The seven anchor languages were chosen for coverage, not count &mdash; English (foundation reference), Czech
(denser clusters), Italian (vowel/syllable structure and consonant length), Hindi (dental vs retroflex,
aspiration), Swahili (Bantu phonotactics), Xhosa (clicks; only 348 rows, a stress test) and Yoruba (tone;
1,739 rows) &mdash; 11,412 rows in total. Each language is present because it probes features the English
foundation does not cover on its own: design motivations the experiments then test, not conclusions
assumed in advance.</p>
""")
    # ---------- 3 genealogy ----------
    h.append(f"""
<h2><span class="n">3</span>&nbsp; Verified checkpoint genealogy</h2>
<p>UPB has two published lines from one foundation family, and they must not be conflated. The
<b>historical multilingual line</b> (EU14 and AFR7 as separate fine-tunes, then Mixed21 mixed-pool training
and continued training to Mixed23) was generation-0&rsquo;s backbone: UPB encoders were later placed over the
<u>frozen</u> Mixed23 backbone as the public G0 preview. Mixed21/Mixed23 were continued training runs on
combined EU+AFR data pools &mdash; not a merge of the EU14 and AFR7 checkpoints. The <b>UPB-native line</b>
retrains from the English foundation with the shared encoder <u>inside</u> the model: its anchor is
<b>W2-HYBRID</b> (published as G1), and Mixed23 is not its parent. Evolution from Pocket TTS to UPB-native is
therefore a change of where the phonetic interface lives &mdash; from a table/reset-tokenizer stack over a
frozen backbone to a feature encoder trained jointly with the backbone &mdash; not a continuation of the
historical weights.</p>
<div class="fig">{fig_genealogy()}</div>
<p class="caption">Figure 2 &mdash; Verified genealogy. Solid boxes are published or anchor checkpoints; the
bottom row is the experimental cumulative chain on the W2 anchor (Section 7). The Arabic step is diagnostic
only and is not promoted.</p>
<table><thead><tr><th style="width:22%">Checkpoint</th><th style="width:34%">Role and parentage</th><th>Identity (short)</th></tr></thead>
<tr><td><b>Pocket TTS English</b> (Kyutai)</td><td>Open 24-layer foundation for both lines</td>
<td><i>kyutai/pocket-tts</i> rev. <i>db04f0e</i>; safetensors sha256 <i>778b53db&hellip;9f9a</i></td></tr>
<tr><td><b>Mixed23</b> N@14250</td><td>Historical 23-language backbone; parent of G0 only</td>
<td>sha256 <i>08d0698a&hellip;0d7e</i> (local = published, verified 2026-12-12)</td></tr>
<tr><td><b>G0 encoders</b> v0.1.0</td><td>UPB encoders over frozen Mixed23; public preview</td>
<td><i>upb-23</i> encoder sha256 <i>3ee5890f&hellip;f0b7</i></td></tr>
<tr><td><b>W2-HYBRID = G1 anchor</b></td><td>Primary research anchor; 7 languages, 8,000 steps from foundation</td>
<td>index sha256 <i>0eedf70c&hellip;e5</i>; config <i>3df57abd&hellip;b8f</i></td></tr>
<tr><td><b>W2-HYBRID-P2</b></td><td>Independent alternative parent (same recipe)</td>
<td>index sha256 <i>d6dd111c&hellip;2d2</i></td></tr>
<tr><td><b>W2-FLAT</b></td><td>Scientific control parent (flat encoder)</td>
<td>index sha256 <i>43d28723&hellip;d5e</i> (identical on both workers)</td></tr>
<tr><td><b>A0 / A1</b></td><td>Matched prosody derivatives of the G1 population (published)</td>
<td>Canonical tags <i>v0.2.0-preview.2-rev3</i></td></tr></table>
<p class="src">Source: <i>docs/MODEL_REGISTRY.md</i> (foundation, anchors, G0, legacy); <i>docs/SUPERVISED_TRACK.md</i>
&sect;2 (historical training record). Hashes are truncated for print; full values are in the registry and must
be re-checked before any campaign that forks from an anchor.</p>
""")
    # ---------- 4 releases vs experimental ----------
    h.append("""
<h2><span class="n">4</span>&nbsp; Public releases vs experimental lineages</h2>
<p>UPB publishes under immutable tags in one repository, with the historical and current lines clearly
separated. They share the Pocket TTS foundation family and the feature-encoder idea, but <b>no checkpoint of
one line is the parent of the other</b> &mdash; read the labels, not just the version numbers. Equally important
in v3: the cumulative research chain (DE &rarr; ES &rarr; PT &rarr; AR) and every acquisition arm are
<b>experimental checkpoints, not releases</b>. No STABLE_RELEASE exists for the UPB-native line; &ldquo;Universal10&rdquo;
is a goal (ten validated languages), not an artifact. Promotion of any new generation still requires the
owner&rsquo;s approval of the exact files, plus every gate in <i>docs/SUPERVISED_TRACK.md</i> &sect;6 &mdash; and promotion
is currently <b>HALTED</b> by the EOS gate (Section 12).</p>
<table><tr><th style="width:20%">Release / lineage</th><th style="width:38%">What it is</th><th>Status / use</th></tr>
<tr><td><b>G0 encoders</b><br>v0.1.0</td><td>Historical line: phonetic encoders over the <b>frozen Mixed23</b>
backbone (23 languages). Accesses only sounds the backbone already produces.</td>
<td>Published research preview; broadest language coverage in its line.</td></tr>
<tr><td><b>G1 anchor</b><br>v0.2.0-preview.1</td><td>UPB-native: backbone trained with the shared encoder from the
English foundation (7 languages). The immutable reference parent (= W2-HYBRID).</td>
<td>Published immutable preview; research anchor for all later work.</td></tr>
<tr><td><b>A0 / A1</b><br>v0.2.0-preview.2-rev3</td><td>Matched prosody derivatives on the G1 population: <b>A0</b>
conservative no-boundary default; <b>A1</b> experimental typed-boundary variant.</td>
<td>Published verified preview; canonical A0/A1 tags.</td></tr>
<tr><td><b>G1.1</b> (main root)</td><td>Current reference: identical A0/A1 weights plus the declared
MIT/historical frontend (Section 16). A consolidation, not a retraining.</td>
<td><b>Recommended starting point</b>; research-preview status.</td></tr>
<tr><td><b>Cumulative chain</b><br>W2 &rarr; DE &rarr; ES &rarr; PT &rarr; AR</td><td>Sequential-acquisition research
lineage on the W2 anchor (Sections 7&ndash;8). Each step is a separate experimental checkpoint.</td>
<td><b>EXPERIMENTAL &mdash; not a release.</b> DE/ES/PT demonstrated under gates; AR step-4 diagnostic,
promotion halted (EOS).</td></tr>
<tr><td><b>Acquisition arms</b><br>(Kabyle, French, Arabic A1/A2/B&hellip;)</td><td>Single-acquisition continuations
from G1 or the chain, each holding one capability with its own stopping state.</td>
<td>EXPERIMENTAL, separate checkpoints; never silently promoted or used as a parent without its gates.</td></tr></table>
<div class="callout"><p><b>Where to get the models.</b> Model repository (all tags, G1.1 on <i>main</i>):
<a href="https://huggingface.co/gabrione/pocket-tts-upb">https://huggingface.co/gabrione/pocket-tts-upb</a> &middot;
G1.1 / A0 at the root &middot; A1 variant: <i>variants/a1</i> &middot; Code:
<a href="https://github.com/mynah-org/upb">github.com/mynah-org/upb</a>. Inference input is IPA; use only
consented voice prompts. Dataset training rights are not blanket consent to clone corpus speakers
(Section 16).</p></div>
""")
    # ---------- 5 economical acquisition ----------
    h.append(f"""
<h2><span class="n">5</span>&nbsp; Economical language acquisition</h2>
<p>If the shared representation works, growth should be cheap: a short continuation from an anchor on a
measured dose of new real speech, with balanced replay protecting earlier capabilities, and the ordinary
flow-matching objective &mdash; no twin term, no new loss or module in Track S unless a matched comparison
against the plain baseline shows it is needed. Three probes established the pattern before the cumulative
chain. <b>French</b> (one hour, Multilingual LibriSpeech) adds nasal vowels (/&#593;&#771;/, /&#603;&#771;/, /&#596;&#771;/),
front rounded vowels and a uvular fricative. <b>Kabyle</b> adds emphatic (pharyngealised) consonants such as
/s&#736;/ and /z&#736;/ and a new uvular place, /q/. <b>German</b> serves as the positive control for the chain:
acquisition proven, retention clean at the first step.</p>
<table class="twocol"><tr><td style="width:54%">
<div class="fig">{fig_french()}</div>
<p class="caption">Figure 3 &mdash; Corpus phone error rate (lower is better): FX3 EMA continuation from the G1
anchor on the frozen 100-item French panel (seed 11, cfg 2.0; real-speech floor 0.178). The economical
region is short continuation, not long exposure.</p>
</td><td>
<p><b>Reading the dose curve.</b> French is acquired rapidly, with 500&ndash;2,000 steps as the economical
region. At 4,000 steps matched error worsens on both seeds (paired 4k&minus;500 = +0.056/+0.072, interval
entirely positive): prolonged exposure degrades retention and stopping. One hour is acquired at 500 steps
and is worse at 1,000 in four arms &mdash; an <b>exposure optimum</b> exists, and UPB budgets dose deliberately
rather than assuming more training is better.</p>
<p>Kabyle seen targets tell the same story at a different scale: emphatics and /q/ are learned in short
continuations from &asymp;3 h of donor speech (1,000 steps in the first arms; the plain-supervision curve then
reaches the level of real recordings for the emphatic class at 3,000&ndash;4,000 steps in two seeds, while /q/
keeps rising and stays under half of real at 4,000 &mdash; Sections 6 and 10). The lesson generalises across
French, Kabyle and the chain: <b>acquisition is cheap; retention and stopping are what long runs cost</b>.</p>
</td></tr></table>
<p class="src">French dose: <i>STATE.md</i> (French curve complete; paired STIT v3, 100 units, floor 0.178);
Kabyle plain curve scope: <i>PLAN.md</i> &sect;1, <i>docs/SUPERVISED_TRACK.md</i> &sect;2. Costs: Section 17.</p>
""")
    # ---------- 6 curves ----------
    h.append(f"""
<h2><span class="n">6</span>&nbsp; Acquisition and retention curves</h2>
<p>Dose curves are the central measurement instrument of Track S: checkpoints along a single continuation,
scored on frozen panels, separating &ldquo;more training helps&rdquo; from &ldquo;more training only erodes&rdquo;.
The Arabic step-4 line provides the most complete curves in v3 (seed 23, 54-item judged-recall panel for the
curve; the enlarged &sect;62 panel for the endpoint verdict &mdash; different estimands, labelled separately and
never mixed on one axis).</p>
<div class="fig">{fig_dose()}</div>
<p class="caption">Figure 4 &mdash; Measured dose curves, 54-item panel: D3a (natural dose) and D3b
(PT-context-expanded replay), judged /q/ recall by training step. Both arms are still rising at 3,000 steps
(last-500 gains +0.056/+0.019; AUC 0.880/0.884); the pre-declared plateau falsifier (last-500 gain &le;+0.02
<b>and</b> AUC &le;0.87) is <b>not</b> met on either arm. Source: <i>reviews/20261220_s61prep/D3_REPORT.md</i>.</p>
<p><b>Natural dose is real.</b> On the curve, /q/ recall climbs monotonically
.167 &rarr; .222 &rarr; .407 &rarr; .500 &rarr; .556 (D3a) across 500&ndash;3,000 steps. At 2,000 steps the
effect already replicates across seeds (B3b seed 23; R1 seed 11: recall .352, &Delta; CI-lo +.177,
AUC .852 &mdash; <i>docs/SUPERVISED_TRACK.md</i> &sect;60). The dose primary on the enlarged panel
(D3a@3000 &minus; B3b@2000 = <b>+.103, 97.5% CI [+.023, +.190]</b>) excludes zero: 3,000 steps genuinely
beats 2,000.</p>
<p><b>Context is inconclusive.</b> The PT-context-expanded replay (D3b) shows no significant /q/ gain over
natural dose (+.056, 97.5% CI [&minus;.004, +.120], interval containing zero). Per the pre-registered
tie-break the simpler <b>D3a recipe</b> is the candidate basis; D3b&rsquo;s better PT retention
(&minus;.0189 vs &minus;.0056 dual delta) is recorded for the owner&rsquo;s decision, not claimed as a win.</p>
<p><b>Enrichment never helped.</b> The factorial cells (500nat .074; 500enr .241; 1000nat .241; 1000enr .185)
show no monotone dose/enrichment effect at n=54, one seed; q-enriched donor slices and PT-boost replay were
both closed (Section 15). What works is plain longer exposure to natural donor speech &mdash; within the
retention and stopping limits that Sections 7 and 12 price in.</p>
<div class="fig">{fig_s62()}</div>
<p class="caption">Figure 5 &mdash; Measured endpoint verdict on the enlarged &sect;62 panel (213 marked tokens,
81 speakers; seed 23 except R1). D3a@3000 recall .446 (&Delta; CI-lo +.338) and D3b@3000 .502 (+.386) pass the
&sect;59 /q/ form on the full panel <b>and</b> on the disjoint extension-only estimand (159 marked / 71 speakers:
.434/.497), so the gain is not driven by the original 54 items. Twin false alarms &le;.038; /&#661;/|&#295; retained
on both arms. Source: <i>reviews/20261220_s61prep/D3_REPORT.md</i>; <i>docs/SUPERVISED_TRACK.md</i> &sect;62.</p>
<p>Two evidentiary guards matter here. First, the seed-11 @3000 replica completes the two-seed gate on the
54-panel (panels PASS: AR pooled 0.2645, PT dual &minus;.0082; /q/ recall <b>.593</b>, &Delta; vs zero-shot ARFS0
+.537, CI-lo +.364, AUC .913 &mdash; <i>STATE.md</i> &sect;61/&sect;62 outcome; <i>d3s11_corrected2.json</i>), but its
&sect;62 enlarged-panel cell was <b>not generated</b> (recorded limit): the .593 lives on the 54-panel estimand
and must not be compared axis-wise with Figure 5. Second, an endpoint-builder defect (S62-04) initially
pointed the @3000 endpoint cells at <i>checkpoint_002000</i>; the affected readouts were relabelled @2000
retrain measurements and the true @3000 endpoints regenerated (<i>HARVEST_NOTES.md</i>). The corrected
endpoints are the ones reported here.</p>
""")
    # ---------- 7 chain ----------
    h.append("""
<h2><span class="n">7</span>&nbsp; The cumulative chain DE &rarr; ES &rarr; PT &rarr; AR: real gate states</h2>
<p>The chain tests cumulativity directly: starting from the frozen W2 anchor, add German (step 1), then
Spanish (step 2), then Portuguese (step 3, TRIM25P lineage), then Arabic (step 4, diagnostic). Each step
must acquire the new language <i>and</i> retain every earlier capability against both its immediate parent
and frozen anchors (anti-ratchet), with stopping (frame-cap) gates per step. The honest summary is:
<b>DE &rarr; ES &rarr; PT is demonstrated; AR acquires but does not promote</b>.</p>
<table><thead><tr><th style="width:16%">Step</th><th style="width:42%">Acquisition</th><th>Retention &amp; stopping (gate form)</th></tr></thead>
<tr><td><b>1 &mdash; DE</b><br>(500 steps)</td><td>DEACQ-S11 EMA PER 0.079; positive control for the chain.
Velocity-distilled (&#955;=1) DE-inclusive replay replicates <b>zero DE retention loss</b> across seeds
(s11 &minus;0.0005 [&minus;0.0047,+0.0036]; s23 &minus;0.0012 [&minus;0.0074,+0.0049]).</td>
<td>DE contrast /&#231;/|x: recall quotable (0.99+; 226/226 under TRIM25P); absolute false-alarm gate
quotable only on the enlarged EXP panel (n=210 x: codec FA 4/210, paired &Delta;FA &minus;0.0048, no
measurable worsening) &mdash; <span class="pass">retention confirmed</span> in EXP+paired form.</td></tr>
<tr><td><b>2 &mdash; ES</b><br>(TRIM / PROP25 pools)</td><td>Spanish acquired under the step-2 recipe; step-2 gates
read on the standard panels (POR/ES/PV legs as registered).</td>
<td>SEQTRIM step-2: PV caps valid-only <b>0</b> (vs 5 untrimmed), DE intact &mdash; <span class="pass">PASS</span>.
25% proportional pool: DE CI-upper +0.0081, ES/PV pass, caps 0. Prompt-aware 17% pool (440 effective rows,
PROP17P): <span class="pass">PASS step-2 on both seeds</span>. Coverage-selected pool does <b>not</b> beat
proportional at equal rows (Section 8).</td></tr>
<tr><td><b>3 &mdash; PT</b><br>TRIM25P (25% trimmed)</td><td>PT acquired on both seed lineages (0.240&ndash;0.242,
&sect;39-form PASS); nasal marking retained at PTACQ level (0.772, Section 9).</td>
<td><b>s23: every gated leg PASS.</b> <b>s11: fails only ES absolute</b> (pooled 0.0955 vs bound 0.095,
miss by <b>0.0005</b>; every other leg passes, incl. PV macro and caps at bound).
<b>S47: all legs PASS</b> (DE cumulative margin 0.0003). Headline, exactly as measured:
<span class="pass">2 of 3 seeds pass all gates</span> &mdash; no seed-general &ldquo;holds at step 3&rdquo; claim
follows at this n. The pooled multi-generation-seed caps gate (gen seeds 11+29) <span class="pass">passed on
both evaluated TRIM25P checkpoints</span> (s11: 3 pooled &mdash; PASS at bound; s23: 2 pooled).</td></tr>
<tr><td><b>3 &mdash; PT</b><br>TRIM17P (17% trimmed)</td><td>Step-2 positive (above), but at step 3 the package
<b>fails, legs rotating by seed</b> (s11: PV macro; s23: DE gated + ES absolute).</td>
<td><span class="fail">Not robust at step 3</span> &mdash; recorded as such. The 17%&ndash;25% frontier is
genuine: 25% trimmed passes (modulo the s11 ES leg), 17% does not hold cumulatively.</td></tr>
<tr><td><b>4 &mdash; AR</b><br>(diagnostic only)</td><td>500 steps: AR PER PASS (0.2919) but /q/ marking
<b>absent</b> (recall .074 &asymp; zero-shot .056; donor real recall .819 &mdash; a generation gap, not codec or
dilution). Natural dose to 3,000 steps acquires /q/ form (Figure 5); /&#661;|&#295; retained throughout
(recall .92&ndash;.97, AUC .98&ndash;1.0 on the curve).</td>
<td>Retention dual-bulk PASS at step-4 diagnosis; caps <b>FAIL</b> the strict joint gate (7/180 pooled,
seed-29 spike 5) at 500 steps, and the EOS diagnose is <span class="fail">EOS_PATHOLOGY at every dose</span>
(Section 12). <b>Promotion HALTED</b>; AR recipe frozen at D3a-3000-natural as the candidate basis.</td></tr></table>
<p class="src">Sources: <i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;34, 37&ndash;62 (gate forms per step);
<i>reviews/20261218_trim25pread/REPORT.md</i> (TRIM25P s11/s23 paired readouts, caps by generation seed);
<i>reviews/20261220_s61prep/D3_REPORT.md</i> (AR endpoints); <i>FINDINGS.md</i> (chain, &#231;|x, replay sections).
Untrimmed step-3 caps did not seed-replicate (s23 5, s11 12 valid-only) &mdash; trimming is what carries the
step-3 caps gate, and even then only as tabled above.</p>
""")
    # ---------- 8 replay & cost ----------
    h.append("""
<h2><span class="n">8</span>&nbsp; Scalable replay and marginal cost</h2>
<p>Cumulative training needs replay, and replay is where the bill grows: every step re-reads earlier
languages to protect them. UPB&rsquo;s scaling hypothesis is a <b>fixed-size replay pool</b> (M &le; 3,000 rows)
whose draw-share dilution is the named limit. Measured at step 2 on matched panels, a <b>25% proportional
pool</b> (647 rows, 629 trainer-effective) retains DE (CI-upper +0.0081), ES and PV with PV caps 0 &mdash; a 4&times;
pool reduction costing nothing measurable. The minimum-replay frontier for the as-built proportional recipe
lies in <b>(10%, 25%]</b>: the 10% pool fails (effective DE dose 5.4% after prompt drops; DE CI-upper +0.0206,
PV macro fail), the prompt-aware 17% pool passes step 2 on both seeds but fails step 3 (Section 7), and the
25% trimmed pool carries step 3 in two of three seeds. Two refinements matter commercially:</p>
<ul>
<li><b>Trimming is the caps cure at steps 2&ndash;3.</b> Target-end trimming (energy-end + 0.15 s, trim iff
trailing silence &gt; 0.25 s; manifest trails exceed 0.25 s in 69&ndash;97% of rows) takes PV caps from 5 to 0
(step 2) and halves them untrimmed-to-trimmed at step 3, without PER cost, on three seeds (0/2/0). Caps are
Type-A silent tails (53/53 valid-language in triage) &mdash; prevention by data hygiene, not by threshold.
Trimming does <b>not</b> cure the EOS-diagnose pathology itself (Section 12).</li>
<li><b>Coverage selection is not better than proportional</b> at equal rows (DE COV&minus;PROP &minus;0.0004,
interval containing zero; PV caps 8 vs 0 against coverage despite +20.8% duration favouring it). STIT
coverage analysis remains the instrument for <i>choosing</i> pools and stratifying tests; the measured claim
&ldquo;selection beats random&rdquo; is <b>not</b> made (Section 15).</li>
<li><b>Distillation is marginal under compression.</b> Velocity distillation (&#955;=1) cuts step-2 DE loss
measurably on the full pool, but with the 25% pool and anchors off, PV macro fails: most of the step-2 gain
is flow-replay itself (&asymp;71% point attribution; anchor residual inconclusive). &#955;=2 stalls and its caps
cure does not replicate at step 3.</li>
</ul>
<p><b>Marginal cost of one language.</b> A 500-step continuation with readouts costs on the order of
<b>0.25 GPU-hours</b> (French pilot trainings; a 1,000-step Kabyle arm &asymp;0.4 GPU-h with readouts); the full
step-4 Arabic diagnostic package (15 entries: zero-shot screen, training, five panels, joint-caps companions,
probes) charged <b>2.40 GPU-h</b>. The cumulative chain is therefore cheap in compute &mdash; the binding
constraints are retention at compressed replay and, above all, stopping (Section 12), not GPU-hours.
Per-experiment envelope caps (e.g. &sect;58: 8 GPU-h; &sect;59: 5.0 GPU-h; &sect;60: 5.0 GPU-h) are pre-registered
and enforced by the queue guard; realised spend is reconciled in Section 17.</p>
<p class="src">Sources: <i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;52&ndash;56, 58&ndash;60; <i>STATE.md</i> (day-2 session:
scalable replay, TRIM builder); <i>FINDINGS.md</i> (scalable replay, TRIM sections).</p>
""")
    # ---------- 9 capability matrix ----------
    h.append("""
<h2><span class="n">9</span>&nbsp; Capability matrix and phonetic coverage</h2>
<p>Two questions are kept apart: <b>(A)</b> is there a usable multilingual phonetic TTS model? and <b>(B)</b> does
it compose and accumulate phonetic capabilities? The G1 anchor answers A for seven languages; the chain and
Track C address B. &ldquo;Universal10&rdquo; does not exist: no checkpoint covers ten validated languages in the
UPB-native line. On matched panels (same 94 items, IPA, prompts, seeds 11/29, one recogniser) G1 reaches
the phone recogniser&rsquo;s real-speech floor for <b>Italian, Czech, English and Swahili</b>, and is not worse
than Mixed23 or G0 on any of the four the recogniser can judge; <b>Hindi, Xhosa and Yoruba are trained but
weakly judged</b> (floors 0.37&ndash;0.55 &mdash; UNCALIBRATED rows decide nothing; Xhosa clicks need acoustic
inspection, as the recogniser cannot emit clicks). Source: <i>docs/MODEL_CAPABILITY.md</i> &sect;&sect;2, 4.1.</p>
<table><thead><tr><th style="width:26%">Capability</th><th style="width:18%">Status</th><th>Evidence / what is missing</th></tr></thead>
<tr><td>Intelligible synthesis of it, cs, en, sw from IPA</td><td><span class="pass">MEASURED</span></td>
<td>At the evaluator&rsquo;s real-speech floor on matched panels; no listening score.</td></tr>
<tr><td>hi, xh, yo intelligibility</td><td>MEASURED-WEAK</td>
<td>At a high floor (0.37&ndash;0.55): the recogniser cannot certify these languages.</td></tr>
<tr><td>German &rarr; Spanish &rarr; Portuguese (chain)</td><td><span class="pass">MEASURED</span></td>
<td>Sequential acquisition under gates (Section 7); TRIM25P 2/3 seeds full pass. Experimental checkpoints.</td></tr>
<tr><td>Arabic /q/ form by natural dose</td><td><span class="pass">MEASURED</span> (diagnostic)</td>
<td>&sect;62 enlarged panel pass, full + extension (Figure 5); promotion halted by EOS (Section 12).</td></tr>
<tr><td>&#231;|x contrast retention (DE)</td><td><span class="pass">MEASURED</span></td>
<td>Recall 226/226; EXP-panel absolute FA + paired form (Section 7).</td></tr>
<tr><td>Stopping (EOS) on the seven languages</td><td>MIXED</td>
<td>0&ndash;2 of 42&ndash;60 at cap (EMA) on six languages; <span class="fail">yo fails</span> (19/60). Chain caps
gated per step; EOS-diagnose pathology persists (Section 12).</td></tr>
<tr><td>Trailing non-speech; stop-frame diversity</td><td><span class="fail">MEASURED weakness</span></td>
<td>Mean trailing silence 1.59 s after normal stops (real &asymp;0.65 s); 32% of generations stop at a frame
shared by &ge;5 sentences of the same seed (G0 13%, Mixed23 5%).</td></tr>
<tr><td>PT nasal contrasts (probe)</td><td><span class="pass">MEASURED</span></td>
<td>Hidden-state LDA legs quotable on fresh speakers incl. codec tier (AUC CI-lowers &ge;0.968); &#593;&#771; joint
quotable only with eval-population lock; &#363; identity blocked. Representation &ne; causal control (Section 11).</td></tr>
<tr><td>Naturalness; speaker similarity</td><td>NOT MEASURED</td>
<td>No listening test of G1 on its languages; no speaker-similarity score computed (STIT runner exists).</td></tr>
<tr><td>Long utterances (&gt;19 s); CPU speed</td><td>NOT MEASURED</td>
<td>Evaluator cap 240 frames; GPU RTF 0.166 measured (single utterance, not a benchmark).</td></tr>
<tr><td>Held-out composition; causal control</td><td>RESEARCH (Track C)</td>
<td>Marking transfers; base identity weaker; new place not composed. Sections 10&ndash;11.</td></tr></table>
<p><b>Phonetic coverage</b> (feature combinations, contexts, acoustic diversity in a manifest) is an
instrument for choosing training languages and for stratifying tests &mdash; never evidence of capability
(<i>PLAN.md</i> &sect;0). The chain demonstrates why: German, Spanish and Portuguese donors were chosen for the
features each step needed (e.g. Portuguese nasal vowels, the /&#231;/&ndash;/x/ contrast), and capability was then
<em>measured</em> on frozen panels with twin controls. Conversely, a coverage-selected replay pool did not
outperform a proportional pool at equal rows (Section 8). Coverage picks the questions; only readouts answer them.</p>
""")
    # ---------- 10 generalisation ----------
    h.append("""
<h2><span class="n">10</span>&nbsp; Generalisation and compositionality</h2>
<p>Track C asks the strict question: can the model produce a sound it has <b>never heard</b> by composing
features it has heard elsewhere &mdash; reported the strict way, with target recall <i>and</i> twin false alarms,
base-segment identity checked separately, common-sample intervals and cross-voice discipline? The measured
pattern, across three years of probes condensed here, is a clean split:</p>
<table><thead><tr><th style="width:26%">Capability question</th><th>Current reading (scope stated)</th></tr></thead>
<tr><td>New language / sound (seen in training)</td>
<td>Acquired cheaply (Section 5). Kabyle trained targets (emphatics and /q/) learned in short continuations;
French within 500&ndash;2,000 steps; Arabic /q/ by 3,000-step natural dose (Figure 5).</td></tr>
<tr><td>Modifier transfer (held out)</td>
<td>Kabyle emphatic marking (/s&#736;/, /z&#736;/ class) <b>transfers to bases where it was held out</b> &mdash;
marking is measured (hybrid held-out /z&#736;/ recall 0.73/0.71/0.81 over three acquisition seeds, twin FA
0.00&ndash;0.04; joint holdout {z&#736;,s&#736;} replicated: hybrid&minus;flat +0.63/+0.49/+0.69 on /z&#736;/). <b>Full
base-identity preservation is weaker than the marking itself</b> and, read jointly (marked <i>and</i> decoded
as the base), the /z&#736;/ result is <b>not replicated across seeds</b> &mdash; a failed prediction recorded as such
(<i>FINDINGS.md</i>). No broader held-out composition is claimed.</td></tr>
<tr><td>New place (held out)</td>
<td>A wholly new place (held-out /q/) is <b>not composed</b>: recall 0.05 [0.03, 0.07] vs 0.09 parent and 0.78
when seen in donor rows; output falls back to /k/ (376 of 434). New places of this class still need seen
data or a stronger design. (One parent, one seed, twin-term arm; no plain-supervision or flat control &mdash;
limits stated in <i>FINDINGS.md</i>.)</td></tr>
<tr><td>Cross-voice reuse</td>
<td>Promising but confounded: probe validity under voice shift must be established before host-voice claims.
A cross-voice invariance term (A3/A4 implementation) is NEGATIVE for that form; the principle stays open.
Validated controls are the gating step.</td></tr></table>
<p>The pattern is scientifically productive: <b>the one measured held-out trait &mdash; Kabyle emphatic marking
&mdash; transfers, while base identity and stopping are the fragile components</b>. That split focuses design
&mdash; stronger identity preservation, anchored-span causal protocols (Section 11), and replay-balanced growth
&mdash; over generic &ldquo;train more&rdquo;. Composition claims in this overview are <b>PROVISIONAL</b> where they rest on
the exploratory decode or a single parent, and say so; the marking verdicts above are MEASURED within their
stated Kabyle/one-parent/calibrated-probe scope.</p>
""")
    # ---------- 11 causal ----------
    h.append("""
<h2><span class="n">11</span>&nbsp; Causal control evidence</h2>
<p>The owner&rsquo;s first scientific priority is causal: changing one feature value of one segment at the
input should change that property of the output &mdash; and only that, in a graded way (G-ctl). The evidence
splits into an older, replicated result on Kabyle emphatics and a newer, messier geometric result on
Portuguese nasals that has already falsified one instrument.</p>
<h3>What is measured (Kabyle emphatics, hybrid arm)</h3>
<ul>
<li><b>Necessity.</b> Removing the pharyngeal feature at the token collapses held-out /z&#736;/ marking
0.73 &rarr; 0.07; zeroing the modifier lane gives 0.09; replacing the token&rsquo;s encoder output with plain
/z/ gives 0.07 &mdash; while replacing only the <i>neighbours&rsquo;</i> outputs leaves 0.67, and removing the
interaction term leaves 0.69. An untrained modifier of the same norm (labialisation) gives 0.06; a random
vector on top costs 0.07&ndash;0.17 (three seeds). The effect is <b>local to the token and specific to the
pharyngeal direction</b>.</li>
<li><b>Sufficiency.</b> Injecting the modifier on 111 plain /z/ tokens in sentences without emphatics gives
0.49 against 0.04 for the null edit (+0.45 [0.36, 0.55]); a random vector gives 0.03&ndash;0.04 (three seeds).</li>
<li><b>Graded response.</b> Strength response is a threshold between 0.5 and 0.75 of trained strength,
replicated on three acquisition seeds; the arm that saw /z&#736;/ responds gradually (0.55 at half strength)
and still needs the lane (0.16 without it). Feature-driven marking is not specific to the modifier lane:
on the flat encoder with /s&#736;/ held out, removing the feature also removes marking (0.46 &rarr; 0.14).</li>
</ul>
<h3>What is provisional &mdash; and what collapsed (Portuguese nasals)</h3>
<p>On TRIM25P-S11, transplanting nasal activations moves frozen probe and posterior scores
bidirectionally and dose-responsively at layers 6/12/18 (creation saturates at &#945;=0.5; abolition at
&#945;=1.0 strongest, L18 largest on the cleanest pair) &mdash; but no sharp site, binary flips are undefined
(clean oral twins already call nasal: decodability &ne; realised contrast), only 5/30 pairs align under
free-running length equality, and the clean-separation funnel finds <b>0/88 pairs</b> with binary twin
separation (twin /&#593;/ in nasal context is realised nasal-like). The bounded claim is continuous-score
causality, <b>PROVISIONAL</b> (&sect;57). Then the specificity instrument itself failed: mismatched-donor
whole-trajectory patching (FT3) shifts probe deltas uniformly &minus;12&hellip;&minus;39 in <b>both</b> directions
&mdash; an off-manifold collapse. Specificity is therefore neither confirmed nor falsified by that instrument
(NEGATIVE for whole-trajectory mismatched patching as a specificity tool only).</p>
<p>Two verified geometry facts now govern the next protocol. The model <b>prefills text once</b> into the KV
cache (source-verified; no per-token text stream to patch against). And minimal pairs are <b>2-token
insertions</b> under the model tokenizer (<b>28/35</b>; 0/35 equal-length), so whole-utterance donor swaps
misalign by construction. The adopted protocol is therefore <b>anchored-span patching</b> (suffix-anchored
sufficiency primary; Neon #18/#19, <i>reviews/20261221_neon17</i>, <i>reviews/20261220_trackc</i>): patch an
anchored token span, keep the host trajectory on-manifold, and read the frozen probe at the anchored
position. Until that runs with review and smoke gates, Track C causal claims beyond the Kabyle cells above
stay PROVISIONAL &mdash; stated plainly, as the releases do.</p>
<p class="src">Sources: <i>FINDINGS.md</i> (causal cells 2026-12-11/12; &sect;57 patching; &sect;61 Track C geometry);
<i>reviews/20261220_trackc/ALIGNMENT_VERIFICATION.md</i>; prefill verification in <i>STATE.md</i> (&sect;61 execution).</p>
""")
    # ---------- 12 EOS ----------
    h.append(f"""
<h2><span class="n">12</span>&nbsp; Stopping (EOS), temporal stability, prevention and repair</h2>
<p>Stopping is UPB&rsquo;s open defect, and v3&rsquo;s most consequential negative result. A generation stops
when the EOS head fires on the backbone state; too early truncates speech, too late trails silence or hits
the frame cap. The official <b>diagnose</b> estimand (threshold &minus;1.0, countdown 1) classifies late-stop
and premature-stop rates per panel. On the Arabic dose lineage the pathology is present at <b>every dose</b>,
in both directions at once:</p>
<div class="fig">{fig_eos()}</div>
<p class="caption">Figure 6 &mdash; Measured EOS diagnose rates, D3a lineage (seed 23): PV late-stop
(parent .500 &rarr; .424 @3000; inherited, slowly improving) and PT premature-stop (parent .174 &rarr; .318
@1000, .238 @2000, .280 @3000 &mdash; present <b>from step 1,000</b>). All cells EOS_PATHOLOGY; the clean-EOS
promotion gate is not met at any dose. B3b@2000 for reference: PV late .360 (lowest), PT premature .304
(worst). Source: <i>reviews/20261220_s61prep/D3_REPORT.md</i>.</p>
<h3>Where the defect lives (mechanism evidence)</h3>
<ul>
<li><b>Head-swap falsifies the head locus.</b> EOS heads barely move under AR training (cos(parent, child) =
0.9999984; biases &minus;0.2942&hellip;&minus;0.2944 on all arms &mdash; anchor regularisation). Swapping the parent
head onto child states changes premature-stop counts by <b>zero</b> (R1: 8/32 both cells; D3A3000: 7/33 both;
reconstruction vs stored logits &le;2.7&times;10<sup>&minus;6</sup>). Premature stopping is a <b>backbone
state-trajectory</b> phenomenon (closed-loop caveat: states are child-rollout states).</li>
<li><b>Duration concentration.</b> Premature elevation concentrates in the longest-content tercile
(T3 &Delta; vs parent +.10 to +.314; shortest tercile <i>improves</i> &minus;.09&hellip;&minus;.18); 3&ndash;5 of each
child&rsquo;s premature items were already premature in the parent &mdash; an inherited item set that training
pushes over the edge. Logit trajectories show gradual drift, no sharp misfire signature.</li>
<li><b>Bias cures are dead ends.</b> No bias shift in [&minus;4,+4] cures PV late-stop (&ge;23% everywhere;
post-speech logits sit far below threshold&minus;4) &mdash; falsified on CPU dumps at zero GPU cost. The
chunk-boundary hypothesis (per-chunk EOS in serving) does not apply to the single-shot evaluator.</li>
</ul>
<h3>Prevention, repair &mdash; and their limits</h3>
<p><b>Prevention that works (for caps, at steps 2&ndash;3):</b> target-end trimming (Section 8). <b>Prevention
that does not:</b> backbone-LR attenuation to 3&times;10<sup>&minus;6</sup> (caps 5/7 vs gate &le;4, FR cost
+0.0299 &mdash; falsified as rescue); parent&harr;child interpolation (no Pareto knee; FR acquisition is
backbone-resident and collinear with PV drift). <b>Repair:</b> the <i>eos_repair</i> tool
(<i>experiments/prosody/eos_repair.py</i>) &mdash; diagnose &rarr; head-only refit on the checkpoint&rsquo;s own
free-running states &rarr; validate &rarr; export &mdash; is available <b>diagnostic-only and fail-closed</b>:
independently reviewed APPROVE-FOR-EXPERIMENTAL-USE (fix pass #2; deployed symmetric), with mandatory
regime-coverage and early-stop gates. Its own gates have rejected every promotion-shaped use so far:
D1 multi-regime refit on SEQDIST-S11 validate-FAILs (proven premature harm, no export); the step-4
Stage-1 pooled refit validate-FAILs (single-head repair trades regimes). A refitted head belongs to one
backbone state and is never a training parent. Given the head-swap result, head refits are now a dead end
for the PT-premature component specifically; the remaining candidate is <b>training-side prevention</b>
(E4: duration-matched replay weighting for long PT utterances &mdash; design released by Neon #19 for the
owner&rsquo;s prioritisation decision vs promotion-design work). Per &sect;59 branching, q+PT succeed but EOS
persists &rarr; dedicated EOS mechanism track, AR recipe frozen at D3a-3000-natural. <b>Promotion remains
HALTED</b> (clean-EOS gate 2; capability matrix and spec review for a promotion design still outstanding).</p>
<p class="src">Sources: <i>reviews/20261221_eosmech/EOS_MECH_RECEIPT.md</i> (E1&ndash;E3, E5);
<i>reviews/20261220_eos_cpu/EOS_CPU.md</i> (bias falsifier); <i>FINDINGS.md</i> (EOS repair tool, LR attenuation,
interpolation, trimming); <i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;58&ndash;62 (branching, E4 design hold).</p>
""")
    # ---------- 13 prosody ----------
    h.append("""
<h2><span class="n">13</span>&nbsp; Prosody and temporal representations</h2>
<p>Duration, syllable structure and pauses ride on the same phonetic representation as segment identity
(length /&#720;/, syllable boundaries, stress, tone &mdash; Section 2), rather than on a parallel text-side
channel. The matched <b>A0/A1 prosody pair</b> tests whether typed boundary information helps: on the identical
11,412-row population and recipe, A0 is the no-boundary control and A1 adds typed boundary events. The
typed channel is <b>demonstrably live</b> &mdash; output changes only where boundary events are present
(78 event-bearing rows change) while no-event controls stay bit-identical (48/48) &mdash; and frame-cap hits
fall from G1 to A0 to A1 on the matched panel (127-row seed-11 panel; v2 measurement). But <b>semantic
prosody is not established</b>: the duration response is heterogeneous, removing events makes
event-bearing outputs longer on average, and on-demand pause placement has not passed its directed test.
Releases state this plainly, and v3 repeats it: A1 is an experimental variant, A0 the conservative default.</p>
<p>Temporally, the honest maturity split is: <b>completion</b> (stopping) is measured per language with the
diagnose estimand and currently failing (Section 12); <b>duration</b> is measured against references
(median ratios at the floor on six of seven anchor languages; trailing silence is the weakness, Section 9);
<b>pause semantics</b> are instrumented (energy-based estimates, declared non-calibrated &mdash; not VAD, not
human evidence) and unproven. Continuation training also modulates timing early (PT premature-stop appears
by step 1,000 while PV late-stop is inherited), which is why E4 prevention targets the training
distribution &mdash; duration-matched replay &mdash; rather than the head or the threshold.</p>
""")
    # ---------- 14 instruments ----------
    h.append("""
<h2><span class="n">14</span>&nbsp; Scientific instruments and maturity</h2>
<p>UPB&rsquo;s measurement layer is part of the result: gates fail closed, panels are frozen before generation,
and every transferred or acquired contrast is reported with target recall <i>and</i> twin false alarm,
alignment coverage, paired common-sample intervals and missing-sample bounds. The general toolkit is
<b>STIT</b> (model-agnostic speech analysis, pinned commit; <i>docs/ECOSYSTEM.md</i>): level/clip and acoustic
analysis, prompt quality, speech bounds, EOS margin/diagnose, recognition and ASR/IPA scoring. UPB-specific
instruments sit on top: the pinned <i>eval_upb_native</i> evaluator (refuses checkpoints whose recorded
trainer hashes differ), paired bootstrap readouts, probe legs with codec tiers (quotable / provisional /
rejected &mdash; a REJECTED tier decides nothing), and the verdict/ledger machinery that keeps a failed gate
failed (a re-based criterion is a second, labelled verdict, never a weakened gate).</p>
<table><thead><tr><th style="width:26%">Instrument</th><th style="width:16%">Maturity</th><th>Role and limits</th></tr></thead>
<tr><td>Exposure Contract (fail-closed)</td><td><span class="pass">Implemented / reviewed / deployed</span></td>
<td>Queue gate proving donor/replay exposure accounting before training; FIX-FIRST &rarr; fix &rarr; APPROVE;
deployed symmetrically (a30a5962), pinned-hash mode only. Caught the SEQ46 replay-language exclusion
retrospectively (Section 15).</td></tr>
<tr><td>eos_repair (diagnose&ndash;fit&ndash;validate&ndash;export)</td><td>Experimental, diagnostic-only</td>
<td>APPROVE-FOR-EXPERIMENTAL-USE after fix pass #2 (all four blocking silent-PASS constructions fixed with
discriminating tests). Fail-closed: every promotion-shaped use to date validate-FAILs (Section 12).</td></tr>
<tr><td>Eos diagnose estimand (threshold &minus;1.0)</td><td>Standard</td>
<td>The registered stopping measurement (PV late / PT premature rates). Energy-based end estimates are a
heuristic, declared non-calibrated; STIT is not VAD/ASR/human evidence.</td></tr>
<tr><td>Paired panels + speaker-cluster bootstrap</td><td>Standard</td>
<td>Common-sample paired intervals; &sect;62 primaries at 97.5% simultaneous CIs (Holm). An interval
containing zero is inconclusive, never equivalence.</td></tr>
<tr><td>Probe legs (q|k quotable-form / &#661;|&#295; / &#231;|x EXP)</td><td>Tiered</td>
<td>Codec-tiered: quotable only within tier and panel; n=70 absolute FA NOT quotable (parents fail the real
rule); EXP n=210 + paired form is the promotion form (cxreview).</td></tr>
<tr><td>Anchored-span patching (Track C v2)</td><td>Specified, not yet run</td>
<td>Neon #18/#19 protocol replacing whole-trajectory patching after the FT3 collapse (Section 11).
Awaiting capture-hook implementation + review/smoke.</td></tr>
<tr><td>Gradient probe (Q5)</td><td><span class="pass">MEASURED</span></td>
<td>PT erosion is diffuse allocation (donor energy &asymp;25&times; PT replay, gradients orthogonal:
swamping+drift, not interference). PT replay pool: 196 rows / 28 speakers / 2,853 s.</td></tr></table>
<p>Independent review is binding (<i>docs/REVIEW_POLICY.md</i>): a materially changed trainer, objective,
evaluator or selection component is reviewed before its results are authoritative; until then they are
PROVISIONAL. Every defect found carries a retrospective impact statement (VALID / SUPERSEDED / INVALID /
REQUIRES RE-EVALUATION). Neon High is the default scientific co-reviewer for pre-registrations and result
readings; its verdicts are input, never a gate substitute.</p>
""")
    # ---------- 15 negatives ----------
    h.append("""
<h2><span class="n">15</span>&nbsp; Important negative results and retracted conclusions</h2>
<p>Negative results narrow the mechanism, not the goal (<i>PLAN.md</i> &sect;0). The load-bearing ones:</p>
<table><thead><tr><th style="width:34%">Result</th><th>Form tested &mdash; and what remains open</th></tr></thead>
<tr><td>EOS bias/threshold cure</td><td><span class="fail">FALSIFIED</span> (CPU, zero GPU-h): no shift in [&minus;4,+4]
cures PV late-stop. Head-only refits for PT-premature likewise dead after the head-swap zero effect.
Open: training-side prevention (E4).</td></tr>
<tr><td>Enrichment &amp; PT-boost replay for Arabic</td><td><span class="fail">CLOSED</span>: q-enriched donors never beat
natural dose at matched steps; PT replay boost &times;3 does NOT rescue PT (substitution-dominated,
boost-invariant). Natural dose is the surviving lever (Section 6).</td></tr>
<tr><td>Coverage-selected replay beats proportional</td><td><span class="fail">NOT SHOWN</span>: DE COV&minus;PROP
&minus;0.0004 &ni; 0 at equal rows; caps 8 vs 0 against coverage. Selection stays an analysis tool.</td></tr>
<tr><td>Backbone-LR attenuation; parent&harr;child interpolation</td><td><span class="fail">FALSIFIED as rescues</span>:
attenuation trades acquisition for partial cap relief; interpolation has no Pareto knee (acquisition is
backbone-resident, collinear with drift).</td></tr>
<tr><td>&#955;=2 velocity distillation caps cure</td><td><span class="fail">DOES NOT REPLICATE at step 3</span> (macro
repaired, caps 11 FAIL). &#955;=1 remains a partial step-2 effect only.</td></tr>
<tr><td>Fragment/self-split donor for caps</td><td><span class="incon">INCONCLUSIVE mechanism</span>: caps prevented
at full-FR PER cost +0.040; donor-seconds confound unresolved. Closed at the tradeoff curve.</td></tr>
<tr><td>Whole-trajectory mismatched patching (FT3)</td><td><span class="fail">NEGATIVE for the instrument</span>:
off-manifold collapse both directions (&minus;12&hellip;&minus;39). Replaced by anchored-span protocol.</td></tr>
<tr><td>Held-out /z&#736;/ joint (marked <i>and</i> base kept)</td><td><span class="fail">NOT REPLICATED across seeds</span>
(seed 2: marked 108, decoded /z/ 41). The marking verdict stands; the joint claim does not.</td></tr>
<tr><td>&ldquo;&sect;37 capability replay falsified&rdquo;</td><td><span class="fail">INVALID / SUPERSEDED</span>: all
&sect;37-family arms silently excluded the DE replay slice (SEQ46-01, trainer default). Never tested; matched
comparisons on the effective PV-only replay remain valid. Similarly the old M2 alignment-failure verdict is
INVALID (wrong panel + defective class contract &mdash; instrument failures, not model failures), and
&ldquo;hybrid acquires less /q/&rdquo; is WITHDRAWN (revision-2 trainer defect).</td></tr>
<tr><td>&sect;44 TRIM two-seed reading; &sect;58 A2 caps PASS</td><td><span class="incon">INCONCLUSIVE / sampling variance</span>:
TRIM-S23 was donor-only trimmed (SEQ46-03); A2&rsquo;s 2/180 caps became 18/480 at eight generation seeds.
Both recorded; neither licenses a claim.</td></tr></table>
<p>An implementation failure does not reject a hypothesis, and inconclusive is not negative &mdash; the two
distinct failure modes this table is careful to separate. Every retraction above kept its failed verdict on
record and appended the corrected one; no gate was weakened to make a result pass.</p>
""")
    # ---------- 16 provenance ----------
    h.append("""
<h2><span class="n">16</span>&nbsp; Provenance, licences and reproducibility</h2>
<p>UPB is published so anyone can see what it stands on: an open foundation, public datasets in pinned
training/evaluation snapshots behind the released models, and component licences kept distinct. Nothing is
inferred &mdash; every row traces to a release receipt. New data enter only after the binding Dataset
Reproducibility Contract (<i>docs/reproducibility.md</i>): a versioned dataset/sidecar receipt before training
(source URLs and revisions, row IDs, transcripts and effective IPA, frontend route per row, transformations,
seed, foundation identity, checksums), deterministic two-build equality, and clean-environment
reconstruction. Unknown prosody is explicit, never a negative. Training rights never imply speaker voice or
prompt consent; prompts must be consented donations, never corpus speakers. <b>G1-original, G1-recovered and
G1-enhanced keep separate identities</b>; provenance recovery never edits the original pool.</p>
<p><b>Foundation.</b> Kyutai&rsquo;s open English Pocket TTS checkpoint (24-layer <i>english_2026-09_24l</i>):
<a href="https://huggingface.co/kyutai/pocket-tts">huggingface.co/kyutai/pocket-tts</a> &middot;
<a href="https://github.com/kyutai-labs/pocket-tts">github.com/kyutai-labs/pocket-tts</a> (code MIT; base
weights CC BY 4.0). G1 and its derivatives are trained from that foundation with the shared encoder; the
historical Mixed23 line and generation-0 encoders are separate lineages, not parents of G1.</p>
<table><thead><tr><th style="width:30%">Dataset (upstream)</th><th style="width:30%">UPB role</th><th style="width:10%">Rows</th><th>Licence</th></tr></thead>
<tr><td><a href="https://huggingface.co/datasets/google/fleurs">FLEURS &mdash; google/fleurs</a> (pinned revision)</td>
<td>Training: all seven G1 languages</td><td>7,621</td><td>CC BY 4.0 (attribution)</td></tr>
<tr><td><a href="https://commonvoice.mozilla.org/en/datasets">Common Voice 17 &mdash; Mozilla</a> (cs, sw)</td>
<td>Training: Czech, Swahili (G1 pool)</td><td>2,583</td><td>CC0</td></tr>
<tr><td><a href="https://www.openslr.org/94">Multilingual LibriSpeech &mdash; OpenSLR 94</a> (Italian)</td>
<td>Training: Italian (G1 pool)</td><td>1,208</td><td>CC BY 4.0 (attribution)</td></tr>
<tr><td>MLS French donor (acquisition study)</td><td>French continuation probe; not in G1</td><td>722</td>
<td>CC BY 4.0 (receipt)</td></tr>
<tr><td><a href="https://commonvoice.mozilla.org/en/datasets">Common Voice 17 &mdash; Kabyle</a> (kab_train)</td>
<td>Kabyle acquisition-study donor; not in G1</td><td>9,793 manifest; 3,000-row selection</td>
<td>CC0 (K0L receipt); tarball-hash gap labelled</td></tr>
<tr><td>Chain donors: MLS de/es/pt; CV17-ar (Arabic)</td><td>DE/ES/PT chain steps; AR step-4 diagnostic donor</td>
<td>per-step receipts</td><td>MLS CC BY 4.0; CV17-ar CC0 RECORDED (Mozilla Legal Terms in force at
CV17.0, captured+hashed; <i>reviews/20261219_licence</i>) &mdash; internal diagnostic training; no
redistribution claim</td></tr></table>
<p class="src">G1 pool: 11,412 rows, &asymp;22.3 h &mdash; cs 1,991 &middot; en 1,816 &middot; hi 1,518 &middot; it 2,000 &middot;
sw 2,000 &middot; xh 348 &middot; yo 1,739. One historical population is shared by G1, A0, A1 and G1.1; evaluation
panels draw on the same public corpora with held-out sentences.</p>
<table><thead><tr><th style="width:32%">Component</th><th style="width:16%">Kind</th><th>Terms</th></tr></thead>
<tr><td>UPB code &amp; documentation</td><td>Code</td><td>MIT</td></tr>
<tr><td>UPB model weights (G0/G1/A0/A1/G1.1)</td><td>Weights</td><td>CC BY 4.0</td></tr>
<tr><td>Pocket TTS code / base weights (Kyutai)</td><td>Code / weights</td>
<td>MIT / CC BY 4.0 &mdash; retain upstream notices</td></tr>
<tr><td>G2P rule tables for sw / xh / yo (G1.1 frontend)</td><td>Tables</td>
<td>MIT (lineage verified in the G1.1 release; two historical archive revisions labelled unrecovered)</td></tr>
<tr><td>Historical eSpeak-ng routes (cs / en / hi / it)</td><td>Tool</td>
<td>GPL tool; <b>no eSpeak code or data redistributed</b> &mdash; G1.1 inference input is IPA; users supply
their own frontend for these languages. Declared compatibility routes, never silent fallbacks, never
presented as MIT routes; an unavailable route or unmapped character is a visible non-authoritative result.</td></tr>
<tr><td><a href="https://github.com/mynah-org/mynah-stit">STIT</a> evaluation toolkit (optional)</td><td>Tool</td>
<td>Own terms; model-independent checks, <b>not</b> a runtime dependency</td></tr></table>
<div class="warn"><p><b>Historical archive revisions &mdash; a labelled gap, in proportion.</b> For the earliest
G1 pool, the exact Common Voice 17 and Multilingual LibriSpeech archive revisions used historically were
not recovered. The gap is confined to those two historical archive revisions: the pool itself is fully
identified by its row manifest, and the G1.1 frontend lineage, reproducibility packs and public release
hashes are pinned and verified. The released models&rsquo; training and evaluation snapshots are pinned and
receipted; the two historical revisions are labelled unrecovered and are not silently relied upon.
Component licences (software, tables, IPA, datasets, weights) are audited separately; no whole-model
licence conclusion is inferred from one component.</p></div>
<p><b>Frontend provenance (binding).</b> Every authoritative row records the effective frontend identity,
version/revision, implementation and table/rewrite hashes, the actual route selected, raw and normalised
orthography hashes, source and output IPA hashes, and fallback/cleanup status. G1.1 routes over the
11,412-row pool: 3,681 candidate-clean, 23 transform (explicit normalisations), 381 unsafe and 2 alignment
rows quarantined <b>fail-closed</b> &mdash; never silently repaired or dropped &mdash; plus 7,325 historical-route
rows. Execution cleanliness proves the row contract, not acoustic superiority.</p>
""")
    # ---------- 17 budget ----------
    h.append(f"""
<h2><span class="n">17</span>&nbsp; GPU budget and acquisition costs</h2>
<div class="fig">{fig_budget()}</div>
<p class="caption">Figure 7 &mdash; Authorised envelope: 380 GPU-h cumulative (180 original + 200 authorised
2026-12-15; soft checkpoint 180, crossed). Used 196.0 GPU-h by the queue-time guard&rsquo;s end-to-end read at
the &sect;61/&sect;62 close (including the 0.5 h peer margin); 184.0 GPU-h remain. Source: <i>STATE.md</i>
(&sect;61/&sect;62 outcome); reconciliation <i>reviews/20261220_budget/RECONCILIATION.md</i>.</p>
<p>The guard counts both workers symmetrically (campaign + standalone lanes, peer snapshots fetched live):
at the 2026-12-20 reconciliation the total was <b>184.43 GPU-h</b> (campaign R10 68.16 h &mdash; dgx 36.750 +
dgx2 31.410; standalone SA 116.27 h &mdash; dgx 65.130 + dgx2 51.138; cross-checked end-to-end at 184.93
including margin). The &sect;61/&sect;62 window (D3a/D3b trainings, &sect;62 generations, EOS dumps, seed-11
replica) brought the guard total to <b>196.0/380</b>. Two earlier public numbers are explained, not hidden:
116.3 omitted both R10 campaign lanes (perimeter error, corrected), and 175.29 differs by one night&rsquo;s
realised spend. No counter was reset and no ceiling edited by any agent; any further envelope change needs
the owner&rsquo;s explicit GO, recorded the same way. Symmetric deployment (identical code, dependencies,
configurations and pinned STIT on both DGX, verified by SHA-256 plus environment fingerprint) means either
worker can execute any authorised entry; partitions differ, environments do not.</p>
<table><thead><tr><th style="width:36%">Item</th><th style="width:20%">Cost (GPU-h)</th><th>Basis</th></tr></thead>
<tr><td>One 500-step language continuation + readouts</td><td>&asymp;0.25</td>
<td>French pilot trainings (<i>docs/SUPERVISED_TRACK.md</i> &sect;4: four trainings &asymp;0.25 each)</td></tr>
<tr><td>1,000-step Kabyle acquisition arm + readouts</td><td>&asymp;0.4</td><td>&sect;9 (K0 design estimate)</td></tr>
<tr><td>Step-4 Arabic diagnostic package (15 entries)</td><td>2.40 charged (&asymp;3.10 stage-estimate)</td>
<td>&sect;56.1 entry charges</td></tr>
<tr><td>Pre-registered section envelopes</td><td>&sect;58 &le;8; &sect;59 &le;5.0; &sect;60 &le;5.0</td>
<td>Queue-guard caps; EOS CPU analyses 0 GPU-h</td></tr>
<tr><td>Marginal cost per added language (chain steady state)</td><td>500 steps on a &le;3,000-row replay pool</td>
<td>Section 8: compute is not the binding constraint; retention + EOS are</td></tr></table>
""")
    # ---------- 18 limits/roadmap ----------
    h.append("""
<h2><span class="n">18</span>&nbsp; Limits, open questions and roadmap to a universal UPB</h2>
<h3>Limits (stated plainly)</h3>
<ul>
<li><b>Stopping blocks promotion.</b> EOS_PATHOLOGY at every Arabic dose (PV late inherited .42&ndash;.47;
PT premature .24&ndash;.32 from step 1,000); clean-EOS gate not met; promotion HALTED. The locus is the
backbone state trajectory, concentrated on long items; head/bias cures are falsified/dead ends.</li>
<li><b>Composition is partial.</b> Held-out emphatic <i>marking</i> transfers; joint marking+base identity
does not replicate across seeds; a held-out new place is not composed. Track C claims beyond Kabyle stay
PROVISIONAL pending the anchored-span protocol.</li>
<li><b>Evaluator blindness.</b> Hindi, Xhosa and Yoruba cannot be certified by the current phone recogniser
(floors 0.37&ndash;0.55); Xhosa clicks, naturalness, speaker similarity and long utterances (&gt;19 s) remain
unmeasured. No formal human listening score exists for G1 on its languages.</li>
<li><b>Scale of evidence.</b> Chain gates rest on 2&ndash;3 seeds, one parent per architecture in the plain
line, 54&ndash;213-token probe panels. &ldquo;2 of 3 seeds&rdquo; is the claim; seed-general robustness is not yet
earned. The &sect;62 seed-11 cell was not generated (recorded limit).</li>
<li><b>Provenance gaps, labelled.</b> Two historical upstream archive revisions unrecovered (confined,
Section 16); Yo stopping fails on the anchor; the public runtime (mynah-s2s) has no G1 loader yet.</li>
</ul>
<h3>Open questions, in decision order</h3>
<ul>
<li><b>E4 prevention design</b> (duration-weighted replay for long PT utterances) vs promotion-design work
(capability matrix + spec review) &mdash; Neon #19 released E4 for design only; prioritisation is the
owner&rsquo;s. Target-end-truth (&sect;61.3) did not fire and stays unfired until its condition holds.</li>
<li><b>Anchored-span Track C A1</b>: capture-prefill hook + implementation + review/smoke, then the
suffix-anchored sufficiency test &mdash; the first causal-specificity instrument that can survive the
2-token-insertion geometry.</li>
<li><b>Identity-preserving composition</b>: why marking transfers but base identity does not replicate
jointly; flat-vs-hybrid under plain supervision (C1-F matrix); second-parent replication (C1-P2).</li>
<li><b>Calibration:</b> a recogniser/evaluator that can judge hi/xh/yo (and Xhosa clicks acoustically);
speaker-similarity scoring; blinded listening packs. M1 owner labelling stays excluded (fixture ready).</li>
</ul>
<h3>Roadmap to a universal UPB</h3>
<p>Near term: run E4 as a pre-registered, matched training-side prevention test (same parent, recipe, seed,
panel; EOS-diagnose primary, /q/ form and PT retention as guards). In parallel on CPU: anchored-span A1
implementation review, capability-matrix update, and the promotion-design specification &mdash; so that if E4
clears the clean-EOS gate, a generation can be promoted without delay. Medium term: consolidate the next
generation (G2 candidate) only through &sect;6 gates &mdash; acquisition at floor, dual-bulk retention vs parent
<em>and</em> frozen anchors, caps/EOS, listening + speaker preservation, export parity &mdash; then re-run the
Track C composition probe on it (broader supervised coverage is itself a composition hypothesis). Long term:
repeat the chain pattern &mdash; coverage-chosen donors, measured small budgets, fixed-size trimmed replay,
fail-closed instruments &mdash; toward ten validated languages, with the phonetic interface and acquisition
method (not any one backbone) as the durable result. Pocket TTS is the present experimental foundation, not
the boundary of the idea; the claims concern the interface and the method, designed to survive a change of
backbone.</p>
<div class="callout"><p><b>What &ldquo;done&rdquo; will require.</b> Acquisition (a missing language or feature learned
from a measured small budget) <b>and</b> retention (earlier capabilities inside pre-registered bounds after
each addition) <b>and</b> reliable stopping <b>and</b> held-out composition with base identity preserved,
false alarms reported &mdash; cross-speaker, with release integrity verified before publication. UPB has
moved from broad multilingual engineering to a focused scientific programme: G1 provides the shared anchor,
the chain demonstrates economical cumulative growth, EOS names the blocker, and the negative results have
narrowed &mdash; not diminished &mdash; what comes next.</p></div>
""")
    # ---------- references ----------
    h.append("""
<h2>References &mdash; intellectual foundations</h2>
<p class="small"><i>Selected papers cited in UPB research notes and reviews. Links point to the papers; no
cited result is claimed as reproduced by UPB.</i></p>
<ol class="refs">
<li><a href="https://arxiv.org/abs/2509.06926">Orsini, Rouard et al. (2025). <i>Continuous Audio Language
Models.</i> arXiv:2509.06926 (Pocket TTS).</a></li>
<li><a href="https://arxiv.org/abs/2008.04107">Staib, Teh &amp; Torresquintero (2020). <i>Phonological Features for
0-shot Multilingual Speech Synthesis.</i> INTERSPEECH 2020. arXiv:2008.04107.</a></li>
<li><a href="https://arxiv.org/abs/2306.04306">Glockner et al. (2023). <i>Allophant: Cross-lingual Phoneme
Recognition with Articulatory Attributes.</i> INTERSPEECH 2023, pp. 2258&ndash;2262. arXiv:2306.04306.</a></li>
<li><a href="https://arxiv.org/abs/2203.03191">Lux &amp; Vu (2022). <i>Language-Agnostic Meta-Learning for
Low-Resource Text-to-Speech with Articulatory Features.</i> ACL 2022. arXiv:2203.03191.</a></li>
<li><a href="https://arxiv.org/abs/2406.06403">Lux et al. (2024). <i>Meta Learning Text-to-Speech Synthesis in
over 7000 Languages.</i> INTERSPEECH 2024. arXiv:2406.06403.</a></li>
<li><a href="https://arxiv.org/abs/2410.06940">Yu et al. (2025). <i>Representation Alignment for Generation:
Training Diffusion Transformers Is Easier Than You Think (REPA).</i> ICLR 2025 (Oral). arXiv:2410.06940.</a></li>
<li><a href="https://arxiv.org/abs/2505.18825">Boffi, Albergo &amp; Vanden-Eijnden (2025). <i>How to Build a
Consistency Model: Learning Flow Maps via Self-Distillation.</i> NeurIPS 2025. arXiv:2505.18825.</a></li>
<li><a href="https://arxiv.org/abs/2103.14512">Hemati &amp; Borth (2021). <i>Continual Speaker Adaptation for
Text-to-Speech Synthesis.</i> arXiv:2103.14512 (preprint).</li>
<li><a href="https://arxiv.org/abs/2105.14849">Zeyer, Schlüter &amp; Nev (2021). <i>Why Does CTC Result in Peaky
Behavior?</i> arXiv:2105.14849.</a></li>
<li><a href="https://arxiv.org/abs/2004.08031">Mortensen et al. (2020). <i>AlloVera: A Multilingual Allophone
Database.</i> LREC 2020. arXiv:2004.08031.</a></li>
<li><a href="https://arxiv.org/abs/2205.12446">Conneau et al. (2022). <i>FLEURS: Few-shot Learning Evaluation of
Universal Representations of Speech.</i> arXiv:2205.12446.</a></li>
<li><a href="https://arxiv.org/abs/2506.05350">Stoica et al. (2025). <i>Contrastive Flow Matching.</i>
arXiv:2506.05350.</a></li>
<li><a href="https://arxiv.org/abs/2001.06782">Yu et al. (2020). <i>Gradient Surgery for Multi-Task Learning
(PCGrad).</i> NeurIPS 2020. arXiv:2001.06782.</a></li>
</ol>
<p class="small">Public resources &mdash; Models:
<a href="https://huggingface.co/gabrione/pocket-tts-upb">https://huggingface.co/gabrione/pocket-tts-upb</a> &middot;
Code: <a href="https://github.com/mynah-org/upb">https://github.com/mynah-org/upb</a> &middot; Foundation:
<a href="https://huggingface.co/kyutai/pocket-tts">https://huggingface.co/kyutai/pocket-tts</a> &middot;
Evaluation toolkit: <a href="https://github.com/mynah-org/mynah-stit">https://github.com/mynah-org/mynah-stit</a></p>
<h2>Sources and receipt map</h2>
<p class="small">Every quantitative claim in this overview traces to a receipt below (claim &rarr; source).
Paths are repository-relative. PROVISIONAL qualifications travel with the numbers.</p>
<table><thead><tr><th style="width:38%">Claim</th><th>Receipt</th></tr></thead>
<tr><td>Budget 196.0/380 (guard); 184.43 decomposition (R10 68.16 + SA 116.27)</td>
<td><i>STATE.md</i> (&sect;61/&sect;62 outcome); <i>reviews/20261220_budget/RECONCILIATION.md</i></td></tr>
<tr><td>Chain W2&rarr;DE&rarr;ES&rarr;PT demonstrated; DE=0 retention loss both seeds; &#231;|x EXP form</td>
<td><i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;34, 49&ndash;53; <i>FINDINGS.md</i> (chain, &#231;|x)</td></tr>
<tr><td>TRIM25P: s23 all PASS; s11 ES-absolute miss 0.0005; S47 all PASS; caps pooled (11+29) both PASS</td>
<td><i>reviews/20261218_trim25pread/REPORT.md</i>; <i>docs/SUPERVISED_TRACK.md</i> &sect;56</td></tr>
<tr><td>TRIM17P step-3 not robust; PROP17P step-2 PASS both seeds; 25% pool PASS step-2; PROP10 FAIL</td>
<td><i>STATE.md</i> (day-2 session); <i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;53&ndash;55</td></tr>
<tr><td>Scalable replay (647/629 rows, DE CI-upper +0.0081, caps 0); coverage &ne; proportional; trimming cure</td>
<td><i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;52&ndash;55; <i>FINDINGS.md</i> (scalable replay, TRIM)</td></tr>
<tr><td>Arabic dose curves (54-panel); &sect;62: 213/81, .446/+.338, .502/+.386; dose +.103 excl. 0; context inconclusive</td>
<td><i>reviews/20261220_s61prep/D3_REPORT.md</i>; <i>HARVEST_NOTES.md</i> (S62-04)</td></tr>
<tr><td>Seed11@3000 (54-panel): AR .2645 PASS; /q/ .593, &Delta; +.537 CI-lo +.364, AUC .913; &sect;62 cell NOT generated</td>
<td><i>STATE.md</i> (&sect;61/&sect;62); <i>reviews/20261220_s61prep/d3s11_corrected2.json</i></td></tr>
<tr><td>EOS at every dose: PV late .42&ndash;.47 inherited; PT premature .24&ndash;.32 from step 1,000; HALTED</td>
<td><i>reviews/20261220_s61prep/D3_REPORT.md</i> (EOS trajectory, judgement)</td></tr>
<tr><td>Head-swap zero effect &rarr; backbone-trajectory locus; duration concentration (E1)</td>
<td><i>reviews/20261221_eosmech/EOS_MECH_RECEIPT.md</i></td></tr>
<tr><td>Bias cure falsified (&ge;23% late in [&minus;4,+4]); PV inherited item-persistent</td>
<td><i>reviews/20261220_eos_cpu/EOS_CPU.md</i>; <i>STATE.md</i> (&sect;60)</td></tr>
<tr><td>eos_repair diagnostic-only fail-closed; validate-FAIL precedents; APPROVE-FOR-EXPERIMENTAL</td>
<td><i>FINDINGS.md</i> (EOS repair tool); <i>experiments/prosody/eos_repair.py</i>; <i>STATE.md</i> (day-2)</td></tr>
<tr><td>Exposure Contract implemented/reviewed/deployed (symmetric, pinned-hash mode)</td>
<td><i>STATE.md</i> (day-2 session, item 1); <i>docs/SUPERVISED_TRACK.md</i> &sect;55</td></tr>
<tr><td>Track C: prefill once; 2-token insertions 28/35; anchored-span (Neon #18/#19); FT3 collapse PROVISIONAL</td>
<td><i>FINDINGS.md</i> (&sect;61 Track C geometry); <i>reviews/20261220_trackc/</i>; <i>reviews/20261221_neon17/</i></td></tr>
<tr><td>Kabyle causal necessity/sufficiency/threshold; joint non-replication; held-out /q/ NOT composed</td>
<td><i>FINDINGS.md</i> (causal cells; NEGATIVE; JOINT READING)</td></tr>
<tr><td>&sect;57 continuous patching PROVISIONAL; 0/88 clean separation; 5/30 align</td>
<td><i>FINDINGS.md</i> (&sect;57; PT nasal twin separation)</td></tr>
<tr><td>Q5 gradient probe ALLOCATION (25&times;, orthogonal); PT replay 196/28/2,853 s</td>
<td><i>STATE.md</i> (&sect;60 CPU done); <i>reviews/20261220_neon15/Q5_AUDIT.md</i></td></tr>
<tr><td>French dose .104/.109/.144, floor .178 (seed 11, 100-item panel)</td>
<td><i>STATE.md</i> (French curve complete); paired STIT v3 receipts</td></tr>
<tr><td>Genealogy, hashes, capability matrix, matched panel floors</td>
<td><i>docs/MODEL_REGISTRY.md</i>; <i>docs/MODEL_CAPABILITY.md</i></td></tr>
<tr><td>Mission &sect;0, tracks, G-ctl priority; gates fail-closed</td>
<td><i>PLAN.md</i> &sect;0; <i>docs/SUPERVISED_TRACK.md</i> &sect;&sect;1, 6; <i>AGENTS.md</i></td></tr></table>
<p class="small">Internal research report v3, December 2026. Supersedes v2 (7 pp., 2026-12-16) without
overwriting it. Generator: <i>reviews/20261221_overview_v3/build_overview_v3.py</i>; claim&rarr;receipt audit
and visual-QA notes: <i>reviews/20261221_overview_v3/RECEIPT.md</i>.</p>
</body></html>
""")
    return "".join(h)


def stamp():
    """Stamp running header/footer + page numbers; render page images for QA."""
    import fitz
    doc = fitz.open(str(RAW_PDF))
    W, H = 595.28, 841.89
    for i, page in enumerate(doc):
        n = i + 1
        # whiten Chrome's built-in header/footer bands (top/bottom margins only;
        # body starts at 22mm=62pt top / ends 18mm=51pt above bottom edge)
        page.draw_rect(fitz.Rect(0, 0, W, 58), color=(1, 1, 1), fill=(1, 1, 1))
        page.draw_rect(fitz.Rect(0, H - 50, W, H), color=(1, 1, 1), fill=(1, 1, 1))
        # header
        page.insert_text((45, 34), "UPB  \u2014  Universal Phonetic Backbone", fontsize=9,
                         fontname="hebo", color=(0.086, 0.196, 0.31))
        tw = fitz.get_text_length("Project overview", fontname="helv", fontsize=9)
        page.insert_text((W - 45 - tw, 34), "Project overview", fontsize=9,
                         fontname="helv", color=(0.36, 0.42, 0.49))
        page.draw_line((45, 40), (W - 45, 40), color=(0.055, 0.486, 0.482), width=1.1)
        # footer
        fy = H - 38
        page.insert_text((45, fy), "UPB \u00b7 Universal Phonetic Backbone", fontsize=8.5,
                         fontname="helv", color=(0.42, 0.48, 0.54))
        mid = "huggingface.co/gabrione/pocket-tts-upb"
        mw = fitz.get_text_length(mid, fontname="helv", fontsize=8.5)
        page.insert_text(((W - mw) / 2, fy), mid, fontsize=8.5, fontname="helv",
                         color=(0.42, 0.48, 0.54))
        pw_ = fitz.get_text_length(str(n), fontname="helv", fontsize=9)
        page.insert_text((W - 45 - pw_, fy), str(n), fontsize=9, fontname="helv",
                         color=(0.42, 0.48, 0.54))
        if i == 0:
            sub = "Gabriele Mastrapasqua \u00b7 December 2026 \u00b7 v3"
            sw = fitz.get_text_length(sub, fontname="helv", fontsize=8.5)
            page.insert_text(((W - sw) / 2, fy + 12), sub, fontsize=8.5, fontname="helv",
                             color=(0.42, 0.48, 0.54))
    doc.save(str(FINAL_PDF), garbage=3, deflate=True)
    doc.close()
    doc = fitz.open(str(FINAL_PDF))
    outdir = HERE / "pages_v3"
    outdir.mkdir(exist_ok=True)
    for old in outdir.glob("*.png"):
        old.unlink()
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=130)
        pix.save(str(outdir / f"p{i + 1:02d}.png"))
    print(f"stamped {len(doc)} pages -> {FINAL_PDF}")
    print(f"page images -> {outdir}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "html"
    if mode == "html":
        HTML_OUT.write_text(build_html(), encoding="utf-8")
        print(f"wrote {HTML_OUT} ({HTML_OUT.stat().st_size} bytes)")
        print("next: Chrome --print-to-pdf-no-header (escalated), then: stamp")
    elif mode == "stamp":
        stamp()
    else:
        sys.exit(f"unknown mode {mode!r} (use html|stamp)")


if __name__ == "__main__":
    main()