#!/usr/bin/env python3
"""UPB Project Overview — revised concise edition (December 2026).

2026-12-27 snapshot refresh: restored canonical generator (commit
73052429 of the v3rev builder), selectively updated to the evidence
available on 2026-12-27. See CHANGELOG.md in this directory.

Concise external-facing overview (8 pages), following the v2
editorial/visual reference. Same pipeline as the earlier internal
report: HTML + inline SVG -> Chrome print-to-PDF -> PyMuPDF stamp.
The overview does not cite the internal detailed report.

Usage (final recheck copy; canonical generator stays in
reviews/20261227_overview/):
  python3 build_overview_final.py html
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
      --disable-gpu --no-sandbox --print-to-pdf-no-header \
      --print-to-pdf=UPB_project_overview_final_raw.pdf UPB_project_overview_final.html
      (run escalated outside the sandbox; Chrome cannot run sandboxed on this Mac)
  python3 build_overview_final.py stamp
      stamps header/footer + page numbers -> UPB_project_overview_final.pdf,
      copies it to ~/Downloads/UPB_project_overview_20261227_final.pdf, and
      renders pages/pNN.png for visual QA. The two preserved PDFs
      (…_v3rev_final.pdf, …_20261227.pdf) are never written by this copy.

Gallery counts/labels are read from gallery_stats.json (sidecar in
this directory) so the post-LAN regeneration can refresh them from
the final pack manifest without rewriting the document.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML_OUT = HERE / "UPB_project_overview_final.html"
RAW_PDF = HERE / "UPB_project_overview_final_raw.pdf"
FINAL_PDF = HERE / "UPB_project_overview_final.pdf"
DEST_PDF = Path.home() / "Downloads" / "UPB_project_overview_20261227_final.pdf"

_LANG_NAMES = {"ar": "Arabic", "cs": "Czech", "de": "German", "en": "English",
               "es": "Spanish", "fr": "French", "hi": "Hindi", "it": "Italian",
               "pt": "Portuguese", "sw": "Swahili", "xh": "Xhosa", "yo": "Yoruba"}


def _join_names(codes):
    names = [_LANG_NAMES.get(c, c) for c in codes]
    if len(names) <= 1:
        return "".join(names)
    if len(names) == 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def load_gallery_stats():
    """Sidecar refreshed from the pack manifest; defaults = preview2."""
    p = HERE / "gallery_stats.json"
    if p.exists():
        G = json.loads(p.read_text(encoding="utf-8"))
    else:
        G = {"languages_present": ["ar", "cs", "de", "en", "es", "fr", "hi", "it", "pt"],
             "languages_pending": ["sw", "xh", "yo"]}
    # Derive display names from codes when the sidecar names are stale/absent,
    # so a final-manifest refresh (e.g. pending cleared) needs no prose edit.
    if not G.get("languages_present_names"):
        G["languages_present_names"] = _join_names(G.get("languages_present", []))
    if G.get("languages_pending") and not G.get("languages_pending_names"):
        G["languages_pending_names"] = _join_names(G["languages_pending"])
    return G

NAVY = "#16324f"
TEAL = "#0e7c7b"
SLATE = "#7d8ea3"
AMBER = "#b97a1a"
GRID = "#d5dee8"
INK = "#18222e"

CSS = """
@page { size: A4; margin: 22mm 16mm 18mm 16mm; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Helvetica Neue", Helvetica, Arial, "Noto Sans", sans-serif;
       font-size: 10.0pt; line-height: 1.34; color: #18222e; margin: 0; }
p { margin: 0 0 6px 0; text-align: justify; }
ul, ol { margin: 2px 0 9px 0; padding-left: 18px; }
li { margin-bottom: 3px; text-align: justify; }
h2 { font-size: 14.5pt; color: #16324f; margin: 8px 0 6px 0; padding-bottom: 3px;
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
.caption { font-size: 8.6pt; color: #5b6b7d; font-style: italic; margin: 2px 0 7px 0; text-align: left; }
.src { font-size: 8.2pt; color: #5b6b7d; margin: -4px 0 10px 0; }
.callout { border: 1px solid #0e7c7b; background: #eef6f5; padding: 8px 12px; margin: 8px 0 12px 0; }
.callout p { margin-bottom: 4px; }
.statstrip { width: 100%; border-collapse: collapse; margin: 10px 0 12px 0; }
.statstrip td { background: #eef3f8; border: 1px solid #c9d4e0; padding: 7px 9px; width: 25%;
                font-size: 9.3pt; vertical-align: top; }
.statstrip b { color: #16324f; }
.fig { page-break-inside: avoid; margin: 8px 0 2px 0; }
.fig svg { width: 100%; height: auto; }
a { color: #0e7c7b; text-decoration: underline; }
.small { font-size: 9pt; }
.refs { font-size: 8.6pt; }
.refs li { margin-bottom: 3px; }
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
    """Conceptual diagram (not measured data): inference path, as in v2/v3."""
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
                 f'consented voice prompt · encoder runs once · no extra module</text>')
    parts.append(f'<text x="8" y="{h - 6}" font-size="11.5" font-style="italic" fill="#5b6b7d">'
                 f'Conceptual diagram. Text reaches the model only as IPA segments; the encoder decomposes '
                 f'each segment into shared features.</text>')
    return svg_open(w, h) + "".join(parts) + "</svg>"


def fig_chain():
    """Genealogy (conceptual): public line to G1.1; experimental branch DE/ES/PT -> Arabic."""
    w, h = 760, 232
    bw, bh = 210, 64
    xs = [8, 262, 516]
    y_top = 24
    parts = [_ARROW_DEF]
    top = [("English foundation", "Kyutai Pocket TTS · open backbone", "#eef3f8"),
           ("G1 anchor", "7 anchor languages · 11,412 rows", "#e6f3f1"),
           ("G1.1 public release", "public anchor preview", "#e9f4ec")]
    for i, (t, s, f) in enumerate(top):
        parts.append(_box(xs[i], y_top, bw, bh, t, s, fill=f, tsize=12))
        if i < 2:
            parts.append(_arrow(xs[i] + bw + 2, y_top + bh / 2, xs[i + 1] - 18, y_top + bh / 2))
    # experimental branch hanging from the G1 anchor (xs[1]), NOT on the public line
    y_br = y_top + bh + 52
    parts.append(_arrow(xs[1] + bw / 2, y_top + bh + 2, xs[1] + bw / 2, y_br - 4))
    parts.append(f'<text x="{xs[1] + bw / 2 - 10}" y="{y_top + bh + 34}" text-anchor="end" '
                 f'font-size="10.5" font-style="italic" fill="{AMBER}">experimental branch</text>')
    branch = [("+ DE \u2192 ES \u2192 PT", "sequential continuations + replay", "#fdf6ea"),
              ("+ Arabic steps", "experimental · dose to 3,000 steps", "#fdf6ea")]
    for j, (t, s, f) in enumerate(branch):
        x = xs[1 + j]
        parts.append(_box(x, y_br, bw, bh, t, s, fill=f, tsize=12))
    parts.append(_arrow(xs[1] + bw + 2, y_br + bh / 2, xs[2] - 18, y_br + bh / 2))
    parts.append(f'<text x="8" y="{h - 6}" font-size="11.5" font-style="italic" fill="#5b6b7d">'
                 f'Conceptual genealogy. The public line ends at the G1.1 anchor release; DE/ES/PT and Arabic are experimental branches from the anchor.</text>')
    return svg_open(w, h) + "".join(parts) + "</svg>"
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
    return _bars("French continuation — phone error by dose (lower is better)",
                 [("500 steps", 0.104, NAVY, "0.104"), ("2,000 steps", 0.109, NAVY, "0.109"),
                  ("4,000 steps", 0.144, TEAL, "0.144")],
                 0.20, ylabel_fmt="{:.2f}")


def fig_s62():
    """Measured: S62 enlarged panel, 213 marked / 81 speakers (D3_REPORT.md)."""
    rows = [("parent", 0.042, SLATE, ".042"), ("baseline · 2,000 steps", 0.343, "#34506b", ".343"),
            ("natural dose · 3,000", 0.446, NAVY, ".446"), ("+ PT context · 3,000", 0.502, TEAL, ".502"),
            ("baseline, seed replicate", 0.343, "#34506b", ".343")]
    return _bars("Arabic /q/ recall on the enlarged panel (213 marked, 81 speakers)",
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
         f'fill="{NAVY}">Arabic /q/ dose curve — 54 marked tokens, judged recall</text>']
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
    for vals, color, lab in ((a, NAVY, "natural dose"), (b, TEAL, "PT-context replay")):
        pts = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in zip(xs, vals))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for s, v in zip(xs, vals):
            p.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="4" fill="{color}"/>')
        dy = -16 if lab.startswith("natural") else 32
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
         f'fill="{NAVY}">Stopping errors persist as Arabic training increases</text>']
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


def build_html():
    G = load_gallery_stats()
    present = G.get("languages_present", [])
    pending = G.get("languages_pending", [])
    n_lang = len(present)
    n_targeted = n_lang + len(pending)
    if pending:
        gallery_sentence = (
            f"The gallery targets {n_targeted} languages; {n_lang} are present in this snapshot "
            f"({G.get('languages_present_names', '')}), and "
            f"<b>{G.get('languages_pending_names', '')} are being added</b> and are not yet present.")
        gallery_ref = (f"{n_lang} of {n_targeted} targeted languages present; "
                       f"{G.get('languages_pending_names', '')} being added")
    else:
        gallery_sentence = (
            f"The gallery covers all {n_lang} targeted languages "
            f"({G.get('languages_present_names', '')}); none are pending.")
        gallery_ref = f"all {n_lang} targeted languages present"
    arch = fig_architecture()
    chain = fig_chain()
    french = fig_french()
    s62 = fig_s62()
    dose = fig_dose()
    eos = fig_eos()
    parts = []
    parts.append(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>UPB — Universal Phonetic Backbone: project overview (revised)</title>
<style>{CSS}</style></head><body>

<p class="kicker">UNIVERSAL PHONETIC BACKBONE &middot; TEXT-TO-SPEECH RESEARCH</p>
<p class="title">UPB: one backbone,<br>many sounds.</p>
<p class="subtitle">UPB studies whether a single compact speech-synthesis backbone can learn
<b>reusable phonetic structure</b> from seven anchor languages chosen for phonetic coverage &mdash; acquiring new
sounds economically from small amounts of real speech, retaining earlier abilities, and reusing
what is learned across languages and speakers &mdash; without per-language models or extra modules
at inference. Inside: the cumulative acquisition chain (German &rarr; Spanish &rarr;
Portuguese), the Arabic experiments, and the investigation of the project&rsquo;s main open
problem &mdash; reliable stopping.</p>

<table class="statstrip"><tr>
<td><b>7 anchor languages</b><br>11,412 rows (&asymp;22 h) in the G1 anchor pool</td>
<td><b>&asymp;317M parameters</b><br>0.86M phonetic encoder</td>
<td><b>Cumulative chain</b><br>DE &rarr; ES &rarr; PT demonstrated</td>
<td><b>Arabic /q/ recall</b><br>0.04 &rarr; 0.45 on the enlarged panel</td>
</tr></table>

<p style="color:#16324f;font-weight:bold;margin-bottom:2px;">The project in brief</p>
<ul>
<li><b>Problem.</b> Multilingual speech synthesis usually scales by adding languages and data.
UPB asks whether phonetic knowledge can instead be learned <b>once</b> from representative
languages and reused across languages and speakers.</li>
<li><b>Approach.</b> A shared, feature-indexed phonetic encoder over a flow-matching backbone.
Languages are chosen for <b>phonetic coverage</b> &mdash; features, contrasts and combinations
&mdash; not for count. New languages enter through short, balanced training continuations.</li>
<li><b>Status.</b> The UPB-native G1 anchor is trained and publicly previewed (G1.1 at the
repository root is the recommended starting point, unchanged). Cumulative acquisition of
German, Spanish and Portuguese is demonstrated experimentally; Arabic sounds are measurably
acquired with enough training, and single-trait acquisition (Georgian ejective, Tamil
retroflex) is now measured &mdash; research-only where retention is still owed. Reliable
stopping remains the main open problem, and composition without new supervision is still open.</li>
</ul>

<table style="margin-top:2px;"><tr>
<td style="width:25%;text-align:center;"><b>/s/ + pharyngealisation</b><br><i>/s&#x2e4;/</i></td>
<td style="width:25%;text-align:center;"><b>/&#x251;/ + nasalisation</b><br><i>/&#x251;&#x303;/</i></td>
<td style="width:25%;text-align:center;"><b>/&#x3b8;/ &middot; /&#x283;/</b><br>place &amp; manner</td>
<td style="width:25%;text-align:center;"><b>/&#x3a;/ length</b><br><i>/t&#601;.m&#593;&#720;.to&#x28a;/</i> syllables</td>
</tr></table>
<p class="caption">One representation, many realisations: base identity, secondary articulations
(&#x2e4;), nasalisation (&#x303;), length (&#720;) and syllable structure are all part of the
phonetic input &mdash; shared across languages instead of re-learned per language.</p>

<div style="page-break-inside:avoid;"><table><tr>
<th style="width:46%;">Contents</th><th>How to read the evidence</th></tr>
<tr><td>1&nbsp; The research question<br>2&nbsp; Architecture: one shared representation<br>
3&nbsp; Learning languages cumulatively<br>4&nbsp; Arabic: a genuinely new sound inventory<br>
5&nbsp; Capability snapshot<br>6&nbsp; Representations, causality and composition<br>
7&nbsp; Stopping: the main open problem, investigated mechanistically<br>
8&nbsp; What this could become &mdash; and its current limits<br>
9&nbsp; Provenance, licences and reproducibility<br>References</td>
<td>Every capability claim is tied to a matched comparison: same parent, recipe and panel,
scored against the recogniser&rsquo;s real-speech floor and paired twin controls (target recall
<i>and</i> false alarm). Where an evaluator cannot judge a language, the overview says so and
bounds the claim. Negative and inconclusive results are reported as precisely as positive ones.</td></tr></table></div>

<p>Start from the public release: <a href="https://huggingface.co/gabrione/pocket-tts-upb">huggingface.co/gabrione/pocket-tts-upb</a>
(G1.1 at the repository root) and the code at <a href="https://github.com/mynah-org/upb">github.com/mynah-org/upb</a>.
Section 9 documents foundations, datasets, licences and reproducibility in full.</p>

<h2><span class="n">1</span>&nbsp; The research question</h2>
<p>Today&rsquo;s multilingual speech synthesis mostly scales outward: more languages, more data,
more capacity per language. UPB tests the complementary hypothesis &mdash; that much of what
distinguishes languages is a shared inventory of phonetic features (place and manner of
articulation, secondary articulations such as pharyngealisation and nasalisation, vowel length,
syllable structure) and that a compact model which learns these features <i>once</i>, from a few
linguistically representative languages, should acquire additional languages quickly &mdash; from
small amounts of real speech, in short training continuations &mdash; while retaining what it
already knows, and should be able to recombine acquired components in combinations never
trained.</p>
<p>That hypothesis has three testable parts, and this overview keeps them apart because the
evidence differs: <b>acquisition</b> (can a new language or sound be learned cheaply from real
speech?), <b>retention</b> (does learning it damage earlier languages?), and <b>composition</b>
(do acquired components recombine zero-shot?). Acquisition and retention are demonstrated
experimentally (Sections 3&ndash;4); composition is measured and remains open (Section 6). A
fourth issue cuts across all three: synthesis must also know <i>when to stop</i>, and that is
currently the least reliable part of the system (Section 7).</p>

<h2><span class="n">2</span>&nbsp; Architecture: one shared representation</h2>
<div class="fig">{arch}</div>
<p class="caption">Figure 1 &mdash; Inference path (conceptual). Text reaches the model only as IPA
segments; a small phonetic encoder decomposes each segment into shared core and modifier
features before the flow-matching backbone generates speech. The voice prompt is processed once.</p>
<p>The model has two parts. A small phonetic encoder (&asymp;0.86M parameters) turns each IPA
(International Phonetic Alphabet) segment into a representation built from reusable features:
segment identity plus secondary
articulations &mdash; nasalisation (/&#x251;&#x303;/ from /&#x251;/), pharyngealisation
(/s&#x2e4;/ from /s/; the modifier &#x2e4; marks pharyngealisation, distinct from velarisation
&#x2e0;), length and syllable position. A flow-matching backbone (&asymp;316M parameters, &asymp;317M including the encoder, in the
current anchor) then generates audio conditioned on that representation and on a short voice
prompt. There are no per-language modules and nothing language-specific is added at inference:
moving to a new language means training the shared checkpoint further on that language&rsquo;s
speech, with replay of earlier languages to protect them (Section 3).</p>
<p>Two model lineages exist and should not be conflated. The <b>historical line</b> (G0, public
preview v0.1.0) placed UPB encoders over a frozen, separately trained 23-language backbone.
The <b>UPB-native line</b> (G1 and its descendants, including the G1.1 public preview) trains
the backbone together with the phonetic encoder from an open English foundation. All
acquisition results below belong to the UPB-native line.</p>
""")
    parts.append(f"""
<h2><span class="n">3</span>&nbsp; Learning languages cumulatively</h2>
<div class="fig">{chain}</div>
<p class="caption">Figure 2 &mdash; Genealogy (conceptual). The public line (top) runs from the
English foundation through the G1 anchor to the G1.1 anchor release. The German, Spanish,
Portuguese and Arabic continuations (bottom) form an experimental branch from the anchor:
they also retain the earlier languages, but they are not ancestors of the public G1.1 release
and are not themselves public releases. Georgian and Tamil single-trait screens and the plasticity arms are diagnostics, not cumulative parents.</p>
<p>The anchor model was trained on seven anchor languages &mdash; the G1 anchor pool: Czech, English, Hindi, Italian,
Swahili, Xhosa and Yoruba (11,412 rows, about 22 hours) &mdash; chosen because together they
cover a wide range of phonetic features and contrasts rather than because they are the most
spoken languages. On standard evaluation its phone error rate sits at the recogniser&rsquo;s
own real-speech floor for Italian, English, Czech and Swahili; for Hindi, Xhosa and Yoruba the
floor itself is so high that the recogniser can certify little, a limitation Section 8 returns
to.</p>
<p>German, Spanish and Portuguese were then added <b>sequentially</b>: short continuations of
the same checkpoint (hundreds to a few thousand optimiser steps each), with a balanced replay
of earlier languages mixed in so that new learning does not overwrite old abilities. Retention
was measured directly, by comparing each continuation against its own parent on the earlier
languages&rsquo; evaluation panels. The full chain qualified in <b>two of the three training
seeds</b>; the third missed a single Spanish retention criterion by 0.0005 pooled phone error
&mdash; a margin-level miss, not a collapse. That is the precise sense in which cumulative
acquisition is demonstrated here: a reproducible procedure whose outcome varies slightly by
seed, reported with its margins rather than as a blanket success.</p>
<p>Two findings make this economical in practice. First, dose: in a controlled French
experiment (seed 11), 500 continuation steps already reached a phone error rate of 0.104 on the 100-item
panel &mdash; below the recogniser&rsquo;s 0.178 real-speech floor on the same panel &mdash;
while 2,000 steps gave 0.109 and 4,000 steps degraded to 0.144 (Figure 3). On this French panel the best measured
point is early (500 steps); that panel-specific optimum does not set a universal step count
&mdash; Arabic /q/ below needed 3,000 steps, the Georgian labial ejective 500 and the Tamil
stop 100 on their own panels.
Second, replay compression: cutting the replay pool to 25% (647 rows, 629 trainer-effective) kept German retention
within measurement noise (upper confidence bound +0.0081 pooled error), kept the Spanish/parent panels passing with no capped generations at that measured step. A fourfold smaller
replay pool cost nothing measurable at that step &mdash; the storage footprint of incremental
training can stay small as the language set grows.</p>
<p>The same procedure is now tested at the level of a <b>single phonetic trait</b>, with
recogniser-independent paired measurements. Acquisition of the Georgian <b>labial
ejective</b> is confirmed: recall 0.229 in the zero-training control rises to 0.500 at 500
steps (paired +0.271, interval [+0.143, +0.400]) and 0.656 at 1,000. The <b>velar</b>
ejective is <b>inconclusive for lack of power</b>, not negative &mdash; only 39 aligned tokens
across 31 sentences, a positive point estimate (+0.154) whose interval includes zero, and the
expected false-alarm collapse (0.373 to 0.015); a larger prospective panel is owed. A Tamil
retroflex stop was acquired strikingly fast (0.880 at 100 steps to 0.991 at 500, control
flat at 0.32&ndash;0.37), but that training inherited a replay pool with no Arabic rows, so
Arabic ability was unprotected: the checkpoint is <b>research-only</b>, with retention on
Arabic-inclusive replay still owed. How much of the backbone is trained also matters:
<b>selective freezing</b> matched full training on Spanish acquisition in both seeds, but
its retention edge appeared in only one seed, so adoption gates are not fully met
&mdash; <b>conditional</b>, with the step-size screen/matched control still owed &mdash; while
encoder-only training was insufficient in both seeds. These single-trait and plasticity runs
are screens on the anchor lineage, not steps in the cumulative chain and not parents of the
Arabic checkpoints.</p>
<div class="fig" style="width:50%;margin-left:auto;margin-right:auto;">{french}<p class="caption">Figure 3 &mdash; French phone error by continuation dose (seed 11, 100-item panel;
lower is better). The real-speech floor of the recogniser on this panel is 0.178. Scoped claim: on this panel 500 steps already
reached 0.104; other languages and traits have their own dose curves (Sections 3&ndash;4) &mdash; no universal step count is claimed.</p></div>

<h2><span class="n">4</span>&nbsp; Arabic: a genuinely new sound inventory</h2>
<p>Arabic adds sounds the anchor never contained &mdash; most diagnostically the uvular stop
/q/ (against /k/) and the pharyngeal pair <span style="font-family:'Arial Unicode MS','Noto Sans',sans-serif">/&#x295;/&#x127;/</span> &mdash; so it tests whether
new phonetic categories, not just new languages with familiar sounds, can be acquired by the
same continuation procedure. The first diagnostic step is instructive: after 500 steps the
pharyngeal contrast was essentially acquired (generated recall 0.969 at zero false alarms),
while /q/ was not (recall 0.074, indistinguishable from the zero-shot parent at 0.056).
Different sounds have different dose requirements; a single short continuation is not a
universal recipe.</p>
<p>Extending the Arabic dose to 3,000 steps with natural replay raises /q/ recall on the
enlarged evaluation panel (213 marked /q/ tokens from 81 speakers, Figure 4) from 0.042 in
the parent to 0.446 for the natural-dose recipe (paired difference
+0.404, interval lower bound +0.338) and 0.502 for a variant with expanded
Portuguese-context replay. The dose effect itself is measured: 3,000 steps beats 2,000 by
+0.103 [+0.023, +0.190] (primary dose/context comparisons use 97.5% simultaneous intervals). The context variant&rsquo;s additional +0.056 [&minus;0.004, +0.120] includes
zero, so the simpler natural-dose recipe is the candidate basis. Throughout,
German, Spanish and Portuguese retention held under replay in the same runs &mdash; Arabic was
added without measurably damaging the earlier languages. The 3,000-step Arabic-trained
checkpoints remain <b>research candidates</b> (natural-dose recipe first, context variant second): reliable stopping (Section 7) still blocks
promotion, and the public G1.1 anchor is unchanged.</p>
<div class="fig" style="width:88%;margin-left:auto;margin-right:auto;">{s62}</div>
<p class="caption">Figure 4 &mdash; Arabic /q/ recall on the enlarged panel (213 marked tokens,
81 speakers; seed-23 arms, seed-11 replicate shown). The parent checkpoint, which never saw Arabic training of this kind, scores
0.042; supervised continuations reach 0.446&ndash;0.502. False-alarm rates stay at or below 0.038.</p>
<div class="fig" style="width:50%;margin-left:auto;margin-right:auto;">{dose}</div>
<p class="caption">Figure 5 &mdash; /q/ recall by training dose on the smaller 54-marked-token panel (34 items).
The two recipes track each other closely; the enlarged-panel verdict in Figure 4 is the
primary evidence.</p>
<div class="callout"><p><b>Supervised acquisition is not zero-shot composition.</b> The Arabic
gains above come from supervised training continuations on real Arabic speech. Whether the
components acquired this way &mdash; a new place of articulation, a new secondary articulation
&mdash; can then be <i>recombined</i> in untrained combinations is a different question,
measured separately in Section 6 and still open.</p></div>

<h2><span class="n">5</span>&nbsp; Capability snapshot</h2>
<p>The table summarises what the evidence supports, separating the public anchor from
experimental candidates: the cumulative and Arabic checkpoints demonstrate acquisition under
controlled comparison but are not the public release (Section 7).</p>
<div><table style="font-size:8.4pt;">
<tr><th style="width:30%;">Capability</th><th style="width:36%;">What is demonstrated</th><th>Limits</th></tr>
<tr><td>Anchor languages (cs, en, hi, it, sw, xh, yo)</td>
<td>Intelligible synthesis from IPA; phone error at the recogniser&rsquo;s real-speech floor
for it, en, cs, sw under the standard evaluation</td>
<td>For hi, xh and yo the recogniser floor is too high to certify quality; Yoruba stopping is
unreliable in the anchor</td></tr>
<tr><td>German, Spanish, Portuguese</td>
<td>Sequentially acquired on one shared checkpoint with earlier languages retained, in two
of three seeds (third misses one margin by 0.0005)</td>
<td>Experimental lineage, not the public release</td></tr>
<tr><td>Arabic contrasts</td>
<td>Pharyngeal pair acquired within 500 steps; /q/ recall 0.04 &rarr; 0.45 with dose (enlarged
panel), retention of DE/ES/PT maintained</td>
<td>Research candidates at 3,000 steps; public G1.1 anchor unchanged; /q/ needs the full
dose; zero-shot composition not established</td></tr>
<tr><td>Single traits: Georgian ejectives, Tamil retroflex stop</td>
<td>Labial ejective confirmed (0.23 &rarr; 0.50 at 500 steps, interval excludes zero); Tamil
stop 0.88 at 100 steps &rarr; 0.99 at 500</td>
<td>Velar inconclusive-power (39 aligned tokens, 31 sentences &mdash; not negative); Tamil
research-only, retention owed; selective freezing conditional (edge in 1 of 2 seeds)</td></tr>
<tr><td>Stopping</td>
<td>Teacher-forced completion-contingent response and representation-dependent decodability measured (Section 7)</td>
<td>Late stops inherited at all doses; premature stops on long items; not solved &mdash; the
main open problem</td></tr>
<tr><td>Naturalness and voice fidelity</td>
<td>Listening gallery provided for direct inspection (Section 8)</td>
<td>No systematic human listening study completed yet; no naturalness or speaker-similarity
score is claimed</td></tr>
<tr><td>Long utterances (&gt;~19 s)</td>
<td>&mdash;</td><td>Not evaluated; training and evaluation panels stay below this length</td></tr>
</table>
<p class="caption">Table 1 &mdash; Capability snapshot. &ldquo;Demonstrated&rdquo; always means
measured against the recogniser&rsquo;s real-speech floor and matched controls on the stated
panel &mdash; never inferred from training loss or from a single listening impression.</p></div>
""")
    parts.append(f"""
<h2><span class="n">6</span>&nbsp; Representations, causality and composition</h2>
<p>Does the backbone actually <i>represent</i> phonetic identity and modifiers in a reusable
way, or does it merely memorise surface patterns? Three kinds of evidence bear on this, and
they point in different directions &mdash; which is why the overview separates them.</p>
<p><b>Decodability (information present) is strong.</b> Linear probes trained on backbone hidden states distinguish
nasalised from oral vowels on speakers never used for probe training (areas under the curve
with confidence-interval lower bounds of 0.968 or better), and the Portuguese nasal marking
survives the cumulative chain (0.772 after three acquisitions). The information is present,
generalises across speakers, and is carried through the backbone&rsquo;s own geometry.</p>
<p><b>Representational causality is localised but narrow.</b> When activations from a nasalised donor are
transplanted into an oral host at the anchored position during generation, the result shifts
toward nasal along the probe direction (median +1.15 on the frozen leg, against a clean
host-to-nasal gap of +3.43) &mdash; but only at the transplanted span: a distant span gives
+0.04 and a wrong-modifier donor gives &minus;0.36. The effect is span-localised and
donor-specific at layer 12 on this checkpoint (a diagnostic-scope result; the clean host
baseline is already saturated, so the claim is about continuous scores, not flipped
percepts).</p>
<p><b>Steering from other pairs is not yet demonstrated; segment-final steering is
representationally directional.</b> Build a steering direction for &ldquo;nasalise here&rdquo;
from other utterance pairs (leave-one-pair-out), then apply it to a held-out pair: executed
in full (12 cells, exact identity at zero strength), the held-out effect was small
(median +0.21 against a preregistered floor of 25% of the clean gap, 0.86; intervals
covering zero). Steering concentrated at the differing segment itself, by contrast, moved
the representational readout directionally (a two-position variant was descriptively
larger) &mdash; a representational-leg result only. Whether the leave-one-pair-out shortfall
is span width, estimation noise or deeper non-compositionality is unresolved. Four claims
must stay separate: <b>decodability</b> (information present, above), <b>representational
causality</b> (transplant/steering moves the probe score, narrowly), <b>acoustic
realisation</b> (steered audio heard as the intended segment: <b>inconclusive as
measured</b> &mdash; the acoustic readout failed calibration and a measurement-side defect
in it has since been superseded, so corrected re-evaluation is owed), and <b>zero-shot
composition</b> (a modifier estimated in one language applied in a host language that never
trained that contrast: not yet run; its design is conditional on a calibrated acoustic
measurer). Supervised acquisition (Section 4) is none of these four by itself.</p>

<h2><span class="n">7</span>&nbsp; Stopping: the main open problem, investigated mechanistically</h2>
<div class="fig" style="width:58%;margin-left:auto;margin-right:auto;">{eos}<p class="caption">Figure 6 &mdash; Stopping errors as Arabic training increases.
Late stops on the PV (parent-preservation) panel are inherited at every dose; premature stops on
Portuguese rise from 1,000 steps (parent already 0.174). Neither trend is cured by more of the same training.</p></div>
<p>Every generated utterance must end. In the current checkpoints the model&rsquo;s stopping
behaviour is the least reliable component, and it is also the reason experimental checkpoints
are not promoted to public releases. The symptoms are two-sided. On the PV panel &mdash; the
multilingual parent-preservation panel (panel_test8) used to measure retention of earlier
languages &mdash; the model
stops <i>late</i> &mdash; generations run long past the reference end &mdash; and this is
inherited from the parent at every training dose (parent 0.500; 0.42&ndash;0.47 across D3 doses). On
Portuguese it stops <i>early</i> from 1,000 steps onward (parent 0.174, then 0.24&ndash;0.32),
concentrated on long items. Swapping stop-head weights between the tested parent and child changes
nothing in that tested form; the locus is the backbone&rsquo;s state trajectory, not the stopping head itself.</p>
<p>Teacher-forced counterfactuals &mdash; feeding the reference audio latents into the model
and watching its stopping (EOS, end-of-speech) logit &mdash; sharpen the picture. Under
ground-truth history the
head fires at the <i>audio</i> end of the reference, trailing silence included, not at the
labelled content end; and the two arms (parent-lineage and Arabic-trained) show near-identical
profiles, so this behaviour does not explain what changed between them. A paired differential
design then separated the remaining hypotheses cleanly: slice the reference at its content
end and continue with silence, versus slice mid-utterance and continue with the identical
silence. In that teacher-forced design (content-end slice vs mid-utterance slice, identical
+25 silence frames; clipped items excluded) the head fired after the content-end slice in
about half of PV-panel items (51%/48% for the two arms) but after only about 1% of
mid-utterance controls (discordant items 38 vs 0); Portuguese items showed the same direction
at lower rates (32%/36% vs 7%). Paired delta-logit intervals excluded zero at silence frames
3, 6 and 12 in all four arm-by-panel pairings, with near-identical parent-lineage and
Arabic-trained profiles. Scoped reading: under ground-truth history the stopping logit
responds differentially to content completion versus mid-utterance truncation. That
teacher-forced sensitivity does not by itself establish reliable free-running stopping
&mdash; closed-loop versus open-loop timing remains undistinguished &mdash; and trailing-silence
exposure in training targets still matters.</p>
<p>Stopping evidence is also <b>representation-dependent</b>. Classifiers trained on the
codec latents of real speech collapse on generated speech (mean broad-class area under the
curve 0.868 on real speech, 0.446 on native generated latents, 0.511 on generated audio
re-encoded through the codec), while the same waveforms remain classifiable in an external
self-supervised representation &mdash; the Tamil readouts above use such a layer (wav2vec2-xlsr-53 SSL
layer 8, recall 0.880 to 0.991). Generated audio can thus realise phonetic identity
decodably without that identity aligning in codec-latent space. One anomaly keeps this
reading conditional &mdash; a classifier scoring higher across spaces than within its own
(0.618 against 0.527) suggests a possible frame-alignment (lag) defect in that capture path, so the domain-shift reading is conditional on a lag sweep that is still
owed. None of this solves stopping: verification must live where generated speech is
decodable, but reliable ending behaviour is not yet demonstrated.</p>
<p>That last point is measurable in the data: the replay pool&rsquo;s utterances carry trailing
silence with a 90th percentile of 1.0 s, against 0.15 s for the Arabic donor pool &mdash; the
models are being taught inconsistent notions of where speech ends. A label-construction audit
found no missing stopping examples (every training row, longest included, contributes exactly
one positive stopping frame). Trimming training audio to measured speech bounds has already
been tested in its 1,000-step form and did not improve the EOS endpoints (PV late-stop
unchanged; PT premature point estimate adverse; locked verdict inconclusive, no continuation
promoted). Trimming therefore stands as label hygiene for future pool builds &mdash;
&ldquo;end of content&rdquo; and &ldquo;end of audio&rdquo; made to coincide &mdash; not as a demonstrated stopping fix; duration-weighted replay likewise showed no material
premature-stop reduction in its tested form. An auxiliary countdown/progress head does not
run under the locked branch rule after the teacher-forced differential result. The next
discriminating work is readout-side on existing captures (free-run residual-content screen;
representation lag/span checks), with authoritative forms still owed &mdash; none of which is
claimed here as a stopping solution. Until stopping is reliable, this remains the obstacle
between the experimental results in Sections 3&ndash;4 and a release that contains them.</p>

<h2><span class="n">8</span>&nbsp; What this could become &mdash; and its current limits</h2>
<p>The practical implication is a different scaling shape for multilingual synthesis: instead
of one model per language (or one ever-growing joint training), a single compact checkpoint
gains languages through short continuations with a small replay of earlier ones &mdash;
with a measured dose that varies by language and trait (hundreds of steps for French, the
Georgian labial ejective and the Tamil stop on their panels; 3,000 steps for Arabic /q/), with
retention checked against the parent at every step. The public inference export is verified to
reproduce the research evaluator&rsquo;s samples exactly on its release check (12 of 12 items),
and the architecture keeps inference free of per-language machinery: the same weights serve
every language the checkpoint has acquired. For speech-to-speech systems the relevant property
is the same one: reusable phonetic representations learned once, recombined at inference
through the IPA input rather than through language-specific components.</p>
<p>The limits are equally concrete. Stopping (Section 7) remains unreliable
enough to block promotion of experimental checkpoints.
Intelligibility numbers for Hindi, Xhosa and Yoruba rest on a recogniser whose own error floor
is too high to certify quality there. No systematic human listening study &mdash; naturalness,
speaker similarity &mdash; has been completed, so none is claimed. Utterances longer than about
19 seconds are unevaluated. And the acquisition checkpoints remain experimental candidates, distinct from
the public G1.1 anchor.</p>
<h3>Listening to the evidence</h3>
<p>The companion listening gallery presents grouped demonstration cards designed for direct
comparison. Cards are paired <b>same-text / different-voices</b> and
<b>same-voice / different-sentences</b>; dedicated groups cover <b>phonetic contrasts</b>
and <b>prosody, pauses and completion</b>. Every card shows
the input text and the exact IPA sent to the model, and keeps the three audio roles distinct:
the <b>human reference</b> recording, the <b>voice prompt</b> the synthesis was conditioned
on, and the <b>generated</b> output. Technical measures sit behind a Research/Advanced
mode, one toggle away. {gallery_sentence}
Human references are included only where licence and quality checks
allow, and missing ones are marked as such rather than substituted. The gallery is an
inspection tool, not a listening study: no formal human evaluation has been completed, and
the overview&rsquo;s claims rest on the measured comparisons cited throughout, not on
selected examples.</p>

<h2><span class="n">9</span>&nbsp; Provenance, licences and reproducibility</h2>
<p><b>Foundations.</b> The UPB-native line starts from Kyutai Pocket&nbsp;TTS &mdash; the open
24-layer English foundation (`kyutai/pocket-tts`, `languages/english_2026-09_24l`, revision
`db04f0e`, CC&nbsp;BY&nbsp;4.0) &mdash; and trains the phonetic encoder and backbone jointly; the
historical G0 line instead froze a separately trained 23-language backbone (Mixed23). Sample
voices in the public packs are CC0 donations from `kyutai/tts-voices`. Public
releases are the G1.1 anchor preview (repository root, recommended starting point),
v0.2.0-preview.1 (the immutable seven-language anchor) and the rev3 prosody pair
(v0.2.0-preview.2-rev3); cumulative checkpoints and Arabic/single-trait research candidates are experimental lineages, not public releases or parents of G1.1.</p>
<p><b>Data.</b> Training pools are public, licence-recorded datasets, documented per language
in dataset receipts (source, revision, split, selection rules and every transformation needed
to rebuild them). Two provenance notes are worth recording. First, some historical archive
revisions underlying early pools (Common Voice and Multilingual LibriSpeech snapshots) could
not be recovered; those gaps are labelled as gaps in the receipts rather than reconstructed
after the fact. Second, training rights for a pool and rights to redistribute its recordings
are recorded separately: in the listening gallery, human reference recordings are included
only where their licence permits (Section 8); checkpoint replay composition is audited the
same way &mdash; the Tamil gap in Section 3 is recorded as a gap, not reconstructed.</p>
<p><b>Licences.</b> Code is released under MIT; published weights under CC&nbsp;BY, per their
release cards. Component licences are audited separately: the G1.1 release ships MIT-sourced
grapheme-to-phoneme tables for Swahili, Xhosa and Yoruba with recorded lineage, and declares
its historical eSpeak-based routes for Czech, English, Hindi and Italian explicitly rather
than presenting them as MIT-sourced. No broader licensing claim is made than these receipts
support.</p>
<p><b>Reproducibility.</b> Datasets are built deterministically with recorded hashes;
two independent builds must agree byte-for-byte before a pool becomes authoritative, and
checkpoints carry their parent, recipe and panel provenance, so every headline number
traces to a named receipt.</p>

<h2><span class="n">R</span>&nbsp; References</h2>
<ol class="refs">
<li>Kyutai Pocket&nbsp;TTS &mdash; upstream English foundation (`kyutai/pocket-tts`,
`languages/english_2026-09_24l`, revision `db04f0e`), CC&nbsp;BY&nbsp;4.0; sample voices
`kyutai/tts-voices`, CC0. UPB weights are further-trained derivatives under the licences
recorded in Section 9.</li>
<li>UPB capability snapshot and model registry &mdash; which checkpoints exist, what each
contains, and how the public releases relate to the experimental lineage.</li>
<li>UPB findings register &mdash; established, preliminary and withdrawn claims with their
evidence classes (Sections 4, 6 and 7 summarise the Arabic, causal and stopping results).</li>
<li>Public releases: <a href="https://huggingface.co/gabrione/pocket-tts-upb">huggingface.co/gabrione/pocket-tts-upb</a>
(G1.1 at the repository root; G1 v0.2.0-preview.1; A0/A1 rev3; historical G0 v0.1.0) and source
at <a href="https://github.com/mynah-org/upb">github.com/mynah-org/upb</a>.</li>
<li>Listening gallery &mdash; grouped cards ({gallery_ref}): input text
and sent IPA, voice prompt, human reference where licensed, generated output, metrics under
a Research/Advanced mode.</li>
</ol>

</body></html>
""")
    return "".join(parts)


def stamp():
    """Stamp running header/footer + page numbers; render page images for QA."""
    import fitz
    doc = fitz.open(str(RAW_PDF))
    W, H = 595.28, 841.89
    # Remove (not merely cover) Chrome's own print header/footer text
    # objects (date, local file path, duplicate page numbers) so they
    # vanish from the text layer as well as visually. Body margins are
    # 22mm top (=62pt) and 18mm bottom (=51pt), outside these zones.
    for page in doc:
        page.add_redact_annot(fitz.Rect(0, 0, W, 58))
        page.add_redact_annot(fitz.Rect(0, H - 48, W, H))
        page.apply_redactions()
    for i, page in enumerate(doc):
        n = i + 1
        page.draw_rect(fitz.Rect(0, 0, W, 58), color=(1, 1, 1), fill=(1, 1, 1))
        page.draw_rect(fitz.Rect(0, H - 50, W, H), color=(1, 1, 1), fill=(1, 1, 1))
        page.insert_text((45, 34), "UPB  —  Universal Phonetic Backbone", fontsize=9,
                         fontname="hebo", color=(0.086, 0.196, 0.31))
        tw = fitz.get_text_length("Project overview", fontname="helv", fontsize=9)
        page.insert_text((W - 45 - tw, 34), "Project overview", fontsize=9,
                         fontname="helv", color=(0.36, 0.42, 0.49))
        page.draw_line((45, 40), (W - 45, 40), color=(0.055, 0.486, 0.482), width=1.1)
        fy = H - 38
        page.insert_text((45, fy), "UPB · Universal Phonetic Backbone", fontsize=8.5,
                         fontname="helv", color=(0.42, 0.48, 0.54))
        mid = "huggingface.co/gabrione/pocket-tts-upb"
        mw = fitz.get_text_length(mid, fontname="helv", fontsize=8.5)
        page.insert_text(((W - mw) / 2, fy), mid, fontsize=8.5, fontname="helv",
                         color=(0.42, 0.48, 0.54))
        pw_ = fitz.get_text_length(str(n), fontname="helv", fontsize=9)
        page.insert_text((W - 45 - pw_, fy), str(n), fontsize=9, fontname="helv",
                         color=(0.42, 0.48, 0.54))
        if i == 0:
            sub = "Gabriele Mastrapasqua · December 2026 · overview updated 27 December 2026"
            sw = fitz.get_text_length(sub, fontname="helv", fontsize=8.5)
            page.insert_text(((W - sw) / 2, fy + 12), sub, fontsize=8.5, fontname="helv",
                             color=(0.42, 0.48, 0.54))
    doc.set_metadata({
        "title": "UPB — Universal Phonetic Backbone: project overview (revised)",
        "author": "Gabriele Mastrapasqua",
        "subject": "A shared phonetic backbone for efficient, compositional speech synthesis",
        "keywords": "UPB, phonetic backbone, Pocket TTS, IPA, text-to-speech, multilingual",
        "creator": "", "producer": "",
    })
    doc.save(str(FINAL_PDF), garbage=3, deflate=True)
    doc.close()
    doc = fitz.open(str(FINAL_PDF))
    outdir = HERE / "pages"
    outdir.mkdir(exist_ok=True)
    for old in outdir.glob("*.png"):
        old.unlink()
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=130)
        pix.save(str(outdir / f"p{i + 1:02d}.png"))
    import shutil
    if DEST_PDF.parent.exists():
        shutil.copyfile(FINAL_PDF, DEST_PDF)
    print(f"stamped {len(doc)} pages -> {FINAL_PDF}")
    print(f"copied -> {DEST_PDF}")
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
