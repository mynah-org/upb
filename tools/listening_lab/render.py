"""Static page of the laboratory: one HTML file + local audio, native players, filters in plain inline script.
Input is the build record (cases, columns, cells); nothing is computed here."""
from __future__ import annotations

import html
import json

E = html.escape
CSS = """body{font-family:system-ui,sans-serif;margin:16px;color:#111;background:#fff}h1{font-size:20px}h2{font-size:16px;margin-top:22px}
table{border-collapse:collapse;font-size:12.5px}td,th{border:1px solid #bbb;padding:5px;vertical-align:top}th{background:#f1f1f1;position:sticky;top:0}
audio{width:190px;height:30px;display:block}.ipa{font-size:14px}.b{display:inline-block;border-radius:3px;padding:0 5px;margin:1px;font-size:11px;color:#fff}
.VALIDATED{background:#1b7f3b}.EXPLORATORY{background:#b26a00}.UNSUPPORTED{background:#777}.cap{background:#b3261e}.cat{background:#2456a6}.ph{background:#555}
.miss{color:#888;font-style:italic}.small{color:#333;font-size:11.5px}.f{margin:6px 0}.f label{margin-right:10px;white-space:nowrap}
.note{background:#fff8dc;border:1px solid #e0d28a;padding:8px;max-width:1100px}details{margin:6px 0}"""
JS = """function upd(){var q=function(n){return Array.from(document.querySelectorAll('input[name='+n+']:checked')).map(function(x){return x.value})};
var L=q('lang'),C=q('cat'),K=q('kind'),P=q('ph'),M=q('model');
document.querySelectorAll('tr.case').forEach(function(r){var ph=r.dataset.ph?r.dataset.ph.split(' '):[];
var ok=L.indexOf(r.dataset.lang)>=0&&C.indexOf(r.dataset.cat)>=0&&K.indexOf(r.dataset.kind)>=0&&(ph.length==0?document.getElementById('ph_none').checked:ph.some(function(x){return P.indexOf(x)>=0}));
r.style.display=ok?'':'none'});
document.querySelectorAll('[data-model]').forEach(function(c){c.style.display=M.indexOf(c.dataset.model)>=0?'':'none'});
document.getElementById('count').textContent=document.querySelectorAll('tr.case:not([style*="none"])').length}
function all(n,v){document.querySelectorAll('input[name='+n+']').forEach(function(x){x.checked=v});upd()}
document.addEventListener('DOMContentLoaded',upd)"""


def badge(cls, text):
    return f'<span class="b {cls}">{E(str(text))}</span>'


def boxes(name, values, labels=None):
    return (f'<div class="f"><b>{E(name)}</b> <a href="#" onclick="all(\'{name}\',true);return false">all</a> / <a href="#" onclick="all(\'{name}\',false);return false">none</a> '
            + "".join(f'<label><input type="checkbox" name="{name}" value="{E(v)}" checked onchange="upd()">{E((labels or {}).get(v, v))}</label>' for v in values) + "</div>")


def cell_html(cell):
    if cell is None or not cell.get("file"):
        return f'<span class="miss">missing: {E((cell or {}).get("reason", "not generated"))}</span>'
    m, out = cell["meta"], [f'<audio controls preload="none" src="{E(cell["file"])}"></audio>']
    line = [f'{m["duration_s"]:.2f} s' if m.get("duration_s") is not None else "", f'{m.get("frames")} fr' if m.get("frames") is not None else ""]
    if m.get("hit_max_frames"):
        line.append(badge("cap", "FRAME CAP (no stop)"))
    if m.get("origin") == "legacy_generation":
        line.append(badge("EXPLORATORY", "legacy provenance"))
    if m.get("unknown_atomic_segments"):
        line.append(badge("ph", f'{m["unknown_atomic_segments"]} unknown seg'))
    out.append('<div class="small">' + " ".join(x for x in line if x) + "</div>")
    for o in cell.get("observations") or []:
        st = o.get("status", "UNSUPPORTED")
        if o.get("kind") == "probe":
            if st == "UNSUPPORTED":
                txt = "probe: none"
            elif o.get("pair"):
                txt = f'{o["pair"]}: {o.get("judged_marked")}/{o.get("scored")} marked ({o.get("marked_tokens")} tokens)' + (f'; tail {o["tail"]}' if o.get("tail") else "")
            else:
                txt = f'alignment {o.get("alignment")}; tail {o.get("tail")}'
            out.append(f'<div class="small">{badge(st, st.lower())} {E(txt)}</div>')
        elif o.get("kind") == "recognition":
            if st == "UNSUPPORTED":
                out.append(f'<div class="small">{badge(st, "no recogniser")}</div>')
            else:
                out.append(f'<div class="small">{badge(st, st.lower())} PER {o.get("per")} len x{o.get("length_ratio")}</div><details><summary class="small">recognised phones</summary><span class="small ipa">{E(o.get("transcript") or "")}</span></details>')
    out.append(f'<div class="small" title="{E(json.dumps(m.get("settings"), ensure_ascii=False))}">{E(str(m.get("weights")))} · seed {m.get("seed")} · {E(str(m.get("checkpoint_sha256"))[:10])}</div>')
    return "".join(out)


def page(build):
    cases, cols = build["cases"], build["columns"]
    langs = sorted({c["language"] for c in cases}); cats = sorted({c["category"] for c in cases}); kinds = sorted({c["kind"] for c in cases})
    phs = sorted({p for c in cases for p in c.get("phenomena") or []})
    head = "".join(f'<th data-model="{E(c["label"])}">{E(c["label"])}<div class="small">{E(c.get("description", ""))}</div></th>' for c in cols)
    rows = []
    for c in cases:
        ref, pr = c.get("_reference") or {}, c.get("_prompt") or {}
        info = (f'<b>{E(c["language"])}</b> {badge("cat", c["category"])} {badge("ph", c["kind"])}<br>' + "".join(badge("ph", p) for p in c.get("phenomena") or [])
                + f'<div class="ipa">{E(c["ipa"])}</div><div class="small">{E(c.get("text") or "")}</div>'
                + (f'<div class="small"><b>target</b> {E(c["target"]["pair"])}: {E(c["target"].get("note", ""))}</div>' if c.get("target") else "")
                + (f'<div class="small"><b>selected</b> {E(c["selection"])}</div>' if c.get("selection") else "") + f'<div class="small">{E(c["id"])} v{E(str(c["version"]))}</div>')
        if ref.get("present"):
            r = ((f'<audio controls preload="none" src="{E(ref["file"])}"></audio>' if ref.get("file") else "") + f'<div class="small">{badge("VALIDATED", "human recording")} {E(ref.get("dataset") or ref.get("kind") or "")}'
                 + (f' · {E(ref["license"])}' if ref.get("license") else "") + (f'<br>{E(ref["attribution"])}' if ref.get("attribution") else "")
                 + (f'<br><a href="{E(ref["url"])}">source</a>' if ref.get("url") else "") + (f'<br>{E(ref["note"])}' if ref.get("note") else "") + "</div>")
        else:
            r = '<span class="miss">no human reference</span>'
        p = f'<audio controls preload="none" src="{E(pr["file"])}"></audio><div class="small">voice prompt (another recording, another text)</div>' if pr.get("file") else '<span class="miss">-</span>'
        cells = "".join(f'<td data-model="{E(col["label"])}">{cell_html(c["_cells"].get(col["label"]))}</td>' for col in cols)
        rows.append(f'<tr class="case" data-lang="{E(c["language"])}" data-cat="{E(c["category"])}" data-kind="{E(c["kind"])}" data-ph="{E(" ".join(c.get("phenomena") or []))}"><td>{info}</td><td>{r}</td><td>{p}</td>{cells}</tr>')
    cov = "".join(f'<tr><td>{E(x["language"])}</td><td>{E(x["status"])}</td><td>{E(x.get("phenomena", ""))}</td><td>{E(x.get("note", ""))}</td></tr>' for x in build.get("coverage") or [])
    models = "".join(f'<tr><td>{E(c["label"])}</td><td>{E(c.get("description", ""))}</td><td>{E(str(c["model"].get("alias") or ""))}</td><td><code>{E(c["model"]["identity"])}</code></td>'
                     f'<td>{E(c["model"].get("weights", "raw"))}</td><td>{E(", ".join(c["model"].get("trained_languages") or []))}</td><td>{E(c["model"].get("checkpoint", ""))}</td></tr>' for c in cols)
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>{E(build["title"])}</title><style>{CSS}</style><script>{JS}</script></head><body><h1>{E(build["title"])}</h1>'
            f'<div class="note">{E(build.get("note", ""))}<br>Built {E(build["built_at"])} · {len(cases)} cases · {len(cols)} model columns. Within a row every model reads the same IPA with the same voice prompt, seed and inference '
            'settings. Badges: <span class="b VALIDATED">validated</span> a measurement calibrated on real speech for this contrast or language; <span class="b EXPLORATORY">exploratory</span> the same measurement outside its calibration '
            '(not a conclusion); <span class="b UNSUPPORTED">unsupported</span> no measurement. <span class="b cap">FRAME CAP</span> the model did not stop by itself. A missing cell says why; no audio is substituted.</div>'
            + boxes("lang", langs) + boxes("cat", cats) + boxes("kind", kinds) + boxes("ph", phs) + '<div class="f"><label><input type="checkbox" id="ph_none" checked onchange="upd()">cases without a tagged phenomenon</label></div>'
            + boxes("model", [c["label"] for c in cols]) + '<p class="small"><span id="count"></span> cases shown</p>'
            f'<table><tr><th>case</th><th>human reference</th><th>prompt</th>{head}</tr>{"".join(rows)}</table>'
            f'<h2>Models (immutable identities)</h2><table><tr><th>column</th><th>what</th><th>alias</th><th>checkpoint sha256</th><th>weights</th><th>trained languages</th><th>checkpoint</th></tr>{models}</table>'
            + (f'<h2>Language and phenomenon coverage of this pack</h2><table><tr><th>language</th><th>status in the current UPB foundation</th><th>phenomena of interest</th><th>note</th></tr>{cov}</table>' if cov else "")
            + "</body></html>")
