"""Simple / Listening view: one card per example, a human reference beside ONE explicitly chosen listening candidate
(and optionally one comparison model). Technical details are inside collapsed sections; the full multi-model matrix
stays in research.html. Plain inline script, local audio only."""
from __future__ import annotations

import html
import json

E = html.escape
CSS = """*{box-sizing:border-box}body{font-family:system-ui,-apple-system,sans-serif;margin:0;background:#f4f5f7;color:#15171a}
header{background:#fff;border-bottom:1px solid #d5d8dd;padding:14px 18px;position:sticky;top:0;z-index:5}h1{font-size:19px;margin:0 0 6px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:14px}select,button{font-size:14px;padding:6px 10px;border-radius:8px;border:1px solid #b9bec6;background:#fff}
button.go{background:#1f5fbf;color:#fff;border-color:#1f5fbf}main{max-width:820px;margin:16px auto;padding:0 12px 60px}
.card{background:#fff;border:1px solid #d5d8dd;border-radius:14px;padding:16px 18px;margin:0 0 16px;scroll-margin-top:120px}.card.cur{outline:3px solid #1f5fbf}
.tags span{display:inline-block;font-size:12px;border-radius:10px;padding:2px 9px;margin:0 5px 5px 0;background:#e7ecf5;color:#23406e}.tags .lang{background:#1f5fbf;color:#fff;font-weight:600}
.tags .warn{background:#fde8e6;color:#8f1d14}.text{font-size:23px;line-height:1.3;margin:6px 0 4px;font-weight:600}.label{font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;color:#5b6370;margin-top:10px}
.ipa{font-size:17px;font-family:"Charis SIL","Doulos SIL","Noto Sans",serif}.row{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px}@media(max-width:640px){.row{grid-template-columns:1fr}.text{font-size:20px}}
.who{border:1px solid #e1e4e9;border-radius:10px;padding:10px}.who h3{margin:0 0 6px;font-size:14px}.who audio{width:100%}.small{font-size:12.5px;color:#444b55}
.st{display:inline-block;border-radius:4px;padding:0 6px;font-size:11px;color:#fff}.VALIDATED{background:#1b7f3b}.EXPLORATORY{background:#b26a00}.UNSUPPORTED{background:#7a808a}.cap{background:#b3261e}
details{margin-top:8px;font-size:12.5px}summary{cursor:pointer;color:#1f5fbf}.none{color:#8a909a;font-style:italic}.note{background:#fff8dc;border:1px solid #e3d48a;border-radius:10px;padding:10px 12px;font-size:13.5px;margin-bottom:16px}
textarea{width:100%;min-height:44px;font:inherit;font-size:13px;border:1px solid #cfd3da;border-radius:8px;padding:6px}"""
JS = """var cur=0;function vis(){return Array.from(document.querySelectorAll('.card')).filter(function(c){return c.style.display!='none'})}
function upd(){var l=document.getElementById('f_lang').value,k=document.getElementById('f_kind').value,p=document.getElementById('f_ph').value;
document.querySelectorAll('.card').forEach(function(c){var ok=(l==''||c.dataset.lang==l)&&(k==''||c.dataset.kind==k)&&(p==''||(' '+c.dataset.ph+' ').indexOf(' '+p+' ')>=0);c.style.display=ok?'':'none'});
document.getElementById('count').textContent=vis().length+' examples';cur=0;mark(false)}
function mark(scroll){var v=vis();document.querySelectorAll('.card').forEach(function(c){c.classList.remove('cur')});if(!v.length)return;cur=Math.max(0,Math.min(cur,v.length-1));v[cur].classList.add('cur');if(scroll)v[cur].scrollIntoView({behavior:'smooth',block:'start'})}
function step(d){cur+=d;mark(true)}
function seq(card){var a=Array.from(card.querySelectorAll('audio.seq')).filter(function(x){return x.getAttribute('src')});document.querySelectorAll('audio').forEach(function(x){x.pause()});
var i=0;function next(){if(i>=a.length)return;var x=a[i++];x.currentTime=0;x.onended=function(){setTimeout(next,350)};x.play()}next()}
function playcur(){var v=vis();if(v.length)seq(v[cur])}
function note(id,el){try{localStorage.setItem('upb-note-'+id,el.value)}catch(e){}}
document.addEventListener('DOMContentLoaded',function(){document.querySelectorAll('textarea[data-id]').forEach(function(t){try{t.value=localStorage.getItem('upb-note-'+t.dataset.id)||''}catch(e){}});upd();
document.addEventListener('keydown',function(e){if(e.target.tagName=='TEXTAREA'||e.target.tagName=='SELECT')return;if(e.key=='ArrowRight'||e.key=='j')step(1);if(e.key=='ArrowLeft'||e.key=='k')step(-1);if(e.key==' '){e.preventDefault();playcur()}})})"""
PH = {"pharyngealization": "pharyngealization", "uvular": "uvular", "click": "click", "implosive": "implosive", "retroflex": "retroflex", "aspiration": "aspiration", "labialization": "labialization",
      "length": "length / gemination", "lexical_stress": "lexical stress", "tone": "tone", "rhotic": "rhotic", "nasal_vowel": "nasal vowel", "affricate": "affricate"}
CAT = {"trained": "language in training", "acquired": "acquired capability", "held_out_segment": "held-out segment", "held_out_language": "held-out language", "zero_shot": "zero-shot (exploratory)", "unsupported": "unsupported"}
KIND = {"sentence": "sentence", "word": "word", "minimal_pair": "minimal pair", "contrast": "targeted contrast"}


def model_box(title, cell, seq=True):
    if cell is None or not cell.get("file"):
        return f'<div class="who"><h3>{E(title)}</h3><div class="none">no audio: {E((cell or {}).get("reason", "not generated"))}</div></div>'
    m = cell["meta"]
    stop = '<span class="st cap">did not stop (frame cap)</span>' if m.get("hit_max_frames") else "stopped by itself"
    obs, phones = [], ""
    for o in cell.get("observations") or []:
        st = o.get("status", "UNSUPPORTED")
        if o.get("kind") == "probe" and o.get("pair") and st != "UNSUPPORTED":
            obs.append(f'<span class="st {st}">{st.lower()}</span> contrast {E(o["pair"])}: {o.get("judged_marked")} of {o.get("scored")} target tokens realised as marked')
        elif o.get("kind") == "recognition" and st != "UNSUPPORTED":
            obs.append(f'<span class="st {st}">{st.lower()}</span> phone error {o.get("per")} (recognised / expected length {o.get("length_ratio")})')
            phones = o.get("transcript") or ""
    if not obs:
        obs.append('<span class="st UNSUPPORTED">no measurement</span> listening only (exploratory)')
    dur = f'{m["duration_s"]:.1f} s' if m.get("duration_s") is not None else "duration n/a"
    return (f'<div class="who"><h3>{E(title)}</h3><audio controls preload="none" class="{"seq" if seq else ""}" src="{E(cell["file"])}"></audio>'
            f'<div class="small">{dur} · {stop}</div><div class="small">' + "<br>".join(obs) + "</div>"
            + (f'<div class="label">Detected phones (recogniser)</div><div class="ipa small">{E(phones)}</div>' if phones else "")
            + f'<details><summary>technical details</summary><div class="small">checkpoint <code>{E(str(m.get("checkpoint_sha256")))}</code><br>weights {E(str(m.get("weights")))} · seed {m.get("seed")} · settings {E(json.dumps(m.get("settings"), ensure_ascii=False))}'
              f'<br>origin {E(str(m.get("origin")))} · prompt policy {E(str(m.get("prompt_policy")))} · RTF {E(str(m.get("rtf") or "not measured"))}<br>{E(str(m.get("readout")))}</div></details></div>')


def page(build, primary, compare=None, research="research.html"):
    cases = build["cases"]
    cols = {c["label"]: c for c in build["columns"]}
    P, Cmp = cols[primary], cols.get(compare) if compare else None
    langs = sorted({c["language"] for c in cases}); kinds = sorted({c["kind"] for c in cases}); phs = sorted({p for c in cases for p in c.get("phenomena") or []})
    opt = lambda vals, lab=None: '<option value="">all</option>' + "".join(f'<option value="{E(v)}">{E((lab or {}).get(v, v))}</option>' for v in vals)   # noqa: E731
    cards = []
    for i, c in enumerate(cases):
        ref, pr = c.get("_reference") or {}, c.get("_prompt") or {}
        tags = (f'<span class="lang">{E(c.get("language_name") or c["language"])}</span><span>{E(KIND.get(c["kind"], c["kind"]))}</span><span>{E(CAT.get(c["category"], c["category"]))}</span>'
                + "".join(f"<span>{E(PH.get(p, p))}</span>" for p in c.get("phenomena") or []))
        if ref.get("present") and ref.get("file"):
            human = (f'<div class="who"><h3>Human reference</h3><audio controls preload="none" class="seq" src="{E(ref["file"])}"></audio><div class="small">{E(ref.get("dataset") or ref.get("kind") or "")}'
                     + (f' · {E(ref["license"])}' if ref.get("license") else "") + (f'<br>{E(ref["attribution"])}' if ref.get("attribution") else "")
                     + (f' · <a href="{E(ref["url"])}">source</a>' if ref.get("url") else "") + (f'<br>{E(ref.get("note_fragment") or "")}' if ref.get("note_fragment") else "") + "</div></div>")
        elif ref.get("present"):
            human = f'<div class="who"><h3>Human reference</h3><div class="small">not cached locally: <a href="{E(ref.get("url", ""))}">open the source recording</a><br>{E(ref.get("license") or "")} {E(ref.get("attribution") or "")}</div></div>'
        else:
            human = '<div class="who"><h3>Human reference</h3><div class="none">no verified human recording for this example</div></div>'
        tgt = f'<div class="label">What to listen for</div><div class="small">{E(c["target"]["pair"])}: {E(c["target"].get("note", ""))}</div>' if c.get("target") else ""
        cards.append(
            f'<div class="card" id="c{i}" data-lang="{E(c["language"])}" data-kind="{E(c["kind"])}" data-ph="{E(" ".join(c.get("phenomena") or []))}"><div class="tags">{tags}</div>'
            f'<div class="label">Text to pronounce</div><div class="text">{E(c.get("text") or "(no orthographic text: IPA only)")}</div>'
            + (f'<div class="label">Expected IPA (reference)</div><div class="ipa">{E(c["expected_ipa"])}</div>' if c.get("expected_ipa") else "")
            + f'<div class="label">IPA given to the model</div><div class="ipa">{E(c["ipa"])}</div>{tgt}'
            f'<div class="row">{human}{model_box("UPB: " + P["label"], c["_cells"].get(primary))}</div>'
            + (f'<div class="row">{model_box("Comparison: " + Cmp["label"], c["_cells"].get(compare), seq=False)}<div></div></div>' if Cmp else "")
            + f'<div style="margin-top:10px"><button class="go" onclick="seq(this.closest(\'.card\'))">▶ human, then UPB</button></div>'
            + (f'<details><summary>voice prompt used for conditioning (NOT the text being spoken)</summary><audio controls preload="none" src="{E(pr["file"])}"></audio>'
               '<div class="small">another recording of the same speaker with another text: it gives the voice only</div></details>' if pr.get("file") else "")
            + (f'<details><summary>why this example</summary><div class="small">{E(c.get("selection") or "")}<br>{E(c["id"])} v{E(str(c["version"]))}</div></details>' if c.get("selection") else "")
            + f'<details><summary>listening notes (kept in this browser)</summary><textarea data-id="{E(c["id"])}" oninput="note(\'{E(c["id"])}\',this)" placeholder="your notes"></textarea></details></div>')
    pm = P["model"]
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{E(build["title"])}</title><style>{CSS}</style><script>{JS}</script></head><body>'
            f'<header><h1>UPB Listening Lab</h1><div class="bar"><label>Language <select id="f_lang" onchange="upd()">{opt(langs)}</select></label>'
            f'<label>Type <select id="f_kind" onchange="upd()">{opt(kinds, KIND)}</select></label><label>Phenomenon <select id="f_ph" onchange="upd()">{opt(phs, PH)}</select></label>'
            '<button onclick="step(-1)">◀ previous</button><button onclick="step(1)">next ▶</button><button class="go" onclick="playcur()">▶ human, then UPB</button>'
            f'<span id="count" class="small"></span><a href="{E(research)}" class="small">Advanced / Research view</a></div></header><main>'
            f'<div class="note"><b>Listening candidate:</b> {E(P["label"])} — {E(P.get("description", ""))}. Chosen explicitly for listening; it is not "the newest checkpoint" and not a validated best model.'
            f'<details><summary>identity and limits</summary><div class="small">checkpoint sha256 <code>{E(pm["identity"])}</code>, weights {E(pm.get("weights", "raw"))}; trained languages: {E(", ".join(pm.get("trained_languages") or []))}.'
            f'<br>{E(build.get("candidate_note", ""))}</div></details>'
            + (f'Comparison model: {E(Cmp["label"])} — {E(Cmp.get("description", ""))}.' if Cmp else "")
            + '<br><span class="small">Badges: <span class="st VALIDATED">validated</span> measured with a probe or recogniser calibrated on real speech for this case; <span class="st EXPLORATORY">exploratory</span> outside calibration; '
              '<span class="st UNSUPPORTED">no measurement</span> listening only. Keys: ← → move, space plays human then UPB.</span></div>'
            + "".join(cards) + "</main></body></html>")
