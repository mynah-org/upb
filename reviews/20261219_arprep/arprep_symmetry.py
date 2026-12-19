#!/usr/bin/env python3
"""Minimal dgx2 symmetric-screen subset accounting on dgx (read-only).

Scopes (manifests_g2p_v2):
 K     : ar_train_k1match rows (audio + prompt_audio)
 F193  : ar_heldout_all primary tier (vowels written), audio + prompt_audio
 F198  : ar_heldout_all expanded tier (no vowel_guess flag), audio + prompt_audio
 E1227 : ar_eval all rows, audio + prompt_audio (reference scope)
Writes /tmp/arprep_needed.tsv (basename, bytes, inK, inF193, inF198, inE1227)
and prints a summary JSON. No other writes.
"""
import json, os, collections
from pathlib import Path

ROOT = Path.home() / "disk/ft-audio/ar_donor_20261204"
V2 = ROOT / "manifests_g2p_v2"
TSV = "/tmp/arprep_needed.tsv"

def flags_flat(r):
    out = []
    for w in (r.get("ipa_flags") or []):
        if isinstance(w, list):
            out.extend(x for x in w if x)
        elif w:
            out.append(w)
    return out

def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def is_primary(r):
    fl = flags_flat(r)
    return (r.get("vowels") == "written" and r.get("n_vowel_guess") == 0
            and "vowel_guess" not in fl and "mater_guess" not in fl)

def is_expanded(r):
    return "vowel_guess" not in flags_flat(r)

def files_of(rows):
    s = set()
    for r in rows:
        for k in ("audio", "prompt_audio"):
            v = r.get(k)
            if v:
                s.add(v)
    return s

held = load(V2 / "ar_heldout_all.jsonl")
f193_rows = [r for r in held if is_primary(r)]
f198_rows = [r for r in held if is_expanded(r)]
k_rows = load(V2 / "ar_train_k1match.jsonl")
e_rows = load(V2 / "ar_eval.jsonl")

scopes = {
    "K_k1match": files_of(k_rows),
    "F193_primary": files_of(f193_rows),
    "F198_expanded": files_of(f198_rows),
    "E1227_evalall": files_of(e_rows),
}
scopes["UNION_K_F198"] = scopes["K_k1match"] | scopes["F198_expanded"]
scopes["ALLREF_K_F198_E"] = scopes["UNION_K_F198"] | scopes["E1227_evalall"]

summary = {}
for name, paths in scopes.items():
    total = 0; missing = 0
    for p in paths:
        try:
            total += os.path.getsize(p)
        except OSError:
            missing += 1
    summary[name] = dict(distinct_files=len(paths), bytes=total,
                         mb=round(total / 1e6, 1), missing_on_dgx=missing)

row_info = {"K_k1match": (len(k_rows), len(set(r.get("speaker", "") for r in k_rows))),
            "F193_primary": (len(f193_rows), len(set(r.get("speaker", "") for r in f193_rows))),
            "F198_expanded": (len(f198_rows), len(set(r.get("speaker", "") for r in f198_rows))),
            "E1227_evalall": (len(e_rows), len(set(r.get("speaker", "") for r in e_rows)))}

allref = scopes["ALLREF_K_F198_E"]
with open(TSV, "w", encoding="utf-8") as fo:
    fo.write("basename\tbytes\tinK\tinF193\tinF198\tinE1227\n")
    for p in sorted(allref):
        try:
            b = os.path.getsize(p)
        except OSError:
            b = -1
        fo.write(f"{Path(p).name}\t{b}\t{int(p in scopes['K_k1match'])}\t"
                 f"{int(p in scopes['F193_primary'])}\t{int(p in scopes['F198_expanded'])}\t"
                 f"{int(p in scopes['E1227_evalall'])}\n")

man = {}
for p in sorted(V2.glob("*.jsonl")):
    man[p.name] = dict(bytes=p.stat().st_size, rows=sum(1 for _ in open(p, encoding="utf-8")))
man["RELABEL_V2_REPORT.json"] = dict(bytes=(V2 / "RELABEL_V2_REPORT.json").stat().st_size)

print(json.dumps(dict(row_info={k: dict(rows=v[0], speakers=v[1]) for k, v in row_info.items()},
                      scopes=summary, manifests_v2=man,
                      manifests_v2_total_bytes=sum(v["bytes"] for v in man.values())),
                 indent=1))
print("TSV_WRITTEN", TSV, flush=True)
