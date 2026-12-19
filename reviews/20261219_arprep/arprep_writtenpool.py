#!/usr/bin/env python3
"""Written-pool file accounting on dgx (read-only): train_full v2 primary-tier rows.

Scopes: W = train_full primary (vowels written) audio+prompt files;
overlap with K (k1match all rows) file set. Writes /tmp/arprep_written.tsv, prints JSON.
"""
import json, os
from pathlib import Path

ROOT = Path.home() / "disk/ft-audio/ar_donor_20261204"
V2 = ROOT / "manifests_g2p_v2"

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

def files_of(rows):
    s = set()
    for r in rows:
        for k in ("audio", "prompt_audio"):
            if r.get(k):
                s.add(r[k])
    return s

full = load(V2 / "ar_train_full.jsonl")
w_rows = [r for r in full if is_primary(r)]
k_rows = load(V2 / "ar_train_k1match.jsonl")
W = files_of(w_rows)
K = files_of(k_rows)

def stats(paths):
    tot = 0; miss = 0
    for p in paths:
        try:
            tot += os.path.getsize(p)
        except OSError:
            miss += 1
    return dict(distinct=len(paths), bytes=tot, mb=round(tot/1e6,1), missing_on_dgx=miss)

with open("/tmp/arprep_written.tsv", "w", encoding="utf-8") as fo:
    fo.write("basename\tbytes\tinW\tinK\n")
    for p in sorted(W | K):
        try:
            b = os.path.getsize(p)
        except OSError:
            b = -1
        fo.write(f"{Path(p).name}\t{b}\t{int(p in W)}\t{int(p in K)}\n")

print(json.dumps(dict(
    W_rows=len(w_rows), W_speakers=len(set(r["speaker"] for r in w_rows)),
    W_hours=round(sum(r["duration"] for r in w_rows)/3600, 3),
    W_files=stats(W), K_files=stats(K),
    W_overlap_K=stats(W & K), W_only=stats(W - K),
    union_WK=stats(W | K)), indent=1))
