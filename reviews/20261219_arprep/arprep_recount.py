#!/usr/bin/env python3
"""Independent recount of vowel-written tiers + clip-id structure over ar manifests (dgx, read-only).

Run via ~/fable-upb-staging/cpu.sh. Tier definitions mirror arflr/arflr2 exactly:
 primary : vowels=="written" and n_vowel_guess==0 and no vowel_guess/mater_guess flag
 strict  : primary and no flag containing "guess"
 expanded: no vowel_guess flag
No writes. Prints one JSON object.
"""
import json, os, re, collections
from pathlib import Path

ROOT = Path.home() / "disk/ft-audio/ar_donor_20261204"
NAME_RE = re.compile(r"^common_voice_ar_\d+$")

def flags_flat(r):
    fl = r.get("ipa_flags") or []
    out = []
    for w in fl:
        if isinstance(w, list):
            out.extend(x for x in w if x)
        elif w:
            out.append(w)
    return out

def tiers(r):
    fl = flags_flat(r)
    has_vg = "vowel_guess" in fl
    has_mg = "mater_guess" in fl
    primary_by_field = (r.get("vowels") == "written")
    primary_by_count = (r.get("n_vowel_guess") == 0)
    primary_by_flags = (not has_vg and not has_mg)
    primary = primary_by_field and primary_by_count and primary_by_flags
    strict = primary and not any("guess" in f for f in fl)
    expanded = not has_vg
    return dict(primary=primary, strict=strict, expanded=expanded,
                pf=primary_by_field, pc=primary_by_count, pfl=primary_by_flags)

def analyse(path):
    st = dict(path=str(path), rows=0, speakers=set(), hours=0.0,
              primary=0, strict=0, expanded=0,
              primary_spk=set(), strict_spk=set(), expanded_spk=set(),
              primary_hours=0.0, expanded_hours=0.0,
              mismatch_field_count=0, mismatch_flags=0, mismatch_any=0,
              names=collections.Counter(), dup_names=0, bad_names=0,
              audio_missing=0, keys=collections.Counter(),
              sources=collections.Counter(), splits=collections.Counter(),
              sr=collections.Counter(), g2p=collections.Counter(),
              spk_rows=collections.Counter(), primary_spk_rows=collections.Counter(),
              first_keys=None)
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            st["rows"] += 1
            if st["first_keys"] is None:
                st["first_keys"] = sorted(r.keys())
            for k in r:
                st["keys"][k] += 1
            t = tiers(r)
            if not (t["pf"] == t["pc"] == t["pfl"]):
                st["mismatch_any"] += 1
            if t["pf"] != t["pc"]:
                st["mismatch_field_count"] += 1
            if t["pf"] != t["pfl"]:
                st["mismatch_flags"] += 1
            spk = r.get("speaker", "")
            st["speakers"].add(spk)
            st["spk_rows"][spk] += 1
            dur = float(r.get("duration") or 0)
            st["hours"] += dur
            if t["primary"]:
                st["primary"] += 1; st["primary_spk"].add(spk)
                st["primary_hours"] += dur; st["primary_spk_rows"][spk] += 1
            if t["strict"]:
                st["strict"] += 1; st["strict_spk"].add(spk)
            if t["expanded"]:
                st["expanded"] += 1; st["expanded_spk"].add(spk)
                st["expanded_hours"] += dur
            fn = r.get("filename", "")
            st["names"][fn] += 1
            if fn in seen:
                st["dup_names"] += 1
            seen.add(fn)
            if not NAME_RE.match(fn or ""):
                st["bad_names"] += 1
            ap = r.get("audio", "")
            if ap and not os.path.exists(ap):
                st["audio_missing"] += 1
            st["sources"][r.get("source", "")] += 1
            st["splits"][r.get("split", "")] += 1
            st["sr"][str(r.get("sample_rate", ""))] += 1
            st["g2p"][str(r.get("g2p", ""))] += 1
    def top_share(counter):
        tot = sum(counter.values())
        if not counter or tot == 0:
            return 0.0, ""
        k, v = counter.most_common(1)[0]
        return round(v / tot, 4), k
    pshare, ptop = top_share(st["primary_spk_rows"])
    sshare, stop = top_share(st["spk_rows"])
    return {
        "path": st["path"], "rows": st["rows"],
        "speakers": len(st["speakers"]), "hours": round(st["hours"] / 3600, 3),
        "primary": st["primary"], "primary_speakers": len(st["primary_spk"]),
        "primary_hours": round(st["primary_hours"] / 3600, 3),
        "primary_top_speaker_share": pshare,
        "strict": st["strict"], "strict_speakers": len(st["strict_spk"]),
        "expanded": st["expanded"], "expanded_speakers": len(st["expanded_spk"]),
        "expanded_hours": round(st["expanded_hours"] / 3600, 3),
        "mismatch_any": st["mismatch_any"],
        "mismatch_field_vs_count": st["mismatch_field_count"],
        "mismatch_field_vs_flags": st["mismatch_flags"],
        "distinct_filenames": len(st["names"]), "dup_filename_rows": st["dup_names"],
        "bad_name_rows": st["bad_names"], "audio_missing": st["audio_missing"],
        "max_speaker_share": sshare,
        "sources": dict(st["sources"]), "splits": dict(st["splits"]),
        "sample_rates": dict(st["sr"]), "g2p_values": dict(st["g2p"]),
        "first_row_keys": st["first_keys"],
        "keys_never_in_first_but_present": sorted(k for k, c in st["keys"].items()
                                                   if st["first_keys"] and k not in st["first_keys"]),
    }

out = {}
for tag in ["manifests", "manifests_g2p_v2"]:
    for name in ["ar_eval.jsonl", "ar_heldout_all.jsonl",
                 "ar_train_full.jsonl", "ar_train_k1match.jsonl"]:
        p = ROOT / tag / name
        out[f"{tag}/{name}"] = analyse(p)
        print(f"done {tag}/{name}", flush=True)
print(json.dumps({"recount": out}, ensure_ascii=False, indent=1))
