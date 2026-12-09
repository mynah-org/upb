#!/usr/bin/env python3
"""Per-source counts of a manifest: rows, hours, speakers, unflagged target / twin tokens, vowels written. CPU.
usage: ar_pool_stats.py MANIFEST.jsonl [OUT.json]"""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "stit-integration/src"))
from stit.ctc_tail import expected_phones
T = ["q", "ħ", "ʕ", "sˤ", "dˤ", "tˤ", "ðˤ", "k", "h", "s", "d", "t", "ð", "z", "χ", "ʁ", "d͡ʒ", "dʒ"]
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
by = collections.defaultdict(list)
for r in rows:
    by[r["source"]].append(r)
out = {}
for s, v in sorted(by.items()):
    c = collections.Counter()
    for r in v:
        for w, f in zip(r["ipa"].split(), r["ipa_flags"] or []):
            for p, fl in zip(expected_phones(w), f):
                if fl == "":
                    c[p.replace("ː", "")] += 1
    sc = collections.Counter(r["speaker"] for r in v)
    out[s] = {"rows": len(v), "hours": round(sum(r["duration"] for r in v) / 3600, 2), "speakers": len(sc),
              "top_speaker_rows": sc.most_common(1)[0][1], "speakers_ge_10_rows": sum(n >= 10 for n in sc.values()),
              "vowels_written_rows": sum(r.get("vowels") == "written" for r in v),
              "flags_none": sum(r["ipa_flags"] is None for r in v),
              "tokens_unflagged": {k: c[k] for k in T if c[k]},
              "sample_rates": collections.Counter(r["sample_rate"] for r in v).most_common(3),
              "accents": collections.Counter(r.get("accent", "") for r in v if r.get("accent")).most_common(8),
              "genders": collections.Counter(r.get("gender", "") for r in v).most_common(4)}
spk = {s: {r["speaker"] for r in v} for s, v in by.items()}
ks = sorted(spk)
out["_speaker_overlap"] = {f"{a}&{b}": len(spk[a] & spk[b]) for i, a in enumerate(ks) for b in ks[i + 1:]}
sha = collections.Counter(r.get("audio_sha1") for r in rows if r.get("audio_sha1"))
out["_dup_audio_sha1_groups"] = sum(n > 1 for n in sha.values())
out["_dup_filenames"] = sum(n > 1 for n in collections.Counter(r["filename"] for r in rows).values())
txt = json.dumps(out, ensure_ascii=False, indent=1)
print(txt)
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(txt + "\n", encoding="utf-8")
