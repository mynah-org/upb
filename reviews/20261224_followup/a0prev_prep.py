"""A0 prevalence manifest prep: per-language splits (cap 80)."""
import json
import os
import shutil

BASE = os.path.expanduser("~/upb-runtime/exp/nc1/A0PREV/manifests")
os.makedirs(BASE, exist_ok=True)


def split(src, lang, out, cap=80):
    n = 0
    with open(out, "w") as f:
        for line in open(os.path.expanduser(src)):
            r = json.loads(line)
            if r.get("language") == lang and n < cap:
                f.write(line if line.endswith("\n") else line + "\n")
                n += 1
    print(lang, n)


split("~/upb-runtime/exp/nc1/EOSDUMP-DEACQ/pv11/eval_manifest.jsonl", "en", f"{BASE}/en.jsonl")
split("~/upb-runtime/exp/nc1/EOSDUMP-DEACQ/pv11/eval_manifest.jsonl", "it", f"{BASE}/it.jsonl")
split("~/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl", "es", f"{BASE}/es.jsonl")
shutil.copy(os.path.expanduser(
    "~/upb-runtime/exp/nc1/EOSDUMP-DEACQ/de11/eval_manifest.jsonl"), f"{BASE}/de.jsonl")
print("de copied")
