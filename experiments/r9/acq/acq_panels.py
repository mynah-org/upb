#!/usr/bin/env python3
"""Evaluation manifests for donor admission, built from existing pre-registered material (nothing new is selected):
  kab_eval.jsonl        run/kab1b/kab_eval.jsonl (speakers disjoint from kab_train; prompts = same-speaker mates)
  host_hostvoice.jsonl  H1KV-x host sentences (control / edited) in the parent's calibrated host languages, the
                        row's own clean prompt as voice
  host_kabvoice.jsonl   the same texts of the pairs that carry a Kabyle voice, with that voice as prompt
usage: acq_panels.py OUT_DIR"""
import json
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
HOSTS = ("cs", "en", "it")
items = json.loads((S / "regression/reuse_h1kv/items_x.json").read_text(encoding="utf-8"))
texts = {t["text_id"]: t for t in items["texts"]}


def row(t, prompt):
    return {"filename": t["text_id"], "audio": t["real_audio"], "ipa": t["ipa"], "language": t["language"],
            "speaker": Path(t["real_audio"]).stem, "prompt_audio": prompt, "kind": t["kind"]}


host, kab, seen_h, seen_k = [], [], set(), set()
pairs = [p for p in items["pairs"] if p["language"] in HOSTS]
for p in pairs:
    for tid in (p["control"], p["edited"]):
        t = texts[tid]
        if tid not in seen_h:
            seen_h.add(tid)
            host.append(row(t, t["prompt_audio"]))
        if p.get("kab_voice") and tid not in seen_k:
            seen_k.add(tid)
            kab.append(row(t, p["kab_voice"]))
dump = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)  # noqa: E731
(OUT / "host_hostvoice.jsonl").write_text(dump(host), encoding="utf-8")
(OUT / "host_kabvoice.jsonl").write_text(dump(kab), encoding="utf-8")
(OUT / "kab_eval.jsonl").write_text((S / "run/kab1b/kab_eval.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
(OUT / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
counts = {}
for p in pairs:
    counts[p["contrast"] + "|" + p["language"]] = counts.get(p["contrast"] + "|" + p["language"], 0) + 1
print(json.dumps({"pairs": len(pairs), "host_rows": len(host), "kabvoice_rows": len(kab), "by_contrast_language": counts}, ensure_ascii=False))
