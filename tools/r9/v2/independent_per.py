#!/usr/bin/env python3
"""Phone error rate of one readout from an INDEPENDENT recogniser (ZIPA, CPU), next to the registered one.

The registered recogniser of the campaign is circular for runs trained against its hidden states
(`stit.independence`). This re-recognises the same generated files with ZIPA (Zipformer on filterbanks, weights
CC BY 4.0, no shared lineage) through STIT's runner and scores with `stit.phonetics` (STIT's segmentation on both
sides). A language is reported as valid only if ZIPA's real-speech PER on the calibration recordings is within the
campaign's floor (<= .40); the others are listed, not averaged. Label conventions differ (ZIPA writes broad IPA
without tie bars, the references are espeak-style): absolute values are not comparable with the registered PER;
only differences between arms on the same items are read.

usage: independent_per.py EVAL_DIR OUT_DIR  (env: BACKENDS=~/stit-backends, STIT_SRC, CELLS=zipa cells json)
"""
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ev, out = Path(sys.argv[1]), Path(sys.argv[2])
B = Path(os.environ.get("BACKENDS", str(Path.home() / "stit-backends")))
sys.path.insert(0, os.environ.get("STIT_SRC", str(B / "stit_src")))
from stit import phonetics as P  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
records = json.loads((ev / "recognition_input.json").read_text())["records"]
man = out / "items.jsonl"
with man.open("w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps({"item": f"{r['condition']}|{r['filename']}|{r['seed']}", "audio": r["file"], "ipa": r["ipa"],
                            "language": r["language"], "condition": r["condition"]}, ensure_ascii=False) + "\n")
snap = sorted((B / "hf/models--anyspeech--zipa-small-crctc-500k/snapshots").iterdir())[0]
rec = out / "zipa.jsonl"
subprocess.run([str(B / "zipa-venv/bin/python"), str(B / "zipa_onnx_runner.py"), "--manifest", str(man), "--model",
                str(snap / "model.onnx"), "--tokens", str(snap / "tokens.txt"), "--name", "zipa-small-crctc-500k",
                "--system", "generated", "--threads", "6", "--out", str(rec)], check=True,
               env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
cells = json.loads(Path(os.environ.get("CELLS", str(B / "out/zipa_small_cells.json"))).read_text())["cells"]
floor = {v["lang"]: v["per"] for v in cells.values() if v["feature"] == "PER"}
hyp = {}
for line in rec.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    hyp[r["item"]] = r
acc, items, bad = defaultdict(list), [], 0
for line in man.read_text(encoding="utf-8").splitlines():
    it = json.loads(line)
    h = hyp.get(it["item"])
    if h is None or h["status"] != "MEASURED":
        bad += 1
        continue
    pairs = P.align(P.segment(it["ipa"]), P.segment(h["phones"]))
    er = P.error_rates(pairs)
    acc[(it["condition"], it["language"])].append(pairs)
    items.append({"item": it["item"], "condition": it["condition"], "language": it["language"], **er})
valid = sorted(lg for lg, p in floor.items() if p is not None and p <= 0.40)
table = {}
for (cond, lg), plist in sorted(acc.items()):
    er = P.error_rates([p for pairs in plist for p in pairs])
    table[f"{cond}|{lg}"] = {**er, "utterances": len(plist), "real_speech_floor": floor.get(lg), "valid": lg in valid}
res = {"schema": "upb-independent-per/1", "status": "COMPLETE" if not bad else "PARTIAL", "not_measured_items": bad,
       "recogniser": hyp[next(iter(hyp))]["recogniser"] if hyp else None, "valid_languages_by_floor": valid,
       "by_condition_language": table, "items": items, "eval_dir": str(ev)}
(out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({k: (v["per"], v["valid"]) for k, v in table.items()}, ensure_ascii=False))
