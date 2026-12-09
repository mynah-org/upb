#!/usr/bin/env python3
"""E2 checks on data/mls23clean (CPU, read-only): contract class of every row, audio integrity, per-language rows and
hours vs data/mls23, segment inventory lost by cutting transcripts (the encoder's atomic vocabulary is built from the
training corpus), and smoke subsets for the trainer's dry run. STIT's lab copy has no prompt/target contract command
(capabilities --search contract/prompt), so the contract classes are computed here.
usage: check_clean_mls23.py ORIG_DIR CLEAN_DIR OUT_JSON"""
import collections
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, "/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder")
from neon_cpe.encoder import CPEConfig  # noqa: E402
from neon_cpe.phonetics import segment_utterance  # noqa: E402

ORIG, CLEAN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cfg = CPEConfig.from_json(json.loads(Path("/home/gabriele/fable-upb-staging/checkpoints/20261201/bundles/UPB-23-seed1/cpe_config.json").read_text()))
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
rep = {"contract": {}, "problems": [], "inventory": {}, "hours": {}}
for split in ("train", "dev", "test"):
    rows = jl(CLEAN / f"{split}.jsonl")
    cls = collections.Counter()
    for r in rows:
        if r.get("split"):
            pi, ti, si = sf.info(r["prompt_audio"]), sf.info(r["audio"]), sf.info(r["split"]["source_audio"])
            ok = (r["prompt_audio"] != r["audio"] and pi.duration + ti.duration <= si.duration + 0.01 and ti.duration >= 1.49
                  and abs(ti.duration - r["duration"]) < 0.01 and pi.duration >= 1.0
                  and r["split"]["target_start_s"] >= r["split"]["prompt_s"] - 1e-3 and r["ipa"].strip())
            cls["continuation" if ok else "PROBLEM"] += 1
            if not ok:
                rep["problems"].append(r["filename"])
        elif r.get("prompt_audio") == r["audio"] or r.get("self_prompt"):
            cls["overlapping"] += 1; rep["problems"].append(r["filename"])
        else:
            cls["independent_same_speaker_by_loader"] += 1
            if not Path(r["audio"]).exists():
                cls["missing_audio"] += 1; rep["problems"].append(r["filename"])
    rep["contract"][split] = dict(cls)
inv = {}
for name, d in (("orig", ORIG), ("clean", CLEAN)):
    c = collections.Counter()
    for r in jl(d / "train.jsonl"):
        c.update(t.text for t in segment_utterance(r["ipa"], cfg.segmenter))
    inv[name] = c
lost = sorted(set(inv["orig"]) - set(inv["clean"]))
rep["inventory"] = {"segments_orig": len(inv["orig"]), "segments_clean": len(inv["clean"]), "lost": lost,
                    "lost_counts_orig": {s: inv["orig"][s] for s in lost},
                    "rare_after_cut_(<5)": {s: [inv["orig"][s], inv["clean"][s]] for s in inv["clean"] if inv["clean"][s] < 5}}
audit = json.loads((CLEAN / "clean_split_audit.json").read_text())
rep["per_language_train"] = audit["splits"]["train"]["per_language"]
for k in ("train", "dev", "test"):
    s = audit["splits"][k]
    rep["hours"][k] = {"rows": [s["rows_orig"], s["rows_kept"]], "hours": [s["hours_orig"], s["hours_kept"]]}
# smoke subsets for the trainer's dry run (12 train / 3 dev rows per language, as jobs/cpe23_all.sh)
for k, n in (("train", 12), ("dev", 3)):
    c = collections.Counter(); out = []
    for l in open(CLEAN / f"{k}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if c[r["language"]] < n:
            c[r["language"]] += 1; out.append(l)
    (CLEAN / f"{k}_smoke.jsonl").write_text("".join(out), encoding="utf-8")
rep["status"] = "PASS" if not rep["problems"] else "FAIL"
OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({"status": rep["status"], "contract": rep["contract"], "hours": rep["hours"], "lost_segments": lost,
                  "n_problems": len(rep["problems"])}, ensure_ascii=False))
