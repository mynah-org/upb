#!/usr/bin/env python3
"""Post-hoc analysis of the Tamil floor scoring (cached hyps only, no new CTC run).

Reads recognition_ta2.json (scorer items: ref/hyp phones, edits, ref_len) plus the
ta2/ta3 manifests on the worker. Computes:
- coverage: hyp-nonempty rate; empty-hyp filenames (unknown/empty rate = 1-coverage)
- per-speaker corpus PER (edits/ref_len) and mean utterance PER
- retroflex phone counts in ref vs hyp (recogniser output inventory)
- EXACT ta3-ipa sensitivity: scorer transcribe() is ref-independent (greedy CTC on
  audio only), and floor PER == record-condition PER exactly in the output, so
  recomputing edit distance of the cached hyps against phone_string(ta3 ipa)
  gives the floor the scorer would report had references used ta3 `ipa`.
- retroflex-collapse diagnostic (labelled, NOT the scorer floor): map ref
  retroflexes to alveolar counterparts and recompute PER on cached hyps.
Usage: ta_floor_analysis.py STAGE RECOGNITION_JSON OUT.json
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

stage = Path(sys.argv[1]); recog_p = Path(sys.argv[2]); out_p = Path(sys.argv[3])
sys.path.insert(0, str(stage / "fable-experiments"))
from upb_iface.ipa import phone_string
from upb_iface.metrics import edit_distance, error_rate

d = json.loads(recog_p.read_text(encoding="utf-8"))
items = d["items"]
ta2 = {r["filename"]: r for r in (json.loads(l) for l in (stage/"run/ta2/ta_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
ta3 = {r["filename"]: r for r in (json.loads(l) for l in (stage/"run/ta3/eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

per_spk = defaultdict(lambda: {"n":0, "edits":0, "ref_len":0, "pers":[]})
for it in items:
    spk = ta2[it["filename"]]["speaker"]
    s = per_spk[spk]; s["n"] += 1; s["edits"] += it["edits"]; s["ref_len"] += it["ref_len"]
    s["pers"].append(it["edits"]/max(1, it["ref_len"]))
spk_out = {k: {"n": v["n"], "per_corpus": round(v["edits"]/v["ref_len"], 4),
               "mean_utterance_per": round(sum(v["pers"])/len(v["pers"]), 4),
               "edits": v["edits"], "ref_len": v["ref_len"]} for k, v in sorted(per_spk.items())}

retro = ["ʈ","ɖ","ʂ","ɻ","ɭ","ɳ"]
refc = Counter(t for i in items for t in i["ref"]); hypc = Counter(t for i in items for t in i["hyp"])

# ta3-ipa sensitivity on cached hyps
ta3_pairs, changed_tokens, diff_files = [], 0, []
for it in items:
    r3 = ta3.get(it["filename"])
    if r3 is None: continue
    ref3 = phone_string(r3["ipa"])
    ta3_pairs.append((ref3, it["hyp"]))
    if ref3 != it["ref"]:
        diff_files.append(it["filename"])
        if len(ref3) == len(it["ref"]):
            changed_tokens += sum(a != b for a, b in zip(ref3, it["ref"]))
        else:
            changed_tokens += abs(len(ref3)-len(it["ref"])) + sum(a != b for a, b in zip(ref3, it["ref"]))
collapse = {"ʈ":"t", "ɖ":"d", "ʂ":"s", "ɻ":"r", "ɭ":"l", "ɳ":"n"}
collapsed_pairs = [([collapse.get(t, t) for t in it["ref"]], it["hyp"]) for it in items]

out = {
  "status": d["status"], "valid_languages": d["valid_languages"],
  "floor_per": d["real_speech_floor"]["ta"]["per"],
  "n_utterances": len(items), "n_speakers": len(per_spk),
  "coverage_hyp_nonempty": {"n_nonempty": sum(1 for i in items if i["hyp"]), "n": len(items),
                            "rate": sum(1 for i in items if i["hyp"])/len(items),
                            "empty_filenames": [i["filename"] for i in items if not i["hyp"]],
                            "note": "coverage here = fraction of utterances with a non-empty phone hyp; "
                                    "scorer drops <unk>/<s> tokens before phone_string, so a dropped-<unk> rate "
                                    "is NOT recoverable from recognition.json (not verified)."},
  "ref_len_total": sum(i["ref_len"] for i in items),
  "edits_total": sum(i["edits"] for i in items),
  "per_speaker": spk_out,
  "retroflex_counts": {t: {"ref": refc.get(t,0), "hyp": hypc.get(t,0)} for t in retro},
  "retroflex_ref_total": sum(refc.get(t,0) for t in retro),
  "ta3_ipa_sensitivity_cached_hyps": {
      "per_corpus": error_rate(ta3_pairs), "n": len(ta3_pairs),
      "files_with_different_phone_ref": len(diff_files),
      "changed_ref_tokens": changed_tokens,
      "max_per_shift_bound": changed_tokens / sum(i["ref_len"] for i in items),
      "note": "exact recomputation on cached hyps; transcribe() is ref-independent and floor PER == record PER in scorer output"},
  "retroflex_collapse_diagnostic_NOT_scorer_floor": {
      "per_corpus_ref_collapsed_hyp_unchanged": error_rate(collapsed_pairs),
      "note": "diagnostic only: ref retroflexes mapped to alveolar counterparts, hyps unchanged; not a scorer output"},
}
out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"floor": out["floor_per"], "coverage": out["coverage_hyp_nonempty"]["rate"],
                  "speakers": out["n_speakers"], "retro_ref": out["retroflex_ref_total"],
                  "retro_hyp": sum(hypc.get(t,0) for t in retro),
                  "ta3_ipa_per": out["ta3_ipa_sensitivity_cached_hyps"]["per_corpus"],
                  "changed_tokens": changed_tokens,
                  "collapsed_per_diag": out["retroflex_collapse_diagnostic_NOT_scorer_floor"]["per_corpus_ref_collapsed_hyp_unchanged"]}, ensure_ascii=False))
