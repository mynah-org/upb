"""U7 evaluation item sets (CPU, deterministic; built before any U7 generation). Writes eval_items.json for u7_gen.py:
  kab_q        Kabyle held-out speakers (run/kab1b/kab_eval.jsonl, cv17-test, speaker-disjoint from every arm), rows with
               >= 1 unflagged q, one row per speaker, salted-hash order; prompt = another recording of the same speaker
               (upb_iface assign_prompts over kab_eval, seed 20261201). In-donor q|k competence (+ ħ|χ, ʕ|ħ, zˤ|z, ðˤ|ð).
  ar_q         Arabic held-out speakers (ar_eval.jsonl, 200 speakers never in any arm), rows with >= 1 q, one per speaker;
               prompt = the row's independent same-speaker prompt. In-language Arabic test.
  eval_replay  the kab1b plan's eval_replay rows (first 120), prompts as generate_acquisition assigns them; preservation
               (frozen preserve gate, reference = base).
  h1_qk/h1_zz  the U7 reuse panel (items_u7.json): texts with voices host / kab / ar; h1_qk_held = held-out-source q|k
               texts (sentinel host panel).
usage: u7_evalsets.py ITEMS_U7.json OUT.json"""
import collections
import hashlib
import json
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path[:0] = [str(S / "fable-experiments"), str(S / "regression/reuse_h1"), str(S / "regression/kab_acq")]
from upb_iface.data import assign_prompts  # noqa: E402
import h1_core as C  # noqa: E402
from kab_probe import OK_FLAGS, RULE_TWINS  # noqa: E402

AR_EVAL = Path.home() / "disk/ft-audio/ar_donor_20261204/manifests/ar_eval.jsonl"


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def n_unflagged(r, sym):
    n = 0
    for wi, w in enumerate(r["ipa"].split()):
        ph = C.expected_phones(w)
        fl = r["ipa_flags"][wi] if r.get("ipa_flags") and len(r["ipa_flags"][wi]) == len(ph) else None
        for j, p in enumerate(ph):
            if p.replace("ː", "") == sym and fl is not None and (fl[j] in OK_FLAGS or (fl[j] == "spirant_rule" and sym in RULE_TWINS)):
                n += 1
    return n


def one_per_speaker(rows, salt, need):
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: h(f"{salt}|{r['filename']}")):
        if r["speaker"] in seen or n_unflagged(r, "q") < 1 or not (2.0 <= r["duration"] <= 15.0):
            continue
        seen.add(r["speaker"]); out.append(r)
        if len(out) >= need:
            break
    return out


def main():
    items_u7, out = Path(sys.argv[1]), Path(sys.argv[2])
    items = []
    kab = [json.loads(l) for l in open(S / "run/kab1b/kab_eval.jsonl", encoding="utf-8")]
    kp, _ = assign_prompts(kab, kab, 20261201)
    for r in one_per_speaker(kp, "u7kabq", 150):
        items.append({"id": f"kabq__{r['filename']}", "filename": r["filename"], "role": "kab_q", "language": "kab", "speaker": r["speaker"],
                      "ipa": r["ipa"], "ipa_flags": r["ipa_flags"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]}})
    ar = [json.loads(l) for l in open(AR_EVAL, encoding="utf-8")]
    for r in one_per_speaker(ar, "u7arq", 150):
        items.append({"id": f"arq__{r['filename']}", "filename": r["filename"], "role": "ar_q", "language": "ar", "speaker": r["speaker"],
                      "ipa": r["ipa"], "ipa_flags": r["ipa_flags"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]}})
    plan = json.load(open(S / "run/kab1b/plan.json", encoding="utf-8"))
    ev = [json.loads(l) for l in open(S / "run/kab1b/eval.jsonl", encoding="utf-8")]
    ev, _ = assign_prompts(ev, ev, 20261201)
    by = {r["filename"]: r for r in ev}
    n = 0
    for it in plan["roles"]["eval_replay"]:
        r = by.get(it["filename"])
        if r is None or n >= 120:
            continue
        n += 1
        items.append({"id": f"rep__{it['filename']}", "filename": it["filename"], "role": "eval_replay", "language": it["language"], "speaker": it["speaker"],
                      "ipa": it["text"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]}})
    u = json.load(open(items_u7, encoding="utf-8"))
    contr = collections.defaultdict(set)
    for p in u["pairs"]:
        for k in (p["control"], p["edited"]):
            contr[k].add(p["contrast"])
    for t in u["texts"]:
        cs = contr[t["text_id"]]
        role = "h1_qk_held" if ("q|k" in cs and t["x_source"] == "heldout") else "h1_qk" if "q|k" in cs else "h1_zz"
        items.append({"id": t["text_id"], "filename": t["text_id"], "role": role, "language": t["language"], "ipa": t["ipa"],
                      "speaker": "", "voices": {"host": t["prompt_audio"], "kab": t["kab_voice"], "ar": t["ar_voice"]}})
    rep = {"schema": "u7-eval-items/1", "items_u7": str(items_u7), "items_u7_sha256": hashlib.sha256(items_u7.read_bytes()).hexdigest(),
           "counts": dict(collections.Counter(i["role"] for i in items)), "items": items}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(rep["counts"])


if __name__ == "__main__":
    main()
