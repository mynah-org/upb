#!/usr/bin/env python3
"""Step-4 Arabic diagnostic readout (SUPERVISED_TRACK section 56, Neon #12
gate forms). CPU-only; reads preserve-score recognition.json files.

Arms (dgx native anchors + hash-verified dgx2 copies in /tmp/step4read/files):
  STEP4AR  = SEQSTEP4AR-S23 (parent TRIM25P-S23, donor CV17-ar, 500 steps s23)
  PARENT   = SEQSTEP3TRIM25P-S23
  ANCHOR_DE/PV = DEACQ-S23 (step-0), ANCHOR_ES = SEQTRIM-S23 (step-2)
  ARFS0    = zero-shot parent on AR500 panel (--unknown-language null)

Forms: dual-bulk retention (pooled PER and winsorized-5% mean-utterance PER;
gate point <= +0.015 AND bootstrap CI-upper <= +0.020 for BOTH forms) vs
parent AND frozen anchors; catastrophic-loop companion (Q3 form: not
hit_max_frames AND (PER>1 OR hyp_len>2*ref_len); 0 PASS / 1 PROVISIONAL /
>=2 FAIL); joint PV caps (pooled <=5/180 AND each-seed <=3/60 over gen
seeds 11/29/47, valid-only); per-panel caps guardrails (<=5/100, dcaps<=+2
vs parent); ES absolute pooled guardrail <=0.105; AR acquisition
(pooled/mean-utt <= floor+0.05, paired improvement vs ARFS0).
Bootstrap: 20000 reps, seed 20261219, paired item resampling (precedent
family form). Winsorization: per-arm per-item PER capped at the arm's
95th percentile (upper tail only), then paired mean difference.

usage: step4_readout.py NC1_ROOT FILES_DIR OUT.json
"""
import collections
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

BOOT = 20000
SEED = 20261219
NC1 = Path(sys.argv[1])
FILES = Path(sys.argv[2])
OUT = Path(sys.argv[3])

ARM_FILES = {
    "STEP4AR_DE": FILES / "step4_de.json",
    "STEP4AR_ES": FILES / "step4_es.json",
    "STEP4AR_PT": FILES / "step4_pt.json",
    "STEP4AR_AR": FILES / "step4_ar.json",
    "STEP4AR_PV500": FILES / "step4_pv500.json",
    "STEP4AR_PV47": FILES / "step4_pv47.json",
    "PARENT_DE": FILES / "parent_de.json",
    "PARENT_ES": FILES / "parent_es.json",
    "PARENT_PT": FILES / "parent_pt.json",
    "PARENT_PV500": FILES / "parent_pv500.json",
    "ARFS0_AR": FILES / "arfs0.json",
    "ANCHOR_DE": NC1 / "DEACQ-S23E500-EMA/DEACQ-S23E500-EMA_preserve/recognition.json",
    "ANCHOR_PV": NC1 / "DEACQ-S23PV500-EMA/DEACQ-S23PV500-EMA_preserve/recognition.json",
    "ANCHOR_ES": NC1 / "SEQTRIM-S23ES-EMA/SEQTRIM-S23ES-EMA_preserve/recognition.json",
}


def load(p):
    raw = Path(p).read_bytes()
    return json.loads(raw.decode()), hashlib.sha256(raw).hexdigest()


def per(i):
    return i["edits"] / i["ref_len"] if i.get("ref_len") else None


def key(i):
    return (str(i["language"]), str(i["filename"]), str(i.get("seed")))


def pct95(vals):
    s = sorted(vals)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)] if s else float("nan")


def boot_ci(diffs, rng, boot=BOOT):
    n = len(diffs)
    if n == 0:
        return (None, None)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    return (means[int(0.025 * (boot - 1))], means[int(0.975 * (boot - 1))])


def loops(doc):
    n = 0
    items = []
    for i in doc["items"]:
        p = per(i)
        hl = i.get("hyp_len")
        if p is None:
            continue
        if not i.get("hit_max_frames") and (p > 1 or (hl is not None and i.get("ref_len") and hl > 2 * i["ref_len"])):
            n += 1
            items.append(i["filename"])
    return n, items


def caps_split(doc):
    vl = {l for l, v in (doc.get("valid_languages") or {}).items() if v}
    out = {}
    for i in doc["items"]:
        s = str(i.get("seed"))
        d = out.setdefault(s, {"all_n": 0, "all_caps": 0, "valid_n": 0, "valid_caps": 0})
        d["all_n"] += 1
        d["all_caps"] += bool(i.get("hit_max_frames"))
        if i["language"] in vl:
            d["valid_n"] += 1
            d["valid_caps"] += bool(i.get("hit_max_frames"))
    return out


def aggregates(doc):
    its = [i for i in doc["items"] if per(i) is not None]
    pooled = sum(i["edits"] for i in its) / sum(i["ref_len"] for i in its)
    meanutt = statistics.fmean(per(i) for i in its)
    cap95 = pct95([per(i) for i in its])
    wins = statistics.fmean(min(per(i), cap95) for i in its)
    by = collections.defaultdict(lambda: [0, 0])
    for i in its:
        by[i["language"]][0] += i["edits"]
        by[i["language"]][1] += i["ref_len"]
    macro = statistics.fmean(e / r for e, r in by.values() if r)
    lc, litems = loops(doc)
    return {"n": len(its), "pooled": pooled, "mean_utt": meanutt, "winsor95_mean_utt": wins,
            "macro_valid_langs": macro, "per_lang_pooled": {l: e / r for l, (e, r) in sorted(by.items())},
            "caps_by_seed": caps_split(doc), "q3_loops": lc, "loop_items": litems,
            "valid_languages": sorted(l for l, v in (doc.get("valid_languages") or {}).items() if v)}


def paired(doc_a, doc_b, rng):
    """STEP4AR (a) minus base (b) on common items: dual-bulk forms."""
    A = {key(i): i for i in doc_a["items"] if per(i) is not None}
    B = {key(i): i for i in doc_b["items"] if per(i) is not None}
    common = sorted(set(A) & set(B))
    ca95 = pct95([per(A[k]) for k in common])
    cb95 = pct95([per(B[k]) for k in common])
    d_wins = [min(per(A[k]), ca95) - min(per(B[k]), cb95) for k in common]
    d_mean = [per(A[k]) - per(B[k]) for k in common]
    # pooled delta bootstrap: resample items, ratio of sums
    ea = [A[k]["edits"] for k in common]; ra = [A[k]["ref_len"] for k in common]
    eb = [B[k]["edits"] for k in common]; rb = [B[k]["ref_len"] for k in common]
    n = len(common)
    pooled_deltas = []
    for _ in range(BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        pooled_deltas.append(sum(ea[j] for j in idx) / sum(ra[j] for j in idx)
                             - sum(eb[j] for j in idx) / sum(rb[j] for j in idx))
    pooled_deltas.sort()
    pooled_ci = (pooled_deltas[int(0.025 * (BOOT - 1))], pooled_deltas[int(0.975 * (BOOT - 1))])
    pooled_pt = sum(ea) / sum(ra) - sum(eb) / sum(rb)
    w_pt = statistics.fmean(d_wins)
    w_ci = boot_ci(d_wins, rng)
    m_pt = statistics.fmean(d_mean)
    m_ci = boot_ci(d_mean, rng)
    gate = lambda pt, ci: bool(pt is not None and ci[1] is not None and pt <= 0.015 and ci[1] <= 0.020)
    return {
        "n_common": n, "n_a": len(A), "n_b": len(B),
        "pooled_delta": pooled_pt, "pooled_ci95": list(pooled_ci), "pooled_gate": gate(pooled_pt, pooled_ci),
        "winsor_delta": w_pt, "winsor_ci95": list(w_ci), "winsor_gate": gate(w_pt, w_ci),
        "meanutt_delta": m_pt, "meanutt_ci95": list(m_ci),
        "dual_bulk_gate": gate(pooled_pt, pooled_ci) and gate(w_pt, w_ci),
    }


def main():
    rng = random.Random(SEED)
    docs, hashes, aggs = {}, {}, {}
    for name, p in ARM_FILES.items():
        docs[name], hashes[name] = load(p)
        aggs[name] = aggregates(docs[name])
    contrasts = {}
    def C(label, a, b):
        contrasts[label] = paired(docs[a], docs[b], rng)
    for panel in ("DE", "ES", "PT"):
        C(f"STEP4AR_{panel}_vs_PARENT", f"STEP4AR_{panel}", f"PARENT_{panel}")
    C("STEP4AR_DE_vs_ANCHOR_DEACQ", "STEP4AR_DE", "ANCHOR_DE")
    C("STEP4AR_PV500_vs_PARENT", "STEP4AR_PV500", "PARENT_PV500")
    C("STEP4AR_PV500_vs_ANCHOR_DEACQ", "STEP4AR_PV500", "ANCHOR_PV")
    C("STEP4AR_ES_vs_ANCHOR_SEQTRIM", "STEP4AR_ES", "ANCHOR_ES")
    C("STEP4AR_AR_vs_ARFS0", "STEP4AR_AR", "ARFS0_AR")
    # PV joint caps: seeds 11/29 from PV500 doc, seed 47 subset of PV47 doc
    def seed_caps(doc, seed):
        vl = {l for l, v in (doc.get("valid_languages") or {}).items() if v}
        its = [i for i in doc["items"] if str(i.get("seed")) == seed and i["language"] in vl]
        return {"valid_n": len(its), "valid_caps": sum(1 for i in its if i.get("hit_max_frames")),
                "capped": sorted(i["filename"] for i in its if i.get("hit_max_frames"))}
    pv11 = seed_caps(docs["STEP4AR_PV500"], "11")
    pv29 = seed_caps(docs["STEP4AR_PV500"], "29")
    pv47 = seed_caps(docs["STEP4AR_PV47"], "47")
    pv11_rep = seed_caps(docs["STEP4AR_PV47"], "11")
    joint = {"seed11_PV500": pv11, "seed29_PV500": pv29, "seed47_PV47": pv47,
             "seed11_PV47_replicate": pv11_rep,
             "pooled_caps": pv11["valid_caps"] + pv29["valid_caps"] + pv47["valid_caps"],
             "pooled_n": pv11["valid_n"] + pv29["valid_n"] + pv47["valid_n"]}
    joint["gate_pooled_le5"] = joint["pooled_caps"] <= 5
    joint["gate_each_le3"] = all(d["valid_caps"] <= 3 for d in (pv11, pv29, pv47))
    # seed-11 replicate identity PV500 vs PV47 (edits/frames per item)
    def item_map(doc, seed):
        return {i["filename"]: (i.get("edits"), i.get("frames")) for i in doc["items"] if str(i.get("seed")) == seed}
    m500, m47 = item_map(docs["STEP4AR_PV500"], "11"), item_map(docs["STEP4AR_PV47"], "11")
    common11 = set(m500) & set(m47)
    joint["seed11_replicate_match"] = sum(1 for f in common11 if m500[f] == m47[f])
    joint["seed11_replicate_n"] = len(common11)
    res = {"arms_sha256": hashes, "aggregates": aggs, "contrasts": contrasts,
           "pv_joint_caps": joint,
           "notes": ["PT anchor = parent (TRIM25P-S23 PT) per section 56: single contrast.",
                     "PV47 doc also carries seed-11 records (multiseed route); used only for replicate check.",
                     "AR floor (arflr primary subset, same 60 rows): pooled 0.265, mean-utt 0.272."]}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"aggregates": {k: {kk: aggs[k][kk] for kk in ("n", "pooled", "mean_utt", "winsor95_mean_utt", "macro_valid_langs", "q3_loops")} for k in aggs},
                      "contrasts": {k: {kk: v[kk] for kk in ("pooled_delta", "pooled_ci95", "winsor_delta", "winsor_ci95", "dual_bulk_gate")} for k, v in contrasts.items()},
                      "pv_joint_caps": joint}, indent=1))


if __name__ == "__main__":
    main()
