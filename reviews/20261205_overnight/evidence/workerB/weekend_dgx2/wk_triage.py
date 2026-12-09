#!/usr/bin/env python3
"""Weekend DGX2 per-clip / route integrity triage (DGX2_PLAN_REVISED.md "Per-clip bar"). CPU, numpy + soundfile.
For every candidate record (model in CANDIDATES) paired with its reference (same filename, role, seed, cond). REF is a map
"ta=ta_orig,kab=kab_orig,*=base": native Tamil / Kabyle items (non-replay roles) against their single specialist, replay
(legacy) items against Mixed23; a plain name applies to every item.
  empty      duration < .2 s or empty transcript
  le3        <= 3 frames
  cap        hit the max-frame cap
  ending     recognised last phone != reference last phone (length marks ignored) while REF's matched
  repeat     >= 3 extra repeated units: adjacent repeats (same phone, or same bigram as the previous bigram) in the
             candidate transcript minus those in the reference phone string, and minus REF's excess
  duration   active-speech duration ratio candidate / REF outside [.70, 1.30], corroborated by the total-duration ratio
             (active speech = 20 ms frames within 35 dB of the clip maximum)
  per_rise   absolute PER rise >= .20 vs REF, only for languages valid in the recogniser's real-speech calibration
             (per.json valid_languages); other languages reported as uncalibrated, never flagged
"Candidate-only" = flagged for the candidate and not for REF on the same key. Severe = empty / le3 / cap / ending /
repeat / duration / per_rise (any). Output: JSON with per-arm counts and rates (all records and calibrated-only), the
worst clips, per-language rates, and the listening list (candidate-only severe), plus the named stress keys table.
usage: wk_triage.py GEN_DIR OUT.json REF CAND1,CAND2,... [--stress-anchors b11F,baseF,ta_orig]"""
import json, sys, collections
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path.home() / "stit-integration/examples/experimental"))
import repetition_check as RC  # noqa: E402  (candidate STIT capability, UNCALIBRATED)
STRESS_KEYS = {"pl__3492_2857_000019", "pt__13196_13511_000004", "es__12428_12700_000001", "nl__123_2211_000030", "it__12428_11418_000089",
               "fr__10065_10039_000443", "fr__11954_7727_000042", "pl__3492_2857_000012", "pl__3492_2857_000038", "pl__7014_6254_000414"}

gd, outp, REFS, cands = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split(",")
RM = dict(x.split("=", 1) for x in REFS.split(",")) if "=" in REFS else {"*": REFS}
ref_of = lambda r: RM.get("*") if r["role"] == "eval_replay" else RM.get(r["language"], RM.get("*"))
res = json.load(open(gd / "results.json")); per = json.load(open(gd / "per.json"))
valid = per.get("valid_languages", {})
P = {(x["condition"], x["filename"], x["seed"]): x for x in per["items"]}
strip = lambda s: s.replace("ː", "")


def reps(seq):
    n = 0
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            n += 1
        elif i >= 3 and seq[i - 1:i + 1] == seq[i - 3:i - 1]:
            n += 1
    return n


_act = {}
def active(path):
    if path not in _act:
        x, sr = sf.read(path, dtype="float32")
        x = x.reshape(-1); hop = int(.02 * sr)
        if len(x) < hop:
            a = 0.0
        else:
            fr = x[: len(x) // hop * hop].reshape(-1, hop)
            db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
            a = float((db > db.max() - 35).sum() * .02)
        try:
            lo = RC.acoustic_loops(x.astype("float64"), sr) if len(x) > 0.4 * sr else {}
        except Exception:  # noqa: BLE001
            lo = {}
        _act[path] = (a, lo.get("loop_score"), lo.get("stationary_share"))
    return _act[path]


def info(r):
    h = P.get((r["condition"], r["filename"], r["seed"])) or {}
    hyp, ref = h.get("hyp") or [], h.get("ref") or []
    a, loop, stat = active(str(gd / r["file"]))
    pr = RC.phone_repeats(hyp, ref) if hyp and ref else {"vowel_run_excess": 0}
    g4 = RC.gram_repeat_excess(hyp, ref, 4) if hyp and ref else {"gram_repeat_excess": 0}
    return {"hyp": hyp, "ref": ref, "per": (h["edits"] / h["ref_len"]) if h.get("ref_len") else None,
            "dur": r["duration_s"], "act": a, "frames": r["frames"], "cap": bool(r["hit_max_frames"]),
            "last_ok": bool(hyp and ref and strip(hyp[-1]) == strip(ref[-1])), "rep": reps(hyp) - reps(ref),
            "loop": loop, "stat": stat, "vrx": pr["vowel_run_excess"], "g4": g4["gram_repeat_excess"]}


def cues(a, b):
    """UNCALIBRATED triage cues (repetition_check candidate; thresholds from the coordinator's pack calibration):
    loop >= .75, stationarity >= .30, vowel-run excess >= 4 (candidate fires, reference does not); item1_type = (vowel-run
    excess >= 4 or (stationarity >= .30 and loop >= .75)) and active-speech ratio > 1.30; continuation = PER rise >= .20
    and active-speech ratio > 1.30 (any language; PER not valid in pl / ta / ...)."""
    fire = lambda x: {"loop": (x["loop"] or 0) >= .75, "stationary": (x["stat"] or 0) >= .30, "vowel_run": x["vrx"] >= 4}
    fa, fb = fire(a), fire(b)
    ratio = a["act"] / b["act"] if b["act"] else None
    out = {k: v and not fb[k] for k, v in fa.items()}
    out["item1_type"] = bool((fa["vowel_run"] or (fa["stationary"] and fa["loop"])) and not (fb["vowel_run"] or (fb["stationary"] and fb["loop"])) and ratio and ratio > 1.30)
    out["continuation"] = bool(a["per"] is not None and b["per"] is not None and a["per"] - b["per"] >= .20 and ratio and ratio > 1.30)
    return out


def flags(a, b, cal):
    f = {"empty": a["dur"] < .2 or not a["hyp"], "le3": a["frames"] <= 3, "cap": a["cap"],
         "ending": (not a["last_ok"]) and b["last_ok"], "repeat": a["rep"] - max(0, b["rep"]) >= 3,
         "duration": bool(b["act"] > 0 and b["dur"] > 0 and not (.70 <= a["act"] / b["act"] <= 1.30) and not (.70 <= a["dur"] / b["dur"] <= 1.30)),
         "per_rise": bool(cal and a["per"] is not None and b["per"] is not None and a["per"] - b["per"] >= .20)}
    fb = {"empty": b["dur"] < .2 or not b["hyp"], "le3": b["frames"] <= 3, "cap": b["cap"]}
    return {x for x, v in f.items() if v and not fb.get(x, False)}


def net_harm(rows, seed=0, nb=2000):
    """rows (unit, cand_only, ref_only, group): net harm = P(cand-only severe) - P(ref-only severe); item-cluster bootstrap."""
    import random
    U = collections.defaultdict(list)
    for u, x, y, g in rows:
        U[u].append(x - y)
    keys = sorted(U)
    if not keys:
        return None
    m = lambda ks: sum(sum(U[k]) for k in ks) / max(1, sum(len(U[k]) for k in ks))
    rng = random.Random(seed); bs = sorted(m([rng.choice(keys) for _ in keys]) for _ in range(nb))
    return {"n": sum(len(v) for v in U.values()), "units": len(keys), "net_harm": round(m(keys), 4),
            "ci95": [round(bs[int(.025 * nb)], 4), round(bs[int(.975 * nb) - 1], 4)],
            "cand_only": sum(x for u, x, y, g in rows), "ref_only": sum(y for u, x, y, g in rows)}


sym = {}
recs = res["records"]
key = lambda r: (r["role"], r["filename"], r["seed"], r.get("voice_cond", "host"))
by = collections.defaultdict(dict)
for r in recs:
    by[key(r)][r["model"]] = r
out = {"schema": "wk-triage/1", "gen": str(gd), "ref": RM, "rule": __doc__.split("usage")[0].strip(), "arms": {}, "listen": []}
for c in cands:
    ucnt = collections.Counter(); cnt = collections.Counter(); cnt_cal = collections.Counter(); n = n_cal = 0; worst = []; lang = collections.defaultdict(collections.Counter)
    for k, d in by.items():
        if c not in d:
            continue
        REF = ref_of(d[c])
        if REF not in d or REF == c:
            continue
        a, b = info(d[c]), info(d[REF]); L = d[c]["language"]; cal = bool(valid.get(L))
        only = flags(a, b, cal); back = flags(b, a, cal); cu = cues(a, b)
        for x_, v_ in cu.items():
            if v_:
                ucnt[x_] += 1
        sym.setdefault(c, []).append((k[1], bool(only), bool(back), "replay" if k[0] == "eval_replay" else L))
        n += 1; n_cal += cal; lang[L]["n"] += 1
        for x in only:
            cnt[x] += 1; lang[L][x] += 1
            if cal:
                cnt_cal[x] += 1
        if any(cu.values()) and not only:
            out["listen"].append({"arm": c, "role": k[0], "filename": k[1], "seed": k[2], "language": L, "flags": [], "uncalibrated_cues": sorted(x_ for x_, v_ in cu.items() if v_),
                                  "file": d[c]["file"], "file_ref": d[REF]["file"], "ref": REF})
        if only:
            cnt["any"] += 1; lang[L]["any"] += 1; cnt_cal["any"] += cal
            item = {"arm": c, "role": k[0], "filename": k[1], "seed": k[2], "language": L, "flags": sorted(only),
                    "per": a["per"], "per_ref": b["per"], "dur": round(a["dur"], 2), "dur_ref": round(b["dur"], 2),
                    "act_ratio": round(a["act"] / b["act"], 3) if b["act"] else None, "extra_repeats": a["rep"] - max(0, b["rep"]),
                    "file": d[c]["file"], "file_ref": d[REF]["file"], "ref": REF, "calibrated": cal,
                    "uncalibrated_cues": sorted(x_ for x_, v_ in cu.items() if v_)}
            worst.append(item); out["listen"].append(item)
    worst.sort(key=lambda x: (-len(x["flags"]), -(x["per"] or 0) + (x["per_ref"] or 0)))
    out["arms"][c] = {"n_pairs": n, "n_calibrated": n_cal, "candidate_only": dict(cnt), "candidate_only_calibrated": dict(cnt_cal),
                      "rate_any": round(cnt["any"] / n, 4) if n else None, "worst": worst[:10],
                      "per_language": {L: dict(v) for L, v in sorted(lang.items())},
                      "uncalibrated_cues_candidate_only": dict(ucnt), "uncalibrated_note": "repetition_check candidate cues: UNCALIBRATED triage signals, never a verdict",
                      "net_harm": {g: net_harm([r for r in sym.get(c, []) if g == "all" or r[3] == g]) for g in ["all"] + sorted({r[3] for r in sym.get(c, [])})},
                      "harm_rule": "supported endpoint: upper 95 of net harm <= +.05"}
# named stress keys: every arm per (filename, seed)
st = collections.defaultdict(dict)
for r in recs:
    if r["role"] == "eval_replay" and r["filename"] in STRESS_KEYS:
        a = info(r)
        st[f"{r['filename']}|s{r['seed']}"][r["model"]] = {"dur": round(a["dur"], 2), "frames": a["frames"], "per": None if a["per"] is None else round(a["per"], 3),
                                                            "extra_repeats_vs_ref_text": a["rep"], "last_ok": a["last_ok"], "cap": a["cap"],
                                                            "act_s": round(a["act"], 2), "loop_score": a["loop"], "stationary_share": a["stat"],
                                                            "vowel_run_excess": a["vrx"], "gram4_excess": a["g4"]}
out["stress"] = st
json.dump(out, open(outp, "w"), indent=1, ensure_ascii=False)
for c, v in out["arms"].items():
    print(c, "pairs", v["n_pairs"], "cand-only", v["candidate_only"], "rate_any", v["rate_any"], "net_harm", json.dumps(v["net_harm"]))
for k, v in st.items():
    print(k, json.dumps({m: (x["dur"], x["per"], x["extra_repeats_vs_ref_text"]) for m, x in v.items()}))
print("TRIAGE_DONE")
