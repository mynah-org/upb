#!/usr/bin/env python3
"""EXPLORATORY (not preregistered) duration decomposition of the G2PMT readout for yo (and sw, am): OLD vs NEW, BASE as
reference. The preregistered READOUT.json DECISION FAIL (yo median NEW/OLD duration ratio .865 < .90) stands unchanged.
CPU only. STIT first: speech bounds = stit.speech_bounds/0 (986d853, the vendored copy in
regression/alpha_listen_20261204/auto_eval/scripts, energy ESTIMATES); recogniser text = the readout's own OmniASR
hypotheses (orthographic, per row in report.json); EOS = the run's own per-frame EOS logits (eos_logits.json).
Per clip and in aggregate (sentence-cluster bootstrap, 2,000 draws, seed 20261204, all seeds / voices of a sentence
together) of NEW - OLD (and BASE - OLD):
 a) total output duration; b) effective speech (speech_bounds start..end), lead, trail, internal pauses (runs >= 100 ms of
 non-speech frames inside the span, same thresholds); c) recogniser word deletions vs the reference, by position (first /
 middle / last third of the reference words); d) EOS: early stop = last reference word deleted, late stop / continuation =
 recognised words after the last matched reference word, EOS frame (first logit > threshold) vs frames; e) label length:
 symbols (IPA characters excluding spaces / stress marks) and phones (base letters + attached diacritics / length / tie)
 of the NEW labels (eval_inputs/ipa_map_NEW.json) and the OLD labels (OLD_IPA.json, to_ipa with the OLD path), per word;
 f) local timing: label phones per second of effective speech; per-segment-class durations NOT MEASURED (no alignment).
usage: g2pmt_decomp.py EVAL_DIR OLD_IPA.json NEW_IPA_MAP.json OUT_PREFIX"""
import collections, json, random, statistics, sys, unicodedata, re
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/alpha_listen_20261204/auto_eval/scripts"))
import speech_bounds_986d853 as SB  # noqa: E402

EV, old_ipa_p, new_map_p, outp = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
LANGS = ("yo", "sw", "am"); ARMS = ("BASE", "OLD", "NEW")
OLD_IPA = json.load(open(old_ipa_p)); NEW_MAP = json.load(open(new_map_p))
MOD = set("ːˑʰʲʷˤ̃ʼ͡˥˦˧˨˩")  # tone letters attach to the preceding segment
def phones(ipa):
    out, cur = [], ""
    for ch in unicodedata.normalize("NFC", ipa.replace("ˈ", "").replace("ˌ", "")):
        if ch.isspace() or ch in ".,;:!?¿¡\"'()[]-":
            if cur: out.append(cur)
            cur = ""; continue
        if unicodedata.combining(ch) or ch in MOD or cur.endswith("͡"):
            cur += ch
        else:
            if cur: out.append(cur)
            cur = ch
    if cur: out.append(cur)
    return out
symbols = lambda ipa: sum(1 for ch in unicodedata.normalize("NFC", ipa) if not ch.isspace() and ch not in "ˈˌ.,;:!?")
def norm_words(t):
    t = unicodedata.normalize("NFD", t.lower()); t = "".join(c for c in t if not unicodedata.combining(c))
    return [w for w in re.sub(r"[^\w\s]", " ", t).split() if w]
def align(ref, hyp):
    n, m = len(ref), len(hyp); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1)); i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", i - 1, None)); i -= 1
        else:
            ops.append(("ins", None, j - 1)); j -= 1
    return ops[::-1]
def pauses(x, sr):
    c = SB.config(); e = SB.frame_levels(x, sr, c.get("frame_s", .02))
    if len(e) == 0: return 0.0
    peak, noise = np.percentile(e, 99), np.percentile(e, 10)
    cand = e > max(noise + c.get("noise_margin_db", 10.0), peak - c.get("rel_range_db", 35.0))
    idx = np.nonzero(cand)[0]
    if len(idx) == 0: return 0.0
    inner = ~cand[idx[0]: idx[-1] + 1]; tot, run = 0, 0
    for v in list(inner) + [False]:
        if v: run += 1
        else:
            if run >= 5: tot += run
            run = 0
    return tot * c.get("frame_s", .02)

rows = {}
for arm in ARMS:
    for rep in sorted((EV / arm).glob("*/report.json")):
        cell = rep.parent.name; seed = cell.rsplit("_s", 1)[-1]
        eos = {}
        for ef in rep.parent.glob("wav/*/eos_logits.json"):
            j = json.load(open(ef)); thr = j.get("threshold", -1.0)
            for L, vv in j.get("logits", {}).items():
                for voice, items in vv.items():
                    for i, lg in items.items():
                        eos[(L, voice, int(i))] = {"frames": len(lg), "first_cross": next((k for k, v in enumerate(lg) if v > thr), None)}
        for r in json.load(open(rep))["rows"]:
            if r["lang"] not in LANGS: continue
            wav = rep.parent / "wav" / r["tag"] / r["lang"] / f"{r['i']}.{r['voice']}.wav"
            rows[(arm, r["lang"], seed, r["i"], r["voice"])] = {**r, "wav": str(wav), "eos": eos.get((r["lang"], r["voice"], r["i"]))}
per_clip, agg = [], {}
for (arm, L, seed, i, voice), r in sorted(rows.items()):
    rec = {"arm": arm, "lang": L, "seed": seed, "i": i, "voice": voice, "sentence": r["ref"][:80]}
    if Path(r["wav"]).exists():
        x, sr = sf.read(r["wav"], dtype="float64", always_2d=True); x = x.mean(1)
        b = SB.measure(x, sr)
        rec.update(total_s=round(len(x) / sr, 3), speech_s=b.get("effective_speech_s_est"), lead_s=b.get("lead_s_est"), trail_s=b.get("trail_s_est"),
                   pause_s=round(pauses(x, sr), 3), speech_found=b.get("speech_found"))
    else:
        rec.update(total_s=None, missing_wav=True)
    ref, hyp = norm_words(r["ref"]), norm_words(r.get("hyp") or "")
    ops = align(ref, hyp); n = max(1, len(ref))
    dels = [o[1] for o in ops if o[0] == "del"]
    rec.update(ref_words=len(ref), hyp_words=len(hyp), del_start=sum(1 for d in dels if d < n / 3), del_mid=sum(1 for d in dels if n / 3 <= d < 2 * n / 3),
               del_end=sum(1 for d in dels if d >= 2 * n / 3), last_ref_deleted=bool(ref) and (len(ref) - 1) in dels)
    last_ok = max((k for k, o in enumerate(ops) if o[0] in ("ok", "sub")), default=-1)
    rec["words_after_last_ref"] = sum(1 for o in ops[last_ok + 1:] if o[0] == "ins") if ops else 0
    rec["cer"] = r.get("cer")
    if r.get("eos"):
        rec.update(eos_frames=r["eos"]["frames"], eos_first_cross=r["eos"]["first_cross"])
    lab = NEW_MAP.get(L, {}).get(r["ref"]) if arm == "NEW" else OLD_IPA.get(L, {}).get(r["ref"])
    if lab is None and arm == "BASE":
        lab = OLD_IPA.get(L, {}).get(r["ref"])
    if lab:
        ph = phones(lab); rec.update(label_symbols=symbols(lab), label_phones=len(ph), label_words=len(lab.split()),
                                    phones_per_s=round(len(ph) / rec["speech_s"], 3) if rec.get("speech_s") else None)
    else:
        rec.update(label_symbols=None, label_phones=None)
    per_clip.append(rec)
P = {(c["arm"], c["lang"], c["seed"], c["i"], c["voice"]): c for c in per_clip}
def boot(pairs, f, nb=2000):
    by = collections.defaultdict(list)
    for s, v in pairs: by[s].append(v)
    ks = sorted(by)
    if not ks: return None
    mean = lambda kk: statistics.fmean(v for k in kk for v in by[k])
    rng = random.Random(20261204); bs = sorted(mean([rng.choice(ks) for _ in ks]) for _ in range(nb))
    return {"mean": round(mean(ks), 4), "ci95": [round(bs[int(.025 * nb)], 4), round(bs[int(.975 * nb) - 1], 4)], "n": sum(len(v) for v in by.values()), "sentences": len(ks)}
Q = ["total_s", "speech_s", "lead_s", "trail_s", "pause_s", "del_start", "del_mid", "del_end", "words_after_last_ref", "label_symbols", "label_phones", "phones_per_s", "cer"]
for L in LANGS:
    agg[L] = {"means": {}, "new_minus_old": {}, "base_minus_old": {}, "log_ratio_new_old": {}}
    for arm in ARMS:
        cl = [c for c in per_clip if c["arm"] == arm and c["lang"] == L]
        agg[L]["means"][arm] = {q: (round(statistics.fmean([c[q] for c in cl if c.get(q) is not None]), 4) if any(c.get(q) is not None for c in cl) else None) for q in Q}
        agg[L]["means"][arm].update(n=len(cl), last_ref_deleted=sum(bool(c.get("last_ref_deleted")) for c in cl),
                                    continuation_ge2=sum((c.get("words_after_last_ref") or 0) >= 2 for c in cl))
    for other, key in (("NEW", "new_minus_old"), ("BASE", "base_minus_old")):
        for q in Q:
            pairs = [(k[3] if False else P[k]["sentence"], P[(other,) + k[1:]][q] - P[k][q]) for k in P if k[0] == "OLD" and k[1] == L
                     and (other,) + k[1:] in P and P[k].get(q) is not None and P[(other,) + k[1:]].get(q) is not None]
            agg[L][key][q] = boot(pairs, None)
    for q in ("total_s", "speech_s", "label_phones", "label_symbols"):
        pairs = [(P[k]["sentence"], float(np.log(P[("NEW",) + k[1:]][q] / P[k][q]))) for k in P if k[0] == "OLD" and k[1] == L and ("NEW",) + k[1:] in P
                 and (P[k].get(q) or 0) > 0 and (P[("NEW",) + k[1:]].get(q) or 0) > 0]
        b = boot(pairs, None)
        if b:
            b["ratio_geomean"] = round(float(np.exp(b["mean"])), 4); b["ratio_ci95"] = [round(float(np.exp(v)), 4) for v in b["ci95"]]
        agg[L]["log_ratio_new_old"][q] = b
out = {"schema": "g2pmt-duration-decomposition/0 (EXPLORATORY)", "rule": __doc__.split("usage")[0].strip(), "preregistered_decision": "FAIL (unchanged)",
       "framing": "The matched 2k-step adaptation from Mixed23 (trained on the OLD labels) measures the compatibility of the new labels with the existing backbone, not the absolute linguistic quality of the v2 tables. Shorter does not mean worse.",
       "alignment": "NOT MEASURED (no forced alignment for these outputs)", "aggregate": agg, "per_clip": per_clip}
json.dump(out, open(outp + ".json", "w"), ensure_ascii=False, indent=1)
lines = [f"# G2PMT duration decomposition - EXPLORATORY ({', '.join(LANGS)}; OLD vs NEW, BASE reference)", "",
         "Preregistered readout unchanged: DECISION FAIL (yo median NEW/OLD duration ratio .865 < .90).", "", out["framing"], "",
         "Instruments: stit.speech_bounds/0 energy ESTIMATES (986d853 vendored), the readout's own OmniASR hypotheses (orthographic),",
         "the run's EOS logits; per-segment durations NOT MEASURED (no alignment). Intervals: sentence-cluster bootstrap 2,000, seed 20261204.", ""]
for L in LANGS:
    a = agg[L]; m = a["means"]; lines.append(f"## {L}")
    lines.append("| quantity | BASE | OLD | NEW | NEW - OLD [95 %] |"); lines.append("|---|---|---|---|---|")
    for q in Q:
        d = a["new_minus_old"].get(q)
        lines.append(f"| {q} | {m['BASE'].get(q)} | {m['OLD'].get(q)} | {m['NEW'].get(q)} | {d['mean'] if d else None} {d['ci95'] if d else ''} |")
    lines.append(f"| last reference word deleted (clips) | {m['BASE']['last_ref_deleted']} | {m['OLD']['last_ref_deleted']} | {m['NEW']['last_ref_deleted']} | |")
    lines.append(f"| >= 2 words after the last matched word (clips) | {m['BASE']['continuation_ge2']} | {m['OLD']['continuation_ge2']} | {m['NEW']['continuation_ge2']} | |")
    for q, b in a["log_ratio_new_old"].items():
        if b: lines.append(f"- NEW/OLD geometric-mean ratio of {q}: {b['ratio_geomean']} {b['ratio_ci95']} (n {b['n']}, {b['sentences']} sentences)")
    lines.append("")
open(outp + ".md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
