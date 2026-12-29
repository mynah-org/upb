#!/usr/bin/env python3
"""Silence-prior local quantification (Mac-only, stdlib only).

Inputs (all local, read-only):
  - reviews/20261227_gallery_lan/evidence/diag_base78.jsonl (78 rows)
  - ~/Downloads/UPB_diagnostics_internal_20261227/manifest.json (12 rows)
  - reviews/20261229_night/stage0/c2_battery.json (A0/A1, 188 gens each)
  - reviews/20261229_night/stage0/C2POOL_RECEIPT.md numbers (hard-coded, cited)

Outputs printed numbers with denominators. Nothing here loads a model
or touches audio waveforms; durations come from JSON measures.
Frame rate: Mimi latents at 12.5 fps (0.08 s/frame), per
upbn/progress_labels.py and build_c2_pool.py t0=ceil(end_s/0.08).
"""
import json, math, random, statistics
from collections import Counter, defaultdict
from pathlib import Path

FPS = 12.5
FRAME_S = 0.08

def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)

def summ(name, xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        print(f"{name}: n=0")
        return
    print(f"{name}: n={len(xs)} min={min(xs):.3f} p25={q(xs,0.25):.3f} "
          f"median={statistics.median(xs):.3f} mean={statistics.mean(xs):.3f} "
          f"p75={q(xs,0.75):.3f} p90={q(xs,0.90):.3f} max={max(xs):.3f}")

def frac_gt(xs, thr):
    xs = list(xs)
    return f"{sum(1 for x in xs if x > thr)}/{len(xs)} = {sum(1 for x in xs if x > thr)/len(xs):.1%}" if xs else "n=0"

print("=" * 72)
print("A. diag_base78 panel references (FALLBACK instrument, NOT STIT)")
print("   trail_s = duration_s - lead_s - span_s by construction.")
print("   These are panel human references, NOT proven training targets.")
print("=" * 72)
rows = [json.loads(l) for l in open("reviews/20261227_gallery_lan/evidence/diag_base78.jsonl") if l.strip()]
print(f"rows={len(rows)} langs={dict(Counter(r['language'] for r in rows))}")
ref_trail = [r["reference"]["trail_s"] for r in rows]
ref_lead = [r["reference"]["lead_s"] for r in rows]
ref_dur = [r["reference"]["duration_s"] for r in rows]
ref_span = [r["reference"]["span_s"] for r in rows]
gen_trail = [r["generated"]["trail_s"] for r in rows]
gen_lead = [r["generated"]["lead_s"] for r in rows]
summ("ref trail_s", ref_trail)
summ("ref lead_s", ref_lead)
summ("ref duration_s", ref_dur)
summ("ref span_s", ref_span)
summ("gen trail_s (fallback)", gen_trail)
summ("gen lead_s (fallback)", gen_lead)
for thr in (0.25, 0.5, 1.0, 2.0):
    print(f"ref trail>{thr}s: {frac_gt(ref_trail, thr)}")
for thr in (0.25, 0.5, 1.0):
    print(f"ref lead>{thr}s: {frac_gt(ref_lead, thr)}")
# trail frames at 12.5 fps and share of utterance frames that are trailing silence
tf = [t / FRAME_S for t in ref_trail]
summ("ref trail frames (trail/0.08)", tf)
shares = [t / d if d > 0 else 0 for t, d in zip(ref_trail, ref_dur)]
summ("ref trail/duration share", shares)
# per-language ref trail median + duration median
by = defaultdict(list)
byd = defaultdict(list)
for r in rows:
    by[r["language"]].append(r["reference"]["trail_s"])
    byd[r["language"]].append(r["reference"]["duration_s"])
for lang in sorted(by):
    print(f"  {lang}: n={len(by[lang])} ref_trail median={statistics.median(by[lang]):.3f} "
          f"mean={statistics.mean(by[lang]):.3f} max={max(by[lang]):.3f} | ref_dur median={statistics.median(byd[lang]):.2f} max={max(byd[lang]):.2f}")
# Italian reference durations: capped/selected?
it_durs = sorted(r["reference"]["duration_s"] for r in rows if r["language"] == "it")
print(f"it ref durations (n={len(it_durs)}): {[round(x,2) for x in it_durs]}")

print()
print("=" * 72)
print("B. Diagnostic pack manifest (12 rows, fallback diagnostics_internal)")
print("=" * 72)
man = json.load(open(Path.home() / "Downloads/UPB_diagnostics_internal_20261227/manifest.json"))
mrows = man["rows"]
print(f"rows={len(mrows)} langs={dict(Counter(r['language'] for r in mrows))}")
ptrail = [r["measures"]["diagnostics_internal"]["reference"]["trail_s"] for r in mrows]
plead = [r["measures"]["diagnostics_internal"]["reference"]["lead_s"] for r in mrows]
pdur = [r["measures"]["diagnostics_internal"]["reference"]["duration_s"] for r in mrows]
gtrail = [r["measures"]["diagnostics_internal"]["generated"]["trail_s"] for r in mrows]
summ("pack ref trail_s", ptrail)
summ("pack ref lead_s", plead)
summ("pack gen trail_s", gtrail)
for thr in (0.25, 0.5, 1.0):
    print(f"pack ref trail>{thr}s: {frac_gt(ptrail, thr)}")
# qc instrument disagreement on same rows (reference.qc.trail_s_est)
qc_trail = [r["reference"]["qc"]["trail_s_est"] for r in mrows]
summ("pack ref qc trail_s_est (different instrument)", qc_trail)
diffs = [abs(a - b) for a, b in zip(ptrail, qc_trail)]
summ("|diag trail - qc trail|", diffs)

print()
print("=" * 72)
print("C. c2_battery GENERATED trails (STIT speech_bounds measure)")
print("   Generations from D3A3000 parent (+C2 heads A1). NOT training targets.")
print("=" * 72)
bat = json.load(open("reviews/20261229_night/stage0/c2_battery.json"))
for arm in ("A0", "A1"):
    arows = bat["arms"][arm]["rows"]
    tr = [r["trail_s"] for r in arows]
    ld = [r["lead_s"] for r in arows]
    du = [r["duration_s"] for r in arows]
    summ(f"{arm} gen trail_s", tr)
    summ(f"{arm} gen lead_s", ld)
    summ(f"{arm} gen duration_s", du)
    for thr in (0.25, 0.5, 1.0, 2.0):
        print(f"  {arm} trail>{thr}s: {frac_gt(tr, thr)}")
    print(f"  {arm} capped_trace: {sum(1 for r in arows if r['capped_trace'])}/{len(arows)} "
          f"(trace_frames max={max(r['trace_frames'] for r in arows)})")
    # trail frames implied
    summ(f"{arm} gen trail frames", [t / FRAME_S for t in tr])
# reference durations deduped by filename (panel items)
seen = {}
for r in bat["arms"]["A0"]["rows"]:
    seen[r["filename"]] = (r["language"], r["ref_duration_s"])
print(f"unique battery items={len(seen)}")
byl = defaultdict(list)
for lang, d in seen.values():
    byl[lang].append(d)
for lang in sorted(byl):
    print(f"  battery ref {lang}: n_items={len(byl[lang])} median={statistics.median(byl[lang]):.2f} "
          f"min={min(byl[lang]):.2f} max={max(byl[lang]):.2f}")

print()
print("=" * 72)
print("D. EOS prevalence + padding (code-derived, durations empirical)")
print("   collate: t_max = max_n + 1 (one terminal EOS slot).")
print("   native_loss: per row positives=1 (t=n), negatives=n (t=0..n-1),")
print("   shifted excludes padding beyond first EOS slot. Pooled")
print("   prevalence = rows / sum(n_i + 1). n_i from durations:")
print("   n = round(duration_s * 12.5) (Mimi framing; +-1 tolerance).")
print("=" * 72)
for label, durs in (("diag78 references", ref_dur),
                    ("diag78 generated", [r["generated"]["duration_s"] for r in rows]),
                    ("c2 battery refs (deduped)", [d for _, d in seen.values()])):
    ns = [round(d * FPS) for d in durs]
    pos, tot = len(ns), sum(n + 1 for n in ns)
    print(f"{label}: n_rows={len(ns)} median_n={statistics.median(ns):.0f} "
          f"EOS prevalence={pos}/{tot} = {pos/tot:.2%} (1:{tot/pos:.1f})")
    # per-row ratio distribution
    summ(f"  per-row (n+1) denom [{label}]", [n + 1 for n in ns])
# Simulated batch padding from diag78 reference n distribution (seeded).
# Padding slots beyond each row's n (including EOS slot counted separately):
# pad_frac_i = (t_max - n_i) / t_max where t_max = max_n+1; of the padded
# region exactly 1 slot/row is the EOS slot, rest is masked padding.
rng = random.Random(20261229)
ns_ref = [round(d * FPS) for d in ref_dur]
for B in (8, 16):
    trials = 20000
    pad_sum, eos_sum = 0.0, 0.0
    for _ in range(trials):
        batch = [rng.choice(ns_ref) for _ in range(B)]
        tmax = max(batch) + 1
        pad_sum += sum(tmax - n for n in batch) / (B * tmax)
        eos_sum += B / (B * tmax)
    print(f"SIMULATED padding (B={B}, {trials} batches from diag78 ref durations): "
          f"mean masked-padding fraction={pad_sum/trials:.2%}, mean EOS-slot fraction={eos_sum/trials:.2%}")

print()
print("=" * 72)
print("E. Frame rounding at 12.5 fps + D1 retrim counterfactual")
print("   build_c2_pool: t0 = ceil(speech_end/0.08); done[t]=1 iff t>=t0.")
print("   speech_end_est here = duration - trail (fallback instrument).")
print("   Overshoot = ceil(end/0.08)*0.08 - end in [0, 0.08).")
print("=" * 72)
ends = [d - t for d, t in zip(ref_dur, ref_trail)]
over = [math.ceil(e / FRAME_S) * FRAME_S - e for e in ends]
summ("ceil overshoot s (diag78 refs)", over)
print(f"overshoot mean={statistics.mean(over):.4f}s (uniform expectation 0.040s); "
      f"frac exactly 0: {sum(1 for x in over if x < 1e-9)}/{len(over)}")
# Counterfactual: apply D1 rule (trail>0.25 -> trail'=0.10) to diag78 refs,
# predict acoustic_done positives = ceil(dur'/0.08) - ceil(end/0.08).
def done_pred(dur, trail):
    end = dur - trail
    t2 = 0.10 if trail > 0.25 else trail
    dur2 = end + t2
    return math.ceil(dur2 / FRAME_S) - math.ceil(end / FRAME_S)
pred_after = [done_pred(d, t) for d, t in zip(ref_dur, ref_trail)]
pred_before = [done_pred(d, t) if False else (math.ceil(d / FRAME_S) - math.ceil((d - t) / FRAME_S)) for d, t in zip(ref_dur, ref_trail)]
summ("done positives BEFORE D1 rule (diag78 refs)", pred_before)
summ("done positives AFTER D1 rule (diag78 refs)", pred_after)
print(f"rows with trail>0.25s retrimmed under counterfactual: {sum(1 for t in ref_trail if t > 0.25)}/{len(ref_trail)}")
print(f"pred_after mean={statistics.mean(pred_after):.2f} median={statistics.median(pred_after):.1f} "
      f"frac>=1: {sum(1 for x in pred_after if x >= 1)}/{len(pred_after)}")
# Same for pack references (n=12)
pred_pack = []
for d, t in zip(pdur, ptrail):
    end = d - t
    t2 = 0.10 if t > 0.25 else t
    pred_pack.append(math.ceil((end + t2) / FRAME_S) - math.ceil(end / FRAME_S))
summ("done positives AFTER D1 (pack refs n=12)", pred_pack)

print()
print("=" * 72)
print("F. C2POOL_RECEIPT arithmetic (quoted receipt numbers)")
print("=" * 72)
print("attempted=7021 kept=5323 (donor 2541/4000, replay 2782/3021)")
print(f"kept rate={5323/7021:.1%}; trimmed_tail=1281: of kept={1281/5323:.1%}, of attempted={1281/7021:.1%}")
print("acoustic_done: donor mean 1.59 median 2.0, 94.1%>=1 (n=2541 kept);")
print("               replay mean 1.69 median 2.0, 96.4%>=1 (n=2782 kept)")
print(f"implied mean trail after D1: donor ~{1.59*0.08:.3f}s, replay ~{1.69*0.08:.3f}s (+-1 frame rounding)")
print("NOTE: trimmed_tail denominator (kept vs attempted) is ambiguous in the")
print("receipt prose; builder increments before later rejects, so 1281 counts")
print("rows trimmed at encode time, some of which were later rejected.")
print("Bounds: 1281/7021=18.2% <= trimmed share of attempts; of kept <=24.1% if")
print("no trimmed row was later rejected. Exact kept-trimmed count is LAN-only.")
