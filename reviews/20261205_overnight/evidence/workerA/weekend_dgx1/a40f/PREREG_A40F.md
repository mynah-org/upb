# A40 / A40F — pre-registered 2026-12-04 23:10 UTC, before the A31F result and before any A40F training

## A40 (matched N15 control) — resolved without new GPU
N15 (1,500-step neutral on run/kab1b, CC2 recorded seed/settings) was already trained and evaluated before the plan started
(queue 20:44-21:21 UTC). Readout regression/night/VI_B_CC2.txt (rerun 21:3x UTC after the vib_eval.sh harness fix):
CC2 − N15 host d +.061 [−.041, .17] (< .10, lower ≤ 0) and CC2 fails the donor floor (Kabyle-voice .52 × K1).
A40 verdict: NOT MET -> the CC encoder branch stays HELD for Saturday review; A40F applies ("CC2 fails the floor").

## A40F — strongest completed mechanism + matched comparator, 1,500 steps, training seed 20261203 (cap 1.2 GPU-h)
The only mechanism with a supported partial signal tonight is target-voice-drop (VD: host +.071 [.02, .134] vs K1 with the
donor floor met, VI-B). Branch chosen mechanically from the A31F readout (a31f/A31F.json), fixed now:
- **A40F-mix** if A31F verdict PASS, or A31F host d−b lower 95 % > 0: replicate on the mixed-donor plan (weekend/donor/u7_b):
  neutral = train_r1.py, arm d = train_vi.py --target-voice-drop .5, both seed 20261203, 1,500 steps; eval = A31F/A10 panels
  (U7S2 s11/12, strict host panel s11+s12, preservation), contrast d − neutral, same A31 rule.
- **A40F-single** otherwise: the same-dose dropout/neutral pair on the single-donor plan (run/kab1b; vib_train.sh VD with
  STEPS=1500 and N15, both seed 20261203), evaluated with vib_eval.sh (H1KV-x host/Kabyle-voice, KR4 access, preservation),
  summary vib_summary.py with VIB_REF VD=N15. Same A31 absolute rule: host Δd(VD − N15) ≥ .10 with lower > 0, donor
  (Kabyle-voice d) ≥ .30 and ≥ 90 % of N15, plain FA upper increase ≤ .05, preservation PRESERVED. This also supplies the
  single-donor cell needed to read A31F as a donor × dropout interaction (descriptive only, different panels).
If the pair plus evaluation would exceed the remaining A40F cap, evaluate the existing arms at generation seed 12 instead and
mark the training-seed replication pending. Verdicts PASS / FAIL / INCONCLUSIVE recorded distinctly.

## Amendment 2026-12-05 00:45 UTC (before the A31F readout; coordinator instruction: no idle GPU)
The GPU must not wait on CPU readouts. A40F-train-n (N15, run/kab1b, seed 20261203, 1,500 steps) is queued now as the plans
default comparator; it is needed in A40F-single and is an extra independent control in A40F-mix. The branch rule above is
unchanged and is applied as soon as a31f/A31F.json exists; the second arm is queued then.
