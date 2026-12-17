You are Neon High, independent scientific co-reviewer for the UPB project (one universal shared phonetic backbone). Read-only review: do NOT edit files, do NOT run commands, do NOT grant GO. Confirm in your first line: the END OF INPUT marker and the number of files you received.

CONTEXT: sequential acquisition DE->ES loses DE retention (paired ΔPER +0.037). Velocity distillation (parent-anchored instantaneous-velocity matching on replay rows, trainer r8) at λ=1 cuts the loss ~60% vs matched controls but fails §37 gates on CI margins. λ=2 stalls (paired λ2-λ1 +0.0007 ns). Seed-23 replicates vs-parent regression. Two zero-code variants are now running: unconditional-branch distill (null_prob=0.5) and +final-z anchor (w_z=0.5 calibrated). A selective-distillation design doc proposes next steps and holds ARCH-03 soft preconditioning behind Rule-2 conditions (audited 0/4 met).

QUESTIONS:
Q1. Is the dose-response interpretation (λ=1 operating point, saturation by λ=2 with partial feedback) sound given weighted ratios ~0.9% (λ1) and 1.43x scaling (λ2)? What alternative mechanisms explain stall + ES margin erosion at λ=2?
Q2. Rank the remaining levers by expected information: null-branch distill, final-z anchor, DE-rows-only anchoring (acquire3-only change), two-phase acquire-then-consolidate, hidden-state distillation (new trainer revision + capture hooks), ARCH-03 preconditioning. Which single screen, if any, should fire next under each NULL/Z outcome branch?
Q3. Is holding a third cumulative acquisition (DE->ES->PT) until a λ point passes §37 DE/ES gates the right gate discipline, or should compounding be tested now with the best available recipe (λ=1 distill) as a control arm?
Q4. PV caps: valid-only caps pass at λ=2 (2) but fail at λ=1 s23 (9 vs parent 0). Is caps-as-veto-on-escalation-only the right role, or should PV caps block the cumulative chain regardless?
Q5. Any flaw in the evidence chain (paired panels n=100, ç cell one-token margins, telemetry 20-row aggregation) that changes the decisions above?

Classify measured facts vs hypotheses. End with a clear verdict per question and one recommended next screen.


===== FILE: reviews/20261217_seqdist/REPORT.md =====
# SEQDIST-S11 velocity-distillation screen — paired readout (2026-12-17)

CPU-only readout of the r8 velocity-distillation SEQ screen on dgx. All numbers below were
recomputed from the artifacts on dgx (`~/upb-runtime/exp/nc1/...`); preliminary unpaired
numbers supplied in the tasking were treated as unverified and re-derived. No GPU job was
queued; no worker artifact was modified (analysis ran from a scratch dir
`/tmp/seqdist_readout/` on dgx, all Python via `$UPB_STAGE/cpu.sh` after
`cd ~/upb && . standalone/env.sh`). This report + `analyze_seqdist.py` + CSV/JSON outputs
live in `reviews/20261217_seqdist/`.

**Status: PROVISIONAL** (single seed s11 screen; the ç|x exporter/calibration chain is the
provisional one of `reviews/20261217_contrasts/REPORT.md` §1 — unit-tested, not yet
independent-reviewed; see §6).

## Arm identity (verified from train config.json, not assumed)

| arm | parent | donor | replay | anchors | steps/seed |
|---|---|---|---|---|---|
| SEQDIST-S11 | DEACQ-S11 ckpt500, EMA (sha `540bfcdb…`) | ES R1, share 0.25 | `seqrep_replay/replay_mixed.jsonl` (2099 rows; includes DE capability rows) | vel λ=1.0, null_prob 0.0; eos λ=0.01; z 0 | 500 / s11 |
| SEQREP-S11 (control) | same | same | same manifest | eos 0.0, z 0, vel absent (pre-r8 = off) | 500 / s11 |
| SEQANCH-S11 (extra) | same | same | same manifest | eos λ=0.01 only, vel absent | 500 / s11 |
| SEQDEESR-S11 (SEQ control, §34) | same | same | r9pool7s (DE share 0%) | none | 500 / s11 |

SEQDIST vs SEQANCH therefore isolates the velocity term (both carry eos 0.01 + identical
replay/donor/parent/seed); SEQDIST vs SEQREP measures vel+eos jointly. SEQANCH was not in
the tasking list but its DE/ES/PV generations exist on dgx, so it is reported as an
explicitly-labelled extra control.

Checkpoint: `SEQDIST-S11/train/checkpoint_000500.pt` present; gens scored at EMA 500 for
DE (`gen_de500`), ES (`gen_es500`), PV (`gen_pv` — note: the directory is `gen_pv`, not
`gen_pv500` as the tasking states). All recognition readouts below are `upb_true_cfg2`,
seed 11 for DE/ES panels; the PV panel carries generation seeds 11+29 over 12 sentences
per language (rw: 10 sentences), i.e. 188 items / 94 sentence-units.

## Verdict summary (§37 gates, seed-11 screen)

| gate | criterion | SEQDIST result | verdict | evidence |
|---|---|---|---|---|
| DE retention ΔPER (mean-utt, paired vs parent) | point ≤ +0.015 **and** CI-upper ≤ +0.020 | +0.0144 [+0.0051, +0.0237] (STIT paired, 100/100 units) | **FAIL** (point clause passes, CI-upper clause fails) | MEASURED |
| ç recall / x FA (QUOTABLE cell) | recall ≥ 0.95, FA ≤ 0.05 | recall 216/226 = 0.9558; x FA 3/70 = 0.0429 | **PASS** (tight margins: §6) | MEASURED |
| ES PER | ≤ 0.095 | pooled 0.0883, mean-utt 0.0910 (100 items, caps 0) | **PASS** | MEASURED |
| PV macro (valid langs, paired vs parent) | CI-upper ≤ +0.020 | +0.0145, CI-upper +0.0287 (STIT ALL_CALIBRATED) / +0.0278 stratified macro bootstrap | **FAIL** | MEASURED |
| PV caps | ≤ 3 | valid-only 4/120 items; all-lang 15/188 items | **FAIL** under either definition | MEASURED |

Overall screen verdict: **FAIL §37 at seed 11** — velocity distillation cuts the SEQ DE
regression by roughly 60% and beats both matched controls (below), passes the ES and
ç|x gates, but does not bring DE retention CI, PV macro CI, or PV caps inside the §37
bounds. This is a NEGATIVE for the tested form only (λ_vel=1.0, null_prob=0, this
dose/recipe/seed), per AGENTS rule 1. Per §37 the s23 confirm seed runs only on pass,
so it is not triggered by this screen.

## 1. Paired DE readout (primary retention quantity)

Per-item PER = edits/ref_len; units = sentences (DE panel: 1 seed, 100 items = 100 units,
coverage 100/100 both sides, ref lists identical on all 100 — verified by per_decompose).
Primary CIs are the deployed STIT paired tool (`experiments/nc1/paired_recognition.py`,
percentile bootstrap over units, boot=10000, STIT pin `8b9631f`); my independent
stratified bootstrap (`analyze_seqdist.py`, seed 20261217, 20000 reps) agrees to ~0.0004.

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean | 95% CI (STIT) | sign p | units W/T/B | pooled PER cand/base | caps cand/base |
|---|---|---|---|---|---|---|---|---|
| SEQDIST vs DEACQ parent | 0.0979 | 0.0835 | **+0.0144** | [+0.0051, +0.0237] | 0.0031 | 60/9/31 | 0.0965 / 0.0790 | 8 / 3 |
| SEQDIST vs SEQREP | 0.0979 | 0.1205 | **−0.0226** | [−0.0335, −0.0122] | 3e-5 | 25/10/65 | 0.0965 / 0.1188 | 8 / 7 |
| SEQDIST vs SEQANCH (extra, isolates vel) | 0.0979 | 0.1196 | −0.0217 | [−0.0329, −0.0114] | 0.0013 | 29/11/60 | 0.0965 / 0.1161 | 8 / 9 |
| SEQDIST vs SEQ control (§34) | 0.0979 | 0.1207 | −0.0228 | [−0.0321, −0.0143] | 8e-5 | 26/10/64 | 0.0965 / 0.1186 | 8 / 5 |
| SEQREP vs parent (context) | 0.1205 | 0.0835 | +0.0369 | [+0.0249, +0.0497] | 1e-5 | 66/10/24 | 0.1188 / 0.0790 | 7 / 3 |
| SEQ control vs parent (context) | 0.1207 | 0.0835 | +0.0372 | [+0.0271, +0.0481] | 3e-8 | 73/7/20 | 0.1186 / 0.0790 | 5 / 3 |
| SEQANCH vs parent (context) | 0.1196 | 0.0835 | +0.0360 | [+0.0255, +0.0471] (own boot) | — | 69/9/22 | 0.1161 / 0.0790 | 9 / 3 |

Reading:
- The remaining DE regression vs parent is real but much smaller than SEQ/SEQREP/SEQANCH
  (+0.037/+0.037/+0.036): adding the velocity term on top of eos-anchor+capability-replay
  removes ~0.022 of the ~0.036 regression (≈60%). Evidence class: MEASURED for these
  paired deltas on this panel/seed. Attribution to λ_vel specifically rests on the
  SEQANCH matched triple (same parent/manifests/seed/steps, eos anchor in both) — still
  one seed, one panel.
- Gate arithmetic: point +0.0144 ≤ +0.015 passes by 0.0006; CI-upper +0.0237 > +0.020
  fails. The interval lies entirely above 0 (regression is not zero) and straddles both
  thresholds, so "true Δ ≤ 0.015" is neither established nor refuted — but the §37 gate
  as written (both clauses) is not met. Verdict FAIL (gate), MEASURED (delta).
- Caps on DE panel: SEQDIST 8/100 vs parent 3/100 (7 candidate-only, 2 baseline-only,
  1 both; STIT binary sign p=0.18 over units). SEQREP 7, SEQANCH 9, SEQ control 5 — the
  velocity arm does **not** improve DE caps vs controls despite the PER improvement.

## 2. ES acquisition gate

SEQDIST ES500: pooled PER **0.0883**, mean-utterance 0.0910, caps 0/100, status COMPLETE,
valid language (recognition agg on dgx). Both summaries ≤ 0.095 → **PASS** (MEASURED).
For context SEQREP/SEQANCH ES were not tasked; no ES paired contrast is claimed (no
calibrated ES cell; §31 ES cells rejected — contrasts REPORT §3).

## 3. PV panel (parent-language retention)

Valid languages (recognition `valid_languages`, identical in all arms): **cs, en, it, sw,
xh valid; hi, rw, yo invalid** (recogniser fails its real-speech floor there). Per-language
items 24 (12 sentences × seeds 11/29), rw 20 (10×2).

Per-language paired Δ (SEQDIST vs DEACQ parent, mean-utt; STIT t-intervals at 12 units):

| lang | valid | SEQDIST mean | parent mean | Δ | caps SD/parent (items) |
|---|---|---|---|---|---|
| cs | ✓ | 0.2245 | 0.2207 | +0.0038 | 0 / 0 |
| en | ✓ | 0.1898 | 0.1981 | −0.0083 | 2 / 0 |
| hi | ✗ | 0.5118 | 0.5063 | +0.0055 | 1 / 1 |
| it | ✓ | 0.1742 | 0.1655 | +0.0087 | 1 / 1 |
| rw | ✗ | 0.3409 | 0.3027 | +0.0382 | 0 / 0 |
| sw | ✓ | 0.3062 | 0.2783 | +0.0280 | 0 / 0 |
| xh | ✓ | 0.3898 | 0.3495 | +0.0403 | 1 / 0 |
| yo | ✗ | 0.4720 | 0.4743 | −0.0023 | 10 / 6 |

Macro over valid languages (unweighted mean of per-language paired Δ; valid languages all
have 12 units, so macro = pooled-valid point):
- vs parent: **+0.0145**, STIT ALL_CALIBRATED CI [+0.0015, +0.0287]; my stratified
  (within-language resampling) macro bootstrap CI [+0.0023, +0.0278]. CI-upper > +0.020
  either way → **FAIL** §37 PV-macro clause (MEASURED). The worsening is driven by xh
  (+0.040) and sw (+0.028); en improves.
- vs SEQREP: macro −0.0058 [−0.0173, +0.0057] pooled-valid STIT; stratified −0.0058
  [−0.0168, +0.0052] — SEQDIST PV is better than SEQREP but the interval includes 0.
- vs SEQANCH (extra): macro −0.0116 [−0.0232, −0.00002] STIT pooled-valid.
- vs SEQ control: macro −0.0102 [−0.0216, +0.0015].

Per-language paired Δ SEQDIST vs SEQREP (mean-utt; full CIs in `paired_pv.csv`):
cs +0.0068 (caps 0/0), en −0.0319 (2/2), it −0.0064 (1/0), sw −0.0093 (0/2),
xh +0.0118 (1/1) — valid langs; invalid reference: hi −0.0018 (1/1), rw −0.0315 (0/0),
yo +0.0205 (10/11). SEQREP unpaired pooled PERs: cs 0.2188, en 0.2229, hi 0.5137,
it 0.1802, rw 0.3669, sw 0.2899, xh 0.3490, yo 0.4515 (`unpaired.csv`).

Caps definition — which one matches the historical PV500 counts (measured discriminating
check): recomputing both definitions on dgx for arms with receipt-quoted counts gives
B3@500 quoted **10** → valid-only 10, all-lang 24; W2 quoted **2** → valid-only 2,
all-lang 10; SEQ (§34) quoted **7** → valid-only 7, all-lang 15. The historical PV500
caps numbers are therefore the **valid-only (calibrated-language) item counts**, not the
188-item totals. (The tasking's preliminary "15/188" uses the all-lang definition.)
SEQDIST caps: **valid-only 4** (en 2, it 1, xh 1; parent 1, SEQREP 5, SEQANCH 10, SEQ
control 7) and **all-lang 15** (yo 10, en 2, hi 1, it 1, xh 1; parent 8, SEQREP 17).
Against the §37 bound ≤3: FAIL under the historical (valid-only) definition by one item,
and FAIL under all-lang by a wide margin. Yo (invalid language) accounts for 10/15 of the
all-lang total in every arm and is excluded from the historical count for that reason.

## 4. Training telemetry (was λ_vel=1.0 materially active?)

`train_telemetry.jsonl` holds **20 aggregated rows only** (steps 1–10, then every 50 to
500) — per-step resolution between rows is NOT available. Definitions (objective3.py):
`anchor_vel` = per-dim MSE between student and frozen-parent instantaneous velocities on
replay rows (same units as native flow); `anchor_vel_ratio` = vel/flow;
`anchor_vel_weighted_ratio` = λ_vel·vel/flow (λ=1.0 ⇒ identical to ratio);
`anchor_vel_rel` = vel / mean(teacher vel²); `anchor_eos_ratio` =
anchor_eos/(eos_weight·eos) with trainer eos_weight=0.1; `anchor_eos_weighted_ratio` =
λ_eos·that.

SEQDIST trajectory (medians over steps ≥50, n=10 rows; early = steps ≤10):

| quantity | step1 | step10 | step50 | median ≥50 | step500 | max ≥50 |
|---|---|---|---|---|---|---|
| anchor_vel | 0 | 3.7e-5 | 0.00124 | 0.00272 | 0.00333 | 0.00425 (step400) |
| anchor_vel_weighted_ratio (=ratio, λ=1) | 0 | 0.00012 | 0.0040 | 0.0090 | 0.0111 | 0.0138 |
| anchor_vel_rel | 0 | 2.5e-5 | 0.00085 | 0.00181 | 0.00219 | 0.00290 |
| anchor_eos | 0 | 1.9e-4 | 0.0141 | 0.0588 | 0.0784 | 0.1071 (step250) |
| anchor_eos_weighted_ratio | 0 | 0.0093 | 0.514 | 1.185 | 1.426 | 5.517 (step450) |
| flow | 0.272 | 0.318 | 0.309 | ~0.30 | 0.301 | — |

Shape: both anchors start at exactly 0 (step 1 = parent, before any update — a built-in
sanity zero), grow roughly monotonically to step 50, then plateau with row-to-row jitter
(vel weighted ratio stays 0.004–0.014; eos weighted ratio is far noisier, 0.30–5.52,
because its denominator is the tiny weighted native EOS term).

Materiality vs flow loss (MEASURED, loss-magnitude only): the weighted velocity term is
λ·vel = vel ≈ 0.0027 median late-training vs flow ≈ 0.30 — i.e. **~0.9% of the flow loss**
(1.1% at step 500), and vel_rel ≈ 0.0018–0.0022 means the student/teacher velocity RMS
deviation is ~4–5% of teacher RMS. The eos anchor term λ_eos·anchor_eos ≈ 0.0006 median
late vs total ≈ 0.30 (~0.2%), but it is ~1.2× the weighted native EOS term
(0.1·eos ≈ 0.0005). So in loss-magnitude terms λ_vel=1.0 is a **small but non-zero**
regulariser (~1% of flow), not a dominant term; loss magnitude is not gradient magnitude,
and this report does not claim a gradient share (no per-term gradient norms in telemetry;
`grad_norm_backbone` is total-only). The paired outcome difference vs SEQANCH (§1) is
the evidence that the term had a material *effect* in this run, despite its ~1% loss
share — gradient-direction effects need not scale with loss share.

SEQREP telemetry comparison: SEQREP `train_telemetry.jsonl` is the pre-r8 schema — the
`anchor_vel*`/`anchor_eos*` keys are **absent entirely** (null in `telemetry_rows.csv`),
consistent with its config (eos 0.0, vel off). Its flow/total rows at steps 1–10 match
SEQDIST's to ~1e-6 (same seed/draws before the anchors bite), then diverge
slightly (e.g. step 200 total 0.2716 SEQREP vs 0.2740 SEQDIST, the gap being the anchor
terms). No SEQREP anchor trajectory exists to compare — stated, not imputed.

## 5. Error decomposition of the remaining DE regression (vs parent)

`per_decompose.py` (DP alignment, match>sub>del>ins tie preference; computed edits match
the scorer `edits` field on 100/100 items both systems; ref lists identical, ref_len
11,918 both). Scorer alphabet: ref ç is written `c` (226 tokens, x 70) — component (i)
uses {c,x} as in contrasts REPORT §7.

Pooled counts (SEQDIST vs parent; Δ +209 edits):
sub-other 691 vs 543 (**+148**), deletions 304 vs 241 (**+63**), sub-{c,x} 29 vs 9 (**+20**),
insertions 126 vs 148 (**−22**).

Mean-utterance Δ decomposition (total +0.01437):

| component | Δ mean-PER | share of Δ |
|---|---|---|
| (ii) other substitutions | +0.01127 | **78.4%** |
| (iii) deletions | +0.00467 | 32.5% |
| (i) subs with ref ∈ {c,x} | +0.00175 | 12.2% |
| (iv) insertions | −0.00332 | −23.1% |

Within (i): c→x within-pair subs 2 vs 1 (negligible); the increase is ref-c→other (21 vs 5)
and ref-x→other (6 vs 3). Within deletions: ref-c deletions 3 vs 2 (+1 del_ref_x in
parent); deletions inside cap items 44 (8 items) vs 15 (3 items). Read-out: the remaining
regression is still **diffuse other-substitutions + deletions**, only 12% at the ç/x
tokens themselves — the same qualitative shape as the SEQ control decomposition
(contrasts §7.2: other-subs 58.7%, del 22.8%), with insertions now improving. Alignment
tie ambiguity caveat as in contrasts §7 (totals exact; boundary attribution by convention).
Evidence: MEASURED (summary level; items carry ref/hyp lists, so this was computable —
no missing-alignment limitation).

Vs SEQREP (for reference): SEQDIST−SEQREP Δmean −0.0226 splits as other-subs −0.0122
(54%), ins −0.0056 (25%), del −0.0042 (19%), sub-{c,x} −0.0005 (2%) — the distillation
gain is also diffuse, not ç/x-specific. (`per_decompose_seqdist_vs_seqrep.json`.)

## 6. ç|x cell on SEQDIST DE generations

Probe chain (identical to contrasts REPORT §4/§7.1): `make_panels.py gen` joins the 100
SEQDIST DE wavs to `de_dose/eval_manifest.jsonl` (100/100 matched); `contrast_export.py
--pairs "ç:x" --condition generated --role generated` with the pinned recogniser
(xlsr-53 snapshot `2c733782…`, STIT pin `8b9631f`, neutral ç→x timing token) reads
**296/296 selected tokens (coverage 1.000)** — ç 226/226, x 70/70; 89/100 files carry a
ç/x token (11 eval texts have none), 0 abstentions (`gen_de_seqdist.summary.json`).

Tier used, stated exactly: the **real-speech calibration** `calib_de_cx.json`
(threshold −3.8497 on log max-posterior ç minus best-other, one-vs-rest; real→real
AUC 0.9562, validated) applied via `identity_calib.py apply --one-vs-rest`. This is the
rule whose transport to codec audio is certified **QUOTABLE** by the codec tier in
`calib/codec_compare_de_cx.json` (codec→codec AUC 0.9418/BA 0.9291; cross real-rule-on-
codec recall 0.9232, twin FA 0.0330, ΔFA −0.0045, coverage 0.9944). Sensitivity: applying
the codec-fitted threshold (−3.7168, `calib_codec_de_cx.json`) instead gives **identical
counts** (216/226, 3/70), so the verdict does not hinge on that choice.

| system | ç judged-positive (recall) | x judged-ç (FA) |
|---|---|---|
| **SEQDIST s11 @500** | **216/226 = 0.9558** | **3/70 = 0.0429** |
| DEACQ parent s11 @500 (contrasts §4) | 225/226 = 0.9956 | 5/70 = 0.0714 |
| SEQ control s11 (contrasts §7.1) | 218/226 = 0.9646 | 6/70 = 0.0857 |
| zero-shot W2 (contrasts §4) | 71/226 = 0.3142 | 11/70 = 0.1571 |

Gate: recall ≥0.95 → ≥214.7 tokens required, i.e. minimum passing count 215/226:
216 passes (**one token above the minimum passing count**; 214/226 would fail).
FA ≤0.05 → ≤3.5 tokens: 3 passes, one more judged-ç x token (4/70 = 0.057) would
fail. So the cell gate **passes (MEASURED) with tight count margins** — no CI is
preregistered for this gate, and the shares should not be read as precise to ±0.005.
Substantively: the acquired ich-Laut is retained at 0.956 under SEQDIST (vs 0.965 SEQ
control, 0.996 parent, 0.314 zero-shot) with the cleanest x twin FA of the SEQ arms —
concordant with the scorer-token view (§5: ref-c→other subs 21 vs parent 5, within-pair
c→x only 2 vs 1). The ç|x contrast is largely retained; the remaining DE regression is
not a ç|x loss (12% of Δ, §5).

## 7. NOT verified / limits

- Single seed (s11) screen only; s23 replication not run (per §37 the confirm seed runs
  only on pass — the screen does not pass). Seed-lottery precedent (§28 anchor: s11
  rescue, s23 inert) forbids generalising the SEQDIST-vs-SEQANCH gap beyond s11.
- ç cell: provisional exporter/calibration chain (no independent review yet); generated
  vs roundtripped-real domain gap unmeasured even under the QUOTABLE codec tier (§6 of
  contrasts REPORT). Cell measures realised allophones in conditioning contexts. The
  §37 cell gate passes one token above the minimum passing recall count and at the
  largest passing FA count (3/70);
  treat the pass as measured-but-fragile, not as a precise share estimate.
- Telemetry is 20 aggregated rows; no per-step or per-term-gradient resolution. Loss
  shares ≠ gradient shares.
- PV per-language CIs at 12 units use STIT t-intervals (bootstrap under-powered there);
  macro CI is over 60 valid units. Invalid languages (hi/rw/yo) are excluded from macro
  and historical caps; their PERs are reported descriptively only.
- Recognition files taken as produced on dgx (copied, not re-scored). Checkpoint hashes
  of the scored EMA exports were not re-verified here beyond config parentage; the
  generation provenance files were not audited item-by-item.
- No listening performed; PER/caps/posterior shares are recogniser-mediated measures.
- SEQANCH is an extra control beyond the tasking list; its inclusion changes no §37
  verdict (both SEQREP and SEQANCH comparisons are reported).

## Appendix — commands executed (all on dgx, all Python via $UPB_STAGE/cpu.sh)

Scratch: `/tmp/seqdist_readout/` (scripts copied from this repo worktree; no deployed
tree touched). STIT pin: `~/upb-runtime/stit/8b9631f/src`.

```
$STAGE/cpu.sh analyze_seqdist.py ~/upb-runtime/exp/nc1 /tmp/seqdist_readout/out
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/seqdist_readout/out/paired_stit.json \
  seqdistDE_vs_parent=$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdistDE_vs_seqrep=$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json:$B/SEQREP-S11DE-EMA/SEQREP-S11DE-EMA_preserve/recognition.json \
  seqdistDE_vs_seqanch=$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json:$B/SEQANCH-S11DE-EMA/SEQANCH-S11DE-EMA_preserve/recognition.json \
  seqdistDE_vs_seqctrl=$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json:$B/SEQDEESR-S11DE500-EMA/SEQDEESR-S11DE500-EMA_preserve/recognition.json \
  seqrepDE_vs_parent=$B/SEQREP-S11DE-EMA/SEQREP-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqctrlDE_vs_parent=$B/SEQDEESR-S11DE500-EMA/SEQDEESR-S11DE500-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdistPV_vs_parent=$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json:$B/DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json \
  seqdistPV_vs_seqrep=$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json:$B/SEQREP-S11PV500-EMA/SEQREP-S11PV500-EMA_preserve/recognition.json \
  seqdistPV_vs_seqanch=$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json:$B/SEQANCH-S11PV500-EMA/SEQANCH-S11PV500-EMA_preserve/recognition.json \
  seqdistPV_vs_seqctrl=$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json:$B/SEQDEESR-S11PV500-EMA/SEQDEESR-S11PV500-EMA_preserve/recognition.json
  (B=~/upb-runtime/exp/nc1)
$STAGE/cpu.sh per_decompose.py SEQDIST-S11DE-EMA_preserve/recognition.json DEACQ-S11E500-EMA_preserve/recognition.json out/per_decompose_seqdist_vs_parent.json
$STAGE/cpu.sh per_decompose.py SEQDIST-S11DE-EMA_preserve/recognition.json SEQREP-S11DE-EMA_preserve/recognition.json out/per_decompose_seqdist_vs_seqrep.json
$STAGE/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQDIST-S11DE-EMA/gen_de500/wav /tmp/seqdist_readout/genpanel_de_seqdist.jsonl
$STAGE/cpu.sh contrast_export.py /tmp/seqdist_readout/genpanel_de_seqdist.jsonl \
  /tmp/seqdist_readout/gen_de_seqdist.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_seqdist_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/seqdist_readout/gen_de_seqdist.summary.json
$STAGE/cpu.sh experiments/r9/next/identity_calib.py apply out/apply_seqdist_de_cx_real.json \
  calib_de_cx.json "ç,x" seqdist_s11=/tmp/seqdist_readout/gen_de_seqdist.jsonl --one-vs-rest
$STAGE/cpu.sh experiments/r9/next/identity_calib.py apply out/apply_seqdist_de_cx_codec.json \
  calib_codec_de_cx.json "ç,x" seqdist_s11=/tmp/seqdist_readout/gen_de_seqdist.jsonl --one-vs-rest
```

Outputs in this directory: `paired_de.csv`, `paired_pv.csv`, `unpaired.csv`,
`telemetry_rows.csv`, `summary.json`, `paired_stit.json`,
`per_decompose_seqdist_vs_parent.json`, `per_decompose_seqdist_vs_seqrep.json`,
`apply_seqdist_de_cx_real.json`, `apply_seqdist_de_cx_codec.json`,
`gen_de_seqdist.summary.json`, this REPORT.md, `analyze_seqdist.py`. The token-level
extract (`gen_de_seqdist.jsonl`) and scratch panels remained in the worker scratch dir
(not copied locally, no audio on the dev machine) and are reproducible from the commands
above; the scratch dir was removed after readout.


===== FILE: reviews/20261217_seqdist2/REPORT.md =====
# SEQDIST2 (λ_vel=2.0) + SEQDIST-S23 (λ_vel=1.0, seed 23) — paired readouts (2026-12-17)

CPU-only readouts. SEQDIST2-S11 was trained and scored on dgx; SEQDIST-S23 on dgx2
(DE/ES scoring recovered manually, §6). All numbers below were recomputed from the
recognition artifacts on the workers; preliminary unpaired numbers in the tasking were
treated as unverified and re-derived (they matched: §2 note). No GPU job was queued; no
queue entry was created or modified. The only worker writes were (a) the authorised
`preserve_score.sh` manual recovery of the already-generated s23 DE/ES dirs (§6) and
(b) scratch dirs under `/tmp` on both workers, removed after readout.

**Status: PROVISIONAL** (single-seed screens; the ç|x exporter/calibration chain is the
provisional one of `reviews/20261217_contrasts/REPORT.md` §1 / seqdist REPORT §6).

Arm identity (verified from train `config.json`, not assumed):

| arm | worker | parent | λ_vel | null_prob | seed | steps |
|---|---|---|---|---|---|---|
| SEQDIST2-S11 | dgx | DEACQ-S11 ckpt500 EMA (`540bfcdb…`) | **2.0** | 0.0 | 11 | 500 |
| SEQDIST-S11 (λ1, comparator) | dgx | same | 1.0 | 0.0 | 11 | 500 |
| SEQDIST-S23 | dgx2 | **DEACQ-S23** ckpt500 EMA (`657efc17…`) | 1.0 | 0.0 | **23** | 500 |

Both λ arms: donor ES R1 share 0.25, replay `seqrep_replay/replay_mixed.jsonl`, eos
λ=0.01, z 0 — identical to the λ1 readout except the named flag/seed. Generations are at
EMA 500 (`gen_de500` / `gen_es500` / `gen_pv`), recognition `upb_true_cfg2`; DE/ES panels
carry generation seed 11 (100 items), PV carries seeds 11+29 over 12 sentences/lang
(rw 10), 188 items / 94 units. Identical panel/seed structure to the λ1 readout, so all
paired contrasts are on the full common item sets (100/100 DE, 100/100 ES, 120/120
valid-PV items; 0 only-one-side items in every pair below).

Primary CIs: deployed STIT paired tool (`experiments/nc1/paired_recognition.py`,
percentile bootstrap over sentence-units, boot=10000, STIT pin `8b9631f`). An independent
stratified bootstrap (`analyze_seqdist2.py`, seed 20261217, 20000 reps) agrees to
≤0.0008 everywhere; both are reported where they differ at a gate boundary.

## Verdict summary

**SEQDIST2 branch verdict (pre-committed, `reviews/20261217_seldistill/DESIGN.md` §1.2):
STALLS (saturation/floor).** DE paired Δ(λ2 vs λ1) = +0.0007 [−0.0074, +0.0093] — point
movement 0.0007 (< 0.008) with CI including 0. Not IMPROVES, not NON-MONOTONE, not
ES-DEGRADES (no pre-committed ES trigger fires). Per DESIGN §1.2: **no λ=4; operating
λ = 1.0** (smallest dose within noise of the best DE Δ); proceed to the selective
variants at λ=1 (§2 ranks (a) null-branch, then (d1)). Evidence: MEASURED for the paired
deltas on this panel/seed; "saturation" is a NEGATIVE for "more of the same dose",
scoped to λ∈[1,2] on this recipe/seed (DESIGN §1.2 wording).

§37 gates for SEQDIST2 (conjunctive; each clause reported): **FAIL overall** — DE point
+0.0151 > +0.015 (by 0.0001) and CI-upper +0.0237 > +0.020; ç FA 4/70 = 0.0571 > 0.05
under the primary real-speech rule (PASS under the codec-rule sensitivity, §4); PV macro
CI-upper +0.0208 > +0.020 by 0.0008 (STIT primary; stratified bootstrap +0.0200, exactly
at the bound — borderline either way). ES pooled 0.0933 ≤ 0.095 PASS; PV caps valid-only
2 ≤ 3 PASS. (λ1 failed DE-CI/PV-macro/PV-caps and passed ç/ES; λ2's failing-clause
pattern differs.)

**SEQDIST-S23 (λ1, seed 23):** DE Δ vs its DEACQ-S23 parent +0.0139 [+0.0057, +0.0223]
— the λ1 vs-parent regression replicates almost exactly across seeds (+0.0144 at s11).
ES pooled 0.0903 PASS. PV macro vs parent −0.0011 [−0.0141, +0.0123] (CI-upper clause
passes) but PV caps valid-only **9** (parent 0) FAIL ≤3. The s11 λ1-vs-control gain
(−0.0226 vs SEQREP) is **not** tested at s23 — no SEQREP-S23 control exists; the
available s23 contrast is vs-parent only (§6).

## 1. SEQDIST2 paired DE readout and branch verdict

Per-item PER = edits/ref_len; units = sentences (100/100 both sides every pair).

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| SEQDIST2 vs DEACQ parent | 0.0986 | 0.0835 | **+0.0151 [+0.0070, +0.0237]** | 0.0045 | 56/15/29 | 4 / 3 |
| SEQDIST2 vs SEQDIST λ1 | 0.0986 | 0.0979 | **+0.0007 [−0.0074, +0.0093]** | 1.0 | 43/13/44 | 4 / 8 |
| SEQDIST λ1 vs parent (recheck, same run) | 0.0979 | 0.0835 | +0.0144 [+0.0051, +0.0237] | 0.0031 | 60/9/31 | 8 / 3 |

Branch arithmetic against DESIGN §1.2 (all vs λ1):

| branch | pre-committed definition | observed | fires? |
|---|---|---|---|
| IMPROVES | DE Δ point ≤ λ1−0.008 **and** paired CI-upper <0 | point diff **+0.0007** (wrong direction); CI-upper **+0.0093** | **No** |
| STALLS | \|point diff\| <0.008, or CI includes 0 with point gain <0.008; ES fine | \|+0.0007\| = 0.0007; CI [−0.0074,+0.0093] includes 0; ES pooled passes (§2) | **Yes** |
| ES-DEGRADES | ES pooled >0.095, or mean-utt Δ vs λ1 >+0.010, or median late `flow` >+0.02 vs λ1 | 0.0933; +0.0062; +0.0005 (§5) | No (no clause fires) |
| NON-MONOTONE | DE Δ point ≥ λ1+0.008 | +0.0007 | No |
| PV veto (IMPROVES only) | caps_valid(λ2) ≥ caps_valid(λ1)+3, or PV macro worsens >+0.010 vs λ1 | n/a (not IMPROVES); would not fire: 2 < 7 and macro −0.0090 (§3) | No |

Reading (MEASURED): doubling λ_vel from 1 to 2 does not move DE retention at all on this
panel/seed — the λ1-vs-parent regression (+0.0144) and the λ2 regression (+0.0151) are
indistinguishable (sign p = 1.0 on 100 units). This is the saturation/floor outcome
DESIGN §1.1 hypothesised (floor Δ∈[0,+0.008] was predicted optimistic; observed floor
here is ≈+0.015, i.e. the residual regression lives off the anchored support). DE caps
do improve nominally (4 vs λ1's 8; STIT binary p=0.125 over units — not significant).
§37 DE gate for λ2: point +0.0151 exceeds +0.015 by 0.0001 and CI-upper +0.0237 exceeds
+0.020 — **FAIL** both clauses (the interval lies entirely above 0).

## 2. SEQDIST2 ES acquisition

SEQDIST2 ES500: pooled PER **0.0933**, mean-utterance 0.0972, caps 1/100, COMPLETE.
Pooled ≤ 0.095 → **PASS** §37 ES gate (margin 0.0017; MEASURED). Paired vs λ1 ES
(same 100 items): mean-utt Δ **+0.0062 [−0.0028, +0.0159]**, sign p 0.46, caps 1 vs 0.
The +0.010 ES-DEGRADES trigger does not fire; the IMPROVES-branch ES clause (Δ ≤+0.005)
would have failed at +0.0062 but is moot. (λ1 ES for reference: pooled 0.0883,
mean-utt 0.0910, caps 0.) Preliminary unpaired values supplied in the tasking
(DE 0.095 caps 4/100; ES 0.093 caps 1/100) re-derive exactly (pooled DE 0.0947).

## 3. SEQDIST2 PV panel

Valid languages (identical in all arms): **cs, en, it, sw, xh valid; hi, rw, yo invalid**.

Per-language paired Δ SEQDIST2 vs parent (mean-utt; STIT; caps cand/parent items):

| lang | valid | Δ (STIT 95% CI) | caps λ2/parent |
|---|---|---|---|
| cs | ✓ | −0.0050 [−0.0374, +0.0274] | 0 / 0 |
| en | ✓ | +0.0005 [−0.0271, +0.0281] | 0 / 0 |
| it | ✓ | +0.0078 [−0.0043, +0.0199] | 2 / 1 |
| sw | ✓ | +0.0327 [−0.0116, +0.0770] | 0 / 0 |
| xh | ✓ | −0.0085 [−0.0690, +0.0521] | 0 / 0 |

Macro over valid languages vs parent: **+0.0055**, STIT ALL_CALIBRATED CI
[−0.0100, **+0.0208**]; stratified macro bootstrap [−0.0097, +0.0200]. CI-upper exceeds
the +0.020 §37 bound by 0.0008 under the STIT primary (exactly at the bound under the
stratified bootstrap) → **FAIL as written, borderline** (MEASURED). This is a large
improvement over λ1's PV macro (+0.0145, CI-upper +0.0287): λ2's PV worsening vs parent
is concentrated in sw (+0.033; λ1 was +0.028) with xh now improving (−0.009 vs λ1's
+0.040).

Vs λ1 (paired): macro **−0.0090** [−0.0242, +0.0054] STIT ALL_CALIBRATED (stratified
−0.0090 [−0.0230, +0.0043]) — λ2 PV is nominally better than λ1, interval includes 0.

Caps (historical valid-only definition established in the λ1 readout §3; all-lang in
parentheses):

| arm | valid-only caps | all-lang caps | composition (valid) |
|---|---|---|---|
| SEQDIST2 | **2** | 12 | it 2 |
| SEQDIST λ1 | 4 | 15 | en 2, it 1, xh 1 |
| DEACQ parent | 1 | 8 | it 1 |

Tasking's preliminary "all-lang 12" and "PV valid-only caps 2 (it 2/24)" verify exactly;
parent "1/8" verified (valid-only 1 / all-lang 8, yo 6 + hi 1 + it 1). Against §37 ≤3:
λ2 **PASS** (valid-only). Yo (invalid) is 10/12 of λ2's all-lang total, as in every arm.

## 4. ç|x cell on SEQDIST2 DE generations

Identical chain to the λ1 readout §6: `make_panels.py gen` joins 100/100 SEQDIST2 DE
wavs to `de_dose/eval_manifest.jsonl`; `contrast_export.py --pairs "ç:x"` (pinned
recogniser xlsr-53 `2c733782…`, STIT `8b9631f`) reads **296/296 tokens (coverage 1.000)** —
ç 226/226, x 70/70; 89/100 files carry a token, 0 abstentions.

Primary rule = the real-speech calibration `calib_de_cx.json` (one-vs-rest), the same
rule as the λ1 readout; codec-fitted rule as sensitivity.

| system / rule | ç recall | x FA | cell gate (≥0.95 / ≤0.05) |
|---|---|---|---|
| **SEQDIST2, real rule (primary)** | **221/226 = 0.9779** | **4/70 = 0.0571** | recall **PASS** (6 tokens above the 215 minimum); FA **FAIL** (one token over the 3/70 maximum passing count) |
| SEQDIST2, codec rule (sensitivity) | 220/226 = 0.9735 | 1/70 = 0.0143 | PASS both |
| SEQDIST λ1, real rule (λ1 readout §6) | 216/226 = 0.9558 | 3/70 = 0.0429 | PASS both (1-token margins) |
| DEACQ parent s11 (contrasts §4) | 225/226 = 0.9956 | 5/70 = 0.0714 | — |

So under the primary rule the ç gate **fails on the FA clause by one token**, where λ1
passed at exactly the largest passing FA count. The two rules disagree on 3 x tokens
(4 vs 1 judged-ç) — the verdict hinges on rule choice at this count resolution; per the
pre-committed primary rule the cell verdict is **FAIL (MEASURED, fragile)**. Note the
STALLS branch verdict (§1) does not depend on the ç cell. Substantively the acquired
ich-Laut is retained at 0.978 (λ2) ≥ 0.956 (λ1), with twin FA in the same few-token
band as every SEQ arm; no precise share difference is claimed.

## 5. Training telemetry: λ2 vs λ1 feedback discriminator

`train_telemetry.jsonl` holds **20 aggregated rows only** (steps 1–10, then every 50 to
500) in both arms — per-step resolution between rows is NOT available, and there are no
per-term gradient norms (`grad_norm` is total-only). All trajectory statements below are
over these 20 rows; medians over steps ≥50 (n=10), matching DESIGN §1.1 / λ1 readout §4.

| quantity | λ1 median ≥50 | λ1 step500 | λ2 median ≥50 | λ2 step500 | λ2/λ1 median | λ2/λ1 step500 |
|---|---|---|---|---|---|---|
| anchor_vel_weighted_ratio | 0.00902 | 0.01108 | 0.01294 | 0.01702 | **1.43×** | **1.54×** |
| anchor_vel (raw) | 0.00272 | 0.00333 | 0.00192 | 0.00257 | 0.71× | 0.77× |
| anchor_vel_rel | 0.00181 | 0.00219 | 0.00129 | 0.00169 | 0.71× | 0.77× |
| flow | 0.3012 | 0.3010 | 0.3017 | 0.3018 | Δ +0.0005 | — |
| anchor_eos_weighted_ratio | 1.185 | 1.426 | 1.153 | 0.979 | — | — |

Pre-committed discriminator (DESIGN §1.1): weighted-ratio(λ2)/weighted-ratio(λ1) ≈ 2.0 →
no feedback, dose genuinely doubled; ≈ 1.0 → full feedback (raw vel halved); ≥ 4 → stop
and inspect. Observed **1.43× (median) / 1.54× (step 500)** — intermediate: **partial
feedback**. The raw drift shrank ~29% (median) under the doubled weight but did not
halve, so the effective weighted dose rose ~1.4–1.5×, and the DE outcome still did not
move (§1). No instability signature (ratio nowhere near 4× at any late row; max
weighted ratio λ2 = 0.0218). Loss-magnitude only: λ2's weighted velocity term
(2·anchor_vel ≈ 0.0038 median) is ~1.3% of flow (~0.30) vs λ1's ~0.9%. The late-`flow`
interference clause of ES-DEGRADES (lift >+0.02) does not fire (+0.0005). Limits: 20
aggregated rows, no between-row resolution, loss share ≠ gradient share — the
discriminator is a loss-trajectory statement, and the outcome (DE Δ) remains primary per
DESIGN §1.1.

## 6. SEQDIST-S23 (λ1, seed 23, dgx2) — recovery, readout, seed verdict

**Generation/scoring state found.** Train PASS; PV GEN+SCORE PASS. DE/ES generations
are COMPLETE with 100/100 wavs, 100 manifest rows and 100 eos traces each, but their
GEN queue entries are INCONCLUSIVE and the dependent SCORE entries BLOCKED: the GEN
entries' `expect` stages point at `gen_fr500e/` (a template path bug) while the runs
wrote `gen_de500/` / `gen_es500/` (verify reports name exactly this mismatch, all three
stages; parent stage ok). Scoring was therefore recovered manually with the queue's own
SCORE commands, unchanged (CPU only, no generations repeated, no queue entries touched):

```
bash $HOME/upb/experiments/nc1/preserve_score.sh SEQDIST-S23DE-EMA@$HOME/upb-runtime/exp/nc1/SEQDIST-S23DE-EMA/gen_de500
bash $HOME/upb/experiments/nc1/preserve_score.sh SEQDIST-S23ES-EMA@$HOME/upb-runtime/exp/nc1/SEQDIST-S23ES-EMA/gen_es500
```

(on dgx2; outputs `SEQDIST-S23DE-EMA_preserve/` pooled 0.097 caps 7/100 and
`SEQDIST-S23ES-EMA_preserve/` pooled 0.090 caps 1/100, with `source_hashes.sha256` /
`recognition.complete` recorded by the wrapper). The queue entries remain
BLOCKED/INCONCLUSIVE in `standalone.json` — the expect-path fix is a coordinator action,
not done here. Parent DEACQ-S23 recognition JSONs live on dgx; they were copied
dgx→dgx2 (SHA-256 verified identical both sides) into a scratch mirror on dgx2 for the
paired analysis (symlinks for the s23 arms; deployed trees untouched).

**s23 readout** (STIT paired vs DEACQ-S23 parent; 100/100 DE units, 120/120 valid-PV):

| quantity | SEQDIST-S23 | parent (DEACQ-S23) | paired Δ (STIT 95% CI) |
|---|---|---|---|
| DE mean-utt PER (pooled) | 0.1005 (0.0971), caps 7 | 0.0866 (0.0822), caps 3 | **+0.0139 [+0.0057, +0.0223]**, sign p 0.0055 |
| ES pooled PER | **0.0903** ≤ 0.095 PASS (mean-utt 0.0943, caps 1) | — | — (no calibrated ES contrast) |
| PV macro vs parent (valid) | — | — | **−0.0011 [−0.0141, +0.0123]** (CI-upper ≤ +0.020 PASS) |
| PV caps valid-only (all-lang) | **9** (21) | 0 (12) | FAIL ≤3; STIT binary sign p 0.0156 |

Per-language PV Δ vs parent23 (valid): cs −0.0094, en +0.0051, it −0.0056, sw +0.0062,
xh −0.0017 — all small; the PV failure at s23 is a caps failure (en 3, sw 3, xh 2, it 1),
not a macro-PER failure. (Parent23 PV status is PARTIAL with 188 items present, same
invalid-language structure as every PV readout.)

**Seed-replication verdict.** The λ1 vs-parent DE regression replicates across seeds:
+0.0144 (s11) vs +0.0139 (s23), CIs nearly coincident — MEASURED on two seeds. What
does *not* replicate-test here is the velocity term's gain over its matched control:
the s11 headline −0.0226 is vs SEQREP-S11, and **s23 has no SEQREP (or SEQANCH)
control**, so no s23 velocity-effect estimate exists; the vs-parent contrast above is
the only available s23 contrast and it measures the residual regression, not the
distillation gain. PV caps at λ1 are seed-variable (valid-only: s11 4, s23 9; parents
1 and 0) — caps claims at λ1 should be read per-seed. s23 §37 screen verdict:
DE FAIL (CI-upper +0.0223 > +0.020; point +0.0139 passes ≤+0.015), ES PASS, PV macro
PASS, PV caps FAIL; ç cell on s23 gens NOT RUN (not in tasking deliverables).

## 7. NOT verified / limits

- SEQDIST2 DE outcome is a single-seed (s11) screen; the STALLS verdict is scoped to
  λ∈[1,2] on this recipe/panel/seed (DESIGN §1.2). A different seed could in principle
  sit off the floor; no λ2-s23 arm exists.
- ç cell: provisional exporter/calibration chain (no independent review yet);
  generated-vs-real domain gap unmeasured even under the QUOTABLE codec tier. The
  λ2 FA verdict flips with the calibration rule (real 4/70 FAIL vs codec 1/70 PASS);
  counts are at one-token resolution — treat shares as measured-but-fragile.
- PV macro gate for λ2 is borderline by construction (STIT CI-upper +0.0208 vs bound
  +0.020; stratified +0.0200). Reported as FAIL as written (STIT primary); a different
  bootstrap seed could move it across the line — the honest statement is "at the bound".
- Telemetry is 20 aggregated rows per arm; no per-step or per-term-gradient resolution.
  The 1.43×/1.54× discriminator ratios are loss-trajectory quantities at aggregated-row
  resolution only.
- s23 DE/ES recognition files were produced by manual `preserve_score.sh` recovery
  (documented §6), not by the queue: the wrapper, scorer and CTC snapshot are the
  queue's own (hashes in each preserve dir), but the queue taxonomy still records the
  SCORE entries BLOCKED and the GEN entries INCONCLUSIVE (expect-path `gen_fr500e`
  bug) — the numbers are MEASURED from those artifacts; the queue state is a separate,
  unfixed operational defect.
- Checkpoint hashes of the scored EMA exports were not re-verified beyond config
  parentage (λ2 parent sha `540bfcdb…`, s23 parent `657efc17…` from train configs);
  generation provenance not audited item-by-item. Recognition files taken as produced
  on the workers (copied for s23 parent, SHA-verified; not re-scored).
- No listening performed; PER/caps/posterior shares are recogniser-mediated measures.
- PV per-language CIs at 12 units use STIT t-intervals; macro CI is over 60 valid
  units. Invalid languages (hi/rw/yo) excluded from macro and historical caps.

## Appendix — commands executed (all Python via $UPB_STAGE/cpu.sh after
## `cd ~/upb && . standalone/env.sh`; STIT pin ~/upb-runtime/stit/8b9631f/src)

Scratch: dgx `/tmp/seqdist2_readout/`, dgx2 `/tmp/seqdist2_s23/` (mirror root with
symlinks to the real s23 dirs + SHA-verified copies of the dgx parent JSONs); both
removed after readout. Scripts copied from this repo worktree; no deployed tree touched.

```
# dgx (s11):
$STAGE/cpu.sh analyze_seqdist2.py ~/upb-runtime/exp/nc1 /tmp/seqdist2_readout/out s11
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/seqdist2_readout/paired_stit_s11.json \
  seqdist2DE_vs_parent=$B/SEQDIST2-S11DE-EMA/SEQDIST2-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdist2DE_vs_seqdist1=.../SEQDIST2-S11DE-EMA/....json:.../SEQDIST-S11DE-EMA/....json \
  seqdist1DE_vs_parent=... \
  seqdist2ES_vs_seqdist1=$B/SEQDIST2-S11ES-EMA/...:$B/SEQDIST-S11ES-EMA/... \
  seqdist2PV_vs_parent=$B/SEQDIST2-S11PV500-EMA/...:$B/DEACQ-S11PV500-EMA/... \
  seqdist2PV_vs_seqdist1=$B/SEQDIST2-S11PV500-EMA/...:$B/SEQDIST-S11PV500-EMA/... \
  seqdist1PV_vs_parent=$B/SEQDIST-S11PV500-EMA/...:$B/DEACQ-S11PV500-EMA/...   (B=~/upb-runtime/exp/nc1)
$STAGE/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQDIST2-S11DE-EMA/gen_de500/wav /tmp/seqdist2_readout/genpanel_de_seqdist2.jsonl
$STAGE/cpu.sh contrast_export.py /tmp/seqdist2_readout/genpanel_de_seqdist2.jsonl \
  /tmp/seqdist2_readout/gen_de_seqdist2.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_seqdist2_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/seqdist2_readout/gen_de_seqdist2.summary.json
$STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/seqdist2_readout/apply_seqdist2_de_cx_real.json \
  /tmp/seqdist2_readout/calib_de_cx.json "ç,x" seqdist2_s11=/tmp/seqdist2_readout/gen_de_seqdist2.jsonl --one-vs-rest
$STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/seqdist2_readout/apply_seqdist2_de_cx_codec.json \
  /tmp/seqdist2_readout/calib_codec_de_cx.json "ç,x" seqdist2_s11=/tmp/seqdist2_readout/gen_de_seqdist2.jsonl --one-vs-rest

# dgx2 (s23): manual scoring recovery (§6), then
$STAGE/cpu.sh analyze_seqdist2.py /tmp/seqdist2_s23/nc1 /tmp/seqdist2_s23/out s23
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/seqdist2_s23/paired_stit_s23.json \
  seqdist23DE_vs_parent=.../SEQDIST-S23DE-EMA_preserve/recognition.json:.../DEACQ-S23E500-EMA_preserve/recognition.json \
  seqdist23PV_vs_parent=.../SEQDIST-S23PV500-EMA_preserve/recognition.json:.../DEACQ-S23PV500-EMA_preserve/recognition.json
```

Outputs in this directory: `s11/` and `s23/` subdirs each holding `summary.json`,
`unpaired.csv`, `paired_de.csv`, `paired_pv.csv` (`paired_es.csv` s11 only),
`telemetry_rows.csv`, `paired_stit_s11.json` / `paired_stit_s23.json`; s11 also
`apply_seqdist2_de_cx_real.json`, `apply_seqdist2_de_cx_codec.json`,
`gen_de_seqdist2.summary.json`; plus `analyze_seqdist2.py` and this REPORT.md. The
token-level extract (`gen_de_seqdist2.jsonl`) and scratch panels remained in the worker
scratch and were removed with it; reproducible from the commands above.


===== FILE: reviews/20261217_seldistill/DESIGN.md =====
# Follow-up consolidation screens after SEQDIST — design (2026-12-17)

CPU-only design document. No trainer code was written, no GPU job was queued,
no worker was touched. Status: **PROVISIONAL design** — every arm below still
needs its pre-registration in `docs/SUPERVISED_TRACK.md`, symmetric deployment
where code changes, and (for code-changing arms) independent review before any
result is authoritative. The draft Neon High prompt for the selective-distill
decision is in `PROMPT_DRAFT.md` in this directory (not invoked).

Evidence classes used throughout: **MEASURED** (in a cited readout/receipt),
**HYPOTHESIS** (mechanistic prediction, untested), **NOT-VERIFIED** (listed in
§5; nothing in those items may be quoted as fact).

## 0. Basis, and two corrections to the tasking premises

Basis read: `reviews/20261217_seqdist/REPORT.md` (s11 readout),
`docs/SUPERVISED_TRACK.md` §§37, 40, 41, 45, `reviews/20261217_phaseA2/REPORT.md`,
`reviews/20261217_arch_recovery/REPORT.md`, `upbn/objective3.py`
(`anchor_vel_term`, `native_loss3`), `upbn/acquire3.py` (CLI flags, anchor
wiring), `reviews/20261217_r8impl/REPORT.md`, `reviews/20261217_neon7/NEON_RAW7_20261217.txt`,
`reviews/20261217_neon5/NEON_RAW5_20261217.txt`.

Correction 1 — where the ARCH-03 Rule-2 conditions are. The tasking pointed at
`reviews/20261217_neon8/`. That directory contains the r8 *implementation*
reviews (#8, #8B: `NEON_RAW8_20261217.txt`, `NEON_RAW8B_20261217.txt`); a search
of it for `ARCH-03`, `precondition`, `null-space`, `Rule 2` returns **no hits**
(verified by grep for this design). The Rule-2 conditions are in Neon #7 Q2
(`reviews/20261217_neon7/NEON_RAW7_20261217.txt:112-119`), with the earlier
formulation in Neon #5 Q1/Q2/Q4 (`NEON_RAW5_20261217.txt:42-61,85,158-164`).
§3 below quotes #7 as primary and #5 as supporting. Neon #8/#8B remain relevant
to variant (a) feasibility (§2a).

Correction 2 — timing provenance. "SEQDIST train 563 s" is **not in**
`reviews/20261217_seqdist/REPORT.md` (which publishes no wall times); it is
taken here as coordinator-supplied observed timing (tasking), class
NOT-VERIFIED in-repo. The queued entry files give stage *estimates* instead:
`reviews/20261215_research/SEQDIST_ENTRIES_20261217.json` (identical estimates
in `SEQDIST2_…` and `SEQDIST23_…`): TRAIN 1.3 h, DE gen 0.3 h, ES gen 0.3 h,
PV gen 0.15 h, SCORE entries estimated 0 — total **2.05 GPU-h envelope per
screen**. All GPU-h figures below use that envelope as the planning upper
bound and note the measured-train lower bound (563 s = 0.156 h) where it
matters. Scoring (ASR recognition) wall time is estimated 0 in the entry
files and is **not measured** in any document read — treat 2.05 h as an
envelope with unknown scoring slack, not as a measurement.

Canonical base recipe for every variant (change only the named flag(s); copy
the exact SEQDIST entry command at queue time): parent `DEACQ-S11@500` EMA,
donor ES R1, `--donor-share 0.25`, replay `seqrep_replay/replay_mixed.jsonl`
(2099 rows: 70% PV pool + 30% DE capability pool, §37), 500 steps, seed 11,
`--scope joint --twin-weight 0 --parent-weights ema --anchor-eos-weight 0.01
--anchor-z-weight 0`, velocity term `--anchor-vel-weight λ --anchor-vel-null-prob 0`
unless stated. Anchor rows are **all replay rows drawn into the batch, marked
by position** (`acquire3.py:785-789,834-838`); there is no per-row anchor flag
in the manifests today. That single fact drives the feasibility split in §2.

Established starting point (MEASURED, SEQDIST readout §§1-6, s11):

| quantity | λ_vel=0 (SEQANCH, eos-only matched control) | λ_vel=1.0 (SEQDIST) |
|---|---|---|
| DE ΔPER vs parent (paired mean-utt) | +0.0360 | **+0.0144 [+0.0051, +0.0237]** — §37 FAIL on CI-upper (>+0.020) |
| DE Δ vs λ=0 arm | — | −0.0217 [−0.0329, −0.0114] vs SEQANCH |
| ç recall / x FA | 0.965-class (SEQ ctrl) | **0.9558 / 0.0429 PASS** (1 token and 1 FA token of margin) |
| ES PER pooled / mean-utt | — | 0.0883 / 0.0910 **PASS** (≤0.095) |
| PV macro Δ vs parent | — | +0.0145, CI-upper +0.0287 **FAIL** |
| PV caps (valid-only, historical def.) | 10 (SEQANCH) | **4 FAIL** (bound ≤3) |
| `anchor_vel_weighted_ratio` median ≥step50 | — | **0.0090** (~0.9% of flow loss; max 0.0138) |
| `anchor_vel_rel` median | — | 0.00181 ⇒ student/teacher velocity RMS deviation ≈4.3% |

Residual DE regression is diffuse: other-substitutions 78% of Δ, deletions
33%, ç/x-token subs 12% (readout §5). Prior falsifications binding on this
design: encoder freeze (SEQENC, §40) cut DE loss only +0.0372→+0.0324 despite
encoder gradient cosine −0.167 — encoder-only protection is bounded at ~13%;
EOS-only anchor (SEQANCH, §41) is insufficient (+0.0360). Velocity
distillation is the first term that moved DE retention materially (~60% cut),
at ~1 seed, one panel — seed replication is queued as SEQDIST-S23 (§45).

## 1. Dose-response logic for λ_vel, and pre-committed λ=2 decision rules

### 1.1 What the λ=1 point does and does not say

Weighted ratio 0.0090 at λ=1 is a **loss-magnitude** share, not a gradient
share (readout §4: no per-term gradient norms exist in telemetry). What *is*
exact: the anchor loss is linear in λ, so at fixed θ its gradient contribution
scales exactly with λ. What is not known: the gradient-norm ratio
‖λ∇L_vel‖/‖∇L_flow‖ at any step (HYPOTHESIS: order 0.01–0.1, because the
terms share units and the velocity deviation is ~4% RMS — unmeasured).

Naive linear extrapolation in DE ΔPER: effect of the first unit of λ is
−0.0216 (λ0→λ1, vs SEQANCH). Linear zero-crossing at λ≈1.67; λ=2 would predict
Δ≈−0.007. A negative DE Δ is mechanistically implausible as a *distillation*
effect — the teacher is the parent itself, so on replay support the student
can at best return to parent function; the LSD replay term (present in both
λ0 and λ1 arms) already had its chance to teach DE beyond parent and did not
(SEQREP Δ+0.0369). HYPOTHESIS: the dose-response therefore saturates to a
floor Δ∈[0.000, +0.008] before or at λ=2, the remaining regression living
off-support (unconditional CFG branch, free-running exposure, rows/contexts
absent from replay). λ=2 is well chosen: it sits just past the linear
zero-crossing, so it discriminates linear-vs-floor cleanly. λ=4 (naive
weighted ratio ≈0.036, still small as a loss share) is informative *only* if
λ=2 is still on the linear part — otherwise it buys a second confirmation of
a plateau at full screen cost.

Feedback complicates the loss-share reading (HYPOTHESIS, testable from
telemetry): as λ rises the student is held closer to the parent on replay
rows, so `anchor_vel` itself shrinks along the trajectory. Pre-committed
telemetry discriminator, computed identically to readout §4 (medians over
steps ≥50):

- `weighted_ratio(λ=2) / weighted_ratio(λ=1) ≈ 2.0` → no feedback yet; the
  dose genuinely doubled (linear regime in loss terms).
- ratio ≈ 1.0 → full feedback (raw `anchor_vel` halved; product constant).
  DE Δ may still improve via gradient direction, but loss-share reasoning
  no longer applies — treat outcome, not telemetry, as primary.
- ratio ≥ 4 → drift *larger* under λ=2 trajectory: stop and inspect before
  interpreting (possible instability/clipping interaction).

Power note (MEASURED basis): DE panel is 100 sentence-units; vs-parent CI
half-width ≈0.009. Paired λ2-vs-λ1 on the same items is tighter (readout
comparisons vs controls had half-widths ≈0.010). Pre-committed thresholds
below therefore use **0.008 point + paired CI** for "improves": smaller
point movements are INCONCLUSIVE at screen power and default to *no
escalation* (conservative on GPU spend; reversible later).

### 1.2 Regimes and branch rules (pre-committed before the λ=2 readout)

Primary paired quantity: DE ΔPER (mean-utt, STIT paired tool) vs parent, and
the direct paired λ2-vs-λ1 DE difference. ES guard: pooled PER (gate ≤0.095)
plus mean-utt Δ vs the λ1 arm on the same ES panel items (descriptive —
§31 ES cells rejected; readout §2 claims no calibrated ES paired contrast).
Ç|x cell as §37. PV is a promotion gate (§1.3) but only a *veto* on dose
escalation (§1.2, last row) — caps sit on the EOS pathway, which velocity
dose does not directly anchor (eos anchor is a separate λ=0.01 term;
SEQANCH showed eos-only does not move DE Δ).

| λ=2 branch (all vs λ=1 SEQDIST unless stated) | Definition (pre-committed) | Action |
|---|---|---|
| **IMPROVES, gates pass** | DE Δ point ≤ λ1 −0.008 **and** paired λ2−λ1 CI-upper <0; ES pooled ≤0.095 and mean-utt Δ ≤+0.005; ç PASS; **and all §37 gates pass** (DE CI-upper ≤+0.020, PV macro CI-upper ≤+0.020, caps ≤3) | **Stop escalation. λ=2 is the operating point.** Repoint s23 confirmation to λ=2 (coordinator decision; §45's queued s23 is λ=1); §37 promotion path. No λ=4. |
| **IMPROVES, gates fail** | DE/ES/ç as above, but ≥1 §37 gate still fails (expected candidates: PV caps/macro, DE CI-upper) | **Escalate to λ=4 screen** (single variable), *unless* the failing gate is PV-only and DE already ≤+0.005 with CI-upper ≤+0.020 — then λ=4 cannot plausibly fix caps (EOS pathway) and the screen should go to variant (a)/(d1) instead (see §4). |
| **STALLS (saturation/floor)** | |DE Δ(λ2)−Δ(λ1)| point <0.008, or paired CI includes 0 with point gain <0.008; ES fine | **No λ=4.** Operating λ = 1.0 (smallest dose within noise of best DE Δ — plasticity margin). Proceed to selective variants §2 at λ=1. Saturation is a NEGATIVE for "more of the same dose", scoped to λ∈[1,2] on this recipe/seed. |
| **ES-DEGRADES (plasticity/rigidity)** | ES pooled >0.095, **or** ES mean-utt Δ vs λ1 >+0.010 (margin erosion: λ1 already sits 0.004–0.007 from the gate), or median late `flow` telemetry lifted >+0.02 vs λ1 arm (interference signature; aggregated-row resolution only) | **No λ=4.** Operating λ = 1.0. Rigidity evidence triggers variant (e) consideration (§2e) and row-restriction logic (b); do not raise dose. |
| **NON-MONOTONE (DE worsens)** | DE Δ point ≥ λ1 +0.008 (paired CI-lower >0 preferred; point alone sufficient to stop) | **No λ=4.** Revert to λ=1. Inspect telemetry first (weighted-ratio discriminator, grad-norm/clip fields if present in raw telemetry — NOT-VERIFIED whether the readout extract retained them). |
| **PV veto on escalation** | In IMPROVES branches only: PV caps_valid(λ2) ≥ caps_valid(λ1)+3, or PV macro point worsens >+0.010 vs λ1 paired | Escalation to λ=4 blocked regardless of DE; PV failure is handled by the EOS line (§45 EOSPIPE on SEQDIST-S11), not by dose. Record as veto, not as DE/ES evidence. |

λ=4 itself, if fired, inherits the same table with λ4-vs-λ2 as the contrast
and a hard stop: no λ=8 screen is pre-committed by anything in this design;
a λ=4 improvement would open a new design question (operating point vs
selectivity), not an automatic escalation.

### 1.3 Gates reused for every screen (§37, unchanged)

Promotion gates (conjunctive; screen verdicts also report each clause):
DE Δ point ≤+0.015 **and** CI-upper ≤+0.020; ç recall ≥0.95 and x FA ≤0.05
(QUOTABLE provisional chain — readout §6 fragility caveat carries over:
λ1 passed recall by one token, FA at the largest passing count);
ES pooled ≤0.095 (mean-utt reported beside it); PV macro CI-upper ≤+0.020
(valid languages cs/en/it/sw/xh); PV caps valid-only ≤3 (historical
definition established in readout §3). Screen-continuation decisions use the
branch table in §1.2; promotion claims require all gates **and** s23
confirmation at the operating λ. No gate is weakened by anything here.

## 2. Selective-distillation variants, ranked by information / cost

Ranking criterion: new causal information per (GPU-h + code/review risk),
given λ0/λ1 measured and λ2/s23 already queued (§45). All variants share the
§1.3 gates; each adds its own falsifier against its matched control.
Cost unit: one s11 screen = train + DE/ES/PV gens + scoring ≈ **2.05 GPU-h
envelope** (entry estimates, §0), measured-train lower bound ≈0.9 GPU-h +
unmeasured scoring. Train-only multipliers are stated where a variant
changes training compute.

### 2a. Rank 1 — (a) Unconditional-branch (null) velocity distillation, `null_prob > 0`

- **Arm:** base recipe with `--anchor-vel-weight 1.0 --anchor-vel-null-prob 0.5`
  (operating λ substituted if §1.2 picks λ=2; never stack a first null screen
  on an undecided λ). Everything else identical to SEQDIST.
- **Hypothesis (HYPOTHESIS):** serving combines branches (upstream CFG;
  Neon #7 H3: `v_cfg = 2·v_cond − v_uncond` at cfg=2 — serving cfg for these
  panels is evaluator-side, NOT-VERIFIED from the readout documents), and
  the unconditional branch drifts freely during ES because SEQDIST anchors
  only the conditioned pass (objective3 LIMIT, `objective3.py:127-130`).
  Residual diffuse DE regression and PV failure are partly unconditional
  drift amplified at inference. The r8 null pass anchors exactly that branch
  (`objective3.py:228-266`, sliced student/teacher passes, `keep_text` forced
  off on drawn replay rows).
- **Dose arithmetic (MEASURED from code):** null contribution =
  `λ · (n_null/n_anchor) · anchor_vel_null`, expected weight `p·λ` at any
  replay-row count (Neon #8 fix, verified in code at `objective3.py:235-256`).
  At p=0.5, λ=1: expected null weight 0.5 beside conditioned 1.0. Per step
  n_anchor=6 replay rows (batch 8, donor share 0.25), n_null~Bin(6, 0.5) —
  step variance is real but averages over 500 steps. p=1.0 is the cleaner
  dose (full-weight null on every replay row) at roughly double the null
  compute; p=0.5 is the cheaper first screen and, paired with SEQDIST2
  (λ=2, p=0), discriminates "more conditioned dose" from "add the missing
  branch at moderate total dose".
- **Matched control:** SEQDIST λ=1, p=0 (existing). Falsifier (pre-committed):
  paired DE Δ vs SEQDIST improves by <0.008 point or CI includes 0 → branch
  hypothesis NEGATIVE at p=0.5/λ=1 (scoped). Supporting telemetry reading:
  if `anchor_vel_null_rel` median is ≫ conditioned `anchor_vel_rel` yet DE Δ
  does not improve, unconditional drift exists but is not causal for the
  residual — record that distinction explicitly.
- **Code change:** **none.** Flags exist (`acquire3.py:127-133`), locked
  options and pre-r8 back-compat in place, 34 tests incl. null grad
  attribution/isolation/fractional-p/sliced≡full (Neon #8B items 3–4
  ADDRESSED). **Owed before the screen:** a 6-step GPU smoke with
  `null_prob > 0` — Neon #8B's APPROVE-FOR-SMOKE was for the
  conditioned-only smoke (`null_prob=0.0`); `r8impl` §9 leaves the null
  smoke as a follow-on eyeball of telemetry. SEQDIST and SEQDIST2 both ran
  p=0, so the null GPU path (CUDA Generator draws, sliced assemble) is
  unit-verified only. Smoke cost: minutes; coordinator-queued, one entry.
- **Cost:** train ×~1.25–1.5 at p=0.5 (HYPOTHESIS — sliced pass on ~3 of 8
  rows, student+teacher; smoke must measure). Screen envelope ≈2.1 GPU-h.
- **Cheap pre-check (recommended, gates the screen):** forward-only
  unconditional velocity drift between DEACQ parent and SEQDIST/SEQ-control
  on held-out DE rows (text dropped, matched noise/`t`): if relative
  unconditional drift ≤ conditioned drift, deprioritize (a). Tooling: no
  existing flag measures keep_text=False drift (`grad_audit` drift path uses
  the normal assembled pass); a small standalone forward script or a
  `grad_audit` extension is owed — coordinator-owned, ~0.05–0.3 GPU-h
  class (NOT-VERIFIED exact cost).

### 2b. Rank 3 — (b) Distillation restricted to DE-capability replay rows

- **Arm:** base recipe, λ=1.0, but anchor rows = replay rows with
  `language == de` only (the manifest's DE capability pool: ç/x rows +
  speaker-stratified general DE — §37 construction), instead of all replay
  rows (which include the 70% PV pool). PV rows keep LSD replay training;
  they lose only the velocity anchor.
- **Hypothesis (HYPOTHESIS):** anchoring every replay row spends gradient
  budget and plasticity on PV rows whose retention is comparatively robust,
  diluting the per-row anchor pressure on DE function; concentrating the
  same λ on DE rows (loss is a mean over selected frames, so magnitude is
  preserved, variance rises as frames/step fall ~3–5×) cuts DE residual
  further at equal ES cost. Counter-hypothesis (also live): PV macro
  already fails at λ=1 (+0.0145, driven by xh +0.040 / sw +0.028) — removing
  the PV anchor may worsen PV, and the diffuse DE residual (78%
  other-subs) may live in general-DE contexts the capability pool
  under-covers (Neon #7 H1/H0 replay-support warning).
- **Matched control:** SEQDIST λ=1 broad-anchor (existing). Falsifiers:
  DE paired Δ vs SEQDIST improvement <0.008 → restriction does not help DE;
  PV macro worsening >+0.010 vs SEQDIST (paired) → breadth was load-bearing
  for PV. Either falsifier is a §37-relevant result, not a failed run.
- **Code change (small trainer revision, acquire3-only):** today
  `anchor_rows = arange(batch) >= n_donor` (position-based,
  `acquire3.py:789`). Exact change: add CLI `--anchor-rows-language`
  (default empty = current behaviour), store in locked options
  (`RESUME_LOCKED` + back-compat default for pre-existing checkpoints,
  following the r8 precedent), and in the training loop compute the anchor
  mask from the drawn rows' `language` fields intersected with the replay
  tail (`acquire3.py:834-838` site; rows are in hand before `collate`, so
  `objective3.py` is untouched). Refuse (fail closed) if the filter matches
  zero replay rows in the manifest. Telemetry: log anchored-row count per
  aggregated row. Tests owed: mask correctness vs drawn-row languages;
  bit-identical total/telemetry when filter empty (current path);
  zero-match refusal; mutation (ignore filter → test fails). Review:
  independent code+test review (Neon #8 pattern), worker torch tests,
  symmetric deployment with SHA-256 + env fingerprint, new queue stage
  registration if the guard requires it. Estimate: hours of code, one
  review cycle — materially cheaper than (c)/(e), not free.
- **Zero-code cousin (not a substitute):** reweighting the replay manifest
  itself toward DE changes LSD replay *and* anchoring together — confounded,
  and it spends PV replay share. It cannot support a claim about anchor
  restriction; listed only so it is not mistaken for this arm.
- **Cost:** screen envelope ≈2.05 GPU-h + code/review cycle. Train wall
  slightly *lower* (fewer anchored frames; teacher velocity pass still runs
  on masked selection only — actually `tz` backbone pass still runs on all
  replay rows; saving is only in `flow_net` masked frames. Treat as ≈1.0×).

### 2c. Rank 5 — (c) Layer-band-restricted "velocity" matching

- **Feasibility verdict first:** as stated, this variant is **not
  implementable via existing hooks**, because velocity matching is
  inherently full-path: `anchor_vel_term` compares `flow_net(z)` outputs
  where `z` is post-L23 (`objective3.py:88-93,287-316`), so its gradient
  flows through encoder + all 24 layers + `flow_net` by construction. There
  is no per-layer capture in `_backbone_z` (monolithic `fl.transformer(x)`
  call). "Restricting velocity matching to a band" therefore collapses into
  hidden-state matching at band boundaries — variant (d2) below. Any design
  claiming band-restricted *velocity* matching without new capture code is
  incoherent; the honest arm is (d2).
- **Evidence gate:** Neon #5 Q4 outcome 3 allows band restriction only if
  drift/conflict localizes (>70% of ‖Δh_DE‖ or ⟨g_DE, dESstep⟩ in a narrow
  sub-band). Current evidence (PhaseA2): at the SEQ point (not the branch
  point) backbone cosines are small-negative everywhere (bands ±0.008, worst
  subgroup bb_L01_attn −0.060; encoder −0.167 is the only strong conflict);
  the 4-row drift smoke shows broad L01-upward elevation and is explicitly
  plumbing-only. The deciding 64-row branch-point audit (PhaseA2 §6a) is
  **pending coordinator queue** — localization is INCONCLUSIVE today.
- **Cost if ungated:** largest of all variants (new capture hooks, new loss
  terms, full review/registration cycle — see 2d). Rank last; build only if
  the 64-row audit localizes drift *and* (a)/(d1) have failed.

### 2d. Rank 2 — (d) Hidden-state distillation alternatives

Two sub-forms with very different costs; do not conflate them.

**(d1) Final-conditioning `z` anchor added to velocity (zero code).**
Arm: SEQDIST + `--anchor-z-weight w_z > 0` (existing flag,
`acquire3.py:122-123`; term in `anchor_terms`, `objective3.py:271-284`:
relative MSE of student vs frozen-parent `z` on anchor rows).
Hypothesis: velocity matching controls `z` drift only indirectly (through
`flow_net` output); direct `z` matching closes any residual conditioning
drift that `flow_net` can compensate for on replay rows but that generalises
poorly free-running. Diagnostic value either way: if `z` is already pinned
by the velocity term, (d1) ≈ SEQDIST and the residual is downstream
(`flow_net`/CFG/exposure); if (d1) improves DE Δ ≥0.008 paired, upstream
drift was still live. Known blind spot (MEASURED from tests, Neon #7):
`anchor_z` gradient reaches enc+transformer+out_norm+z_proj but **not**
`flow_net` — so (d1) cannot substitute for velocity matching, only complement it.
Calibration (zero-GPU pre-step): `anchor_z` magnitude during SEQDIST is
logged by the trainer (`objective3.py:215`) but was not extracted into
`telemetry_rows.csv`; extract its late-training median from the worker
`train_telemetry.jsonl` and set `w_z` so `w_z·anchor_z ≈ 0.01–0.02 × flow`
(the λ=1 velocity weighted-ratio scale). Neon #7's prior range λ_z∈[2,10]
is consistent with relative-MSE scale ~0.01; the extracted median replaces
the guess. If extraction is impossible, a 6-step smoke cannot calibrate
(step-0 anchor_z ≡ 0 at the fork by construction) — then (d1) waits.
Falsifier: paired DE Δ vs SEQDIST improvement <0.008 at calibrated `w_z`.
Cost: one screen ≈2.05 GPU-h envelope, zero code, zero smoke beyond the
standard entry (flag path already exercised by §28-era arms at z_weight=0;
NON-blocking: `anchor_z` value path is pre-r8 code). Ranked below (a)
because the pathway is partially redundant with velocity matching, above
(b) because it is free of code cost.

**(d2) Intermediate hidden-state matching at layer boundary/band (new code).**
Arm form: relative-MSE matching of `h^(l)` student-vs-teacher for
`l ∈ {17}` or a band `{l1..l2}`, optionally composed with velocity.
Exact code change owed (trainer revision): `_backbone_z`
(`objective3.py:88-93`) must optionally return intermediate activations —
either by registering forward hooks on transformer layers during the
student/teacher passes or by looping layers (the latter risks breaking
pocket_tts `Transformer.forward` semantics — hooks are the safer surface;
**attribute path `fl.transformer.layers` is NOT-VERIFIED in this repo**
(pocket_tts is external/pinned on workers) and must be confirmed on the
worker copy before lock). Captured tensors must be sliced to valid audio
frames (prefix offset, as in `_backbone_z`) before the loss; student
captures retain the graph, teacher runs under `no_grad` with existing
RNG-snapshot discipline (`body_rng` restore) so dropout draws stay matched.
Tests owed: zero-at-identity per captured layer; gradient attribution
(layers ≤ captured boundary nonzero from the hidden term, layers above and
`flow_net` exactly zero — the discriminating test vs velocity matching);
RNG neutrality; bit-identical loss/telemetry with the new weight at 0;
mutation (detach captured activations → attribution test fails). Review +
registration: full cycle (independent implementation review on the diff,
worker tests, symmetric SHA deployment, smoke, stage registration) — the
most expensive code path in this design after ARCH-03. VRAM: capturing
full-sequence activations for student+teacher at several layers until
backward; budget in the smoke.
Gate: build only under the same conditions as (c) — 64-row branch-point
audit localizes drift, or (d1) shows upstream drift is live but final-`z`
matching is insufficient.

### 2e. Rank 4 — (e) Two-phase acquire-then-consolidate schedule

- **Form that matches the hypothesis:** Phase 1 acquires ES unconstrained
  (already exists for s11: SEQDEESR-S11, and SEQREP-S11). Phase 2 starts
  from the Phase-1 checkpoint (student has ES, DE already degraded) and
  consolidates toward the DE parent's function on replay rows while LSD on
  ES donor rows holds ES. This is Neon #7 Q5's "direct sequential +
  parent distillation, staggered" — distinct from multi-teacher
  consolidation (two simultaneous teachers), which needs a two-teacher
  objective and is out of scope/cost here.
- **Why it is not runnable today (MEASURED from code):** the trainer's
  frozen teacher **is** the init parent — same checkpoint, same weight
  selection (`acquire3.py:566-592`: teacher built from `ck`/`pck` ==
  `--parent`). Phase 2 as desired needs init=SEQDEESR (ES-trained) with
  teacher=DEACQ (DE function): a `--anchor-teacher-parent` separation.
  The degenerate runnable form (init=teacher=SEQDEESR, anchor replay rows
  to the already-degraded DE function) anchors DE rows to a teacher that
  has forgotten DE — the velocity term would fight LSD recovery on those
  rows. Do not run the degenerate form; it cannot support the hypothesis.
- **Exact code change (acquire3-only, moderate):** optional
  `--anchor-teacher-parent PATH` (+`--anchor-teacher-weights`); teacher
  encoder extended to the student's language list using the existing
  donor-admission precedent (`acquire3.py:573-574`: `add_language` zero-row
  for the donor language the teacher lacks — for DEACQ teacher that is the
  `es` row; anchor rows are replay-only so the zero `es` row is never read
  by the anchor loss, but the language-list asserts at `:577-580` must pass);
  atomic-vocab equality assert unchanged (both checkpoints 229 — PhaseA2 §3,
  MEASURED). New locked options; resume must lock teacher-parent identity.
  Tests: teacher≠init fork term equals the measured inter-checkpoint drift
  (nonzero — the identity test becomes a *value* test against a forward-only
  reference); frozen-teacher assert; bit-identical behaviour when teacher
  parent == parent (default). Review/registration: one independent review
  cycle + symmetric deploy + smoke (heavier than (b): provenance now spans
  two checkpoints).
- **Hypothesis / falsifier:** joint distillation during acquisition taxes
  ES plasticity (rigidity while learning); staggering lets ES reach its
  ceiling first, then consolidation recovers DE without re-learning ES.
  Falsifier: Phase-2 paired DE Δ improvement vs SEQDIST <0.008, or ES PER
  >0.095 after consolidation (Phase-2 ES forgetting), or §37 PV worsening
  vs SEQDIST. Trigger condition (pre-committed): run only if λ=2 hits the
  ES-DEGRADES branch (§1.2) or (a)+(d1) both fail — i.e. rigidity/schedule
  evidence exists. Absent that trigger, (e) spends a code cycle to test a
  schedule nobody has implicated yet.
- **Cost:** Phase 1 sunk (existing checkpoints); Phase 2 = one screen
  ≈2.05 GPU-h envelope + code/review cycle.

### 2f. Ranking summary

| rank | variant | code change | review/registration | screen cost (envelope) | decisive falsifier |
|---|---|---|---|---|---|
| 1 | (a) null-branch p=0.5 | none (6-step null smoke owed) | none new | ~2.1 GPU-h | paired DE gain vs λ1 <0.008 |
| 2 | (d1) +final-z anchor | none (calibration extraction owed) | none new | ~2.05 GPU-h | paired DE gain vs λ1 <0.008 |
| 3 | (b) DE-rows-only anchor | acquire3 flag+mask | 1 review cycle | ~2.05 GPU-h | DE gain <0.008 or PV macro +>0.010 vs control |
| 4 | (e) two-phase consolidate | acquire3 teacher separation | 1 review cycle (2-ckpt provenance) | ~2.05 GPU-h (phase-2 only) | DE gain <0.008 or ES >0.095 post-consolidation |
| 5 | (c)/(d2) band/intermediate hidden | objective3 capture hooks | full cycle + stage | ~2.05 GPU-h + VRAM risk | gated: 64-row audit localization first |

## 3. ARCH-03 soft preconditioning: what would justify it now

ARCH-03 recovered form (arch-recovery catalogue): null-space projection of
donor gradients against cached replay-activation covariance (Neon,
2026-12-11, `docs/IDEA_INVENTORY.md:208-209`), revived by Neon #5 only in
**soft** form: `g̃_ES^(l) = (I + λ·C_DE^(l))^{-1} g_ES^(l)` on L0–17 linear
projections, `C_DE^(l) = E[h_DE^(l) h_DE^(l)ᵀ]` at θ_DE@500, zero inference
cost. Hard null-space projection was rejected by Neon #5 itself (shared
low-frequency speech activations → capacity starvation). PCGrad (ARCH-02)
is the dead sibling: PhaseA2's SEQ-point cosines (bands ±0.008, worst
backbone subgroup −0.060) lean against it, but the branch-point trigger
test is still pending the 64-row audit (§2c).

**Rule-2 conditions (Neon #7 Q2, `NEON_RAW7:112-116`) — prototype
`(I + λC_DE)^{-1}` on L0–17 only if ALL hold:**

1. Causal module-swap localizes **≥70%** of DE PER degradation strictly
   inside L0–17 (flow_net + L18–23 + other_backbone combined <25%);
2. L0–17 activation covariance is strongly low-rank: `r_eff/d ≤ 0.20`
   (participation ratio `(tr C)²/(d·tr C²)`), top-20% singular vectors
   capture ≥80% variance;
3. `ΔW_ES` concentrates in the DE subspace: `ρ_l = ‖ΔW_ES,l U_DE,l^(k)‖²_F /
   ‖ΔW_ES,l‖²_F ≥ 2.0×(k/d_l)` **and** ≥0.40, at k capturing 80% of tr(C_DE);
4. Either `L_vel` fails **due to ES rigidity**, or the run explicitly tests
   replay-free sequential updates.

Plus Neon #7 Rule 0 (replay-support gate runs first: if in-pool replay
utterances degrade <0.008 while general DE degrades >0.030, broaden replay
before any mechanism choice) and Rule 1's default-to-distillation triggers.
Supporting older form (Neon #5 Q4 outcome 2): cosines in −0.05..+0.20
(raw + PV-projected) **with** `ρ_act > 0.70` (top-k subspace capturing 80%
of C_DE; overlap `Tr(U_DEᵀ C_ES U_DE)/Tr(C_ES)`) **and** drift peaking in
L0–17 → close PCGrad, go distillation → ARCH-03 on top-drift blocks. Note
`ρ_act` (#5, activation-overlap) and `ρ_l` (#7, ΔW-energy fraction) are
different metrics; a future audit must report both, not substitute one.

**Status against Rule 2 today: 0 of 4 conditions measured-met.**

| condition | status | evidence |
|---|---|---|
| (1) module-swap ≥70% in L0–17 | NOT MEASURED | No swap run exists. I2 graft locus (L0–17) is suggestive (arch-recovery §2) but is a different intervention (weight graft, FR/caps readout), not a DE-PER swap decomposition. |
| (2) C_DE low-rank | NOT MEASURED | No covariance spectrum computed. `grad_audit` v1 reports mean-only drift (PhaseA2 §7: ρ_act not implemented). |
| (3) ΔW_ES subspace concentration | NOT MEASURED in this form | Weight-delta cosine +0.055 (Neon #5 FILE6) is a direction cosine, not ρ_l. |
| (4) L_vel rigidity failure | NOT MET (contrary evidence) | At λ=1 ES **passed** with margin 0.0883≤0.095 (pooled). Rigidity would be evidenced by the λ=2 ES-DEGRADES branch (§1.2) — unread. |
| (#5 support) ρ_act>0.70, drift peaks L0–17 | NOT MEASURED / plumbing only | 4-row smoke drift broad from L01 up (PhaseA2 §4); 64-row branch-point run (a) pending. |

Owed measurements, in order: (i) PhaseA2 run (a) 64-row branch-point audit
(cosines at fork + real drift; coordinator-queued, Neon #5 estimated
~0.3 GPU-h class); (ii) extension of that audit (or a sibling forward pass)
to per-layer covariance spectra + ρ_act/ρ_l — tool work, CPU-cheap to
design, GPU-minutes to run; (iii) causal module-swap gens (enc / L0–17 /
L18–23+other / flow_net swaps into DEACQ, DE panel read) — each swap is a
gen+score screen fraction (~0.3 GPU-h envelope class per swap panel;
NOT-VERIFIED exact). Items (i)–(iii) are also exactly the measurements
that gate variants (c)/(d2). Until (1)–(3) are measured and (4) flips,
ARCH-03 stays **held behind distillation**, per both Neon #5 and #7.

**Trainer-revision cost, ARCH-03 vs §2 variants.** ARCH-03 needs: offline
per-layer covariance extraction at θ_DE (artefact + hash + provenance);
per-matrix regularised inverse/Cholesky (1024×1024-class objects across
L0–17 projections); an **optimizer-hook** gradient transform in the
training loop with an explicit, reviewed answer to the Adam-interaction
question (preconditioning gradients before Adam's second-moment scaling
is distorted by `v̂^{-1/2}` — Neon #7 Q2 point 3; preconditioning the final
step is a different algorithm and must be chosen deliberately); ordering
vs gradient clipping (clip at 1.0 today) and EMA semantics; λ stability
calibration (Neon #5: 10-step stability check); identity-at-λ=0,
subspace-attenuation, RNG and resume tests; independent review; stage
registration; symmetric deployment; smoke. Neon #5's ~2.0 GPU-h covers only
extraction+smoke+screen compute — the engineering/review term dominates
and is **strictly larger than every §2 variant** ((a)/(d1): zero code;
(b)/(e): one acquire3 flag each; (d2): objective hooks but no optimizer
surgery). Scientific discount on top: `C_DE` is frozen at θ0 while velocity
distillation recomputes the exact Gauss–Newton metric
`J_DEᵀJ_DE` at the current θ every step (Neon #7 Q2 point 1) — ARCH-03
pays more engineering for a staler, layer-local approximation. It is
justified only if Rule 2 fires *and* distillation's failure mode is
specifically the one preconditioning addresses (rigidity with a clean
low-rank DE subspace to hide ES updates in).

## 4. Recommended sequence (conditional on the already-queued §45 arms)

Nothing below queues anything; ordering is pre-committed logic for the
coordinator once SEQDIST2 (λ=2, dgx) and SEQDIST-S23 (λ=1, dgx2) read out.

1. **Read λ=2 through §1.2 first.** Its branch selects the operating λ and
   whether any selective screen runs at λ=1 or λ=2. Do not stack (a)/(d1)
   on an undecided λ.
2. **Zero-GPU pre-steps (CPU, worker telemetry extraction):** late-training
   `anchor_z` median (calibrates (d1)); grad-norm/clip fields if present in
   raw SEQDIST telemetry (informs rigidity reading). Rule-0 replay-support
   audit if constructible from existing artefacts.
3. **Tiny-GPU pre-checks (coordinator-queued single entries):** 6-step
   null>0 smoke (gates (a)); unconditional-drift forward measurement
   (gates (a) priority); PhaseA2 64-row branch-point audit (gates (c)/(d2)
   and ARCH-03 evidence (2)/(3) partially).
4. **First selective screen by branch:** IMPROVES+gates-pass → stop,
   confirm operating λ on s23, done. STALLS → (a), then (d1). ES-DEGRADES
   → (a) at λ=1 still admissible (branch coverage ≠ dose), (b)/(e) enter
   consideration per their triggers. NON-MONOTONE → (a) only after the
   telemetry inspection explains λ=2.
5. **Gate-kept builds:** (b) code change only after (a)/(d1) readouts or a
   Rule-0 support finding; (e) only on rigidity evidence; (c)/(d2) and
   ARCH-03 only on audit localization + Rule-2 measurements (§3).

## 5. NOT verified

- SEQDIST train wall time 563 s and any gen/score wall times: not in the
  readout documents (563 s is tasking-supplied; entry-file estimates are
  planning envelopes, scoring estimated 0). All GPU-h figures inherit this.
- Whether the null (`vel_null_prob>0`) GPU path has ever run on a worker:
  unit-tested and Neon #8B-reviewed; no null>0 smoke record found in-repo.
  Serving cfg value for the PV/DE panels (assumed cfg=2 from Neon #7/upstream
  context, not verified against the evaluator invocation used for SEQDIST).
- `anchor_z` magnitude during SEQDIST (logged by trainer; not extracted in
  the readout CSV read here) — (d1) calibration depends on extracting it.
- Per-term gradient norms at any λ (no instrumentation exists); the
  loss-share→gradient-share inference is HYPOTHESIS.
- pocket_tts transformer attribute structure for hooks (`fl.transformer.layers`)
  — external code, not in this repo; (c)/(d2) design assumes the standard
  layout and must confirm on the worker copy.
- Branch-point (θ_DE@500) gradient cosines, ρ_act, covariance spectra,
  module-swap decomposition: none measured. PhaseA2 numbers are at the SEQ
  point (valid there) plus a 4-row plumbing smoke.
- Whether raw SEQDIST `train_telemetry.jsonl` retains grad-norm/clip fields
  (readout extract did not include them); §1.2 telemetry inspection may find
  them absent.
- Exact cost (dev-days) of review/registration cycles; §2/§3 comparisons are
  ordinal (relative), grounded in diff surface area, not measured effort.
- s23 replication of any SEQDIST effect (queued §45, unread): every
  quantitative effect quoted here is single-seed s11.


===== FILE: docs/SUPERVISED_TRACK.md (sections 37-45) =====
## 37. SEQREP: phonetic-capability replay for sequential preservation (PREREGISTERED 2026-12-17 per Neon #5 Q2 Rank 1; stage ANCHOR28)

Mandatory pre-checks done: §34 SEQ replay manifest = r9pool7s only ⇒ DE
share in replay was 0%. Arm: parent DEACQ-S11@500 (EMA), donor ES R1
share 0.25 (exact §34), 500 steps, replay manifest = mixed file built
deterministically: 70% PV pool rows + 30% DE capability pool (DE train
rows containing ç/x plus speaker-stratified general DE R1/R2 rows; 0 eval
rows), `--max-replay-rows 3000` as control. Control = SEQDEESR-S11 (§34).
Gates (Neon): DE retention ΔPER ≤+0.015 (CI-upper ≤+0.020); ç recall
≥0.95 / x FA ≤0.05 (QUOTABLE cell incl. codec tier); ES PER ≤0.095;
PV macro CI-upper ≤+0.020 and caps ≤3. Screen s11 first; s23 confirm
only if pass. Falsifier: DE Δ>+0.020 ⇒ plain-LSD capability replay
insufficient → Rank 2 selective distillation (same manifest).

## 38. T3-C1/C2: matched-seconds controls (PREREGISTERED 2026-12-17 per Neon #5 Q3; stage ANCHOR28)

T3 frag donor exposes ~1/3 donor-seconds/step of B3 (5.0 s vs 14.7 s rows
at equal draws). Complementary pair (s11 screens, B3 recipe otherwise):
- **T3-C1 (full-utterance, seconds-matched down)**: FR R3 donor,
  `--donor-share 0.0833` (≈333 draws × 14.7 s ≈ frag 1000 × 5 s), 500 steps.
  Replay share rises (declared confound).
- **T3-C2 (fragment, seconds-matched up)**: T3 frag donor,
  `--donor-share 0.75` (3000 draws × 5 s ≈ B3 donor-seconds). Replay
  share falls (declared confound).
Decision matrix per Neon #5 Q3 (caps/PER patterns → seconds-confound vs
fragment-structure vs intrinsic-cost). Evals: FR500 full, FR-frag, PV500.

## 39. PT-ACQ: Portuguese R1 acquisition (PREREGISTERED 2026-12-17 per Neon #5 Q5; stage ANCHOR28)

PT is the next informative language: valid floor (0.223-0.229), W2
zero-shot 0.367 (caps 3/100), nasal vowels shared with FR (caps-content
cross-check), Romance stops/rhotics shared with ES. Donor: custom build
(build_dose eligibility yields 0 training readers on the recipe_eu pt
pool): 196 rows / 28 speakers / 0.81 h, eval readers excluded per
pt_dose REPORT, receipted (CC0 recorded). Recipe B3-like (share 0.25,
500 steps, saves 100/250/500), seeds 11+23 on dgx2, FS0-analog control
s11. Evals: PT@100/250/500, PV500@500. Gates: PT PER within 0.05 of
floor AND paired vs zero-shot/FS0 CI<0; retention §31 bounds; caps
reported with late-stop (speech_bounds). Promotion blocked until nasal
contrast cell calibrated (CPU, follow-up) — PER alone never promotes.
Anchor-transfer Stage-1 (FR_R1/DE_R1/W2 → PT dense checkpoints) runs
only if Stage-0 direct FR-vs-DE paired screen supports it.

## 40. SEQENC: encoder-freeze sequential step (PREREGISTERED 2026-12-17; stage ANCHOR28)

Phase A gradient audit at SEQ checkpoint (Neon #5 Q4): backbone
DE-vs-ES gradient cosines ≈0 in all L0–23 bands (PCGrad stays dead);
**encoder_cpe cosine −0.167** — the only substantial conflict.
Arm: exact §34 SEQ recipe (parent DEACQ-S11@500 EMA, ES R1 donor share
0.25, default PV replay, 500 steps, seed 11, dgx) except
`--lr-encoder 0` (encoder frozen). Hypothesis: encoder drift during the
ES step drives DE retention loss (diffuse subs, §7 decomposition).
Gates: DE retention ΔPER ≤+0.0185 (≥50% cut vs SEQ +0.0372) AND ES PER
≤0.095 AND PV caps ≤4. Falsifier: DE Δ unchanged ⇒ backbone drift alone
→ Rank-2 distillation / ARCH-03 preconditioning decision.

## 41. SEQANCHOR + FRNAS ablation (PREREGISTERED 2026-12-17; stage ANCHOR28)

SEQENC (§40) falsified: encoder freeze cuts DE retention loss only
+0.0372→+0.0324 (gate ≤+0.0185) despite encoder gradient cosine −0.167.
- **SEQANCHOR**: exact SEQREP arm (DE parent, ES donor, mixed capability
  replay) + existing §28 parent-anchored EOS-logit matching on replay
  rows (`--anchor-eos-weight 0.01`, `--anchor-z-weight 0` — anchor eos
  only; r7 machinery, no new code). Gates as §37. Falsifier: DE Δ still
  >+0.020 ⇒ existing anchor insufficient → velocity distillation (r8).
- **FRNAS**: FR donor = R3 rows whose final segment is NOT a nasalized
  vowel (608 rows, 0% nasal-final vs R3 16%), B3 recipe otherwise, seeds
  11+23. Control = B3 (16% nasal-final, caps 10/13). If caps ≤4 ⇒
  nasal-final load causally drives caps (with PT caps 11/12 convergent).
  Donor receipt: filtered-R3 manifest (rows verbatim from R3).

## 42. PT-ANCHOR Stage-1: matched-parent transfer test (PREREGISTERED 2026-12-17 per Neon #5 Q5; stage ANCHOR28)

Stage-0 screen (zero-shot PT PER by parent@500, paired): W2 0.364,
FR_R1 0.376 (Δ vs W2 +0.012 ns), DE_R1 0.399 (Δ +0.034 CI>0), ES 0.404;
direct FR-vs-DE −0.0223 CI [−0.035,−0.009] — screen criterion met
(magnitude ≥0.020, CI<0) though FR parent remains worse than W2.
Stage-1 causal arms (s11, PT R1 donor, saves 50/100/200/350/500):
W2→PT (dgx), DE_R1@500→PT (dgx), FR_R1@500→PT (dgx2). Metrics: PT PER
@100 (primary), steps-to-80%-gain S*, PT@500, PV500 caps@500.
Supported iff FR-parent beats DE-parent by ≥0.015 PT PER @100 (CI<0)
OR S* cut ≥40%, without PV caps >4. Falsified if FR≈DE within ±0.005
at 100 and 500 (generic warmup only).

## 43. D1-SCREEN: EOS-head refit on UPB-native B3@500 (PREREGISTERED 2026-12-17; inference-only + derived checkpoint)

Historical D1 (Mixed21, Nov 2026; `reviews/20261217_eosrepair/`): refit
only the linear EOS head by logistic regression on the checkpoint's own
free-running CFG-combined states (L2 1e-3 to original head, conservative
audio-derived labels, bias shift calibrated on a separate split) →
caps .196/.149→0 with zero acoustic-weight changes. Tools ported
2026-12-11 but never run on UPB-native. Screen here:
1. Head-silenced dumps of B3@500 (EMA) on PV panel, seeds 11+29.
2. Content-end labelling (eos_label_dump, ctc_prefix) + fit
   (eos_fit_adapter, D1 tool unchanged, L2 1e-3 fixed a priori) with
   speaker-split fit/replay/confirm; offline replay screen first.
3. Derived checkpoint (head swap only, equality proof) → free-running
   PV500 gen. Gates: calibrated caps ≤4 (B3@500 = 10), macro Δ vs B3
   within ±0.015 (head-only ⇒ PER guard), FR500 spot PER unchanged ±0.01.
Falsifier: offline replay does not cut caps ≥50% at ≤2% early-stop on
replay split ⇒ D1 does not transfer to UPB-native regime. A refitted
checkpoint is never a training parent (playbook rule).

## 44. TRIM: target-end trim prevention arm (PREREGISTERED 2026-12-17; stage ANCHOR28)

Upstream lineage (#244/#394/#397/#353): training targets should end at
linguistic content, not carry trailing silence that teaches late EOS.
Arm: exact B3 recipe (FR donor, share 0.25, 500 steps saves 100/250/500,
seeds 11 dgx + 23 dgx2) except donor AND replay audio trimmed at
speech_bounds energy-end +0.15 s (rows with trail <0.1 s verbatim;
replay = deterministic 3000-row stride subset, declared deviation).
Control: B3 (whole-file targets). Evals: FR@500, PV500@500 (+frag@500).
Gates: PV caps ≤4 both seeds (B3 10/13); FR PER Δ vs B3 ≤+0.01;
speech_bounds trail>5s rate on FR/PV gens ≤ B3. Falsifier: caps
unchanged (≥8) ⇒ trailing-silence content is not the caps driver
(consistent with November experiment-X negative at its dose).
Combination note: TRIM × D1 evaluated only if TRIM alone shows effect.

- **Rejected first arms (recorded):** (b) terminal-margin hinge (blunt,
  can raise global bias → premature crossings/tail deletions); (c) EOS-bias
  fine-tune (symptomatic; S1/S2 falsified head locus); (d) duration/stretch
  penalty (ill-posed under teacher-forced flow-matching without rollouts).

## 45. SEQDIST readout + dose escalation (PREREGISTERED 2026-12-17 night session; stage VELDIST8)

SEQDIST s11 (λ_vel=1.0, §37 manifest/recipe, parent DEACQ-S11@500) READ OUT
(`reviews/20261217_seqdist/REPORT.md`): overall FAIL vs §37 gates — DE Δ
paired vs parent +0.0144 [+0.0051,+0.0237] (CI-upper >+0.020), PV macro
CI-upper +0.0287, PV caps valid-only 4 (>3); ç PASS (recall 0.9558, x FA
0.0429, coverage 296/296), ES PASS (0.0883 ≤0.095). But vs matched controls
the effect is material: DE Δ −0.0226 [−0.0335,−0.0122] vs SEQREP and
−0.0217 vs SEQANCH (eos-anchor-only), i.e. residual DE loss ~60% below every
prior preservation screen (+0.032…+0.037). Telemetry: λ_vel=1.0 contributes
only ~0.9% of late-training flow loss (weighted ratio median 0.0090) — the
dose is far from saturation. Residual DE regression is diffuse (other
subs 78%), not ç|x-specific.

Arms (s11 screen first; envelope justification: result-motivated dose
response + independent seed confirmation of a measured partial effect):
- **SEQDIST2 (dgx)**: exact SEQDIST recipe with `--anchor-vel-weight 2.0`
  (single-variable dose escalation). Gates as §37. Decision: if DE Δ
  improves monotonically vs λ=1.0 without ES loss (ES ≤0.095), escalate to
  λ=4 screen; if DE Δ stalls or ES degrades, the operating point is near
  λ=1–2 and selective-distillation design (per-regime/per-subgroup) follows.
- **SEQDIST-S23 (dgx2)**: exact SEQDIST recipe, parent DEACQ-S23@500, seed
  23, λ=1.0. Purpose: seed replication of the partial effect (paired DE Δ
  vs s23 parent; §37's s23-confirm-only-on-pass is amended here because the
  s11 effect vs matched controls is CI-excluding-zero while gates fail on
  margins — recorded deviation, not a gate weakening: §37 gates stand for
  any promotion claim).
- **EOSPIPE (dgx2, after SEQDIST-S23)**: head-silenced dumps of SEQDIST-S11
  EMA on PV11/PV29/DE11 panels (entry drafts
  `reviews/20261217_eospipe/EOSPIPE_SEQDIST_DUMP_ENTRIES_20261217.json`),
  then official eos_repair diagnose→fit→validate→export on CPU; post-repair
  free-running PV+DE gens queued only after export exists. Tool stays
  Experimental; no promotion on caps alone (full §43-style gates on the
  derived checkpoint: calibrated caps, macro Δ, DE PER guard).
Third cumulative acquisition (DE→ES→PT-distill) is designed but NOT queued:
it fires only if a λ operating point passes §37 DE/ES gates on s11.

**SEQDIST2/s23 READ OUT (2026-12-17 night; `reviews/20261217_seqdist2/REPORT.md`):**
λ=2 branch = STALLS per DESIGN §1 (λ2−λ1 DE paired +0.0007 [−0.0074,+0.0093];
ES 0.0933 pass at 0.0017 margin; ç FA fails by one token on the real rule).
No λ=4; operating point λ=1.0. SEQDIST-S23 λ=1 replicates the vs-parent DE
regression (+0.0139 [+0.0057,+0.0223]) but PV caps valid-only 9 vs parent 0
FAIL. Next per DESIGN §2 rank-1: **SEQDISTNULL** (exact SEQDIST recipe +
`--anchor-vel-null-prob 0.5`, λ_vel=1.0; 6-step GPU smoke PASS — fork
anchor_vel exactly 0.0, null fraction ≈0.5 active). Gates as §37. Rank-2
(d1) final-z anchor arm waits for the zero-GPU `anchor_z` calibration from
SEQDIST telemetry (target w_z·anchor_z ≈0.01–0.02×flow).
**SEQDISTZ (dgx2, queued behind EOSPIPE dumps)**: exact SEQDIST recipe +
`--anchor-z-weight 0.5` (calibration: SEQDIST late-median anchor_z 0.0081,
flow 0.301 ⇒ w_z=0.5 ⇒ ≈0.013×flow, inside the DESIGN §2 band; flag exists
in r8 CLI, default 0). Gates as §37. EOSPIPE: official-tool CPU pipeline on
SEQDIST-S11 dumps (diagnose→label→fit→validate; export only on validate
PASS) — tool remains Experimental.

===== END OF INPUT =====
