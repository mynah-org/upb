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
