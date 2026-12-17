# SEQDISTNULL-S11 (λ_vel=1.0, anchor_vel_null_prob=0.5) — paired readout (2026-12-17)

CPU-only readout of the null-branch velocity-distillation screen on dgx. All numbers
below were recomputed from the artifacts on dgx (`~/upb-runtime/exp/nc1/...`);
preliminary unpaired numbers in the tasking were treated as unverified and re-derived
(they matched: DE pooled 0.1004 caps 5/100; ES pooled 0.0882 caps 1/100; λ1 rechecks
in §1/§3). No GPU job was queued; no queue entry was created or modified; no worker
artifact was modified by this readout. The only worker writes were in a scratch dir
`/tmp/seqdistnull_readout/` (removed after readout; §7/Appendix). All analysis Python
ran on dgx via `$UPB_STAGE/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `$UPB_STAGE` is the deployed staging root).
This report + `analyze_seqdistnull.py` + CSV/JSON outputs live in
`reviews/20261217_seqdistnull/`.

**PV scoring state (checked first, 21:35 UTC):** the queued PV score entry
`SA-E1-DGX-SEQDISTNULL11-PV500-SCORE` was already **PASS** (finished 21:33:44 UTC)
and `SEQDISTNULL-S11PV500-EMA_preserve/recognition.json` was present — no wait was
needed and PV is not pending. DE/ES scoring/provenance state is detailed in §6:
their queue SCORE entries remain BLOCKED and the GEN entries INCONCLUSIVE (the
`gen_fr500e` expect-path template bug), while `preserve/` recognition files exist
from the coordinator's manual `preserve_score.sh` recovery (tasking; §7). I did not
need to run `preserve_score.sh` myself and did not touch the queue.

**Status: PROVISIONAL** (single-seed s11 screen; the ç|x exporter/calibration chain is
the provisional one of `reviews/20261217_contrasts/REPORT.md` §1 — unit-tested, not yet
independent-reviewed; see §4/§7).

## Arm identity (verified from train config.json, not assumed)

| arm | parent | donor | replay | anchors | steps/seed |
|---|---|---|---|---|---|
| SEQDISTNULL-S11 | DEACQ-S11 ckpt500, EMA (sha `540bfcdb…`) | ES R1, share 0.25 | `seqrep_replay/replay_mixed.jsonl` (2099 rows) | vel λ=1.0, **null_prob 0.5**; eos λ=0.01; z 0 | 500 / s11 |
| SEQDIST-S11 (λ1 comparator) | same | same | same manifest | vel λ=1.0, null_prob 0.0; eos λ=0.01; z 0 | 500 / s11 |

Train queue entry `SA-E1-DGX-SEQDISTNULL11-TRAIN` PASS (21:07:30–21:20:04 UTC;
`train/results.json` COMPLETE, 500 steps). Generations at EMA 500: DE `gen_de500`
(100 wavs), ES `gen_es500` (100 wavs), PV `gen_pv` (188 wavs). Recognition readouts
are `upb_true_cfg2`; DE/ES panels carry generation seed 11 (100 items); PV carries
seeds 11+29 over 12 sentences/language (rw 10), i.e. 188 items / 94 sentence-units.
Identical panel/seed structure to the λ1/λ2 readouts, so all paired contrasts below
are on the full common item sets (100/100 DE, 100/100 ES, 120/120 valid-PV items;
0 only-one-side items in every pair).

Primary CIs: deployed STIT paired tool (`experiments/nc1/paired_recognition.py`,
percentile bootstrap over sentence-units, boot=10000, STIT pin `8b9631f`). An
independent bootstrap (`analyze_seqdistnull.py`, seed 20261217, 20000 reps, same
semantics/boot as the λ1/λ2 readouts) agrees to ≤0.0002 on DE/ES; both where relevant.

## Verdict summary

**Branch verdict (Neon #9 rules, §6): STALLS.** NULL-vs-λ1 paired DE Δ = **+0.0054**
[−0.0037, +0.0151] — the point moves the wrong way by 0.0054 (< 0.008), the CI
includes 0, sign p = 1.0, and the CI excludes a −0.008 gain (lower bound −0.0037).
This is not IMPROVES (requires Δ ≤ −0.008), and no ES-rigidity trigger fires (§2).
Per DESIGN §2a's pre-committed falsifier this is a NEGATIVE for "adding the
null branch at p=0.5/λ=1 helps DE", scoped to this tested form/recipe/seed only —
not a claim that unconditional drift is zero (§5 measures it directly).

§37 gates for SEQDISTNULL (conjunctive; each clause reported): **FAIL overall** —
DE vs parent fails both clauses (+0.0198 > +0.015; CI-upper +0.0301 > +0.020);
PV macro CI-upper +0.0322 > +0.020. ES pooled 0.0882 ≤ 0.095 PASS; ç cell PASS under
both calibration rules (§4, with the do-not-branch caveat); PV caps valid-only
**3** ≤ 3 PASS at the bound. (λ1 failed DE-CI/PV-macro/PV-caps and passed ç/ES;
NULL additionally fails DE point and passes caps at the bound.)

## 1. Paired DE readout (primary retention quantity)

Per-item PER = edits/ref_len; units = sentences (100/100 both sides every pair,
0 only-one-side items).

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQDISTNULL vs DEACQ parent** | 0.1033 | 0.0835 | **+0.0198 [+0.0105, +0.0301]** | 0.0031 | 60/9/31 | 5 / 3 |
| **SEQDISTNULL vs SEQDIST λ1** | 0.1033 | 0.0979 | **+0.0054 [−0.0037, +0.0151]** | 1.0 | 41/18/41 | 5 / 8 |
| SEQDIST λ1 vs parent (recheck, same run) | 0.0979 | 0.0835 | +0.0144 [+0.0051, +0.0237] | 0.0031 | 60/9/31 | 8 / 3 |

Independent bootstrap: NULL-vs-parent +0.0198 [+0.0105, +0.0301]; NULL-vs-λ1 +0.0054
[−0.0035, +0.0152]; λ1-vs-parent recheck +0.0144 [+0.0051, +0.0234] (`paired_de.csv`).

Reading (MEASURED):
- NULL does not improve DE at all on this panel/seed: nominally worse than λ1 by
  +0.0054 with sign p = 1.0 (41 units better, 41 worse). The 95% CI [−0.0037, +0.0151]
  includes 0 and excludes −0.008, so a pre-committed "improves" gain (Δ ≤ −0.008)
  is not merely unproven — it lies outside the interval. DE caps nominally improve
  (5 vs λ1's 8; STIT binary sign p = 0.375 over units — not significant).
- The λ1-vs-parent regression rechecks exactly (+0.0144, same CI as the λ1 readout),
  so the NULL-vs-λ1 contrast is on a verified comparator; the NULL-vs-parent
  regression (+0.0198) is ~0.005 larger in point terms. §37 DE gate for NULL: **FAIL**
  both clauses (interval entirely above 0).

## 2. ES acquisition and rigidity check

SEQDISTNULL ES500: pooled PER **0.0882**, mean-utterance 0.0904, caps 1/100, status
COMPLETE, valid language. Pooled ≤ 0.095 → **PASS** §37 ES gate (margin 0.0068;
MEASURED). Paired vs λ1 ES (same 100 items): mean-utt Δ **−0.0006 [−0.0063, +0.0050]**
(STIT; own bootstrap [−0.0062, +0.0050]), sign p 1.0, units 42 better / 41 worse /
17 tied, caps 1 vs 0. (λ1 ES for reference: pooled 0.0883, mean-utt 0.0910, caps 0 —
ES is essentially unchanged from λ1.)

Rigidity triggers (Neon #9 / DESIGN §1.2 ES-DEGRADES): pooled > 0.095 — **no**
(0.0882); mean-utt Δ vs λ1 > +0.010 — **no** (−0.0006); late-median `flow` lift
> +0.02 vs λ1 — **no** (−0.0001, §5). No rigidity clause fires; the STALLS branch
is not an ES-degradation branch.

## 3. PV panel (parent-language retention)

Valid languages (identical in all arms): **cs, en, it, sw, xh valid; hi, rw, yo
invalid** (recogniser fails its real-speech floor there). Per-language items 24
(12 sentences × seeds 11/29), rw 20 (10×2).

Per-language paired Δ NULL vs parent (mean-utt; STIT t-intervals at 12 units; caps
NULL/parent items):

| lang | valid | Δ (STIT 95% CI) | caps NULL/parent |
|---|---|---|---|
| cs | ✓ | +0.0143 [−0.0084, +0.0370] | 0 / 0 |
| en | ✓ | +0.0010 [−0.0226, +0.0247] | 1 / 0 |
| it | ✓ | +0.0124 [+0.0013, +0.0234] | 1 / 1 |
| sw | ✓ | +0.0417 [+0.0018, +0.0815] | 0 / 0 |
| xh | ✓ | +0.0288 [−0.0181, +0.0756] | 1 / 0 |
| hi | ✗ | +0.0082 [−0.0065, +0.0230] | 1 / 1 |
| rw | ✗ | +0.0307 [−0.0182, +0.0795] | 0 / 0 |
| yo | ✗ | −0.0171 [−0.0616, +0.0273] | 9 / 6 |

Macro over valid languages (unweighted mean of per-language paired Δ; valid
languages all have 12 units, so macro = pooled-valid point):
- **vs parent: +0.0196**, STIT ALL_CALIBRATED CI [+0.0072, **+0.0322**]; stratified
  macro bootstrap [+0.0071, +0.0314]. CI-upper > +0.020 either way → **FAIL** §37
  PV-macro clause (MEASURED). The worsening is concentrated in sw (+0.042) and xh
  (+0.029), as at λ1 (sw +0.028, xh +0.040).
- **vs λ1: +0.0051**, STIT ALL_CALIBRATED [−0.0053, +0.0155]; stratified
  [−0.0051, +0.0153] — nominally worse than λ1, interval includes 0. Per-language
  vs λ1: cs +0.0105, en +0.0093, it +0.0037, sw +0.0137, xh −0.0116 (full CIs in
  `paired_pv.csv`).

Caps (historical **valid-only** definition established in the λ1 readout §3;
all-lang in parentheses):

| arm | valid-only caps | all-lang caps | composition (valid) |
|---|---|---|---|
| SEQDISTNULL | **3** | 13 | en 1, it 1, xh 1 |
| SEQDIST λ1 | 4 | 15 | en 2, it 1, xh 1 |
| DEACQ parent | 1 | 8 | it 1 |

Against §37 ≤3: NULL **PASS at the bound** (valid-only). Yo (invalid) is 9/13 of
NULL's all-lang total, as in every arm. (The tasking's preliminary "PV caps valid 4"
rechecks as the λ1 comparator's count, not NULL's.)

## 4. ç|x cell on SEQDISTNULL DE generations

Identical chain to the λ1/λ2 readouts: `make_panels.py gen` joins 100/100 NULL DE
wavs to `de_dose/eval_manifest.jsonl`; `contrast_export.py --pairs "ç:x"` (pinned
recogniser xlsr-53 snapshot `2c733782…`, STIT pin `8b9631f`, neutral ç→x timing
token) reads **296/296 selected tokens (coverage 1.000)** — ç 226/226, x 70/70;
89/100 files carry a token, 0 abstentions (`gen_de_seqdistnull.summary.json`).

Primary rule = real-speech calibration `calib_de_cx.json` (threshold −3.8497,
one-vs-rest; real→real AUC 0.9562, validated), the certified QUOTABLE rule for codec
audio (`codec_compare_de_cx.json`: codec→codec AUC 0.9418/BA 0.9291; cross
real-rule-on-codec recall 0.9232, twin FA 0.0330, ΔFA −0.0045, coverage 0.9944).
Codec-fitted rule (threshold −3.7168) as sensitivity.

| system / rule | ç recall | x FA | cell gate (≥0.95 / ≤0.05) |
|---|---|---|---|
| **SEQDISTNULL, real rule (primary)** | **222/226 = 0.9823** | **2/70 = 0.0286** | **PASS both** |
| SEQDISTNULL, codec rule (sensitivity) | 221/226 = 0.9779 | 1/70 = 0.0143 | PASS both |
| SEQDIST λ1, real rule (λ1 readout §6) | 216/226 = 0.9558 | 3/70 = 0.0429 | PASS both (1-token margins) |
| SEQDIST2, real rule (λ2 readout §4) | 221/226 = 0.9779 | 4/70 = 0.0571 | FA FAIL (codec rule: PASS) |
| DEACQ parent s11 (contrasts §4) | 225/226 = 0.9956 | **5/70 = 0.0714** | FA fail — baseline |

Gate arithmetic for NULL (primary rule): recall ≥0.95 needs ≥215/226 tokens — 222
passes **7 tokens above the minimum passing count**; FA ≤0.05 allows at most 3/70
judged-ç x tokens — 2 passes, **one token below the maximum passing count**. The
codec sensitivity agrees on the verdict with one-token differences on each token
class, so the PASS does not hinge on rule choice.

**Do-not-branch caveat (Neon #9 Q5.1, binding here):** the DEACQ parent itself
fails the ç FA clause (5/70), so no promotion or branch decision is taken on
one-token ç FA flips. NULL-vs-λ1 differences are +6 recall tokens and −1 FA token —
inside that fragile band. The STALLS branch (§6) rests on the paired DE Δ (§1) and
does not depend on this cell; the cell is reported as MEASURED-but-fragile, and any
promotion relying on ç|x still owes the independent exporter/calibration review.
Substantively the acquired ich-Laut is retained at 0.982 (NULL) with twin FA in the
same few-token band as every SEQ arm.

## 5. Training telemetry: null-branch activity and feedback discriminator

`train_telemetry.jsonl` holds **20 recorded rows** (steps 1–10, then every 50 to
500) in both arms — per-step resolution between rows is NOT available, and there are
no per-term gradient norms (`grad_norm_backbone` is total-only). All trajectory
statements are over these 20 rows; medians over steps ≥50 (n=10), matching the
λ1/λ2 readouts. The aggregation window behind each ≥50 row was not re-derived from
trainer code in this readout (§7); recorded `anchor_vel_null_frac` values are exact
multiples of 1/6, consistent with 6 replay (anchor) rows per recorded batch.

**Was the null branch active at ~0.5? Yes (MEASURED).** `anchor_vel_null_frac`:
all-20 median **0.500**, mean 0.517; late (≥50) median **0.500**, mean 0.550,
range [0.167, 1.000] (trajectory in `telemetry_rows.csv`); `anchor_vel_null_rows`
late median 3 (of 6 anchor rows). Every recorded row has frac > 0. The λ1 arm's
telemetry rows contain no `anchor_vel_null*` keys at all (verified key lists in
`summary.json`), consistent with null_prob=0.0 — so the contrast is real, not a
logging artefact.

**Null-drift magnitude (was unconditional drift ≫ conditioned?): No.** Late
medians: `anchor_vel_null_rel` 0.001224 vs conditioned `anchor_vel_rel` 0.001484
(per-row ratio median 0.82×); raw `anchor_vel_null` 0.001760 vs `anchor_vel`
0.002207 (per-row ratio median 0.78×). Unconditional drift existed at a comparable,
slightly smaller magnitude than conditioned drift. DESIGN §2a's supporting-telemetry
pattern (null_rel ≫ cond_rel yet DE does not improve) is therefore **not** observed:
here null drift ≈ conditioned drift, was anchored at p=0.5, and DE still did not
gain ≥0.008 (§1). Loss-magnitude only: the null weighted term (median late
`anchor_vel_null_weighted_ratio` 0.00278) is ~0.28% of the flow loss (~0.30); the
conditioned term (`anchor_vel`/flow) is ~0.73% median late; total ~1%, as at λ1
(~0.9%). Loss share ≠ gradient share (no per-term gradient norms exist).

**Feedback discriminator vs λ1** (conditioned branch, late medians):

| quantity | λ1 median ≥50 | NULL median ≥50 | NULL/λ1 | step500 NULL/λ1 |
|---|---|---|---|---|
| anchor_vel_weighted_ratio (conditioned) | 0.00902 | 0.00733 | **0.81×** | **0.79×** |
| anchor_vel (raw conditioned) | 0.00272 | 0.00221 | 0.81× | 0.79× |
| anchor_vel_rel (conditioned) | 0.00181 | 0.00148 | 0.82× | 0.79× |
| cond+null weighted ratio (per-row sum) | 0.00902 (cond only) | 0.01069 | 1.18× (median of sums vs median) | 0.98× |
| anchor_eos_weighted_ratio | 1.185 | 1.061 | 0.90× | 0.83× |
| flow | 0.3012 | 0.3011 | Δ −0.0001 | — |

Reading (MEASURED, loss-trajectory only): adding the null branch coincided with
~19% lower conditioned velocity drift (feedback/absorption along the NULL
trajectory — the two mechanisms are not separable at aggregated-row resolution),
while the total velocity loss magnitude stayed ≈ λ1's (step-500 sum 0.01086 vs
0.01108). It did **not** double the dose, and the lower conditioned drift did not
translate into a DE gain (§1). The EOS anchor pathway is materially unchanged
(median weighted ratio 1.06 vs 1.19; the ratio is noisy row-to-row — NULL range
0.23–6.52 — because its denominator is the tiny weighted native EOS term), and the
late-`flow` interference clause of ES-DEGRADES does not fire (−0.0001).

## 6. Branch verdict and provenance

Branch arithmetic against the Neon #9 rules (tasking statement) and DESIGN §2a's
pre-committed falsifier (all contrasts NULL vs λ1):

| branch | definition | observed | fires? |
|---|---|---|---|
| IMPROVES | paired DE Δ ≤ −0.008 (DESIGN §1.2/§2a also: CI-upper <0) | **+0.0054**, CI-upper +0.0151 | **No** (wrong direction; CI excludes −0.008) |
| STALLS | gain <0.008, or \|point diff\| <0.008 / CI includes 0 | \|+0.0054\| = 0.0054 < 0.008; CI [−0.0037, +0.0151] includes 0; ES fine | **Yes** |
| ES rigidity / ES-DEGRADES | ES pooled >0.095, or mean-utt Δ >+0.010, or late flow lift >+0.02 | 0.0882; −0.0006; −0.0001 | No (no clause fires) |
| NON-MONOTONE (DE worsens ≥+0.008) | point ≥ λ1+0.008 | +0.0054 | No (nominal worsening, within noise) |

**NULL's branch: STALLS** (MEASURED for the paired deltas on this panel/seed;
NEGATIVE for the tested form λ_vel=1.0/null_prob=0.5 only). NULL does not pass §37
outright (DE and PV-macro clauses fail, §Verdict), so the Neon #9 "passes §37 →
s23 confirmation of that arm" rule is not triggered for NULL; no s23 NULL
confirmation is indicated by this readout.

**Exact recommended next step if Z also stalls (conditional; Z is read out
separately and is not assessed here):** per Neon #9 (`reviews/20261217_neon9/
RECONCILIATION.md`, "Branch rules adopted for NULL/Z readouts"), if NULL and Z
both stall → run the **Rule-0 in-pool DE replay-support diagnostic (~0.3 GPU-h,
zero code)**, which decides broadened DE replay manifest (zero code) vs
per-language anchor screen (code). NULL alone contributes no partial gain
(point +0.0054 the wrong way), so a zero-code NULL+Z combination / `null_prob=1.0`
escalation is not indicated by this arm; that option in the Neon rules is for the
case where *both* arms show partial independent gains. If Z instead improves, the
coordinator applies the Neon branch table to the pair. Nothing here queues or
authorises any of these steps.

**Provenance / queue state found.** TRAIN PASS; PV GEN PASS; PV SCORE PASS
(finished 21:33:44 UTC — the entry the tasking flagged as possibly pending is
complete, §header). DE500-GEN and ES500-GEN are INCONCLUSIVE and their SCORE
entries BLOCKED: the GEN entries' `expect` stages point at `gen_fr500e/` (the
template path bug) while the runs wrote `gen_de500/` / `gen_es500/` (100/100 wavs
each, verified). The DE/ES `preserve/` recognition files (COMPLETE status,
`source_hashes.sha256`/`recognition.complete` recorded by the wrapper) instead come
from the coordinator's manual `preserve_score.sh` recovery of those already-
generated dirs, per the tasking — I did not re-run scoring, repeated no generation,
and touched no queue entry. The numbers above are MEASURED from those artifacts;
the queue taxonomy for DE/ES remains a separate, unfixed operational defect
(coordinator action, as in the s23 precedent).

## 7. NOT verified / limits

- Single seed (s11) screen; 100 DE units give CI half-width ≈±0.009 (Neon #9 Q5.2),
  so sub-0.008 movements are under-powered by construction — the STALLS verdict is
  scoped to this recipe/panel/seed. No NULL-s23 arm exists and none is triggered
  (NULL does not pass §37).
- ç cell: provisional exporter/calibration chain (no independent review yet);
  generated-vs-real domain gap unmeasured even under the QUOTABLE codec tier.
  The NULL FA margin is one token below the maximum passing count and the parent
  itself fails FA at 5/70 — per Neon #9 this cell must not be branched on
  one-token flips; counts are measured-but-fragile.
- Telemetry is 20 recorded rows per arm; the aggregation window behind the ≥50
  rows was not re-derived from trainer code here (recorded fracs are multiples
  of 1/6). No per-term gradient norms: all dose/feedback statements are
  loss-trajectory quantities, not gradient shares.
- Recognition files taken as produced on dgx (DE/ES via coordinator manual
  `preserve_score.sh` recovery, §6; PV via the PASS queue entry). Not re-scored.
  Checkpoint hashes of the scored EMA exports were not re-verified beyond config
  parentage (parent sha `540bfcdb…` from train config); generation provenance
  was panel-join-verified (DE 100/100) but not audited item-by-item beyond that.
- PV per-language CIs at 12 units use STIT t-intervals; macro CI is over 60 valid
  units. Invalid languages (hi/rw/yo) are excluded from macro and historical caps;
  their PERs are reported descriptively only.
- No listening performed; PER/caps/posterior shares are recogniser-mediated.
- The Z arm (final-z anchor) is not assessed in this readout — tasking assigns it
  a separate readout. The Rule-0 recommendation in §6 is conditional on Z's
  branch, per the Neon #9 table, and is a recommendation to the coordinator, not
  an authorisation.

## Appendix — commands executed (all analysis Python on dgx via $UPB_STAGE/cpu.sh
## after `cd ~/upb && . standalone/env.sh`; STIT pin ~/upb-runtime/stit/8b9631f/src)

Scratch: dgx `/tmp/seqdistnull_readout/` (scripts + calib copies from this repo;
no deployed tree touched), removed after readout. Preliminary queue/config
inspection was read-only ssh metadata.

```
$UPB_STAGE/cpu.sh analyze_seqdistnull.py ~/upb-runtime/exp/nc1 /tmp/seqdistnull_readout/out s11null
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/seqdistnull_readout/paired_stit.json \
  seqdistnullDE_vs_parent=$B/SEQDISTNULL-S11DE-EMA/SEQDISTNULL-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdistnullDE_vs_seqdist1=$B/SEQDISTNULL-S11DE-EMA/SEQDISTNULL-S11DE-EMA_preserve/recognition.json:$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json \
  seqdist1DE_vs_parent=$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdistnullES_vs_seqdist1=$B/SEQDISTNULL-S11ES-EMA/SEQDISTNULL-S11ES-EMA_preserve/recognition.json:$B/SEQDIST-S11ES-EMA/SEQDIST-S11ES-EMA_preserve/recognition.json \
  seqdistnullPV_vs_parent=$B/SEQDISTNULL-S11PV500-EMA/SEQDISTNULL-S11PV500-EMA_preserve/recognition.json:$B/DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json \
  seqdistnullPV_vs_seqdist1=$B/SEQDISTNULL-S11PV500-EMA/SEQDISTNULL-S11PV500-EMA_preserve/recognition.json:$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json \
  seqdist1PV_vs_parent=$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json:$B/DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json
  (B=~/upb-runtime/exp/nc1)
$UPB_STAGE/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQDISTNULL-S11DE-EMA/gen_de500/wav /tmp/seqdistnull_readout/genpanel_de_seqdistnull.jsonl
$UPB_STAGE/cpu.sh contrast_export.py /tmp/seqdistnull_readout/genpanel_de_seqdistnull.jsonl \
  /tmp/seqdistnull_readout/gen_de_seqdistnull.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_seqdistnull_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/seqdistnull_readout/gen_de_seqdistnull.summary.json
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/seqdistnull_readout/apply_seqdistnull_de_cx_real.json \
  /tmp/seqdistnull_readout/calib_de_cx.json "ç,x" seqdistnull_s11=/tmp/seqdistnull_readout/gen_de_seqdistnull.jsonl --one-vs-rest
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/seqdistnull_readout/apply_seqdistnull_de_cx_codec.json \
  /tmp/seqdistnull_readout/calib_codec_de_cx.json "ç,x" seqdistnull_s11=/tmp/seqdistnull_readout/gen_de_seqdistnull.jsonl --one-vs-rest
(+ two small $UPB_STAGE/cpu.sh -c extractions of telemetry medians/ratios from the
 analyze script's own summary.json, also on dgx)
```

Outputs in this directory: `summary.json`, `unpaired.csv`, `paired_de.csv`,
`paired_es.csv`, `paired_pv.csv`, `telemetry_rows.csv`, `paired_stit.json`,
`apply_seqdistnull_de_cx_real.json`, `apply_seqdistnull_de_cx_codec.json`,
`gen_de_seqdistnull.summary.json`, `analyze_seqdistnull.py`, this REPORT.md. The
token-level extract (`gen_de_seqdistnull.jsonl`), scratch panels and copied calib
files remained in the worker scratch dir and were removed with it; reproducible
from the commands above (calib sources: `reviews/20261217_contrasts/calib/`).
