# SEQDEREPLAY-S11 corrected DE-replay screen — paired readout (2026-12-17)

CPU-only readout of the corrected §46-addendum screen on dgx: exact SEQDIST
λ_vel=1.0 recipe + `--replay-languages en,it,hi,xh,yo,sw,cs,de` (tasking
spelling "SEQQDEREPLAY"; worker dirs are `SEQDEREPLAY-S11*`). All numbers
below were recomputed from the artifacts on dgx (`~/upb-runtime/exp/nc1/...`);
preliminary numbers in the tasking (λ1 DE +0.0144 [+0.0051,+0.0237], vs SEQREP
−0.0226, ES 0.0883, PV caps valid 4) were treated as unverified comparators and
re-derived in the same run (they recheck, §1–§3). No GPU job was queued; no
queue entry was created or modified; no worker artifact was modified by this
readout. The only worker writes were in a scratch dir `/tmp/seqdereplay_readout/`
(removed after readout; Appendix). All analysis Python ran on dgx via
`$UPB_STAGE/cpu.sh` after `cd ~/upb && . standalone/env.sh` (the `$STAGE` alias
is unset there; `$UPB_STAGE` is the deployed staging root). This report +
`analyze_seqdereplay.py` + CSV/JSON outputs live in
`reviews/20261217_seqdereplay/`.

**PV scoring state (checked first, then one wait-check):** PV500-GEN was
RUNNING at first check (22:18 UTC, 18/188 wavs) and PV500-SCORE PENDING. One
wait-check (≤600 s watcher, 25 s cadence) followed it to completion: GEN PASS
22:21:46 UTC (188/188 wavs), SCORE PASS 22:24:05 UTC, and
`SEQDEREPLAY-S11PV500-EMA_preserve/recognition.json` present. PV is therefore
**scored, not pending** (§3). DE/ES gens were scored via the queue with the
fixed expect paths: all seven SEQDEREPLAY entries are PASS (§6). No manual
`preserve_score.sh` was needed by this readout.

**Status: PROVISIONAL** (single-seed s11 screen; the ç|x exporter/calibration
chain is the provisional one of `reviews/20261217_contrasts/REPORT.md` §1 —
unit-tested, not yet independent-reviewed; see §4/§7).

## Arm identity (verified from train config.json, not assumed)

Extracted by `analyze_seqdereplay.py` directly from each arm's
`train/config.json` (`summary.json` → `configs`). Exact values:

| field | SEQDEREPLAY-S11 | SEQDIST-S11 (λ1 comparator) | SEQREP-S11 (context) |
|---|---|---|---|
| `replay_languages` | **`en,it,hi,xh,yo,sw,cs,de`** | `en,it,hi,xh,yo,sw,cs` | `en,it,hi,xh,yo,sw,cs` |
| `replay_rows` | **2583** | 2099 | 2099 |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, hi 284, it 373, sw 360, xh 70, yo 345 | cs 340, en 327, hi 284, it 373, sw 360, xh 70, yo 345 (**no `de` key**) | same as λ1 (no `de`) |
| `anchor_vel_weight` (λ_vel) | **1.0** | 1.0 | absent (pre-r8 = off) |
| `anchor_vel_null_prob` | **0.0** | 0.0 | absent |
| `anchor_eos_weight` | **0.01** | 0.01 | 0.0 |
| `anchor_z_weight` | **0.0** | 0.0 | 0.0 |
| parent | DEACQ-S11 ckpt500 EMA, sha `540bfcdbe9cbcad7e87508c15d3b1fe73e4ac8ac68abe55a8b4f23dabff50fb6` | same | same |
| donor | ES R1 (`es_dose/R1.jsonl`), share 0.25, `donor_rows` 241, seed 11, steps 500 | same | same |
| replay manifest | `seqrep_replay/replay_mixed.jsonl`, sha256 `ebbbd45fe51f4aa0fb6d9ff3eb8ed34fb395dc18f90994be495beeef5a787f6f` | same sha | same sha |

So deliverable 1 checks out exactly as the coordinator stated: SEQDEREPLAY is
the λ1 recipe with the single `--replay-languages` correction; `de` is present
with **484 admitted replay rows** (2583 total = 2099 + 484; the 724-line DE
slice of the manifest deduplicates to those 484 unique filenames — the R2
pool, per rule0 REPORT §1). DE rows now enter both native flow replay **and**
the vel/eos anchor passes when drawn (≈18.7% of replay draws expected DE).
The DE slice overlaps the DE500 eval panel by 0 filenames / 0 speakers
(rule0 REPORT §1, not re-derived here), so the DE eval below is out-of-pool
for these rows. Generations at EMA 500: DE `gen_de500` (100 wavs), ES
`gen_es500` (100 wavs), PV `gen_pv` (188 wavs); recognition `upb_true_cfg2`,
DE/ES seed 11, PV seeds 11+29 × 12 sentences/lang (rw 10) = 188 items /
94 sentence-units. Primary CIs are the deployed STIT paired tool
(`experiments/nc1/paired_recognition.py`, percentile bootstrap over units,
boot=10000, STIT pin `8b9631f`); the independent bootstrap in
`analyze_seqdereplay.py` (seed 20261217, 20000 reps) agrees to ≤0.0004 on
every DE/ES contrast below.

## Verdict summary (§37 gates, seed-11 screen)

| gate | criterion | SEQDEREPLAY result | verdict | evidence |
|---|---|---|---|---|
| DE retention ΔPER (mean-utt, paired vs parent) | point ≤ +0.015 **and** CI-upper ≤ +0.020 | **−0.0005 [−0.0047, +0.0036]** (STIT, 100/100 units, coverage 1.000) | **PASS both clauses** | MEASURED |
| ç recall / x FA (QUOTABLE cell) | recall ≥ 0.95, FA ≤ 0.05 | recall 224/226 = 0.9912; x FA 2/70 = 0.0286 (real rule, primary) | **PASS both** (FA margin caveat §4) | MEASURED |
| ES PER | ≤ 0.095 | pooled **0.0899**, mean-utt 0.0937 (100 items, caps 0) | **PASS** | MEASURED |
| PV macro (valid langs, paired vs parent) | CI-upper ≤ +0.020 | **+0.0024**, CI-upper **+0.0148** (STIT ALL_CALIBRATED) / +0.0147 stratified | **PASS** | MEASURED |
| PV caps | ≤ 3 | valid-only **5**/120 items (en 4, it 1); all-lang 16/188 | **FAIL** under either definition | MEASURED |

Overall screen verdict: **FAIL §37 at seed 11 on the PV-caps clause alone** —
the other four clauses pass, three of them by wide margins. For the tested
form this is a NEGATIVE only for "corrected recipe satisfies all §37 bounds
jointly at s11"; the DE-retention, ES, ç and PV-macro clauses are MEASURED
passes. Per §37 the s23 confirm seed runs only on pass, so it is not triggered
by this screen (the §45 recorded deviation that ran λ1-s23 despite gate
margins is a coordinator decision, not assumed here).

## 1. Paired DE readout (primary retention quantity)

Per-item PER = edits/ref_len; units = sentences (100/100 both sides every
pair, coverage 1.000 vs candidate and vs baseline, 0 only-one-side items).

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQDEREPLAY vs DEACQ parent** | 0.0830 | 0.0835 | **−0.0005 [−0.0047, +0.0036]** | 1.0 | 46/9/45 | 2 / 3 |
| **SEQDEREPLAY vs SEQDIST λ1** (single-variable: +DE replay) | 0.0830 | 0.0979 | **−0.0149 [−0.0235, −0.0063]** | 0.00013 | 25/14/61 | 2 / 8 |
| **SEQDEREPLAY vs SEQREP** (context: no vel, no DE) | 0.0830 | 0.1205 | **−0.0375 [−0.0501, −0.0256]** | 4.6e-08 | 20/8/72 | 2 / 7 |
| SEQDIST λ1 vs parent (recheck, same run) | 0.0979 | 0.0835 | +0.0144 [+0.0051, +0.0237] | 0.0031 | 60/9/31 | 8 / 3 |
| SEQREP vs parent (context, same run) | 0.1205 | 0.0835 | +0.0369 [+0.0247, +0.0496] own boot | — | 66/10/24 | 7 / 3 |

Own-bootstrap CIs: vs parent −0.0005 [−0.0047, +0.0037]; vs λ1 −0.0149
[−0.0236, −0.0061]; vs SEQREP −0.0375 [−0.0502, −0.0254] (`paired_de.csv`).

Reading (MEASURED):
- **The corrected screen removes the λ1 DE regression entirely on this
  panel/seed.** SEQDEREPLAY sits at parent parity (−0.0005, CI straddling 0,
  46 worse / 45 better units) where λ1 was +0.0144 and SEQREP +0.0369. §37 DE
  gate: PASS with large margins (point 0.0155 below the point bound; CI-upper
  0.0164 below the CI bound). DE caps also improve: 2 vs parent 3, vs λ1's 8
  (6 candidate-better / 0 worse cap sentences vs λ1, STIT p=0.0312).
- The single-variable contrast (SEQDEREPLAY − λ1 = −0.0149, CI
  entirely below 0) is the evidence that adding DE to `replay_languages`
  under distillation caused the DE recovery in this run. Attribution scope is
  stated in §7: the flag change bundles DE native-flow replay exposure, DE
  vel/eos anchoring occasions, and dilution of PV replay share; there is no
  corrected DE-replay-without-distillation control in this readout, so the
  split among those three sub-mechanisms is INCONCLUSIVE here.
- The vs-SEQREP contrast (−0.0375) bundles vel+eos+DE-replay and is reported
  as context only; it is not the capability-replay isolation.

## 2. ES acquisition gate and rigidity check

SEQDEREPLAY ES500: pooled PER **0.0899**, mean-utterance 0.0937, caps 0/100,
status COMPLETE, valid language. Pooled ≤ 0.095 → **PASS** §37 ES gate
(margin 0.0051 pooled, 0.0013 mean-utt; MEASURED). Paired vs λ1 ES (same 100
items, coverage 1.000): mean-utt Δ **+0.0027 [−0.0048, +0.0102]** (STIT; own
bootstrap +0.0026 [−0.0048, +0.0104]), sign p 0.747, units 41 worse / 14 tied /
45 better, caps 0 vs 0. (λ1 ES for reference, rechecked: pooled 0.0883,
mean-utt 0.0910, caps 0.)

Rigidity reading: no ES-rigidity trigger fires on the gated quantity — pooled
PER stays under 0.095 and the paired point move is +0.0027 (≪ the +0.010
mean-utt degradation clause used in the NULL readout). But the CI upper bound
(+0.0102) sits at that clause, so "no ES cost" is **not** established as
equivalence; the correct statement is gate PASS with a small, non-significant
nominal worsening vs λ1 (MEASURED delta, INCONCLUSIVE equivalence). Acquiring
ES was not bought with DE retention, which is the §37 design point.

## 3. PV panel (parent-language retention) — scored

Valid languages (identical in all arms): **cs, en, it, sw, xh valid; hi, rw,
yo invalid**. PV GEN PASS (188 wavs), SCORE PASS; `recognition.json` COMPLETE
per-language aggregates present (paired tool treats hi/rw/yo as uncalibrated
`*`).

Per-language paired Δ SEQDEREPLAY vs parent (mean-utt; STIT t-intervals at
12 units; caps SEQDEREPLAY/parent items):

| lang | valid | Δ (STIT 95% CI) | caps SEQDEREPLAY/parent |
|---|---|---|---|
| cs | ✓ | +0.0023 [−0.0199, +0.0246] | 0 / 0 |
| en | ✓ | −0.0092 [−0.0290, +0.0107] | **4 / 0** |
| it | ✓ | +0.0094 [−0.0036, +0.0223] | 1 / 1 |
| sw | ✓ | +0.0108 [−0.0287, +0.0503] | 0 / 0 |
| xh | ✓ | −0.0012 [−0.0495, +0.0470] | 0 / 0 |
| hi | ✗ | +0.0146 [+0.0019, +0.0272] | 1 / 1 |
| rw | ✗ | +0.0466 [+0.0038, +0.0893] | 1 / 0 |
| yo | ✗ | −0.0048 [−0.0233, +0.0136] | 9 / 6 |

Macro over valid languages (unweighted mean of per-language paired Δ; valid
languages all 12 units, so macro = pooled-valid point): **vs parent +0.0024**,
STIT ALL_CALIBRATED CI [−0.0094, **+0.0148**]; stratified macro bootstrap
[−0.0093, +0.0147]. CI-upper ≤ +0.020 → **PASS** §37 PV-macro clause
(MEASURED) — unlike λ1 (+0.0145, CI-upper +0.0287, FAIL). Vs λ1: macro
−0.0121 [−0.0270, +0.00009] STIT (nominally better, CI touches 0). Vs SEQREP:
−0.0179 [−0.0315, −0.0056]. The PER-level PV retention is thus repaired by the
same correction that repaired DE; invalid-language rw (+0.047) is descriptive
only.

Caps (historical **valid-only** definition; all-lang in parentheses):

| arm | valid-only caps | all-lang caps | composition (valid) |
|---|---|---|---|
| SEQDEREPLAY | **5** | 16 | en 4, it 1 |
| SEQDIST λ1 | 4 | 15 | en 2, it 1, xh 1 |
| DEACQ parent | 1 | 8 | it 1 |
| SEQREP | 5 | 17 | en 2, sw 2, xh 1 |

Against §37 ≤3: SEQDEREPLAY **FAIL by two items** under the historical
valid-only definition (and by a wide margin all-lang, where invalid yo is
9/16 in every arm). The failure is concentrated in en (4 caps vs parent 0,
STIT sentence-wise 4 worse / 0 better, p=0.125) even though en mean PER
*improves* (−0.0092) — cap/EOS failures and mean PER decouple here, as in the
λ1 readout. This single clause is what keeps the screen at FAIL overall.

## 4. ç|x cell on SEQDEREPLAY DE generations

Identical chain to the λ1/λ2/NULL readouts: `make_panels.py gen` joins
100/100 SEQDEREPLAY DE wavs to `de_dose/eval_manifest.jsonl`;
`contrast_export.py --pairs "ç:x"` (pinned recogniser xlsr-53 snapshot
`2c733782…`, STIT pin `8b9631f`, neutral ç→x timing token) reads **296/296
selected tokens (coverage 1.000)** — ç 226/226, x 70/70; 89/100 files carry a
token, 0 abstentions (`gen_de_seqdereplay.summary.json`).

Primary rule = real-speech calibration `calib_de_cx.json` (threshold −3.8497,
one-vs-rest; real→real AUC 0.9562, validated), the certified QUOTABLE rule for
codec audio (`codec_compare_de_cx.json`: codec→codec AUC 0.9418/BA 0.9291;
cross real-rule-on-codec recall 0.9232, twin FA 0.0330, ΔFA −0.0045, coverage
0.9944). Codec-fitted rule (threshold −3.7168) as sensitivity.

| system / rule | ç recall | x FA | cell gate (≥0.95 / ≤0.05) |
|---|---|---|---|
| **SEQDEREPLAY, real rule (primary)** | **224/226 = 0.9912** | **2/70 = 0.0286** | **PASS both** |
| SEQDEREPLAY, codec rule (sensitivity) | 224/226 = 0.9912 | 1/70 = 0.0143 | PASS both |
| SEQDIST λ1, real rule (λ1 readout §6) | 216/226 = 0.9558 | 3/70 = 0.0429 | PASS both (1-token margins) |
| DEACQ parent s11 (contrasts §4) | 225/226 = 0.9956 | **5/70 = 0.0714** | FA fail — baseline |

Gate arithmetic (primary rule): recall ≥0.95 needs ≥215/226 tokens — 224
passes **9 tokens above the minimum passing count** (vs λ1's one-token
margin). FA ≤0.05 allows at most 3/70 judged-ç x tokens — 2 passes, **one
token below the maximum passing count**; the codec sensitivity differs by
exactly that one FA token (1/70) and agrees on the verdict.

**Do-not-branch caveat (binding, as in the NULL readout):** the DEACQ parent
itself fails the FA clause (5/70), so no promotion or branch decision is taken
on one-token ç FA flips. The SEQDEREPLAY-vs-λ1 FA difference (2 vs 3 tokens)
is inside that fragile band and is **not** branched on; the cell verdict here
rests on both counts passing under both rules, with the recall margin now
comfortable and the FA margin still one token. Substantively the acquired
ich-Laut is retained at 0.991 under the corrected recipe (parent 0.996, λ1
0.956, zero-shot 0.314), concordant with the DE PER parity in §1: the
correction restored DE generally, not ç specifically at the expense of the
rest. Cell: MEASURED-but-fragile on FA; any promotion relying on ç|x still
owes the independent exporter/calibration review.

## 5. Training telemetry: does anchoring DE rows change the anchor dose?

`train_telemetry.jsonl` holds **20 recorded rows** (steps 1–10, then every 50
to 500) in SEQDEREPLAY and λ1 — per-step resolution between rows is NOT
available, and there are no per-term gradient norms (`grad_norm_backbone` is
total-only). Medians over steps ≥50 (n=10), matching the λ1/NULL readouts.
Definitions (objective3.py): `anchor_vel_weighted_ratio` = λ_vel·vel/flow
(λ=1.0 ⇒ = ratio); `anchor_eos_weighted_ratio` = λ_eos·anchor_eos /
(eos_weight·eos), trainer eos_weight=0.1.

| quantity | SEQDEREPLAY late median | λ1 late median | ratio | step500 SEQDEREPLAY/λ1 |
|---|---|---|---|---|
| anchor_vel_weighted_ratio | 0.00781 | 0.00902 | **0.87×** | 0.00848 / 0.01108 = 0.77× |
| anchor_vel (raw) | 0.00230 | 0.00272 | 0.85× | 0.81× |
| anchor_vel_rel | 0.00155 | 0.00181 | 0.85× | 0.90× |
| anchor_eos_weighted_ratio | 1.132 | 1.185 | 0.96× | 0.551 / 1.426 = 0.39× |
| anchor_eos (raw) | 0.0492 | 0.0588 | 0.84× | 0.57× |
| flow | 0.3073 | 0.3012 | Δ +0.0062 | 1.05× |

Reading (MEASURED, loss-trajectory only): adding DE rows to the replay/anchor
pool did **not** increase the aggregate velocity-anchor dose — if anything it
is ~13–15% lower late (median weighted ratio 0.0078 vs 0.0090; ~0.8% of flow
vs λ1's ~0.9%), and lower at step 500 (0.77×). The DE recovery in §1 therefore
cannot be attributed to a larger total vel loss magnitude; the *composition*
of anchored rows changed (DE now included) at a similar-or-slightly-smaller
total dose. The EOS pathway is materially unchanged at the median (0.96×),
but its weighted ratio is extremely noisy row-to-row in SEQDEREPLAY (late
range 0.069–19.25, driven by a step-250 spike of 19.2 and a tiny denominator),
so the step-500 0.39× figure is a single-row value and is not interpreted.
Late `flow` is nominally +0.006 higher than λ1 (below the +0.02
ES-rigidity-style clause; descriptive here). **Not measurable from telemetry:**
any DE-specific drift/dose — rows aggregate all replay languages, so whether
DE rows specifically drifted less under anchoring is NOT verified by this
artifact. SEQREP telemetry is the pre-r8 schema (anchor keys absent),
consistent with its config.

## 6. §37 gate-by-gate verdicts, provenance, and capability-replay STATUS

| §37 clause | criterion | result | verdict |
|---|---|---|---|
| DE retention | point ≤+0.015 and CI-upper ≤+0.020 | −0.0005 [−0.0047,+0.0036] | **PASS** |
| ç\|x cell | recall ≥0.95, FA ≤0.05 | 0.9912 / 0.0286 (real; codec 0.9912/0.0143) | **PASS** (FA 1-token margin; parent-FA caveat §4) |
| ES acquisition | PER ≤0.095 | pooled 0.0899 | **PASS** |
| PV macro | CI-upper ≤+0.020 | +0.0024, upper +0.0148 | **PASS** |
| PV caps | ≤3 valid-only | 5 | **FAIL** |
| **Overall screen** | conjunctive | 4/5 clauses pass | **FAIL** (caps clause only) |

**STATUS of the capability-replay hypothesis — now that it is actually
tested:** **SUPPORTED for the tested form.** The §46 addendum voided the
prior "falsification" (DE never entered training under the trainer-default
`--replay-languages`); this screen is the first arm in which DE capability
rows actually train. In the tested form — corrected recipe = λ_vel=1.0
velocity distillation + eos anchor 0.01 + DE (484 rows) in replay, parent
DEACQ-S11@500, ES donor share 0.25, 500 steps, seed 11 — including DE replay
rows moves paired DE Δ vs parent from +0.0144 (λ1) to −0.0005, a
single-variable-recipe gain of −0.0149 [−0.0235, −0.0063] whose CI excludes
zero, while holding ES (0.0899 ≤0.095 PASS) and PV macro (+0.0024,
CI-upper +0.0148 PASS). Evidence class: MEASURED on this panel/seed for the
combined corrected form.

Scope of that SUPPORTED, stated exactly (not widened):
1. **Bundled mechanism.** The one-flag change simultaneously (a) trains native
   flow on DE rows, (b) anchors vel/eos on DE rows when drawn, (c) dilutes PV
   replay share (2583-row pool vs 2099). No corrected
   DE-replay-*without*-distillation control exists in this readout (SEQREP as
   trained had no DE), so plain-LSD capability replay in isolation remains
   **INCONCLUSIVE/untested** — SUPPORTED applies to capability replay *under*
   the λ1 distillation recipe, which is the §37-family form actually run.
2. **Single seed, single panel.** s11 DE500/PV panels only; §37's s23 confirm
   is pass-gated and the screen fails overall on PV caps, so no s23 claim is
   made or triggered here. The seed-lottery precedent (§28 anchor inert at
   s23) forbids generalising the −0.0149 gain beyond s11 without the confirm.
3. **Overall gate still fails** on PV caps (5 > 3, concentrated in en caps
   despite en PER improving). DE success does not promote this checkpoint;
   §37 is conjunctive.

**Provenance / queue state found.** All seven entries PASS with the fixed
expect paths (contrast the λ1-family `gen_fr500e` template defect): TRAIN
PASS 22:06:09 UTC; DE500-GEN PASS 22:09:22, DE500-SCORE PASS 22:12:06;
E500-GEN PASS 22:15:07, E500-SCORE PASS 22:17:44; PV500-GEN PASS 22:21:46,
PV500-SCORE PASS 22:24:05 (this readout's wait-check interval). No manual
`preserve_score.sh` recovery was needed or performed; generation was not
repeated. (IDs: `SA-E1-DGX-SEQDEREPLAY11-{TRAIN,DE500-GEN,DE500-SCORE,E500-GEN,
E500-SCORE,PV500-GEN,PV500-SCORE}`.)

## 7. NOT verified / limits

- Single seed (s11) screen; 100 DE units give CI half-width ≈±0.004–0.009 on
  these contrasts, so the DE-null vs parent (−0.0005) is parity within noise,
  not proven equivalence to the parent. No SEQDEREPLAY-s23 arm exists and none
  is triggered (screen FAIL overall on caps).
- Mechanism bundle (§6.1): flow-replay-on-DE vs anchor-on-DE vs PV-dilution
  are not separable in this arm; telemetry aggregates all replay languages
  (no DE-specific drift/dose), and loss shares ≠ gradient shares (no
  per-term gradient norms). The §5 dose comparison is loss-trajectory only.
- ç cell: provisional exporter/calibration chain (no independent review yet);
  generated-vs-real domain gap unmeasured even under the QUOTABLE codec tier.
  FA margin is one token (2/70 vs max passing 3/70) and the parent itself
  fails FA at 5/70 — per Neon #9 this cell must not be branched on one-token
  flips; the PASS is reported, the 2-vs-3-token Δ vs λ1 is not branched on.
- PV per-language CIs at 12 units use STIT t-intervals; macro CI is over 60
  valid units. Invalid languages (hi/rw/yo) are excluded from macro and
  historical caps; their PERs are descriptive only. PV caps valid-only 5 is
  the historical definition (λ1 readout §3 discriminating check); all-lang 16
  also fails ≤3, so the caps verdict does not hinge on the definition here.
- Recognition files taken as produced on dgx (all via PASS queue entries, §6).
  Not re-scored. Checkpoint hashes of the scored EMA exports were not
  re-verified beyond config parentage (parent sha `540bfcdb…` from train
  config); generation provenance was panel-join-verified (DE 100/100) but not
  audited item-by-item beyond that. DE-slice/eval non-overlap is rule0's
  measured result, cited, not re-derived here.
- No listening performed; PER/caps/posterior shares are recogniser-mediated.
- Rule-0 as originally designed remains void for DE (§46 addendum); its
  prepared in-pool panel is a secondary eval for this arm if the coordinator
  wants it — not run here, not needed for the §37 verdicts above.

## Appendix — commands executed (all analysis Python on dgx via $UPB_STAGE/cpu.sh
## after `cd ~/upb && . standalone/env.sh`; STIT pin ~/upb-runtime/stit/8b9631f/src)

Scratch: dgx `/tmp/seqdereplay_readout/` (scripts + calib copies from this
repo; no deployed tree touched), removed after readout. Preliminary
queue/config inspection was read-only ssh metadata; PV completion was one
≤600 s watcher (25 s cadence, label-only state prints) per tasking.

```
$UPB_STAGE/cpu.sh analyze_seqdereplay.py ~/upb-runtime/exp/nc1 /tmp/seqdereplay_readout/out dereplay
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/seqdereplay_readout/paired_stit_full.json \
  seqdereplayDE_vs_parent=$B/SEQDEREPLAY-S11DE-EMA/SEQDEREPLAY-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdereplayDE_vs_seqdist1=$B/SEQDEREPLAY-S11DE-EMA/SEQDEREPLAY-S11DE-EMA_preserve/recognition.json:$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json \
  seqdereplayDE_vs_seqrep=$B/SEQDEREPLAY-S11DE-EMA/SEQDEREPLAY-S11DE-EMA_preserve/recognition.json:$B/SEQREP-S11DE-EMA/SEQREP-S11DE-EMA_preserve/recognition.json \
  seqdist1DE_vs_parent=$B/SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve/recognition.json:$B/DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json \
  seqdereplayES_vs_seqdist1=$B/SEQDEREPLAY-S11ES-EMA/SEQDEREPLAY-S11ES-EMA_preserve/recognition.json:$B/SEQDIST-S11ES-EMA/SEQDIST-S11ES-EMA_preserve/recognition.json \
  seqdereplayPV_vs_parent=$B/SEQDEREPLAY-S11PV500-EMA/SEQDEREPLAY-S11PV500-EMA_preserve/recognition.json:$B/DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve/recognition.json \
  seqdereplayPV_vs_seqdist1=$B/SEQDEREPLAY-S11PV500-EMA/SEQDEREPLAY-S11PV500-EMA_preserve/recognition.json:$B/SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve/recognition.json \
  seqdereplayPV_vs_seqrep=$B/SEQDEREPLAY-S11PV500-EMA/SEQDEREPLAY-S11PV500-EMA_preserve/recognition.json:$B/SEQREP-S11PV500-EMA/SEQREP-S11PV500-EMA_preserve/recognition.json
  (B=~/upb-runtime/exp/nc1; saved locally as paired_stit.json)
$UPB_STAGE/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQDEREPLAY-S11DE-EMA/gen_de500/wav /tmp/seqdereplay_readout/genpanel_de_seqdereplay.jsonl
$UPB_STAGE/cpu.sh contrast_export.py /tmp/seqdereplay_readout/genpanel_de_seqdereplay.jsonl \
  /tmp/seqdereplay_readout/gen_de_seqdereplay.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_seqdereplay_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/seqdereplay_readout/gen_de_seqdereplay.summary.json
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/seqdereplay_readout/apply_seqdereplay_de_cx_real.json \
  /tmp/seqdereplay_readout/calib_de_cx.json "ç,x" seqdereplay_s11=/tmp/seqdereplay_readout/gen_de_seqdereplay.jsonl --one-vs-rest
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/seqdereplay_readout/apply_seqdereplay_de_cx_codec.json \
  /tmp/seqdereplay_readout/calib_codec_de_cx.json "ç,x" seqdereplay_s11=/tmp/seqdereplay_readout/gen_de_seqdereplay.jsonl --one-vs-rest
```

Outputs in this directory: `summary.json`, `unpaired.csv`, `paired_de.csv`,
`paired_es.csv`, `paired_pv.csv`, `telemetry_rows.csv`, `paired_stit.json`,
`apply_seqdereplay_de_cx_real.json`, `apply_seqdereplay_de_cx_codec.json`,
`gen_de_seqdereplay.summary.json`, `analyze_seqdereplay.py`, this REPORT.md.
The token-level extract (`gen_de_seqdereplay.jsonl`), scratch panels and
copied calib files remained in the worker scratch dir and were removed with
it; reproducible from the commands above (calib sources:
`reviews/20261217_contrasts/calib/`).
