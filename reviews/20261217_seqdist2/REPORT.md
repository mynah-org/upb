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
