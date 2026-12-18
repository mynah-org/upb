# STEP3TRIM2-S23 / PROP17P paired readouts — CPU only (2026-12-18)

Two paired readouts in one CPU-only pass, mirroring
`reviews/20261218_trim2prop10p/REPORT.md` §A (SEQSTEP3TRIM2) and §B
(SEQPROP10P), with the anomaly follow-up owed by
`reviews/20261218_deanomaly/REPORT.md` §4. No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file used here was
produced by a queue entry and read here — §0). All analysis Python ran on the
workers via `~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only
(`/tmp/trim2s23prop17_20261218/` on dgx and dgx2; left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified identical
to the local copies (§Appendix). Cross-worker baseline copies (dgx→dgx2 for
B parent + exposure FULL config; dgx2→dgx for A PT references) were
hash-verified identical at source, locally, and at destination (§0).
Deliverables in this dir: this report; scripts `analyze_trim2s23prop17.py`
(verbatim copy of `reviews/20261218_trim2prop10p/analyze_trim2prop10p.py`),
`caps_typea.py` (verbatim copy), `make_panels.py`, `contrast_export.py`,
`calib_de_cx.json`, `calib_codec_de_cx.json` (verbatim copies from
`reviews/20261218_trim2prop10p/`), `exposure_accounting.py` (copy of the
trim2prop10p script with the PROP17P pool added, §B6),
`de_gate_sensitivity_s23.py` (this pass; form definitions verbatim from
`reviews/20261218_deanomaly/analyze_deanomaly.py`), `organize_outputs.py`,
`spec_*.json`; full worker summaries `summary_dgx.json` /
`summary_dgx2.json` and full caps files `caps_dgx_full.csv` /
`caps_dgx2_full.csv` at top level; per-arm outputs under `A/`
(SEQSTEP3TRIM2-S23: `summary.json`, `unpaired.csv`, `paired_de/es/pt/pv.csv`,
`telemetry_rows.csv`, `caps.csv`, STIT paired JSON, ç apply JSONs and gen
summary, `de_gate_s23.json`, `de_gate_sensitivity.csv`,
`de_anomaly_target.csv`) and `B/` (SEQPROP17P-S11: same forms plus
`exposure_accounting.csv` / `exposure_by_language.csv`, the exposure CSVs
also at top level with `exposure.json`). Per-arm filtering is mechanical row
selection by `organize_outputs.py`, no recomputation.

**Status: PROVISIONAL.** A is the seed-23 replication of the fully-trimmed
step-3 arm; B is the prompt-aware 17% replay screen on s11. Both are
single-seed chains read on their preregistered panels (§53–§55; §37-family
bounds are the preregistered gate form for this family, applied to step 3 by
analogy as in the s11 step-3 readout). Headline answers, stated up front
because the two arms diverge from their s11 predecessors in opposite legs:

- **A (STEP3TRIM2-S23): the s11 DE FAIL is repaired and the anomaly does NOT
  replicate** — the item `de__5283_4428_000564` is PER **0.000** (exact
  14-phone hyp, S23) vs 3.143 loop at s11, with **zero** PER>1 / hyp>2×ref
  units panel-wide; gated DE vs parent +0.0007 (CI-up +0.0098) PASS. **But
  the PV caps leg does NOT replicate:** valid-only caps **4** (> ≤3 form by
  1 item; parent TRIM23 2, s11 arm 3). PV macro, PT §39-form, ES paired
  retention and ç carry; ES absolute PER and PT level nominally worsen
  (§A6). So the s23 replication is a package FAIL on the caps leg only.
- **B (PROP17P, effective 440): all legs PASS on this seed/panel** — DE
  CI-upper +0.0133 vs parent (≤ +0.020), ES both forms ≤0.095, PV macro
  CI-upper +0.0175 vs parent (was +0.0258 FAIL at 258) and PV caps
  valid-only **2** (PROP10P 5, PROP25R 0). The PV minimum-replay bracket
  narrows from (258, 629] to **(258, 440]** effective rows. Recommendation:
  **stop the downward search** (§B5); 440 is now the smallest proven pool,
  with a thin PV margin (0.0025 macro, 1 cap under the bound).

## 0. Scoring state, wait-check, cross-copy hashes

Label-only queue reads from each worker's
`~/upb-runtime/queues/standalone.json`:

- **Initial read (~21:57Z, 2026-12-18 UTC):** SEQPROP17P-S11 (dgx2) all 7
  entries PASS (`SA-E1-DGX2-SEQPROP17P-11-{TRAIN 21:38:39Z, DE500-GEN
  21:42:02Z, DE500-SCORE 21:44:49Z, E500-GEN 21:47:55Z, E500-SCORE 21:50:32Z,
  PV500-GEN 21:54:21Z, PV500-SCORE 21:56:37Z}`). SEQSTEP3TRIM2-S23 (dgx):
  TRAIN/DE500/ES500/PT500 GEN+SCORE PASS (PT-SCORE 21:57:28Z), PV500-GEN
  RUNNING, PV500-SCORE PENDING.
- **Wait-check (the single allowed one, ≤600 s bound):** one sleep of 420 s,
  then one label-only presence check at **22:09:38Z**: all 9
  SEQSTEP3TRIM2-23 entries PASS (PV500-GEN 22:01:20Z, PV500-SCORE 22:03:33Z)
  and the PV `recognition.json` + `recognition.complete` marker present.
  No manual scoring, no generation repeated, no further queue polling.
  (During mirror setup at ~22:02Z the S23 PV500 arm directory was listed
  once by `ls` — preserve dir present, scoring still queued; the
  `recognition.json` presence check itself was taken only at the
  wait-check above.)

Cross-copy hashes (SHA-256, identical at source / local staging /
destination): dgx→dgx2 DEACQ-S11 DE `139f76f9…`, PV `7abe6287…`, DEACQ config
`f286a2cd…`, SEQDEREPLAY-S11 config `e9bad049…` (exposure validation only);
dgx2→dgx PTACQ PT `3e1182ff…`, PTFS0 PT `dfa59ad0…` (each matching the values
on record in trim2prop10p/covprop). Mirror roots
(`/tmp/trim2s23prop17_20261218/nc1mirror/`) hold symlinks to the deployed
tree for native arms and the verified copies above, so B numbers are
bit-identical to running them on dgx and vice versa. Every native
recognition file read here carries its `recognition.complete` marker
(verified per file this pass, including the sources of the three copied
baselines). DEACQ-S23 DE hash `676f0a0d…` matches the file used in
trim23l0/cleanarms exactly (its E500 queue-label anomaly from trim23l0 §0
was not re-read here — §C).

Manifests hashed **in place** this pass: trimmed dees replay
`staging-trim3/replay_dees_trim.jsonl` `b745ae4e…` and trimmed PT donor
`staging-trim4/pt_dose/R1.jsonl` `42e17ef4…` (dgx); PROP17P pool
`staging-prop17p/replay_prop17p.jsonl` `fa8731f4…` (461 lines), PROP10P pool
`81a971ca…`, PROP25 pool `49b52473…` (dgx2) — each identical to the
corresponding arm config's `manifests_sha256` (§A1/§B1).

---

# A. SEQSTEP3TRIM2-S23 — step-3, trimmed replay AND trimmed PT donor, seed 23 (dgx, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S23 (parent sha `8ed03fa4…`), λ_vel=1.0 recipe, replay = trimmed
DE+ES+PV manifest, PT donor **trimmed** — the exact s11 SEQSTEP3TRIM2 arm
(trim2prop10p §A) at train seed 23. Contrasts: retention vs step-2 parent
SEQTRIM-S23; cumulative anti-ratchet anchor DEACQ-S23 (step-0) for DE per
§53; PT vs §39 floor/FS0, vs PTACQ direct, and cross-seed vs
SEQSTEP3TRIM2-S11 PT; PV vs SEQTRIM-S23 parent (primary), vs DEACQ-S23 and
cross-seed vs S11 (descriptive). The s23-vs-s11 cross-seed paired contrasts
compare two checkpoints on the same units (generation seed 11 in both) and
are reported as descriptive seed differences, not gates.

## A1. Config verify (from `SEQSTEP3TRIM2-S23/train/config.json`, this run)

| field | STEP3TRIM2-S23 actual | expected (tasking §55 / s11 arm) |
|---|---|---|
| parent | `SEQTRIM-S23/train/checkpoint_000500.pt`, EMA, sha **`8ed03fa4…`** (config-read; full `8ed03fa4dc86…`) | `8ed03fa4…` ✓ |
| `replay_rows` / by language | **2824**: cs340 **de484** en327 **es241** hi284 it373 sw360 xh70 yo345 | trimmed de/es effective rows present; counts identical to s11 arm ✓ |
| replay manifest | `staging-trim3/replay_dees_trim.jsonl` sha **`b745ae4e…`** (hashed in place) | trimmed dees ✓ |
| `donor_rows` / language | **194** / pt | ✓ |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` sha **`42e17ef4…`** (hashed in place) | trimmed PT donor ✓ |
| `donor_seconds` | **2820.604** | identical to s11 trimmed donor ✓ |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | ✓ |
| share / seed / steps | 0.25 / **23** / 500 | ✓ |
| `dropped_prompt` | [2, 0, 1, 0] | identical vector to s11 ✓ |

So vs the s11 arm only the train seed (23 vs 11) and the parent checkpoint
differ (SEQTRIM-S23 `8ed03fa4…` vs SEQTRIM-S11 `42ca04f8…`); replay counts,
manifests, donor seconds and recipe are identical — the s23-vs-s11
contrasts below are a clean seed replication of the arm, not of any
single-variable treatment. Telemetry (context, MEASURED): late (step ≥50)
median `anchor_vel_weighted_ratio` 0.00825 (S23) vs 0.00896 (TRIM23 parent;
s11 pair was 0.00799 vs 0.00781) — same aggregate anchor dose class.

## A2. DE retention vs parent + cumulative anchor; the anomaly item

| panel | contrast | S23 mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps S23/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM-S23 (step-2 parent) | 0.0845 (0.0817) | 0.0838 (0.0811) | **+0.0007 [−0.0084, +0.0098]** | +0.0007 [−0.0082, +0.0097] | 5 / 4 |
| DE500 | vs DEACQ-S23 (step-0 anchor) | 0.0845 (0.0817) | 0.0866 (0.0822) | **−0.0021 [−0.0106, +0.0063]** | −0.0021 [−0.0106, +0.0063] | 5 / 3 |
| ES500 | vs SEQTRIM-S23 (step-2 parent) | 0.1019 (0.0981) | 0.0966 (0.0948) | **+0.0053 [−0.0033, +0.0142]** | +0.0053 [−0.0035, +0.0143] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: PASS on the preregistered mean-utterance form**
  (point +0.0007 ≤ +0.015; CI-upper +0.0098 ≤ +0.020; margins 0.0143/0.0102;
  both bootstraps agree; W/T/B better/tied/worse 41/16/43, STIT sign
  p = 0.913). Cumulative vs the step-0 anchor also passes (−0.0021,
  CI ∋ 0) — no anti-ratchet signal on DE at s23.
- **ES retention vs parent: PASS on the paired analog bound** (point
  +0.0053 ≤ +0.015, CI-upper +0.0142 ≤ +0.020). **But the absolute ES level
  fails the 0.095 form on both metrics at s23:** pooled 0.0981 (exceeds by
  0.0031) / mean-utt 0.1019 (by 0.0069), where the parent TRIM23 itself was
  pooled 0.0948 PASS-by-0.0002 / mean-utt 0.0966 fail (trim23l0 §A3) and the
  s11 step-3 arm sat pooled 0.0908 inside the bound. The paired leg is a
  within-seed retention statement; the absolute leg is the §37 acquisition
  form. Both are stated in §A6 and must not be conflated.
- DE caps 5/100 vs parent 4 — item-count level, all v2 Type-A HIGH (§A5).

### A2.1 The anomaly item `de__5283_4428_000564` and gate-form sensitivity

The unit behind the s11 DE FAIL (trim2prop10p §A2; deanomaly REPORT §1–2:
14 phones, shortest in DE500, PER 3.143 = 44 edits, 58-phone hyp, 124
frames, self-terminated repetition loop after a correct first pass, not
frame-capped) was checked explicitly in the s23 arm
(`A/de_anomaly_target.csv`, `A/de_gate_s23.json`; MEASURED):

| arm (DE500, gen seed 11) | PER | edits/ref | hyp_len | frames | cap | hyp (phones) |
|---|---|---|---|---|---|---|
| **SEQSTEP3TRIM2-S23 (focal)** | **0.0000** | 0/14 | 14 | 25 | no | exact ref `a ʊ f d ɛ ɾ ʃ ɪ l d v a x ə` |
| SEQTRIM-S23 (step-2 parent) | 0.2143 | 3/14 | 14 | 25 | no | 3 edits (hyp printed in `de_anomaly_target.csv`) |
| DEACQ-S23 (step-0 anchor) | 0.2143 | 3/14 | 15 | 25 | no | 3 edits |
| SEQSTEP3TRIM2-S11 (reference) | 3.1429 | 44/14 | 58 | 124 | no | ref phrase + bridge + phrase again + tail (deanomaly §2 parse) |

Panel loop counts in the s23 candidate: **PER>1 units 0; hyp_len>2×ref_len
units 0** (s11 arm: 1 and 1, the same item). Largest single-unit
deterioration vs TRIM23 is +0.205 (a 122-phone unit, PER 0.303 vs 0.098) —
vs s11's +3.071 single-unit contribution. The anomaly item itself
*improves* vs both baselines at s23 (diff −0.214 vs TRIM23 and vs DEACQ23).

Gate-form sensitivity (deanomaly conventions, B=20,000, seed 20261218;
**mean-utterance is the gated form and stands; every other row is a
non-gating analog**; `A/de_gate_sensitivity.csv`):

| contrast | form | point Δ | 95% CI | analog verdict |
|---|---|---|---|---|
| vs TRIM23 parent | **mean-utt (preregistered)** | **+0.0007** | [−0.0084, +0.0097] | PASS (gated) |
| vs TRIM23 parent | pooled (974 vs 966 edits / 11918) | +0.0007 | [−0.0080, +0.0095] | pass-analog |
| vs TRIM23 parent | trimmed 5% / winsorized 5% / clip@1.0 | +0.0006 / +0.0003 / +0.0007 | all CI-up ≤ +0.0094 | pass-analog |
| vs TRIM23 parent | mean-utt excl. target (n=99, LOO) | +0.0028 | [−0.0052, +0.0112] | pass-analog (sensitivity only) |
| vs DEACQ23 anchor | **mean-utt (preregistered)** | **−0.0021** | [−0.0106, +0.0063] | PASS (gated) |
| vs DEACQ23 anchor | pooled (974 vs 980 / 11918) | −0.0005 | [−0.0078, +0.0074] | pass-analog |

Every form passes here because there is no outlier to drive the
mean-utterance form: the s11 failure mode (one 14-phone loop carrying
1% mean weight and 0.12% pooled weight) is simply absent at s23. The
sensitivity script's gated-form CIs agree with the family analyzer's to
≤0.0002 (bootstrap seed/method only, as in deanomaly).

**Attribution update (labelled):** deanomaly's verdict was INCONCLUSIVE
between (a) PT-donor trimming raised this checkpoint's loop propensity and
(b) a rare stochastic loop on the s11 chain. The discriminating measurement
it named — score the s23 replication's DE500 and check this item plus the
panel loop count — now reads: item PER 0.000, loop count 0/100, with the
identical trimmed donor manifest (`42e17ef4…`, 2820.6 s). That removes the
deterministic reading of (a) for this item and strengthens (b): the loop
was checkpoint-specific to the s11 chain (MEASURED there: unique across 29
DE arms) and does not recur when only the train seed changes. It does not
estimate a loop-rate effect of donor trimming (a rare tail event missing
twice-chosen checkpoints proves little), so the formal attribution verdict
remains **INCONCLUSIVE at n=1 seed pair**; what is MEASURED is
non-replication of the event itself.

## A3. PT acquisition (vs floor/FS0, vs direct, cross-seed vs S11)

STEP3TRIM2-S23 PT500: pooled PER **0.2491**, mean-utterance **0.2488**, caps
**0/100**, valid, COMPLETE. References measured here: SEQSTEP3TRIM2-S11 PT
pooled 0.2354 / mean-utt 0.2355, caps 0; PTACQ-S11 direct pooled 0.2255 /
mean-utt 0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640,
caps 3; real-speech floor **0.223–0.229** from §39's statement (underlying
receipt not re-derived here — NOT verified beyond §39; PTACQ's measured
0.2255 on the same panel is corroboration, not the floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps S23/ref |
|---|---|---|---|
| vs SEQSTEP3TRIM2-S11 PT (cross-seed, descriptive) | **+0.0133 [+0.0008, +0.0265]** | +0.0133 [+0.0008, +0.0264], sign p = 0.142 | 0 / 0 |
| vs PTACQ11 direct reference | **+0.0220 [+0.0065, +0.0375]** | +0.0220 [+0.0065, +0.0375], sign p = 0.18 | 0 / 1 |
| vs PTFS0 control | **−0.1152 [−0.1336, −0.0970]** | −0.1152 [−0.1331, −0.0963] | 0 / 3 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2488 ≤ 0.223+0.05 = 0.273 (margin 0.0242; pooled margin 0.0239).
  Paired vs FS0 CI entirely below 0 (−0.1152) ✓. Caps 0/100 in both seeds.
- **Level nominally worse than s11 and than direct.** The cross-seed
  contrast vs the s11 arm is +0.0133 with the mean CI just excluding 0
  (sign test ns, p = 0.142 — mean/sign tension at n=100, no equivalence
  claim either way). Vs PTACQ direct, +0.0220 with CI excluding 0 on both
  bootstraps — i.e. at s23 the step-3 PT level is measurably above the
  direct reference, where at s11 it was +0.0086 ∋ 0. The §39-form verdict
  (within 0.05 of floor, far above FS0) is unchanged; the "to direct level"
  point statement from s11 does not replicate at s23.

## A4. PV panel vs parent, vs anchor, cross-seed vs S11 (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid S23/base | caps all S23/base |
|---|---|---|---|---|
| vs SEQTRIM-S23 (step-2 parent, valid 2) | **−0.0013**, CI-up **+0.0125** [−0.0150, +0.0125] | −0.0013 [−0.0159, +0.0138] | **4 / 2** | 14 / 13 |
| vs DEACQ-S23 (step-0, valid 0) | −0.0056, CI-up +0.0094 [−0.0212, +0.0094] | −0.0056 [−0.0218, +0.0096] | 4 / 0 | 14 / 12 |
| vs SEQSTEP3TRIM2-S11 (cross-seed, valid 3) | +0.0042, CI-up +0.0191 [−0.0095, +0.0191] | +0.0042 [−0.0100, +0.0199] | 4 / 3 | 14 / 12 |

Per-language valid Δ vs TRIM23 (12 units each): cs −0.0312, en +0.0194,
it −0.0016, sw −0.0167, xh +0.0238 (cs/en intervals exclude 0 in opposite
directions at n=12; descriptive, no per-language gate). Reading (MEASURED):

- **PV macro PER: PASS on the primary contrast** (CI-upper +0.0125 own /
  +0.0138 STIT ≤ +0.020) and PASS-form vs the step-0 anchor; point at
  parent parity (−0.0013, CI ∋ 0 — within bounds, not equivalence). The
  cross-seed macro vs S11 (+0.0042, CI-up +0.0191) sits just inside the
  +0.020 form (margin 0.0009) — descriptive only.
- **Caps: the ≤3 form FAILS at s23 by one item.** Valid caps **4** (en 2,
  sw 1, xh 1) vs parent TRIM23's 2 and the s11 arm's 3. All 4 are v2
  Type-A `A_silent` (3 HIGH: trails 2.5/13.6/15.0 s; 1 MEDIUM-quality xh
  PER 0.475 trail 15.7 s — §A5). STIT sentence-wise vs parent: 4 worse /
  2 better, p = 0.688 — item-count level. The s11 ladder (12 → 6 → 3 valid
  caps across λ1-untrimmed → trimmed-replay → fully-trimmed) therefore
  does **not** seed-replicate at the ≤3 bound: the fully-trimmed step-3
  cap count is 3 at s11 and 4 at s23, i.e. straddling the bound by
  ±1 item. Whether caps ≤3 is a property of the recipe at this panel
  resolution is INCONCLUSIVE (§A6); the as-written form verdict at s23 is
  FAIL.

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as trim2prop10p §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x) →
`identity_calib.py apply --one-vs-rest`, both calibrations). Recall only is
gated at n=226 ç (x FA at n=70 reported as counts, no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **STEP3TRIM2-S23** | real −3.8497 | **224/226** | **0.9912 PASS** | 2/70 |
| **STEP3TRIM2-S23** | codec −3.7168 | **224/226** | **0.9912 PASS** | 2/70 |
| STEP3TRIM2-S11 (reference, trim2prop10p §A5) | real / codec | 225/226, 225/226 | 0.9956 | 1/70, 0/70 |

**ç recall PASS (≥0.95) under both rules**, two tokens under the full
denominator (s11: one token) — the acquired ich-Laut survives three steps
including the trimmed PT donor at both seeds. The §A2.1 anomaly item's own
hyp at s23 is the exact reference string, so the recall leg at s23 is not
carried by that unit either way (selected-token measurement).

Type-A (`A/caps.csv`, v2 rule): S23 DE caps **5/5** v2 Type-A HIGH
(`A_silent`, trails 6.2–10.3 s, PERs 0.047–0.126; parent TRIM23 DE 4/4 v2
Type-A HIGH re-classified here, s11 arm 7); PT 0 caps (both seeds); PV
valid caps 4/4 v2 Type-A (3 HIGH + 1 MEDIUM-quality xh PER 0.475);
invalid-language PV caps (yo 10) LOW INCONCLUSIVE. References: TRIM23 PV
valid caps 2/2 v2 Type-A HIGH; S11 PV valid caps 3/3 v2 Type-A (2 HIGH +
1 MEDIUM xh PER 0.400). Trimming/seed change the *count* (3 vs 4), not the
cap *type* — silent-after-completion EOS-margin failures throughout.

## A6. Verdict — seed-23 replication of the fully-trimmed step-3 arm

| §49/§37-analog quantity | s23 result (this readout) | s11 result (trim2prop10p §A) | bound | verdict s23 (replicates?) |
|---|---|---|---|---|
| DE retention vs parent (gated mean-utt) | +0.0007, CI-up +0.0098 | +0.0328, CI-up +0.1020 | point ≤+0.015, CI-up ≤+0.020 | **PASS (flips: s11 FAIL was the single loop unit, absent here)** |
| DE cumulative vs step-0 anchor | −0.0021, CI-up +0.0063 | +0.0349, CI-up +0.0997 | same analog | **PASS (flips, same unit)** |
| ES paired retention vs parent | +0.0053, CI-up +0.0142 | −0.0036, CI-up +0.0041 | same analog | **PASS-analog (replicates)** |
| ES absolute PER | pooled 0.0981 / mean 0.1019 | pooled 0.0908 / mean 0.0938 | ≤0.095 (pooled form) | **FAIL both forms (does not replicate)** |
| PT acquisition (§39-form) | 0.2488 mean-utt, within 0.05 of floor ✓; vs FS0 −0.1152 CI<0 ✓; vs PTACQ +0.0220 CI>0; vs S11 +0.0133 (CI low end just >0) | 0.2355; vs PTACQ +0.0086 ∋0 | §39 gate form | **PASS-form (level nominally worse)** |
| PV macro vs parent | −0.0013, CI-up +0.0125 | −0.0001, CI-up +0.0099 | CI-up ≤ +0.020 | **PASS (replicates)** |
| PV caps valid-only | **4** (parent 2; S11 arm 3) | 3 (parent 0) | ≤3 | **FAIL by 1 item (does not replicate)** |
| ç recall (DE500) | 224/226 both rules | 225/226 both rules | ≥0.95 | **PASS (replicates)** |

**Answer: the arm does not seed-replicate as a package.** What replicates:
DE retention (now cleanly — the s11 failure was one self-terminated loop
unit that is PER 0.000 with zero panel loop units at s23, §A2.1), ES
paired retention, PV macro PER, PT §39-form (within floor+0.05, 0 caps,
far above FS0), and ç recall. What does not: the PV caps ≤3 form (4 at
s23 vs 3 at s11 — the bound sits between the two seeds' item counts), the
absolute ES ≤0.095 level (outside on both forms at s23), and the PT
"to direct level" point (s23 is +0.0220 CI>0 above PTACQ, cross-seed
+0.0133 vs S11). Evidence class: MEASURED on this single s23 chain, with
s11 values from trim2prop10p §A (PT/PV caps and the anomaly item
re-measured here on native files, agreeing). Scope: (i) PV caps 4 vs ≤3
is a one-item margin — the form verdict is FAIL as written, and any
seed-general caps claim for this recipe is INCONCLUSIVE at ±1 item
resolution; (ii) every parity statement is within-bounds retention (CIs
straddle 0), equivalence established nowhere; (iii) donor-trim attribution
of the s11 loop remains formally INCONCLUSIVE (§A2.1) — non-replication of
the event at s23 is the measured fact; (iv) §39 nasal-cell block and §49
diagnostic label are unchanged by this readout — no promotion follows from
it (and the caps leg now fails the form at s23 in any case).

---

# B. SEQPROP17P-S11 — prompt-aware 17% pool, effective 440 (dgx2, §55)

Arm: exact SEQQDEREPLAY λ=1 recipe (parent DEACQ-S11@500 EMA, ES donor
share 0.25, 500 steps, seed 11) with the prompt-aware 17% pool
(`staging-prop17p/replay_prop17p.jsonl`, prefix-extended sha-order
selection targeting *effective* counts, same builder family as PROP10P).
Contrasts per tasking: DE Δ vs parent (primary §53 endpoint form), vs
PROP25R (629 eff.) and vs PROP10P (258 eff.) for shrinkage costs both ways;
ES both forms; PV macro/caps vs parent, PROP25R and PROP10P; ç recall;
exposure accounting (§B6).

## B1. Config verify (from `SEQPROP17P-S11/train/config.json`, this run)

| field | PROP17P actual | PROP10P (258 eff.) reference | expected (tasking) |
|---|---|---|---|
| pool file `staging-prop17p/replay_prop17p.jsonl` sha `fa8731f4…` (hashed in place) | **461 lines**: cs58* de95* en56 hi48 it72* sw61 xh12 yo59 (*pool lines; see effective below) | 284 lines (de66, it45) | — |
| `replay_rows` (trainer-effective) | **440** | 258 | **440 ✓ exact** |
| `replay_rows_by_language` | cs58, **de82**, en56, hi48, it64, sw61, xh12, yo59 | de48, it37 (rest proportional) | **de 82 ✓** |
| `dropped_prompt` | [0, 0, **21**, 0] | [0, 0, 26, 0] | **21 ✓ exact** |
| λ / eos / z / share / seed / steps | 1.0 / 0.01 / 0.0 / 0.25 / 11 / 500 | identical | ✓ |
| parent / donor | DEACQ-S11 EMA `540bfcdb…` / es R1 241 rows `849d1c47…`, 3520.8 s | identical | ✓ |

So the trainer-config effective counts match the tasking prediction
**exactly** (440 effective, de 82, `dropped_prompt[2]` = 21 of 461 pool
rows; the exposure simulation in §B6 reproduces 440/21 and every
per-language count from the pool file alone — de drops 13, it drops 8).
The trained de dose is now double PROP10P's designed 48 rows and the pool
sits at 1.71× PROP10P's effective rows. Telemetry (context, MEASURED):
late median `anchor_vel_weighted_ratio` 0.0133 (PROP17P) vs 0.0106
(PROP25R) and 0.0142 (PROP10P) — same λ, realised ratio interpolating with
pool size as before.

## B2. DE retention (primary) + shrinkage costs both ways

| contrast | PROP17P pooled/mean-utt | baseline pooled/mean-utt | paired Δ 95% CI (own) | STIT CI | caps PROP17P/base |
|---|---|---|---|---|---|
| vs parent DEACQ-S11 | 0.0852 / 0.0887 | 0.0790 / 0.0835 | **+0.0052 [−0.0023, +0.0133]** | +0.0052 [−0.0023, +0.0133] | 6 / 3 |
| vs PROP25R (629 eff. rows) | 0.0852 / 0.0887 | 0.0824 / 0.0851 | **+0.0036 [−0.0037, +0.0119]** | +0.0036 [−0.0039, +0.0121] | 6 / 4 |
| vs PROP10P (258 eff. rows) | 0.0852 / 0.0887 | 0.0825 / 0.0856 | **+0.0031 [−0.0035, +0.0107]** | +0.0031 [−0.0035, +0.0107] | 6 / 6 |

Units 100, coverage 1.000; W/T/B vs parent 40/16/44 (better/tied/worse),
vs PROP25R 43/14/43, vs PROP10P 42/19/39. Reading (MEASURED):

- **Primary endpoint PASSES:** point +0.0052 ≤ +0.015, **CI-upper +0.0133
  ≤ +0.020 (margin 0.0067)**, both bootstraps agree, sign p = 0.744 — the
  leg PROP10 (as-built) failed at +0.0206 and PROP10P passed at +0.0080.
  PROP17P's DE point/CI-upper are nominally *worse* than PROP10P's
  (+0.0052/+0.0133 vs +0.0020/+0.0080, trim2prop10p §B2) while still
  passing with margin — the three prompt-aware pools are mutually
  indistinguishable on DE (next bullet), so no dose ordering on DE is
  claimed.
- **Shrinkage cost 25%→17%P is not measurable on DE:** PROP17P−PROP25R =
  +0.0036 [−0.0037, +0.0119] ∋ 0 (any cost bounded ≤0.0119 PER at n=100 —
  a small-difference statement, not equivalence), matching PROP10P−PROP25R
  = +0.0005 ∋ 0. In the other direction PROP17P−PROP10P = +0.0031 ∋ 0:
  enlarging 258→440 buys nothing measurable on DE either. DE caps 6 vs
  parent 3 / PROP25R 4 / PROP10P 6 — item-count debit, all v2 Type-A HIGH
  (§B4).

## B3. ES + PV

ES: PROP17P pooled **0.0892** / mean-utt 0.0919, caps 0 — **both forms
≤0.095 PASS** (margins 0.0058 / 0.0031). Paired PROP17P−PROP25R **−0.0022
[−0.0121, +0.0060]** ∋ 0; PROP17P−PROP10P **+0.0067 [−0.0001, +0.0137]**
(own lo −0.00014; STIT [−0.0002, +0.0137], sign p = 0.0214 — the interval
just touches 0; no superiority claim either form, and ES is the donor
language, insensitive to replay size in this range, as at 10%P/25%).

PV vs parent: macro **+0.0052, CI-upper +0.0175 PASS** (margin 0.0025;
own stratified CI [−0.0076, +0.0175] ∋ 0; STIT pooled-valid +0.0052
[−0.0081, +0.0173] agrees). Per-language valid Δ vs parent: cs +0.0063,
en +0.0044, it +0.0165, sw +0.0068, xh −0.0079 (12 units each; it interval
excludes 0 alone, the rest straddle). Caps valid-only **2** (en 1, xh 1)
vs parent 1 — **passes the ≤3 form**; all-lang 12 (yo 10 invalid).
PV vs PROP25R: macro **−0.0017, CI-upper +0.0076** PASS-form (nominally
at/below the 629-row pool), caps 2 vs 0.
PV vs PROP10P: macro **−0.0077 [−0.0208, +0.0055]** ∋ 0, caps 2 vs 5
(STIT sentence-wise 1 worse / 4 better, p = 0.375 — item-count level).
Reading (MEASURED): **at 440 effective rows the PV leg passes on both
forms against the parent** — the two legs PROP10P failed (+0.0258 CI-up,
caps 5). The macro margin is thin (0.0025 under the bound; both bootstrap
methods agree to 0.0002, so it is not a method artifact, but it is a
single-seed generation-noise-scale margin), and caps sit one item under
the bound (2 vs ≤3). Against PROP25R there is no measurable PV cost of
17%P vs 25% on PER (point nominally favourable), with a 2-item caps debit
(2 vs 0).

## B4. ç recall (DE500 wavs) + Type-A caps

Same chain as §A5 (296/296 tokens read; 100/100 join):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **PROP17P** | real | **226/226** | **1.0000 PASS** | 4/70 |
| **PROP17P** | codec | **226/226** | **1.0000 PASS** | 2/70 |
| PROP10P (reference, trim2prop10p §B4) | real / codec | 225/226, 225/226 | 0.9956 | 2/70, 1/70 |

**ç recall PASS (≥0.95) under both rules at the full denominator** — the
acquired ich-Laut survives the 17% prompt-aware pool with no selected
token lost (one token above PROP10P point-wise; no claim at n=226).

Type-A (`B/caps.csv`, v2 rule): PROP17P DE caps **6/6 valid Type A HIGH**
(`A_silent`, trails 7.0–10.2 s, PERs 0.068–0.157); PV valid caps **2/2
Type A HIGH** (`A_silent`: en PER 0.221 trail 12.8 s, xh PER 0.200 trail
15.4 s) — both HIGH quality, vs PROP10P's 5 valid caps (3 HIGH + 2
MEDIUM); invalid-language PV caps (yo 10) LOW INCONCLUSIVE. PROP25R ref
DE 4/4 v2 Type-A HIGH, PV valid 0. Cap *type* is unchanged throughout —
silent-after-completion EOS-margin failures; the frontier movement is in
count and macro PER, not failure mode.

## B5. Branch verdict — minimum-replay frontier (effective counts)

| tasking criterion | result | bound | verdict |
|---|---|---|---|
| DE CI-upper vs parent | +0.0133 (own) / +0.0133 (STIT); point +0.0052 | ≤ +0.020 | **PASS (margin 0.0067)** |
| DE shrinkage vs PROP25R / vs PROP10P | +0.0036 [−0.0037, +0.0119] ∋ 0 / +0.0031 [−0.0035, +0.0107] ∋ 0 | 0-form | no measurable cost either way (bounded ≤0.0119 / ≤0.0107) |
| ES PER | pooled 0.0892 / mean-utt 0.0919 | ≤ 0.095 | **PASS (both forms)** |
| PV macro CI-upper vs parent | +0.0175 (STIT +0.0173) | ≤ +0.020 | **PASS (margin 0.0025, thin)** |
| (PV macro vs PROP25R) | −0.0017, CI-up +0.0076 ∋ 0 | ≤ +0.020-form | PASS-form, at parity |
| PV caps valid-only | 2 (PROP25R 0, PROP10P 5, parent 1) | ≤3-form | **PASS (1 item under bound)** |
| ç recall | 226/226 both rules | ≥0.95 (context) | **PASS** |

**Branch: PASS at 17%P (effective 440), single s11 seed.** Combined with
the measured prompt-aware points — 258 eff. (PROP10P: DE/ES pass, PV
macro CI-up +0.0258 FAIL, caps 5 FAIL) and 629 eff. (PROP25R: all pass,
caps 0) — the PV minimum-replay frontier in effective rows narrows from
**(258, 629] to (258, 440]**: 440 passes PV on both legs. On DE/ES the
frontier is already flat across 258–629 (all pairwise Δ ∋ 0, all pass vs
parent); PV is the only binding leg, and its binding margin at 440 is
thin: macro CI-up 0.0025 under the bound and caps 2 vs ≤3. For scale,
PROP25R's own PV-vs-parent macro CI-up was +0.0171 (trimprop §B3) — the
same ~0.017–0.018 CI-up cluster — so thinness at 440 is the panel's
noise scale at n=60 valid units, not specific evidence against 440;
what distinguishes 629 is caps 0 (vs 2) at 1.43× the unique rows/seconds
(§B6).

**Recommendation: STOP the downward frontier search.** The question the
15–17% probe was queued to answer (trim2prop10p §B5) is answered: 440
effective rows pass every leg on this seed/panel, and 258 fails PV on
both legs. A further downward probe (~13%, ~340 effective rows, de ~64)
would sit inside the remaining (258, 440] bracket and return another
single-seed point whose PV macro CI-up and caps count resolve at the
same ±0.003 / ±1-item scale as the margins above — it cannot locate the
frontier more precisely than the bound it tests, and nothing below 258
is a candidate under any outcome (PV already fails there). If a smallest
proven pool is needed, it is now 440 eff. (3652.9 unique s, 6.82 reps/row,
§B6); if pool size is not binding, PROP25R (629 eff.) remains the
widest-caps-margin proven point (0 valid caps). Choosing between them —
and any seed-23 confirmation of the 440 point — is a coordinator
decision; this readout does not queue it. Evidence class: MEASURED
paired contrasts for PROP17P; frontier statement is the conjunction of
the PROP17P (here), PROP10P (trim2prop10p §B) and PROP25R (trimprop §B)
measured points, all single-seed s11.

## B6. Exposure accounting (effective seconds + repetitions/row)

Computed by `exposure_accounting.py` (§Appendix) from configs+manifests
on dgx2, same method as trim2prop10p §B6: dedup by filename, then the
validated prompt-assignment simulation — simulated effective counts match
every arm's trainer `config.json` `replay_rows` **exactly** (440 / 258 /
629 / 227 / 2583, fifth validation of the simulation). Draws = steps ×
replay_rows_per_step from each config (500 × 6 = 3000 everywhere). Full
tables: `exposure_accounting.csv`, `exposure_by_language.csv`,
`exposure.json` (also in `B/`).

| pool | pool rows (raw → deduped) | effective rows | dropped_prompt | effective seconds (unique) | mean row dur. | draws | mean reps/row | expected presented s |
|---|---|---|---|---|---|---|---|---|
| FULL (SEQQDEREPLAY λ1) | 2824 → 2584 | **2583** | 1 | **21832.7** | 8.45 s | 3000 | **1.16×** | 25357 |
| PROP25R (25%) | 647 → 647 | **629** | 18 | **5146.5** | 8.18 s | 3000 | **4.77×** | 24546 |
| **PROP17P (17% targeted)** | **461 → 461** | **440** | **21** | **3652.9** | **8.30 s** | 3000 | **6.82×** | **24906** |
| PROP10P (10% targeted) | 284 → 284 | 258 | 26 | 2145.9 | 8.32 s | 3000 | 11.63× | 24953 |
| PROP10 (10% as-built, context) | 258 → 258 | 227 | 31 | 1738.4 | 7.66 s | 3000 | 13.22× | 22975 |

Reading (MEASURED arithmetic on measured counts; sampling-uniformity is
the stated expectation assumption): presented exposure is again flat
(~24.5–25.4k s at every pool size); the pools trade unique seconds for
repetitions/row (1.16× → 4.77× → **6.82×** → 11.63×). PROP17P sits
between PROP25R and PROP10P on both unique seconds (3652.9 vs 5146.5 /
2145.9) and repetitions (6.82× vs 4.77× / 11.63×) — the PV pass at 440
(§B3) is therefore a pass at 6.8 repetitions/row / 3653 unique seconds,
vs the PROP10P fail at 11.6× / 2146 unique s: on this chain the PV leg
binds somewhere in unique-context terms between those two points, while
the DE leg is flat across the whole range. Per-language PROP17P
effective seconds/speakers are in `exposure_by_language.csv` (de: 82 rows,
1169.3 unique s, 30 speakers, 13 simulated drops; xh: 12 rows, 76.5 s).
Actual per-row draw counts were not exported by the trainer
(NOT-verified, §C) — 3000/N is the expectation.

---

# C. NOT verified / limits (both readouts)

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** initial label reads plus the single A wait-check
  (§0); `recognition.complete` markers verified present this pass for
  every native file read and for the sources of the copied baselines.
  DEACQ-S23's DE recognition is bit-identical to the file used in
  trim23l0/cleanarms (hash `676f0a0d…`, marker present); its E500
  queue-label anomaly recorded in trim23l0 §0 was not re-read here —
  scoring provenance beyond hash + marker is NOT verified this pass.
  Checkpoint hashes beyond config parentage not re-verified (parent shas
  read from each arm's config: S23 arm `8ed03fa4…`, TRIM23 parent-of-parent
  `657efc17…`, PROP17P/PROP25R/PROP10P parent `540bfcdb…`).
- **Single-seed chains.** A is one s23 chain (DE500 generations at gen
  seed 11, as in every arm of this family); B is one s11 chain with no
  seed-23 confirmation of the 440 point. Every parity statement is
  retention *within the §37/§53 bounds*; CIs straddle 0 wherever parity
  is claimed and equivalence is established nowhere. A cross-seed paired
  contrasts (PT s23-vs-s11 +0.0133, CI low end just above 0, sign
  p = 0.142; PV macro
  +0.0042) are descriptive differences of two checkpoints, not gates.
- **A caps leg:** PV valid caps 4 exceeds the ≤3 form by one MEDIUM-quality
  item's count (the 4th cap is the xh PER 0.475 item; the other three are
  HIGH). The form verdict FAIL stands as written; the seed-general claim
  (recipe caps ≤3) is INCONCLUSIVE at ±1 item between seeds 3 (s11) and
  4 (s23). ES absolute (both forms >0.095) vs paired-retention PASS are
  different forms of the ES leg and are reported separately (§A2/§A6).
- **A anomaly attribution:** non-replication at s23 is MEASURED (§A2.1);
  a donor-trim effect on loop *rate* is neither confirmed nor excluded by
  one seed pair (n=1 event, observed once). No gate form is changed by
  this readout; the deanomaly recommendation of a preregistered
  robustness companion form for future screens is unchanged.
- **B frontier:** PV pass at 440 rests on a 0.0025 macro margin and a
  1-item caps margin on one seed/panel (n=60 valid PV units); the
  (258, 440] bracket is a conjunction of three single-seed s11 points.
  DE/ES flatness across 258–629 is bounded at ≤0.012 PER, not equivalence.
- **ç legs:** eval100 recall only (296 tokens: 226 ç + 70 x read in both
  candidate arms); x FA counts at n=70 carry no verdict by design
  (cxreview). EXP-scale FA cells were not run on these generations. The
  deployed `identity_calib.py` copies used for apply (worker
  `~/upb/experiments/r9/next/`, sha `4a9628a7…` on both workers, verified
  this pass) match the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (yo/hi/rw) are LOW-quality/INCONCLUSIVE
  everywhere. A PV valid caps include one MEDIUM-quality item (xh PER
  0.475) — counted in the form total, not in HIGH evidence; B's two PV
  valid caps are both HIGH.
- **Pool prompt-drops:** per-row drop lists are not exported by the
  trainer; per-language attribution is config effective counts minus
  in-place pool-file counts, and the exposure simulation (§B6) reproduces
  all five configs' effective counts (and B's per-language counts)
  exactly. Actual per-row draw counts are NOT-verified —
  repetitions/row are expectations under uniform sampling.
- **PT floor** 0.223–0.229 taken from §39's statement; its underlying
  real-speech receipt was not located/re-derived here (measured PTACQ11
  pooled 0.2255 on the same panel is corroboration, not the floor).
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed 20261217
  (sequential over pairs, as in every prior readout of this family);
  STIT cross-check 10,000 reps (paired_recognition default); de_gate
  sensitivity 20,000 reps, seed 20261218 (deanomaly conventions). Gated
  DE forms agree to ≤0.0002 between the two own-boots.
- Worker scratch `/tmp/trim2s23prop17_20261218/` on dgx/dgx2 (scripts,
  mirror copies, token extracts `gen_*.jsonl`) left in place for
  reproducibility; nothing outside scratch + this dir was written. No
  commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/trim2s23prop17_20261218/` (scripts + cx chain copies
from this repo, SHA-256 verified identical to local: `analyze_trim2s23prop17.py
8d3da8d1…` (verbatim trim2prop10p copy), `caps_typea.py 63ccd0a7…`,
`make_panels.py d34fd0b2…`, `contrast_export.py 8c029a0b…`,
`calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`,
`spec_dgx.json f82700de…`, `spec_dgx2.json 56ba048a…`,
`spec_caps_dgx.json e184e592…`, `spec_caps_dgx2.json 3ac11d14…`,
`exposure_accounting.py c101600e…` (dgx2 only; trim2prop10p copy + PROP17P
pool), `de_gate_sensitivity_s23.py dbdfa5ed…` (dgx only; new this pass);
deployed `identity_calib.py 4a9628a7…` and `paired_recognition.py d34bebee…`
identical on both workers, verified this pass). Cross-worker copies (§0)
hash-verified at all three points (source / local staging / destination).
Manifests hashed in place (§0): trimmed dees `b745ae4e…` + trimmed PT donor
`42e17ef4…` (dgx), PROP17P `fa8731f4…` + PROP10P `81a971ca…` + PROP25
`49b52473…` (dgx2). One wait: sleep 420 s (≤600 s bound) + single label
check at 22:09:38Z (§0); no manual scoring. Outputs were fetched and split
per arm locally by `organize_outputs.py` (row filters only).

```
# dgx2 (B): paired readout + exposure + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh analyze_trim2s23prop17.py spec_dgx2.json nc1mirror outB
~/fable-upb-staging/cpu.sh exposure_accounting.py exposure_out nc1mirror
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outB/paired_stit_B.json \
  p17pDE_vs_parent=... p17pDE_vs_prop25r=... p17pDE_vs_prop10p=... \
  p17pES_vs_prop25r=... p17pES_vs_prop10p=... \
  p17pPV_vs_parent=... p17pPV_vs_prop25r=... p17pPV_vs_prop10p=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx2 --spec spec_caps_dgx2.json --nc1 nc1mirror --out caps_dgx2_full.csv
# ç DE500 for PROP17P (make_panels gen → contrast_export → identity_calib apply ×2 rules)

# dgx (A): DE gate sensitivity + anomaly item (PV-independent, run before the wait-check),
# then paired readout + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh de_gate_sensitivity_s23.py nc1mirror outA/de_gate_s23
~/fable-upb-staging/cpu.sh analyze_trim2s23prop17.py spec_dgx.json nc1mirror outA
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outA/paired_stit_A.json \
  s23DE_vs_trim23=... s23DE_vs_deacq23=... s23ES_vs_trim23=... \
  s23PT_vs_s11=... s23PT_vs_ptacq=... s23PT_vs_ptfs0=... \
  s23PV_vs_trim23=... s23PV_vs_s11=... s23PV_vs_deacq23=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json --nc1 nc1mirror --out caps_dgx_full.csv
# ç DE500 for STEP3TRIM2-S23 (same chain)
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
