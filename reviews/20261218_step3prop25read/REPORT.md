# SEQSTEP3PROP25-S11 paired readout — CPU only (2026-12-19)

Paired readout of SEQSTEP3PROP25-S11 (dgx): the step-3 untrimmed
lineage (DE→ES→PT from SEQDEREPLAY-S11, λ_vel=1.0) with the 25%
proportional replay pool **without ES rows**
(`staging-prop25/replay_prop25.jsonl`, 647 pool rows, 629
trainer-effective; `replay_languages` excludes `es` by construction),
PT donor **untrimmed**. Mirrors
`reviews/20261218_trim25pread/REPORT.md` §A (S11) table-for-table and
gate-for-gate, with the DE gate-sensitivity companion of that report
(deanomaly forms, plus the Neon Q3 catastrophic-loop count of
`reviews/20261218_neon11/` Q3) and the PV caps-by-generation-seed
split of `reviews/20261218_multiseedread/`. Contrasts vs SEQSTEP3-S11
(full untrimmed dees pool, same parent) isolate the **bundled**
compression + ES-exclusion treatment — the two cannot be separated
in this arm (§A2–§A4, stated explicitly). Contrasts vs
SEQSTEP3TRIM25P-S11 cross-read trimming×compression descriptively
only (parents differ: SEQTRIM-S11 vs SEQDEREPLAY-S11; PT donor
trimmed there, untrimmed here). No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file used
here was produced by a PASS queue entry and read here — §0). All
analysis Python ran on dgx via `~/fable-upb-staging/cpu.sh` (the
`$STAGE` root; the `$STAGE` alias is unset there) after
`cd ~/upb && . standalone/env.sh`. Worker writes were scratch only
(`/tmp/step3prop25read20261218/` on dgx; left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified
identical to the local copies (§Appendix). Deliverables in this dir:
this report; scripts `analyze_trim17pread.py` (verbatim copy of
`reviews/20261218_trim25pread/analyze_trim17pread.py`),
`caps_typea.py` / `make_panels.py` / `contrast_export.py` /
`calib_de_cx.json` / `calib_codec_de_cx.json` (verbatim copies),
`de_gate_sensitivity.py` (adapted from trim25pread; single-seed
contrasts, plus the Neon-Q3 catastrophic-loop count),
`pv_caps_by_seed.py` (adapted from trim25pread; arms = candidate,
parent, full pool, anchor, TRIM25P); `spec.json` / `spec_caps.json`;
all worker outputs under `out/` (`summary.json`, `unpaired.csv`,
`paired_de/es/pt/pv.csv`, `telemetry_rows.csv`, `caps.csv`,
`paired_stit_prop25.json`, ç apply JSONs and gen summary,
`de_gate_prop25.json` / `_gate.csv` / `_target.csv`,
`pvseed_prop25.json` and `pvseed_prop25_*.csv`).

**Status: PROVISIONAL.** Single-seed (train s11) screen on the
preregistered panels (§53–§55; §37-family bounds are the
preregistered gate form for this family, applied to step 3 by
analogy as in the prior step-3 readouts). Headline answer, stated
up front:

- **The package does NOT hold at step 3 on this seed.** Passes: ES
  paired retention vs parent (thin: +0.0083, CI-upper +0.0171 own /
  +0.0170 STIT), PT §39-form (0.2251 mean-utt, caps 1), ç recall
  both rules (225/226), Neon-Q3 catastrophic-loop count 0
  (by-definition form; §A2.1). Fails: **DE gated retention vs parent**
  (+0.0229, CI-upper +0.0615 — carried 74.7% by one capped unit,
  §A2.1; pooled/winsorized analogs pass but are non-gating), **ES
  absolute level on both forms** (pooled 0.1002 / mean-utt 0.1020 >
  0.095), **PV macro vs parent** (CI-upper +0.0254 own / +0.0265
  STIT > +0.020), and **PV caps on both counting forms** (6 pooled;
  0@11 + 6@29 — seed-29 form fails by 3).
- **ES-slice necessity test (honest reading):** ES degradation vs
  parent is real but is **not measurably larger than the full-pool
  arm's** (+0.0083 here vs +0.0079 for SEQSTEP3-S11 in
  `reviews/20261218_step3s11/` §A2; direct paired PROP25−FULL
  +0.0004 ∋ 0). This bundled arm therefore does **not** demonstrate
  ES-replay necessity at step 3 — and equally does not demonstrate
  ES replay is dispensable: compression and ES-exclusion are
  bundled, the ES−FULL CI is ±0.011 wide, and both arms fail the ES
  absolute bound. Isolated ES-slice effect: **INCONCLUSIVE** (§A2).

## 0. Scoring state, cross-copy hashes

Label-only queue read from dgx `~/upb-runtime/queues/standalone.json`
(first read 2026-12-19 02:24 UTC; `date -u` on dgx the same):

- **SEQSTEP3PROP25-S11 (dgx): 7 entries PASS at first read** —
  TRAIN 02:06:14Z, DE500-GEN 02:09:29Z, DE500-SCORE 02:12:14Z,
  ES500-GEN 02:15:18Z, ES500-SCORE 02:17:55Z, PT500-GEN 02:21:20Z,
  PT500-SCORE 02:24:14Z; PV500-GEN RUNNING, PV500-SCORE PENDING.
- **Single ≤600 s wait-check** (one invocation, 25 s cadence,
  label-only, 02:25:26Z start): PV500-SCORE RUNNING at try 8
  (02:28:22Z), recognition file present at try 13 (02:30:27Z),
  **PASS 02:30:28Z**; wait-check FOUND at **02:30:52Z** (try 14).
  PV500-GEN PASS 02:28:09Z (queue record). All 9 entries PASS.
  Queue-produced; no manual scoring, no generation repeated, no
  further polling.

DE/ES/PT recognition docs are COMPLETE; PV doc is PARTIAL in the
usual hi/rw/yo-invalid form (all baselines likewise). Every native
recognition file read here carries its `recognition.complete`
marker file (verified this pass for all 17 arms/panels read,
including PTACQ/PTFS0 sources on dgx2); the family analyzer's
`missing` list is empty.

Cross-copy hashes (SHA-256, identical at dgx2 source / local staging /
dgx scratch destination): PTACQ-S11 PT recognition
`3e1182ff4fbedb61c726d05f25e70851209a5748eb042b8fda1a5af335b1d6d7`,
PTFS0-S11 PT recognition
`dfa59ad074dd62b820cb87a991c01daf7cdb9d200d78fafc655120bdfea0f30b`
(each matching the values on record in trim25pread §0). All other
arms are native on dgx and were read in place through symlinks in
the scratch mirror (`/tmp/step3prop25read20261218/nc1mirror/`), so
every number below is bit-identical to running it natively.

Manifests hashed **in place** this pass: proportional pool
`staging-prop25/replay_prop25.jsonl` (647 lines)
`49b52473e27a01ad2e730875fd0d137771056f41888b7c9923ca854b43cd8a13`,
untrimmed PT donor `exp/s1/pt_dose/R1.jsonl` (196 lines)
`e86516cf55ba8075bd49f6e8557c56651ad32111893e358ae94e4f9825741036`,
full dees pool `staging-step3/replay_dees.jsonl`
`b415a6e4ab47ed6c08ea15a6d2be11f79ff4054cdf183c602fe48fd47df52049`
— each identical to the candidate/full arm configs'
`manifests_sha256` (§A1) and to the hashes on record in
step3s11 §A1. Parent checkpoint hashed in place:
`SEQDEREPLAY-S11/train/checkpoint_000500.pt`
`21cdf992167014d964676f3e9ed7b5df0c098731cbe2b76beb8818fe50da15aa`
(identical to the value in both step-3 configs).

---

# A. SEQSTEP3PROP25-S11 — step-3, untrimmed PT donor + 25% proportional replay without ES (dgx, §53/§55)

Arm: third cumulative step DE→ES→PT from the untrimmed step-2 parent
SEQDEREPLAY-S11 (parent sha `21cdf992…`), λ_vel=1.0 recipe, PT donor
**untrimmed** (identical manifest to SEQSTEP3-S11), replay = the
deterministic 25% proportional stratified pool
(`staging-prop25/replay_prop25.jsonl` — the §53 step-2 PROP25 pool
file) whose `replay_languages` excludes `es` by construction.
Contrasts: retention vs step-2 parent SEQDEREPLAY-S11; cumulative
anti-ratchet anchor DEACQ-S11 (step-0) for DE per §53; PT vs §39
floor/FS0 and vs PTACQ direct and vs SEQSTEP3-S11 (full untrimmed
pool); PV vs parent (primary), vs SEQSTEP3-S11 and vs DEACQ-S11
(descriptive). Descriptive cross-read vs SEQSTEP3TRIM25P-S11
(trimmed 25% pool, trimmed donor, trimmed parent) included where
measured (§A2–§A4) — parent and donor differ, so no
single-variable claim is made from it. Vs SEQSTEP3-S11 the parent,
donor manifest, recipe, seed and steps are identical; the **only**
config differences are the replay manifest, `replay_languages`
(es absent) and the effective counts (§A1) — compression and
ES-exclusion are **bundled** in that contrast.

## A1. Config verify (from `SEQSTEP3PROP25-S11/train/config.json`, this run)

| field | PROP25-S11 actual | full-pool reference (SEQSTEP3-S11) |
|---|---|---|
| parent | `SEQDEREPLAY-S11/train/checkpoint_000500.pt`, EMA, sha **`21cdf992…`** (full `21cdf992167014d964676f3e9ed7b5df0c098731cbe2b76beb8818fe50da15aa`, config-read; file hashed in place identical, §0) | identical ✓ |
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de` — **`es` absent** | `…,de,es` |
| `replay_rows` (trainer-effective) | **629** | 2824 |
| `replay_rows_by_language` | cs85 **de111** en82 **es0 (absent)** hi71 it86 sw90 xh18 yo86 | cs340 de484 en327 **es241** hi284 it373 sw360 xh70 yo345 |
| pool file | `staging-prop25/replay_prop25.jsonl`, **647 lines**, sha **`49b52473…`** (hashed in place, §0) | `staging-step3/replay_dees.jsonl` sha `b415a6e4…` |
| `dropped_prompt` | **[2, 0, 18, 0]** (647 − 18 = 629 ✓) | [2, 0, 1, 0] |
| `donor_rows` / language | **194** / pt | 194 / pt (identical) |
| donor manifest | `exp/s1/pt_dose/R1.jsonl` (196 lines, **untrimmed**), sha **`e86516cf…`** (hashed in place) | identical file, same sha ✓ |
| `donor_seconds` | **2900.86** | 2900.86 |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | identical ✓ |
| share / seed / steps | 0.25 / 11 / 500 | identical ✓ |

So the trainer-effective counts are 629 (de 111, **es 0**;
`dropped_prompt[2]` = 18 of 647 pool rows). Every non-ES language
sits at ~22–25% of its full-pool count (de 111/484 = 23%); ES sits
at 0/241. Vs SEQSTEP3-S11 only the replay manifest /
`replay_languages` / effective counts differ (629 vs 2824 rows;
parent, donor manifest, recipe, seed, steps identical) — §§A2–A4's
STEP3FULL contrasts are the **bundled compression + ES-exclusion**
treatment effect at step 3 on this chain, not either factor alone.
Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.01113 (PROP25-S11) vs 0.00781 (parent)
and 0.00804 (full pool) — same λ, higher realised ratio on the
smaller pool, the same pattern as in the trimmed compressions.

## A2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | PROP25 mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps PROP25/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQDEREPLAY (step-2 parent) | 0.1059 (0.0859) | 0.0830 (0.0784) | **+0.0229 [+0.0011, +0.0615]** | +0.0229 [+0.0009, +0.0606] | 5 / 2 |
| DE500 | vs DEACQ-S11 (step-0 anchor) | 0.1059 (0.0859) | 0.0835 (0.0790) | **+0.0224 [−0.0001, +0.0608]** | +0.0224 [−0.0001, +0.0608] | 5 / 3 |
| DE500 | vs SEQSTEP3 (full pool, descriptive bundled) | 0.1059 (0.0859) | 0.0835 (0.0811) | +0.0224 [−0.0013, +0.0641] | +0.0224 [−0.0014, +0.0638] | 5 / 8 |
| DE500 | vs SEQSTEP3TRIM25P-S11 (descriptive cross-parent) | 0.1059 (0.0859) | 0.0894 (0.0844) | +0.0165 [−0.0067, +0.0560] | +0.0165 [−0.0070, +0.0557] | 5 / 3 |
| ES500 | vs SEQDEREPLAY (step-2 parent) | 0.1020 (0.1002) | 0.0937 (0.0899) | **+0.0083 [−0.0008, +0.0171]** | +0.0083 [−0.0009, +0.0170] | 0 / 0 |
| ES500 | vs SEQSTEP3 (full pool, descriptive bundled) | 0.1020 (0.1002) | 0.1016 (0.0986) | +0.0004 [−0.0114, +0.0109] | +0.0004 [−0.0109, +0.0110] | 0 / 0 |
| ES500 | vs SEQSTEP3TRIM25P-S11 (descriptive cross-parent) | 0.1020 (0.1002) | 0.0982 (0.0955) | +0.0038 [−0.0054, +0.0134] | +0.0038 [−0.0059, +0.0136] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: FAIL on the preregistered
  mean-utterance gated form** — point +0.0229 > +0.015, CI-upper
  +0.0615 (own) / +0.0606 (STIT) > +0.020. The cumulative step-0
  anchor contrast fails the same analog form (+0.0224 / +0.0608).
  The failure is carried by a single capped unit (§A2.1: the
  anomaly item contributes 74.7% of the mean Δ vs parent; pooled
  Δ is +0.0076 and leave-one-out mean-utt is +0.0059). The gated
  form **stands as written** — the analogs are labelled
  non-gating sensitivity context and rescue nothing (§A2.1). DE
  caps 5/100 vs parent 2, anchor 3, full pool 8, TRIM25P 3.
- **ES retention vs parent: PASS on the paired analog bound, thin**
  — point +0.0083 ≤ +0.015, CI-upper +0.0171/+0.0170 ≤ +0.020
  (margin 0.0029; CI ∋ 0). STIT sign test p = 0.019 (56 worse /
  33 better / 11 tied) — a median-wise worsening signal inside a
  mean-within-bounds pass; both are reported, neither is promoted.
  **But the ES absolute level fails both forms**: pooled 0.1002
  exceeds 0.095 by 0.0052 / mean-utt 0.1020 by 0.0070 (parent sat
  at pooled 0.0899 / mean 0.0937, inside both). **ES-slice
  necessity:** the descriptive bundled contrast vs the full pool
  is +0.0004 [−0.0114, +0.0109] ∋ 0 — no measurable ES cost of the
  bundled compression+ES-exclusion over the full pool at n=100,
  and the vs-parent degradation (+0.0083) is essentially the full
  pool's own step-3 ES degradation (+0.0079, step3s11 §A2). This
  arm therefore does not show that the ES replay slice is
  necessary at step 3; because the factors are bundled and the CI
  is ±0.011 wide, it equally does not show the slice is
  dispensable — the isolated ES effect is INCONCLUSIVE, and the
  absolute ES level fails in both arms on this chain.
- Vs TRIM25P-S11 (descriptive, different parent/donor): DE mean
  +0.0165 ∋ 0 (pooled +0.0015 ∋ 0, §A2.1), ES +0.0038 ∋ 0 — no
  measurable trimming×compression separation at this resolution;
  the DE mean nominal value is again the single capped unit
  (103.7% of that mean Δ, §A2.1).

### A2.1 DE gate-form sensitivity (non-gating analogs) + the anomaly item + Q3 loop count

The gated mean-utterance form **stands as written** above (FAIL).
Per the Neon Q3 companion (deanomaly / trim25pread §A2.1
conventions, B=20,000, seed 20261218; `out/de_gate_prop25_gate.csv`),
pooled / trimmed / winsorized / clipped forms are **labelled
non-gating analogs**, reported as sensitivity context only:

| contrast | form | point Δ | 95% CI | analog reading |
|---|---|---|---|---|
| vs SEQDEREPLAY parent | **mean-utt (preregistered, gated)** | **+0.0229** | [+0.0010, +0.0618] | **FAIL (gated)** |
| vs SEQDEREPLAY parent | pooled (cand−base edits; pooled PER 0.0859−0.0784) | +0.0076 | [+0.0007, +0.0156] | pass-analog (non-gating) |
| vs SEQDEREPLAY parent | trimmed 5% / winsorized 5% | +0.0035 / +0.0043 | [−0.0015, +0.0103] / [−0.0012, +0.0148] | pass-analog (non-gating) |
| vs SEQDEREPLAY parent | trimmed 1% / clip@1.0 | +0.0066 / +0.0137 | CI-up +0.0461 / +0.0333 | fail-analog (non-gating) |
| vs SEQDEREPLAY parent | mean-utt excl. target (n=99, LOO) | +0.0059 | [−0.0005, +0.0129] | sensitivity only |
| vs DEACQ anchor | **mean-utt (preregistered, gated)** | **+0.0224** | [−0.0001, +0.0617] | **FAIL (gated analog)** |
| vs DEACQ anchor | pooled / winsorized 5% | +0.0070 / +0.0042 | CI-up +0.0159 / +0.0151 | pass-analog (non-gating) |
| vs DEACQ anchor | mean-utt excl. target (n=99, LOO) | +0.0053 | [−0.0016, +0.0129] | sensitivity only |
| vs SEQSTEP3 full (descriptive) | pooled | +0.0049 | [−0.0025, +0.0134] | ∋ 0 |
| vs SEQSTEP3 full (descriptive) | mean-utt excl. target (n=99, LOO) | +0.0039 | [−0.0030, +0.0112] | sensitivity only |
| vs TRIM25P (descriptive) | pooled / winsorized 5% | +0.0015 / −0.0005 | ∋ 0 both | ∋ 0 |
| vs TRIM25P (descriptive) | mean-utt excl. target (n=99, LOO) | −0.0006 | [−0.0087, +0.0077] | sensitivity only |

The anomaly unit `de__5283_4428_000564` (14 phones) reads **PER
1.9286** (27 edits, hyp 40 phones, 240 frames, **hit_max_frames =
True — capped**) in PROP25-S11, vs 0.2143 in the parent and in
DEACQ, 0.0714 in SEQSTEP3-S11, 0.2143 in TRIM25P-S11
(`out/de_gate_prop25_target.csv`, MEASURED). It contributes
**74.7%** of the gated mean Δ vs parent (diff +1.7143/100 =
+0.0171 of +0.0229; 26.7% of the pooled excess edits), 82.7% of
the mean Δ vs the full pool, and 103.7% of the mean Δ vs TRIM25P.
Panel loop counts in the candidate: **PER>1 units 1,
hyp_len>2×ref_len units 1 — both the same capped anomaly item —
and Neon-Q3 catastrophic loops (`not hit_max_frames AND (PER>1
OR hyp_len>2×ref_len)`) 0** — the Q3 count is 0 *by the capped
exclusion in its definition*, computed explicitly in
`out/de_gate_prop25.json` (`n_catastrophic_Q3_panel`); as a
definition check it correctly reads **1** for SEQSTEP3TRIM2-S11
(the same item, PER 3.143, hyp 58, 124 frames, *not* capped) and
0 for every other DE arm read here. Both numbers are stated so
the Q3 form verdict (0 = PASS-form) is not misread as "no loop
unit": the candidate has exactly one capped PER>1 unit, and it is
what fails the gated DE leg. The gated-form CIs from this
sensitivity script agree with the family analyzer's to ≤0.0003.
No analog form is promoted: the gated FAIL stands, and the
analogs only localise it to one capped unit.

## A3. PT acquisition (vs floor/FS0, vs direct, vs full pool, vs TRIM25P)

PROP25-S11 PT500: pooled PER **0.2246**, mean-utterance **0.2251**,
caps **1/100**, valid, COMPLETE. References measured here on native /
hash-verified copy files: SEQSTEP3-S11 (full pool) pooled 0.2410 /
mean-utt 0.2405, caps 3; SEQSTEP3TRIM25P-S11 pooled 0.2223 /
mean-utt 0.2239, caps 0; PTACQ-S11 direct pooled 0.2255 / mean-utt
0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640,
caps 3; real-speech floor **0.223–0.229** from §39's statement
(underlying receipt not re-derived here — NOT verified beyond §39;
PTACQ's measured 0.2255 on the same panel is corroboration, not the
floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps PROP25/ref |
|---|---|---|---|
| vs SEQSTEP3 (full pool, bundled compression+ES-exclusion) | **−0.0154 [−0.0293, −0.0025]** | −0.0154 [−0.0293, −0.0026], sign p = 0.332 | 1 / 3 |
| vs PTACQ11 direct reference | **−0.0017 [−0.0166, +0.0119]** | −0.0017 [−0.0168, +0.0125] | 1 / 1 |
| vs PTFS0 control | **−0.1389 [−0.1571, −0.1208]** | −0.1389 [−0.1570, −0.1207] | 1 / 3 |
| vs SEQSTEP3TRIM25P-S11 (descriptive cross-parent) | **+0.0012 [−0.0125, +0.0147]** | +0.0012 [−0.0127, +0.0148] | 1 / 0 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2251 ≤ 0.223+0.05 = 0.273 (margin 0.0479; pooled margin
  0.0484 — the candidate point sits inside the stated floor range
  itself). Paired vs FS0 CI entirely below 0 (−0.1389) ✓. Caps 1/100.
- **The bundled treatment costs no measurable PT PER:** the
  contrast vs the full untrimmed pool is −0.0154 with both mean CIs
  just excluding 0 (sign test ns, p = 0.332 — mean/sign tension at
  n=100, no superiority claim either form), vs PTACQ direct
  −0.0017 ∋ 0, and vs TRIM25P (descriptive) +0.0012 ∋ 0. PT
  acquisition to direct level is retained in point terms on the
  629-row no-ES pool, with 1 cap.

## A4. PV panel vs parent, vs full pool, vs anchor, vs TRIM25P (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid (ALL_CALIBRATED) | caps valid PROP25/base | caps all PROP25/base |
|---|---|---|---|---|
| vs SEQDEREPLAY-S11 (step-2 parent, valid 5) | **+0.0109**, CI-up **+0.0254** [−0.0029, +0.0254] | +0.0109 [−0.0029, +0.0265] | **6 / 5** | 17 / 16 |
| vs SEQSTEP3-S11 (full pool, valid 12, descriptive bundled) | +0.0005, CI-up +0.0164 [−0.0150, +0.0164] | +0.0005 [−0.0156, +0.0173] | 6 / 12 | 17 / 24 |
| vs DEACQ-S11 (step-0, valid 1, descriptive) | +0.0133, CI-up +0.0271 [−0.0004, +0.0271] | +0.0133 [−0.0006, +0.0276] | 6 / 1 | 17 / 8 |
| vs SEQSTEP3TRIM25P-S11 (valid 3, descriptive cross-parent) | +0.0100, CI-up +0.0248 [−0.0034, +0.0248] | +0.0100 [−0.0039, +0.0259] | 6 / 3 | 17 / 8 |

Per-language valid Δ vs parent (12 units each, own boot): cs
−0.0073, en +0.0148, it +0.0007, sw +0.0158, xh +0.0304; every
per-language interval straddles 0 on both methods (STIT t xh
+0.0304 [−0.0267, +0.0875]). The macro point is +0.0109 (cs
negative, xh/en/sw nominally positive). Reading (MEASURED):

- **PV macro PER vs parent: FAIL on the bound form.** CI-upper
  +0.0254 (own stratified) / +0.0265 (STIT pooled-valid) exceeds
  +0.020 (by 0.0054 / 0.0065); the point +0.0109 is inside +0.015
  and the CI ∋ 0 — the failure is the CI-upper clause, as at
  SEQSTEP3-S11 (+0.0237). Descriptively PROP25 sits at parity with
  the full pool on PV macro (+0.0005 ∋ 0, CI-up +0.0164/+0.0173) —
  the bundled treatment adds no measurable PV-macro cost over the
  full pool; both sit nominally above this parent, and the full
  pool itself failed this leg at s11.
- **Caps: FAIL on every form** (§A4.1). Pooled over the preserve's
  two generation seeds, valid caps **6** (en 3, it 1, sw 1, xh 1)
  vs parent 5, full pool 12, TRIM25P 3, anchor 1 — exceeds ≤3 by 3.

### A4.1 PV caps by generation seed (preserve seeds 11+29)

Preserve PV500 items carry generation seeds 11 and 29 (94
items/seed: 60 valid + 34 invalid; item sets and ordered lists
identical across seeds within every arm — MEASURED,
`out/pvseed_prop25.json`; valid languages = {cs,en,it,sw,xh} in
all five sources; condition `upb_true_cfg2` throughout). Per-seed
valid caps, following multiseedread's canonical split (MEASURED;
`out/pvseed_prop25_per_seed_arm.csv`):

| arm | seed 11 valid caps | seed 29 valid caps | pooled (11+29) | seed-11 caps by lang | seed-29 caps by lang |
|---|---|---|---|---|---|
| **SEQSTEP3PROP25-S11 (candidate)** | **0/60** | **6/60** | **6/120** | — | en 3, it 1, sw 1, xh 1 |
| SEQDEREPLAY-S11 (parent) | 1/60 | 4/60 | 5/120 | it 1 | en 4 |
| SEQSTEP3-S11 (full pool) | 4/60 | 8/60 | 12/120 | cs 1, it 1, sw 1, xh 1 | cs 1, en 5, sw 1, xh 1 |
| DEACQ-S11 (anchor) | 1/60 | 0/60 | 1/120 | it 1 | — |
| SEQSTEP3TRIM25P-S11 (trimmed ref) | 2/60 | 1/60 | 3/120 | it 2 | en 1 |

Candidate detail: all six valid caps are distinct items at
generation **seed 29 only** — `en__16971641335479052495` (PER
0.186), `en__5952076577037505884` (0.349),
`en__18190151322333920420` (0.086), `it__6379_5411_000051`
(0.157), `sw__10465326598446755077` (0.367) and
`xh__59976144483832243` (0.550), all 240 frames; no valid item
caps at both seeds. Exact McNemar seed11-vs-29 on valid caps
(candidate): 0 vs 6 discordant, p = 0.03125 — at these counts the
seed concentration is nominally resolvable, unlike the
trim25pread arms (`out/pvseed_prop25.json`). Pooled valid rate
6/120 = 5.00%, Wilson 95% CI [2.31%, 10.48%] (precision summary
only; items×seeds are not independent draws, per multiseedread's
caveat). Per-seed PER macros were validated exactly against each
file's `by_condition_language` pooled-seed PER (max abs diff
**0.0** over all arm×language cells,
`out/pvseed_prop25_validation.csv`); per-seed macros were not
gated here — no per-seed paired PER test was tasked or run.

**Caps verdict, both forms: FAIL.** The historical pooled form
(≤3 valid caps over the preserve) fails at 6 (by 3), and the
per-seed form ("≤3 seed29-form"; cf. multiseedread form A, max ≤3
per seed) also fails — seed 29 = **6** (by 3) while seed 11 = 0.
The parent itself posted 5 pooled / 4@29 (both forms fail there
too), and the full pool 12 pooled / 8@29; PROP25 halves the full
pool's count but all six caps land at generation seed 29. On this
arm both counting conventions agree: FAIL.

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as trim25pread §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x)
→ `identity_calib.py apply --one-vs-rest`, both calibrations).
Recall only is gated at n=226 ç (x FA at n=70 reported as counts,
no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **PROP25-S11** | real −3.8497 | **225/226** | **0.9956 PASS** | 4/70 |
| **PROP25-S11** | codec −3.7168 | **225/226** | **0.9956 PASS** | 2/70 |
| SEQSTEP3TRIM25P-S11 (reference, trim25pread §A5) | real / codec | 225/226, 225/226 | 0.9956 | 1/70, 1/70 |
| SEQSTEP3-S11 (reference) | — | not run on these generations in this readout | — | — |

**ç recall PASS (≥0.95) under both rules**, one token under the
full denominator — the acquired ich-Laut survives three steps on
the 629-row no-ES pool. (The §A2.1 anomaly item is a capped
PER-1.93 unit in this arm; ç is a selected-token measurement on
read tokens (296/296 read), so the recall leg is not carried by
that unit either way.)

Type-A (`out/caps.csv`, v2 rule): PROP25-S11 DE caps **5**: 4 v2
Type-A `A_silent` HIGH (trails 7.6/7.6/8.5/10.0 s, PERs
0.070/0.095/0.123/0.124) + 1 v2 Type-A `A_noisy` LOW (the anomaly
item, PER 1.929, trail 7.1 s — LOW by PER≥0.50); ES 0 caps; PT 1
cap v2 Type-A `A_silent` HIGH (PER 0.155, trail 8.3 s); PV valid
caps **6/6** v2 Type-A `A_silent` (en PERs 0.086/0.186/0.349 HIGH,
it 0.157 HIGH, sw 0.367 MEDIUM, xh 0.550 LOW by PER≥0.50);
invalid-language PV caps (hi 1, yo 10: LOW quality throughout).
References re-classified here: SEQDEREPLAY-S11 PV valid caps 5/5
v2 Type-A HIGH, SEQSTEP3-S11 PV valid caps 12/12 v2 Type-A HIGH,
SEQSTEP3TRIM25P-S11 PV valid caps 3/3 v2 Type-A HIGH, parent DE
caps 2/2 v2 Type-A HIGH — pool size/seed change the cap *count*
and distribution, not the cap *type* (silent-after-completion
EOS-margin failures, with the single DE anomaly item the lone
`A_noisy` exception).

## A6. Verdict — s11 (does the bundled 25% no-ES pool hold at step 3 on this seed?)

| §49/§37-analog quantity | s11 result (this readout) | bound | verdict |
|---|---|---|---|
| DE retention vs SEQDEREPLAY parent (gated mean-utt form) | +0.0229, CI-up +0.0615 (STIT +0.0606) | point ≤+0.015, CI-up ≤+0.020 | **FAIL (both clauses)** |
| DE cumulative vs DEACQ anchor (gated form) | +0.0224, CI-up +0.0608 (STIT +0.0608) | same analog | **FAIL** |
| DE pooled/winsorized analogs (non-gating) | pooled +0.0076 CI-up +0.0156; wins5 +0.0043 CI-up +0.0148; excl-target +0.0059 | analog form | pass-analog (context only; gated FAIL stands) |
| DE catastrophic loops (Neon Q3) | **0** (PER>1: 1, hyp>2×ref: 1 — the same capped item) | 0 = PASS-form | **PASS-form by definition** (capped unit stated, §A2.1) |
| ES retention vs SEQDEREPLAY parent | +0.0083, CI-up +0.0171 (STIT +0.0170) | same analog | **PASS thin (margin 0.0029)** |
| ES absolute PER | pooled 0.1002 / mean 0.1020 | ≤0.095 both forms | **FAIL both forms** |
| PT acquisition | 0.2251 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1389 CI<0 ✓; vs full pool −0.0154 (mean CI<0, sign ns); vs PTACQ −0.0017 ∋0 | §39 gate form | **PASS** (caps 1) |
| PV macro vs SEQDEREPLAY parent | +0.0109, CI-up +0.0254 (STIT +0.0265) | CI-up ≤ +0.020 | **FAIL (CI-up clause)** |
| PV caps valid-only, pooled (seeds 11+29) | **6** (parent 5; full pool 12; TRIM25P 3; anchor 1) | ≤3 | **FAIL by 3** |
| PV caps valid-only, per generation seed | **0@11 + 6@29** (parent 1@11+4@29; full 4@11+8@29) | ≤3 per seed (seed29-form) | **FAIL at seed 29** |
| ç recall (DE500) | 225/226 both rules | ≥0.95 | **PASS** |

**Answer for s11: no — the package fails at step 3.** On this
single-variable-vs-full-pool chain (parent, donor, recipe, seed
identical; §A1) the bundled 629-row no-ES pool (vs the full
2824-row dees pool) fails the gated DE leg (single capped unit,
74.7% of the mean Δ; pooled +0.0076 ∋-bounded but non-gating),
fails the ES absolute level on both forms while passing ES paired
retention thinly — with **no measurable ES cost vs the full pool**
(+0.0004 ∋ 0; the full pool fails ES absolute too, 0.0986/0.1016),
acquires PT to direct level at no measurable PER cost vs the full
pool (−0.0154, sign ns) or PTACQ (−0.0017 ∋ 0) with 1 cap, keeps ç
at 225/226 under both rules, and posts PV macro at parity with
the full pool (+0.0005 ∋ 0) but failing vs parent on CI-upper
with caps 6 (0@11+6@29) failing both counting forms. Descriptively
vs TRIM25P-S11 (different parent/donor — no single-variable
reading) every PER contrast straddles 0 (DE pooled +0.0015, ES
+0.0038, PT +0.0012, PV macro +0.0100 ∋ 0); the legs that separate
the two arms are the gated-DE capped unit (PROP25 5 DE caps incl.
the anomaly cap vs TRIM25P 3) and PV caps (6 vs 3). Evidence
class: MEASURED paired contrasts on this single s11 chain (own
bootstrap 20,000; STIT cross-check 10,000 agreeing to ≤0.0011 on
every gated CI-upper). Scope: (i) the DE gated FAIL is
single-unit-carried — the form verdict stands as written, and no
analog is promoted to soften it; (ii) compression and
ES-exclusion are bundled — no factor attribution follows;
(iii) every parity statement is within-bounds retention (CIs
straddle 0), equivalence established nowhere; (iv) §39 nasal-cell
block and §49 diagnostic label unchanged — no promotion follows
from this readout, and on four legs the form gates fail in any
case.

---

# B. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue state:** label-only reads this pass (§0); PV SCORE was
  obtained by the single ≤600 s wait-check (FOUND 02:30:52Z, SCORE
  PASS 02:30:28Z) — no manual scoring. `recognition.complete`
  marker files verified present this pass for every file read
  (all native on dgx; PTACQ/PTFS0 sources on dgx2, copied
  hash-verified §0). Checkpoint hashes beyond config parentage
  not re-verified (parent sha read from the candidate config and
  the checkpoint file hashed in place, §0; DEACQ/TRIM25P parents
  config-read in the worker summary).
- **n=1 seed (s11) for every statement.** No seed-general claim
  follows. The DE gated failure is one capped unit in one seed;
  trimmed arms show the same item reading 0.071–0.214 (not capped)
  elsewhere — whether the cap is a pool, seed or generation-draw
  property is INCONCLUSIVE at n=1 chain. PV caps concentrate at
  generation seed 29 (0@11 + 6@29, McNemar p = 0.031); per-seed
  caps verdicts at ±1 item would be noise-scale, but the seed-29
  breach is by 3 items and stands as written.
- **Bundled treatment (binding caveat).** Vs SEQSTEP3-S11 the
  candidate differs in replay manifest, `replay_languages` (es
  absent) and effective counts simultaneously: ~25% proportional
  compression of every retained language **and** removal of the
  241-row ES slice. No contrast in this readout separates
  compression from ES-exclusion; the ES-necessity question is
  INCONCLUSIVE for the isolated factor (§A2), and the vs-TRIM25P
  cross-read additionally bundles parent (SEQTRIM vs
  SEQDEREPLAY), donor trimming and pool trimming — descriptive
  only, as tasked.
- **DE gated leg stands as written.** Mean-utterance FAIL vs
  parent and vs anchor; pooled/winsorized/trimmed analogs and
  leave-one-out rows are labelled non-gating sensitivity context
  per the Neon Q3 companion and rescue/change nothing. Q3 count
  0 is by the capped exclusion in the Q3 definition; the panel
  PER>1 / hyp>2×ref counts (1 each, the capped anomaly item) are
  stated alongside (§A2.1).
- **ES legs are different forms, reported separately.** Paired
  PASS (thin, margin 0.0029; STIT sign p = 0.019) vs absolute FAIL
  both forms. The two forms must not be conflated (as at
  STEP3TRIM2-S23 / TRIM17P-S23).
- **PV caps counting conventions are stated, not conflated.** The
  historical form counts pooled preserve items (both generation
  seeds): candidate 6. The per-seed form counts within each seed
  of 60 valid items: candidate 0@11 + 6@29. Both fail as written.
  Pooled Wilson intervals treat items×seeds as independent and
  are precision summaries only.
- **ç legs:** eval100 recall only (296 tokens: 226 ç + 70 x read;
  225/226 both calibrations); x FA counts at n=70 carry no
  verdict by design (cxreview). EXP-scale FA cells were not run
  on these generations. The deployed `identity_calib.py` copy
  used for apply (worker `~/upb/experiments/r9/next/`, sha
  `4a9628a7…`, verified on dgx this pass) matches the local copy
  used in prior readouts. No ç run was made on SEQSTEP3-S11 DE
  generations here (reference row in §A5 is therefore empty —
  NOT verified for that arm in this pass).
- **Caps Type-A** legs reuse triage v2 thresholds verbatim
  (disclosed operators; per-item continuous metrics in
  `out/caps.csv`); v1/v2 disagreements are in the CSV.
  Invalid-language caps (rw/yo/hi) are LOW-quality/INCONCLUSIVE
  everywhere. Candidate valid PV caps: 4 HIGH, 1 MEDIUM (sw
  PER 0.367), 1 LOW (xh PER 0.550); candidate DE caps: 4 HIGH +
  1 LOW (`A_noisy`, PER 1.929).
- **Pool prompt-drops:** per-row drop lists are not exported by
  the trainer. The total `dropped_prompt[2]` = 18 (of 647 pool
  rows) and the per-language effective counts (629; de 111, es 0)
  are config-read; the per-language drop split is NOT verified
  beyond those effective counts (no per-row record this pass).
- **PT floor** 0.223–0.229 taken from §39's statement; its
  underlying real-speech receipt was not re-derived here
  (measured PTACQ11 pooled 0.2255 on the same panel is
  corroboration, not the floor).
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed
  20261217 (sequential over pairs, as in every prior readout of
  this family); STIT cross-check 10,000 reps
  (paired_recognition default); DE gate-sensitivity 20,000 reps,
  seed 20261218 (deanomaly conventions). Gated DE/PV forms agree
  to ≤0.0011 between the two bootstraps.
- `de_gate_sensitivity.py` / `pv_caps_by_seed.py` (adaptations)
  are new this pass and have no independent second-model review
  — status PROVISIONAL like the rest of this readout. Worker
  scratch `/tmp/step3prop25read20261218/` on dgx (scripts, mirror,
  token extracts `gen_*.jsonl` / `genpanel_*.jsonl`, output dirs)
  left in place for reproducibility; nothing outside scratch +
  this dir was written. No commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh`
# after `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/step3prop25read20261218/` (scripts + mirror;
native arms via symlinks, PTACQ/PTFS0 recognition as hash-verified
copies). Script SHA-256 local≡worker: `analyze_trim17pread.py
8d3da8d1…` (verbatim trim25pread copy), `caps_typea.py 63ccd0a7…`,
`make_panels.py d34fd0b2…`, `contrast_export.py 8c029a0b…`,
`calib_de_cx.json 4c1b232e…`, `calib_codec_de_cx.json ee3ab2b5…`,
`de_gate_sensitivity.py cbf87c93…` (adapted this pass),
`pv_caps_by_seed.py 767447a4…` (adapted this pass), `spec.json
58f1e617…`, `spec_caps.json 24d36978…`; deployed `identity_calib.py
4a9628a7…` and `paired_recognition.py d34bebee…` verified on dgx
this pass. Cross-copy source→local→dgx SHA-256 (all identical):
PTACQ recog `3e1182ff…`, PTFS0 recog `dfa59ad0…`. Manifests and
parent checkpoint hashed in place (§0/§A1). The only wait was the
single ≤600 s label-only wait-check for the PROP25 PV recognition
(25 s cadence, FOUND 02:30:52Z); no manual scoring. One
transparency note: the first scp of the PT copies to dgx raced a
not-yet-created destination directory and was retried after
`mkdir` — the retried, hash-verified transfer is the one recorded
in §0; no output was affected.

```
# dgx (candidate + all baselines native via symlinks; PTACQ/PTFS0
#   hash-verified copies in nc1mirror): paired readout
~/fable-upb-staging/cpu.sh analyze_trim17pread.py spec.json nc1mirror out
~/fable-upb-staging/cpu.sh de_gate_sensitivity.py nc1mirror out/de_gate_prop25
~/fable-upb-staging/cpu.sh pv_caps_by_seed.py nc1mirror out/pvseed_prop25
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit_prop25.json \
  p25DE_vs_parent=... p25DE_vs_deacq=... p25DE_vs_s3full=... p25DE_vs_trim25p=... \
  p25ES_vs_parent=... p25ES_vs_s3full=... p25ES_vs_trim25p=... \
  p25PT_vs_s3full=... p25PT_vs_ptacq=... p25PT_vs_ptfs0=... p25PT_vs_trim25p=... \
  p25PV_vs_parent=... p25PV_vs_s3full=... p25PV_vs_deacq=... p25PV_vs_trim25p=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps.json --nc1 nc1mirror --out out/caps.csv
# ç DE500 (native wav dir)
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQSTEP3PROP25-S11DE-EMA/gen_de500/wav genpanel_de500_prop25s11.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_prop25s11.jsonl gen_de500_prop25s11.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_prop25_s11 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_prop25s11.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_prop25s11_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  prop25_s11=/tmp/step3prop25read20261218/gen_de500_prop25s11.jsonl --one-vs-rest
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
