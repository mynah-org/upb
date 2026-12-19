# SEQSTEP3TRIM25P-S11 / -S23 paired readouts — CPU only (2026-12-19)

Paired readout of SEQSTEP3TRIM25P-S11 (dgx) and SEQSTEP3TRIM25P-S23
(dgx2): the step-3 fully-trimmed lineage (DE→ES→PT from SEQTRIM-S11 /
SEQTRIM-S23) with the prompt-aware 25% trimmed replay pool (728 pool
rows, 706 trainer-effective), §55 / Neon Q4 step-3 validation of the
~25% compressed trimmed pool. Mirrors
`reviews/20261218_trim17pread/REPORT.md` §A (S11) and
`reviews/20261218_trim17ps23/REPORT.md` §A (S23) table-for-table and
gate-for-gate, with the DE gate-sensitivity companion of
`reviews/20261218_trim2s23prop17/` (deanomaly forms, plus the Neon Q3
catastrophic-loop count of `reviews/20261218_neon11/` Q3) and the PV
caps-by-generation-seed split of `reviews/20261218_multiseedread/`.
No GPU job queued; no queue entry created or modified; no manual
scoring (every recognition file used here was produced by a queue
entry and read here — §0). All analysis Python ran on dgx via
`~/fable-upb-staging/cpu.sh` (the `$STAGE` root; the `$STAGE` alias is
unset there) after `cd ~/upb && . standalone/env.sh`. The S23 arm was
trained and scored on dgx2; its recognition files, generation wavs,
and train config/telemetry were copied dgx2→dgx hash-verified (§0)
and the S23 paired numbers below are therefore bit-identical to
running them on dgx2. Worker writes were scratch only
(`/tmp/trim25pread20261218/` on dgx; left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified
identical to the local copies (§Appendix). Deliverables in this dir:
this report; scripts `analyze_trim17pread.py` (verbatim copy of
`reviews/20261218_trim17ps23/analyze_trim17pread.py`, itself the
trim2prop10p family analyzer), `caps_typea.py` / `make_panels.py` /
`contrast_export.py` / `calib_de_cx.json` / `calib_codec_de_cx.json`
(verbatim copies), `de_gate_sensitivity.py` (adapted from
`reviews/20261218_trim17ps23/de_gate_sensitivity.py`, forms verbatim;
both seeds in one run, plus the Neon-Q3 catastrophic-loop count),
`pv_caps_by_seed.py` (adapted from
`reviews/20261218_trim17ps23/pv_caps_by_seed.py`; arms extended to
both TRIM25P seeds plus the TRIM17P references),
`organize_outputs.py` (new this pass, mechanical per-arm split),
`spec_s11.json` / `spec_s23.json` / `spec_caps.json`; full worker
summaries `summary_s11.json` / `summary_s23.json`, full caps file
`caps_dgx_full.csv`, STIT paired JSONs `paired_stit_s11.json` /
`paired_stit_s23.json`, unified DE-gate files
`de_gate_trim25p.json` / `de_gate_trim25p_gate.csv` /
`de_gate_trim25p_target.csv`, unified PV-seed files
`pvseed_trim25p.json` and `pvseed_trim25p_*.csv`, and top-level
`out_s11_*.csv` / `out_s23_*.csv` at top level; per-arm outputs under
`A/` (SEQSTEP3TRIM25P-S11) and `B/` (SEQSTEP3TRIM25P-S23):
`summary.json` (copy of the worker summary), `unpaired.csv`,
`paired_de/es/pt/pv.csv`, `telemetry_rows.csv`, `caps.csv`, STIT
paired JSON copy, ç apply JSONs and gen summary,
`de_gate_sensitivity.csv`, `de_anomaly_target.csv`,
`de_gate_trim25p_s11.json` / `de_gate_trim25p_s23.json` (copies of the
unified JSON), `pv_per_seed_arm.csv`, `pv_per_seed_language.csv`,
`pv_capped_items_by_seed.csv`, `pv_item_caps_matrix.csv`,
`pv_per_validation.csv`, `pvseed_trim25p_s11.json` /
`pvseed_trim25p_s23.json` (copies of the unified JSON). Per-arm
filtering is mechanical row selection by `organize_outputs.py`, no
recomputation (the STIT copies and ç files were placed by mechanical
copy, §Appendix).

**Status: PROVISIONAL.** Two single-seed (train s11, s23) screens on
their preregistered panels (§53–§55; §37-family bounds are the
preregistered gate form for this family, applied to step 3 by analogy
as in the prior step-3 readouts). Headline answer, stated up front:

- **The 25% trimmed pool does NOT hold at step 3 on both seeds as a
  package.** At **s23 every gated leg passes as written** — DE gated
  retention PASS (+0.0069, CI-upper +0.0179 own / +0.0178 STIT), ES
  paired PASS and ES absolute PASS on both forms (pooled 0.0889 /
  mean-utt 0.0922 ≤ 0.095), PT §39-form PASS, PV macro PASS
  (CI-upper +0.0171 own / +0.0186 STIT ≤ +0.020), PV caps PASS pooled
  (2) and per-seed (1@11 + 1@29), ç recall PASS both rules (226/226).
  At **s11 the ES absolute leg FAILS on both forms** (pooled 0.0955,
  exceeding 0.095 by 0.0005; mean-utt 0.0982, by 0.0032) while every
  other leg passes, including the PV macro leg that failed at 17%
  on s11 (CI-upper +0.0102) and PV caps at the bound (3 pooled;
  2@11 + 1@29). The failing leg therefore flips seed again relative
  to TRIM17P (s11: PV macro; s23: DE gated + ES absolute): at 25%
  the package fails one leg in one seed and none in the other, but
  no seed-general "holds at step 3" claim follows at n=1 seed pair
  (§C).

## 0. Scoring state, cross-copy hashes

Label-only queue reads from dgx `~/upb-runtime/queues/standalone.json`
and dgx2 `~/upb-runtime/queues/standalone.json` (first read
2026-12-19 ~01:55 UTC; both workers' `date -u` read the same):

- **SEQSTEP3TRIM25P-S11 (dgx): all 9 entries PASS** — TRAIN
  2026-12-19T01:12:14Z, DE500-GEN 01:23:11Z, DE500-SCORE 01:25:54Z,
  ES500-GEN 01:28:54Z, ES500-SCORE 01:31:33Z, PT500-GEN 01:34:57Z,
  PT500-SCORE 01:37:48Z, PV500-GEN 01:41:21Z, PV500-SCORE 01:43:27Z.
- **SEQSTEP3TRIM25P-S23 (dgx2): all 9 entries PASS** — TRAIN
  2026-12-19T01:18:13Z, DE500-GEN 01:21:36Z, DE500-SCORE 01:32:49Z,
  ES500-GEN 01:35:55Z, ES500-SCORE 01:38:32Z, PT500-GEN 01:42:01Z,
  PT500-SCORE 01:44:57Z, PV500-GEN 01:48:48Z, PV500-SCORE 01:51:03Z.

DE/ES/PT recognition docs are COMPLETE; PV docs are PARTIAL in the
usual hi/rw/yo-invalid form (all baselines likewise). Every native
recognition file read here carries its `recognition.complete` marker
(verified by listing this pass on dgx for all native dgx arms and on
dgx2 for the S23 candidate and the PT references, including the
sources of every copied file below); the family analyzer's `missing`
list is empty in both specs. No manual scoring, no generation
repeated, no queue polling loops.

Cross-copy hashes (SHA-256, identical at dgx2 source / local staging /
dgx scratch destination): PTACQ-S11 PT recognition
`3e1182ff4fbedb61c726d05f25e70851209a5748eb042b8fda1a5af335b1d6d7`,
PTFS0-S11 PT recognition
`dfa59ad074dd62b820cb87a991c01daf7cdb9d200d78fafc655120bdfea0f30b`
(each matching the values on record in trim17pread §0);
SEQSTEP3TRIM25P-S23 recognition DE
`ae0293eaf57bed490f6d21a0792de8765469764c380e15735772b1f552e2d13d`,
ES `2172b085155d3b76c989637f420b98d199e4127a8c899ca07b359cab284e9a0c`,
PT `ff07aa27ae0ed201a9d34c7fd5c6a9e85fbc37e2a8b11414cdfcc0498762fc8d`,
PV `1e8689f67b2d799a477bd4dd599dfba652f188a3de5007122258981b83b03447`;
S23 train config
`41d491ac8c8138f2f0874ab6e421a48e15058bbe2f69cdb92161333858956a43`
and telemetry
`c2604e970df20084af533e70ef3232e5fff4d2e291ec10e26065b868486a8e7a`.
The four S23 generation directories were transferred as one tarball
(sha256 `bfe74e6a752b77f21105ec662c74f3a8c65879275b0b7ab53de3dc43a5d12b4f`,
identical on dgx2, locally, and on dgx); after unpacking on dgx the
sorted-wav sha256-manifest hashes match the dgx2 source exactly per
panel — DE `964b1d4c…`, ES `96bc9fac…`, PT `1f952bae…`, PV
`da6ddd54…` — as do the `eos_traces.jsonl` hashes (DE `daa76c74…`,
ES `d2bc9052…`, PT `ebc3a6ca…`, PV `bc578b1c…`). The mirror root
(`/tmp/trim25pread20261218/nc1mirror/`) holds symlinks to the deployed
tree for the native dgx arms and the verified copies above, so every
number below is bit-identical to running it natively on dgx2.

Manifests hashed **in place** this pass: 25% trimmed pool
`staging-trim25p/replay_dees_trim25p.jsonl` (728 lines)
`e7d8108674886dbb22687e11297fae1bfcf8ad428cf2d4e4de6a24f05e2901da`
(identical on dgx and dgx2), trimmed PT donor
`staging-trim4/pt_dose/R1.jsonl` (196 lines)
`42e17ef4e82f9b7573b8c7bba82e998ced912f40682ce591b6a2f3fb6eeebb18`
(identical on both workers), full trimmed replay
`staging-trim3/replay_dees_trim.jsonl` (dgx)
`b745ae4ed6b7ebb653f7a4ac83975e8993350db413d28fe553b46f7e160cbd2a`,
17% trimmed pool `staging-trim17p/replay_dees_trim17p.jsonl` (dgx)
`12a3446de856a4b3e71418485cf479e9ec13f20ed58aa7667ec6dbf010fd4de1` —
each identical to the corresponding arm config's `manifests_sha256`
(§A1/§B1) and to the hashes recorded in trim17prep / trim17pread §0.

---

# A. SEQSTEP3TRIM25P-S11 — step-3, trimmed PT donor + prompt-aware 25% trimmed replay (dgx, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S11 (parent sha `42ca04f8…`), λ_vel=1.0 recipe, PT donor
**trimmed** (identical manifest to SEQSTEP3TRIM2-S11 and to
SEQSTEP3TRIM17P-S11), replay = the prompt-aware 25% compressed trimmed
DE+ES+PV pool (`staging-trim25p/replay_dees_trim25p.jsonl`).
Contrasts: retention vs step-2 parent SEQTRIM-S11; cumulative
anti-ratchet anchor DEACQ-S11 (step-0) for DE per §53; PT vs §39
floor/FS0, vs PTACQ direct and vs SEQSTEP3TRIM2-S11 (full trimmed
pool); PV vs SEQTRIM parent (primary), vs SEQSTEP3TRIM2-S11 and vs
DEACQ-S11 (descriptive). Descriptive same-seed contrast vs
SEQSTEP3TRIM17P-S11 (17% pool) and cross-seed vs
SEQSTEP3TRIM25P-S23 are included where measured (§A2–§A4). Vs
SEQSTEP3TRIM2-S11 the **only** config difference is the replay
manifest/effective counts (§A1) — a single-variable compression
contrast on this chain.

## A1. Config verify (from `SEQSTEP3TRIM25P-S11/train/config.json`, this run)

| field | TRIM25P-S11 actual | full-pool reference (SEQSTEP3TRIM2-S11) |
|---|---|---|
| parent | `SEQTRIM-S11/train/checkpoint_000500.pt`, EMA, sha **`42ca04f8…`** (full `42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f`, config-read) | identical ✓ |
| `replay_rows` (trainer-effective) | **706** | 2824 |
| `replay_rows_by_language` | cs85 **de121** en82 **es60** hi71 it93 sw90 xh18 yo86 | cs340 de484 es241 … |
| pool file | `staging-trim25p/replay_dees_trim25p.jsonl`, **728 lines**, sha **`e7d81086…`** (hashed in place, §0) | `staging-trim3/replay_dees_trim.jsonl` sha `b745ae4e…` |
| `dropped_prompt` | **[2, 0, 22, 0]** (728 − 22 = 706 ✓) | [2, 0, 1, 0] |
| `donor_rows` / language | **194** / pt | 194 / pt (identical) |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` (196 lines), sha **`42e17ef4…`** (hashed in place) | identical file, same sha ✓ |
| `donor_seconds` | **2820.604** | 2820.604 |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | identical ✓ |
| share / seed / steps | 0.25 / 11 / 500 | identical ✓ |

So the trainer-effective counts are exactly the tasked 706 (de 121,
es 60; `dropped_prompt[2]` = 22 of 728 pool rows). Vs
SEQSTEP3TRIM2-S11 only the replay manifest and its effective counts
differ (706 vs 2824 rows; donor manifest, parent, recipe, seed, steps
identical) — §§A2–A5's STEP3TRIM2 contrasts are the compression
treatment effect at step 3 on this chain. Telemetry (context,
MEASURED): late (step ≥50) median `anchor_vel_weighted_ratio` 0.00950
(TRIM25P-S11) vs 0.00781 (TRIM parent) — same λ, higher realised ratio
on the smaller pool, the same pattern as at 17% (0.01164) and 25% at
s23 (§B1).

## A2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | TRIM25P mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps TRIM25P/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM (step-2 parent) | 0.0894 (0.0844) | 0.0857 (0.0820) | **+0.0037 [−0.0049, +0.0122]** | +0.0037 [−0.0048, +0.0122] | 3 / 5 |
| DE500 | vs DEACQ-S11 (step-0 anchor) | 0.0894 (0.0844) | 0.0835 (0.0790) | **+0.0059 [−0.0012, +0.0133]** | +0.0059 [−0.0012, +0.0135] | 3 / 3 |
| DE500 | vs SEQSTEP3TRIM2 (full pool, descriptive) | 0.0894 (0.0844) | 0.1185 (0.0865) | −0.0291 [−0.0962, +0.0094] | −0.0291 [−0.0947, +0.0092] | 3 / 7 |
| DE500 | vs SEQSTEP3TRIM17P-S11 (17% pool, descriptive) | 0.0894 (0.0844) | 0.0924 (0.0852) | −0.0030 [−0.0157, +0.0079] | −0.0030 [−0.0159, +0.0081] | 3 / 2 |
| ES500 | vs SEQTRIM (step-2 parent) | 0.0982 (0.0955) | 0.0974 (0.0940) | **+0.0007 [−0.0086, +0.0094]** | +0.0007 [−0.0086, +0.0094] | 0 / 0 |
| ES500 | vs SEQSTEP3TRIM2 (full pool, descriptive) | 0.0982 (0.0955) | 0.0938 (0.0908) | +0.0043 [−0.0030, +0.0115] | +0.0043 [−0.0030, +0.0115] | 0 / 0 |
| ES500 | vs SEQSTEP3TRIM17P-S11 (17% pool, descriptive) | 0.0982 (0.0955) | 0.0933 (0.0914) | +0.0048 [−0.0027, +0.0131] | +0.0048 [−0.0028, +0.0131] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: PASS on the preregistered mean-utterance
  gated form, with margin** — point +0.0037 ≤ +0.015, CI-upper +0.0122
  ≤ +0.020 (margin 0.0078; STIT +0.0122 agrees exactly). The
  cumulative step-0 anchor contrast also passes: +0.0059, CI-upper
  +0.0133 own / +0.0135 STIT (margin ≥0.0065). Both CIs straddle 0 —
  retention within bounds, not equivalence. Unlike TRIM17P-S11
  (thin PASS, margins 0.0013/0.0006), neither DE margin is at the
  panel-noise edge here (§A2.1: no loop unit anywhere in the DE
  panel).
- **ES retention vs parent: PASS** on the paired analog bound (point
  +0.0007, CI-upper +0.0094). **But the ES absolute level fails both
  forms**: pooled 0.0955 exceeds 0.095 by 0.0005 / mean-utt 0.0982
  by 0.0032. The parent TRIM11 itself sat at pooled 0.0940 (inside
  by 0.0010) / mean-utt 0.0974 (outside), and the descriptive
  contrasts vs the full pool (+0.0043 ∋ 0) and vs TRIM17P-S11
  (+0.0048 ∋ 0) straddle 0 — the absolute failure is thin on the
  pooled form and is not a measurable paired deterioration, but the
  form verdict stands as written (§A6). This is the one failing leg
  on this seed.
- Vs the full trimmed pool, DE shows no compression cost on the
  pooled form (−0.0021 ∋ 0, §A2.1) and a nominal mean-utterance
  advantage (−0.0291) entirely attributable to the full pool's s11
  loop unit (§A2.1); vs TRIM17P-S11 DE is −0.0030 ∋ 0. DE caps 3/100
  vs TRIM 5, DEACQ 3, STEP3TRIM2 7, TRIM17P 2 — item-count level,
  all v2 Type-A HIGH (§A5).

### A2.1 DE gate-form sensitivity (non-gating analogs) + the anomaly item + Q3 loop count

The gated mean-utterance form **stands as written** above. Per the
Neon Q3 companion (deanomaly / trim2s23prop17 §A2.1 conventions,
B=20,000, seed 20261218; `A/de_gate_sensitivity.csv`), pooled /
trimmed / winsorized / clipped forms are **labelled non-gating
analogs**, reported as sensitivity context only:

| contrast | form | point Δ | 95% CI | analog reading |
|---|---|---|---|---|
| vs SEQTRIM parent | **mean-utt (preregistered, gated)** | **+0.0037** | [−0.0046, +0.0122] | **PASS (gated)** |
| vs SEQTRIM parent | pooled (1006 vs 977 edits / 11918) | +0.0024 | [−0.0049, +0.0099] | pass-analog |
| vs SEQTRIM parent | trimmed 5% / winsorized 5% / clip@1.0 | +0.0028 / +0.0038 / +0.0037 | CI-up ≤ +0.0116 | pass-analog |
| vs SEQTRIM parent | mean-utt excl. target (n=99, LOO) | +0.0023 | [−0.0059, +0.0103] | sensitivity only |
| vs DEACQ anchor | **mean-utt (preregistered, gated)** | **+0.0059** | [−0.0013, +0.0134] | **PASS (gated)** |
| vs DEACQ anchor | pooled | +0.0055 | [−0.0013, +0.0126] | pass-analog |
| vs DEACQ anchor | winsorized 5% / trimmed 5% | +0.0049 / +0.0040 | CI-up +0.0117 / +0.0103 | pass-analog |
| vs SEQSTEP3TRIM2 (descriptive) | pooled | −0.0021 | [−0.0145, +0.0086] | ∋ 0 |

Every form agrees in sign and passes its analog bound. The s11
STEP3TRIM2 loop unit `de__5283_4428_000564` (14 phones, PER 3.143)
reads **PER 0.2143** (3 edits, hyp 15 phones, 28 frames, not capped)
in TRIM25P-S11, vs 0.0714 in TRIM, 0.2143 in DEACQ and in
TRIM17P-S11, and 0.2143 in TRIM25P-S23 (`A/de_anomaly_target.csv`,
MEASURED). Panel loop counts in the candidate are **PER>1 units 0,
hyp_len>2×ref_len units 0, and Neon-Q3 catastrophic loops
(`not hit_max_frames AND (PER>1 OR hyp_len>2×ref_len)`) 0** — the
Q3 count is computed explicitly in `de_gate_trim25p.json`
(`n_catastrophic_Q3_panel`); as a definition check it correctly
reads **1** for SEQSTEP3TRIM2-S11 (the same item, PER 3.143, hyp 58,
124 frames, not capped) and 0 for every other DE arm read here. The
gated-form CIs from this sensitivity script agree with the family
analyzer's to ≤0.0002 (bootstrap seed/method only). The non-gating
analogs are not needed to rescue any leg — the gated form passes on
its own — and change no verdict.

## A3. PT acquisition (vs floor/FS0, vs direct, vs full trimmed pool, vs 17% pool)

TRIM25P-S11 PT500: pooled PER **0.2223**, mean-utterance **0.2239**,
caps **0/100**, valid, COMPLETE. References measured here on native /
hash-verified copy files: SEQSTEP3TRIM2-S11 (full pool) pooled 0.2354 /
mean-utt 0.2355, caps 0; SEQSTEP3TRIM17P-S11 pooled 0.2332 /
mean-utt 0.2320, caps 0; PTACQ-S11 direct pooled 0.2255 / mean-utt
0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640,
caps 3; real-speech floor **0.223–0.229** from §39's statement
(underlying receipt not re-derived here — NOT verified beyond §39;
PTACQ's measured 0.2255 on the same panel is corroboration, not the
floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps TRIM25P/ref |
|---|---|---|---|
| vs SEQSTEP3TRIM2 (full pool, single-variable compression) | **−0.0115 [−0.0272, +0.0028]** | −0.0115 [−0.0275, +0.0024] | 0 / 0 |
| vs SEQSTEP3TRIM17P-S11 (17% pool, descriptive) | **−0.0081 [−0.0224, +0.0053]** | −0.0081 [−0.0226, +0.0053] | 0 / 0 |
| vs PTACQ11 direct reference | **−0.0029 [−0.0171, +0.0109]** | −0.0029 [−0.0173, +0.0106] | 0 / 1 |
| vs PTFS0 control | **−0.1401 [−0.1595, −0.1206]** | −0.1401 [−0.1599, −0.1205] | 0 / 3 |
| vs SEQSTEP3TRIM25P-S23 (cross-seed, descriptive) | **−0.0091 [−0.0212, +0.0031]** | −0.0091 [−0.0212, +0.0030] | 0 / 0 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2239 ≤ 0.223+0.05 = 0.273 (margin 0.0491; pooled margin
  0.0507 — the candidate point sits at the low end of the stated
  floor range itself). Paired vs FS0 CI entirely below 0 (−0.1401)
  ✓. Caps 0/100.
- **Compression costs no measurable PT PER:** the single-variable
  contrast vs the full trimmed pool is −0.0115 with CI ∋ 0 (harm
  bounded by +0.0028 — a small-difference statement, not
  equivalence), vs the 17% pool −0.0081 ∋ 0, and vs PTACQ direct
  −0.0029 ∋ 0. PT acquisition to direct level is retained in point
  terms on a 706-row replay pool, with 0 caps in both trimmed arms
  and in the 17% arm.

## A4. PV panel vs parent, vs full pool, vs anchor, vs 17% pool (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid TRIM25P/base | caps all TRIM25P/base |
|---|---|---|---|---|
| vs SEQTRIM-S11 (step-2 parent, valid 0) | **−0.0003**, CI-up **+0.0102** [−0.0112, +0.0102] | −0.0003 [−0.0118, +0.0115] | **3 / 0** | 8 / 5 |
| vs SEQSTEP3TRIM2 (full pool, valid 3, descriptive) | −0.0003, CI-up +0.0091 [−0.0095, +0.0091] | −0.0003 [−0.0098, +0.0092] | 3 / 3 | 8 / 12 |
| vs DEACQ-S11 (step-0, valid 1, descriptive) | +0.0033, CI-up +0.0144 [−0.0086, +0.0144] | +0.0033 [−0.0087, +0.0147] | 3 / 1 | 8 / 8 |
| vs SEQSTEP3TRIM17P-S11 (17% pool, valid 1, descriptive) | −0.0110, CI-up +0.0001 [−0.0227, +0.0001] | −0.0110 [−0.0231, +0.0002] | 3 / 1 | 8 / 3 |

Per-language valid Δ vs TRIM (12 units each, own boot): cs +0.0115,
en +0.0088, it −0.0010, sw **−0.0343 [CI excludes 0]** (STIT sw
−0.0343 [−0.0678, −0.0008] also excludes 0), xh +0.0133; all other
per-language intervals straddle 0 on both methods. The macro point
is −0.0003 (cs/en/xh nominally positive, sw negative and largest,
it ~0). Reading (MEASURED):

- **PV macro PER vs parent: PASS on the bound form.** CI-upper
  +0.0102 (own stratified) / +0.0115 (STIT pooled-valid) ≤ +0.020
  (margins 0.0098 / 0.0085), point at parent parity (−0.0003, CI ∋ 0).
  **This is the leg that failed at 17% on s11** (trim17pread §A4:
  +0.0107, CI-upper +0.0239 / +0.0246); descriptively the 25% pool
  also sits nominally below TRIM17P-S11 on PV macro (−0.0110, CI
  just including 0 at its upper end on both bootstraps — no
  superiority claim) and at parity with the full trimmed pool
  (−0.0003 ∋ 0, which itself was at parent parity in
  trim2prop10p §A4). The gating statement is the vs-parent pass.
- **Caps: PASS on every form, at the pooled bound** (§A4.1). Pooled
  over the preserve's two generation seeds, valid caps **3** (en 1,
  it 2 /24 items each) vs TRIM parent 0, STEP3TRIM2 3, TRIM17P 1,
  DEACQ 1 — at (not under) the ≤3 form.

### A4.1 PV caps by generation seed (preserve seeds 11+29)

Preserve PV500 items carry generation seeds 11 and 29 (94
items/seed: 60 valid + 34 invalid; item sets and ordered lists
identical across seeds within every arm — MEASURED,
`A/pvseed_trim25p_s11.json`; valid languages = {cs,en,it,sw,xh} in
all five sources; condition `upb_true_cfg2` throughout). Per-seed
valid caps, following multiseedread's canonical split (MEASURED;
`A/pv_per_seed_arm.csv`):

| arm | seed 11 valid caps | seed 29 valid caps | pooled (11+29) | seed-11 caps by lang | seed-29 caps by lang |
|---|---|---|---|---|---|
| **SEQSTEP3TRIM25P-S11 (candidate)** | **2/60** | **1/60** | **3/120** | it 2 | en 1 |
| SEQTRIM-S11 (parent) | 0/60 | 0/60 | 0/120 | — | — |
| SEQSTEP3TRIM2-S11 (full pool) | 0/60 | **3/60** | 3/120 | — | en 2, xh 1 |
| DEACQ-S11 (anchor) | 1/60 | 0/60 | 1/120 | it 1 | — |
| SEQSTEP3TRIM17P-S11 (17% pool ref) | 1/60 | 0/60 | 1/120 | it 1 | — |

Candidate detail: the three valid caps are distinct items —
`it__6379_5411_000051` and `it__6380_5411_000045` at generation
**seed 11** (PER 0.135 / 0.174, 240 frames) and
`en__18190151322333920420` at generation **seed 29** (PER 0.229, 240
frames); all v2 Type-A `A_silent` HIGH (§A5); no valid item caps at
both seeds. Exact McNemar seed11-vs-29 on valid caps (candidate):
2 vs 1 discordant, p = 1.0 — no seed effect resolvable at these
counts (`A/pvseed_trim25p_s11.json`). Pooled valid rate 3/120 =
2.50%, Wilson 95% CI [0.85%, 7.09%] (precision summary only;
items×seeds are not independent draws, per multiseedread's caveat).
Per-seed PER macros were validated exactly against each file's
`by_condition_language` pooled-seed PER (max abs diff **0.0** over
all arm×language cells, `A/pv_per_validation.csv`); per-seed macros
(descriptive; candidate 0.2269@11 / 0.2414@29 vs TRIM 0.2438@11 /
0.2252@29 — opposite signs by generation seed) are not gated here —
no per-seed paired PER test was tasked or run.

**Caps verdict, both forms:** the historical pooled form (≤3 valid
caps over the preserve) passes **at the bound** at 3, and the
per-seed form the tasking invokes ("≤3 seed29-form"; cf.
multiseedread form A, max ≤3 per seed) also passes — seed 29 = **1**
(margin 2) and seed 11 = 2 (margin 1). Contrast the full pool's
0@11 + 3@29 (at the bound at seed 29, same pooled total 3) and
TRIM17P-S11's 1@11 + 0@29 (pooled 1). On this arm the pooled form
has zero margin: any seed-general caps claim at ±1 item is
INCONCLUSIVE (§C), while the as-written form verdicts pass.

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as trim17pread §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x) →
`identity_calib.py apply --one-vs-rest`, both calibrations). Recall
only is gated at n=226 ç (x FA at n=70 reported as counts, no
verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM25P-S11** | real −3.8497 | **225/226** | **0.9956 PASS** | 1/70 |
| **TRIM25P-S11** | codec −3.7168 | **225/226** | **0.9956 PASS** | 1/70 |
| SEQSTEP3TRIM17P-S11 (reference, trim17pread §A5) | real / codec | 224/226, 224/226 | 0.9912 | 2/70, 1/70 |
| SEQSTEP3TRIM2-S11 (reference, trim2prop10p §A5) | real / codec | 225/226, 225/226 | 0.9956 | 1/70, 0/70 |

**ç recall PASS (≥0.95) under both rules**, one token under the full
denominator — the acquired ich-Laut survives three steps on the 25%
trimmed pool. (The §A2.1 anomaly item reads PER 0.2143 in this arm
with Q3 loop count 0, so the recall leg is not carried by that unit
either way; it is a selected-token measurement.)

Type-A (`A/caps.csv`, v2 rule): TRIM25P-S11 DE caps **3/3** v2
Type-A `A_silent` HIGH (trails 6.9/9.0/10.5 s, PERs 0.068/0.107/
0.125); ES 0 caps; PT 0 caps; PV valid caps **3/3** v2 Type-A
`A_silent` HIGH (en PER 0.229 trail 14.4 s — v2 Type-A by the
tail-completeness rescue, v1 `text_never_complete`; it PER 0.135
trail 12.7 s; it PER 0.174 trail 8.7 s); invalid-language PV caps
(yo 5: 2 v2 Type-A LOW by language-validity, 3 v2 B
`incomplete_scattered` LOW). References re-classified here:
SEQSTEP3TRIM2-S11 PV valid caps 3/3 v2 Type-A (2 HIGH en + 1 MEDIUM
xh PER 0.400), TRIM17P-S11 PV valid cap 1/1 v2 Type-A MEDIUM (the
same `it__6379…` item at PER 0.371), TRIM DE caps 5/5 v2 Type-A HIGH
— compression changes the cap *count* and distribution, not the cap
*type* (silent-after-completion EOS-margin failures throughout).

## A6. Verdict — s11 (does the 25% pool hold at step 3 on this seed?)

| §49/§37-analog quantity | s11 result (this readout) | bound | verdict |
|---|---|---|---|
| DE retention vs SEQTRIM parent (gated mean-utt form) | +0.0037, CI-up +0.0122 (STIT +0.0122) | point ≤+0.015, CI-up ≤+0.020 | **PASS (margin 0.0078)** |
| DE cumulative vs DEACQ anchor (gated form) | +0.0059, CI-up +0.0133 (STIT +0.0135) | same analog | **PASS** |
| DE pooled/winsorized analogs (non-gating) | pooled +0.0024 CI-up +0.0099; wins5 +0.0038 CI-up +0.0116 | analog form | pass-analog (context only) |
| DE catastrophic loops (Neon Q3) | **0** (also PER>1: 0, hyp>2×ref: 0) | 0 = PASS-form | **PASS-form** |
| ES retention vs SEQTRIM parent | +0.0007, CI-up +0.0094 | same analog | **PASS** |
| ES absolute PER | pooled 0.0955 / mean 0.0982 | ≤0.095 both forms | **FAIL both forms (pooled by 0.0005)** |
| PT acquisition | 0.2239 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1401 CI<0 ✓; vs full pool −0.0115 ∋0; vs PTACQ −0.0029 ∋0 | §39 gate form | **PASS** (caps 0) |
| PV macro vs SEQTRIM parent | −0.0003, CI-up +0.0102 (STIT +0.0115) | CI-up ≤ +0.020 | **PASS** |
| PV caps valid-only, pooled (seeds 11+29) | **3** (TRIM 0; full pool 3; 17% pool 1; anchor 1) | ≤3 | **PASS at bound** |
| PV caps valid-only, per generation seed | **2@11 + 1@29** (full pool 0@11 + 3@29) | ≤3 per seed (seed29-form) | **PASS both seeds** |
| ç recall (DE500) | 225/226 both rules | ≥0.95 | **PASS** |

**Answer for s11: no — not as a package.** The PT donor is trimmed
and the replay pool is compressed to 706 effective rows (§A1); on
this single-variable chain the 706-row pool (vs the full trimmed
pool's 2824 and the 17% pool's 481) retains DE on the gated form
with margin on both the parent and the step-0 anchor contrasts (no
Q3 loop unit anywhere in the DE panel — the STEP3TRIM2 s11 loop,
Q3 count 1 there, does not recur), passes ES paired retention,
acquires PT to direct level with 0 caps at no measurable PER cost
vs the full pool (−0.0115 ∋ 0) or the 17% pool (−0.0081 ∋ 0), keeps
ç at 225/226 under both rules, repairs the 17% pool's PV-macro
failure at s11 (parent parity, −0.0003), and posts PV caps at the
bound (3 pooled; 2@11 + 1@29). The failing leg is the **ES absolute
level on both forms**, thin on pooled (+0.0005 over the bound) with
every paired/descriptive ES contrast straddling 0 (+0.0007 vs
parent, +0.0043 vs full pool, +0.0048 vs 17% pool). Evidence class:
MEASURED paired contrasts on this single s11 chain (own bootstrap
20,000; STIT cross-check 10,000 agreeing to ≤0.0013 on every gated
CI-upper). Scope: (i) the ES pooled breach margin (0.0005) and the
pooled caps margin (0) are at single-seed generation-noise scale —
the form verdicts stand as written in both directions, and no
seed-general claim for either leg follows from one chain; (ii)
every parity statement is within-bounds retention (CIs straddle 0),
equivalence established nowhere; (iii) §39 nasal-cell block and §49
diagnostic label unchanged — no promotion follows from this readout,
and on the ES absolute leg the form gate fails in any case.

---

# B. SEQSTEP3TRIM25P-S23 — step-3, trimmed PT donor + prompt-aware 25% trimmed replay (dgx2-trained, read on dgx from hash-verified copies, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S23 (parent sha `8ed03fa4…`), λ_vel=1.0 recipe, PT donor
**trimmed** (identical manifest to SEQSTEP3TRIM2-S23 and to
SEQSTEP3TRIM17P-S23), replay = the prompt-aware 25% compressed trimmed
DE+ES+PV pool (`staging-trim25p/replay_dees_trim25p.jsonl`, identical
hash on dgx2, §0). Contrasts: retention vs step-2 parent SEQTRIM-S23;
cumulative anti-ratchet anchor DEACQ-S23 (step-0) for DE per §53; PT
vs §39 floor/FS0, vs PTACQ direct, vs SEQSTEP3TRIM2-S23 (full pool,
same seed) and cross-seed vs SEQSTEP3TRIM25P-S11 (descriptive); PV vs
SEQTRIM parent (primary), vs SEQSTEP3TRIM2-S23 and vs DEACQ-S23
(descriptive), vs SEQSTEP3TRIM17P-S23 (17% pool, descriptive) and
cross-seed vs SEQSTEP3TRIM25P-S11 (descriptive). Vs
SEQSTEP3TRIM2-S23 the **only** config difference is the replay
manifest/effective counts (§B1) — a single-variable compression
contrast on this chain.

## B1. Config verify (from `SEQSTEP3TRIM25P-S23/train/config.json`, dgx2 this run; copy hash-verified §0)

| field | TRIM25P-S23 actual | full-pool reference (SEQSTEP3TRIM2-S23) |
|---|---|---|
| parent | `SEQTRIM-S23/train/checkpoint_000500.pt`, EMA, sha **`8ed03fa4…`** (full `8ed03fa4dc868d33c0ac2d51efdf52c6c1b4d475f1fa21dfc7d08f462523db85`, config-read) | identical ✓ |
| `replay_rows` (trainer-effective) | **706** | 2824 |
| `replay_rows_by_language` | cs85 **de121** en82 **es60** hi71 it93 sw90 xh18 yo86 | cs340 de484 es241 … |
| pool file | `staging-trim25p/replay_dees_trim25p.jsonl`, **728 lines**, sha **`e7d81086…`** (hashed in place on dgx2 and dgx, §0) | `staging-trim3/replay_dees_trim.jsonl` sha `b745ae4e…` (dgx) |
| `dropped_prompt` | **[2, 0, 22, 0]** (728 − 22 = 706 ✓) | [2, 0, 1, 0] |
| `donor_rows` / language | **194** / pt | 194 / pt (identical) |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` (196 lines), sha **`42e17ef4…`** (hashed in place on both workers) | identical file, same sha ✓ |
| `donor_seconds` | **2820.604** | 2820.604 |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | identical ✓ |
| share / seed / steps | 0.25 / 23 / 500 | identical ✓ |

Trainer-effective counts are identical to s11 (706; de 121, es 60;
`dropped_prompt[2]` = 22), as expected for the same pool file. Vs
SEQSTEP3TRIM2-S23 only the replay manifest and its effective counts
differ (706 vs 2824 rows; donor manifest, parent, recipe, seed, steps
identical) — §§B2–B5's STEP3TRIM2 contrasts are the compression
treatment effect at step 3 on this chain. Telemetry (context,
MEASURED): late (step ≥50) median `anchor_vel_weighted_ratio` 0.01255
(TRIM25P-S23) vs 0.00896 (TRIM23 parent) — same λ, higher realised
ratio on the smaller pool, the same pattern as at s11 (0.00950 vs
0.00781) and in the 17% family.

## B2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | TRIM25P-S23 mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps TRIM25P/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM-S23 (step-2 parent) | 0.0908 (0.0841) | 0.0838 (0.0811) | **+0.0069 [−0.0023, +0.0179]** | +0.0069 [−0.0022, +0.0178] | 6 / 4 |
| DE500 | vs DEACQ-S23 (step-0 anchor) | 0.0908 (0.0841) | 0.0866 (0.0822) | **+0.0042 [−0.0038, +0.0139]** | +0.0042 [−0.0040, +0.0138] | 6 / 3 |
| DE500 | vs SEQSTEP3TRIM2-S23 (full pool, descriptive) | 0.0908 (0.0841) | 0.0845 (0.0817) | +0.0062 [−0.0030, +0.0170] | +0.0062 [−0.0029, +0.0172] | 6 / 5 |
| DE500 | vs SEQSTEP3TRIM17P-S23 (17% pool, descriptive) | 0.0908 (0.0841) | 0.0958 (0.0879) | −0.0051 [−0.0166, +0.0047] | −0.0051 [−0.0162, +0.0046] | 6 / 5 |
| DE500 | vs SEQSTEP3TRIM25P-S11 (cross-seed, descriptive) | 0.0908 (0.0841) | 0.0894 (0.0844) | +0.0013 [−0.0095, +0.0142] | +0.0013 [−0.0098, +0.0139] | 6 / 3 |
| ES500 | vs SEQTRIM-S23 (step-2 parent) | 0.0922 (0.0889) | 0.0966 (0.0948) | **−0.0044 [−0.0135, +0.0043]** | −0.0044 [−0.0137, +0.0044] | 1 / 0 |
| ES500 | vs SEQSTEP3TRIM2-S23 (full pool, descriptive) | 0.0922 (0.0889) | 0.1019 (0.0981) | −0.0097 [−0.0194, −0.0006] | −0.0097 [−0.0197, −0.0008] | 1 / 0 |
| ES500 | vs SEQSTEP3TRIM17P-S23 (17% pool, descriptive) | 0.0922 (0.0889) | 0.1056 (0.1009) | −0.0134 [−0.0225, −0.0050] | −0.0134 [−0.0223, −0.0050] | 1 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: PASS on the preregistered mean-utterance
  gated form** — point +0.0069 ≤ +0.015, CI-upper +0.0179 (own) /
  +0.0178 (STIT) ≤ +0.020 (margin 0.0021 / 0.0022; sign p = 0.32
  STIT; W/T/B better/tied/worse 36/18/46). The cumulative step-0
  anchor contrast also passes: +0.0042, CI-upper +0.0139 / +0.0138.
  Both CIs straddle 0 — retention within bounds, not equivalence.
  **This leg failed at 17% on s23** (trim17ps23 §B2: +0.0120,
  CI-upper +0.0302 / +0.0298) and passes cleanly for the full pool
  (+0.0007 / +0.0098, trim2s23prop17 §A2) — at 25% it passes here,
  with the thinnest margin of any s23 gated leg except PV-macro
  STIT (§B4).
- **ES retention vs parent: PASS** (point −0.0044, CI-upper +0.0043).
  **ES absolute level also passes both forms**: pooled 0.0889
  (margin 0.0061) / mean-utt 0.0922 (margin 0.0028) ≤ 0.095 — unlike
  TRIM17P-S23 and STEP3TRIM2-S23, where both forms failed. The
  paired leg vs the full pool (−0.0097, own and STIT mean CIs just
  excluding 0, STIT sign p = 0.337 — mean/sign tension, no
  superiority claim) and vs TRIM17P-S23 (−0.0134, both CIs excluding
  0, sign p = 0.0263) are nominally favourable descriptively.
- DE caps 6/100 vs TRIM 4, DEACQ 3, STEP3TRIM2 5, TRIM17P 5 (§B5);
  ES caps 1/100 vs 0 in all references — item-count context (the
  single ES cap is v2 Type-A HIGH, §B5).

### B2.1 DE gate-form sensitivity (non-gating analogs) + the anomaly item + Q3 loop count

The gated mean-utterance form **stands as written** above. Per the
Neon Q3 companion (B=20,000, seed 20261218;
`B/de_gate_sensitivity.csv`), pooled / trimmed / winsorized /
clipped forms are **labelled non-gating analogs**:

| contrast | form | point Δ | 95% CI | analog reading |
|---|---|---|---|---|
| vs SEQTRIM-S23 parent | **mean-utt (preregistered, gated)** | **+0.0069** | [−0.0023, +0.0179] | **PASS (gated)** |
| vs SEQTRIM-S23 parent | pooled (1002 vs 966 edits / 11918) | +0.0030 | [−0.0055, +0.0111] | pass-analog |
| vs SEQTRIM-S23 parent | trimmed 5% / winsorized 5% / clip@1.0 | +0.0035 / +0.0043 / +0.0069 | CI-up +0.0096 / +0.0111 / +0.0179 | pass-analog |
| vs SEQTRIM-S23 parent | mean-utt excl. target (n=99, LOO) | +0.0070 | [−0.0022, +0.0178] | sensitivity only |
| vs DEACQ-S23 anchor | **mean-utt (preregistered, gated)** | **+0.0042** | [−0.0040, +0.0141] | **PASS (gated)** |
| vs DEACQ-S23 anchor | pooled | +0.0018 | [−0.0047, +0.0087] | pass-analog |
| vs DEACQ-S23 anchor | winsorized 5% / trimmed 5% | +0.0021 / +0.0015 | CI-up +0.0082 / +0.0072 | pass-analog |
| vs SEQSTEP3TRIM2-S23 (descriptive) | pooled | +0.0023 | [−0.0044, +0.0089] | ∋ 0 |

The anomaly item `de__5283_4428_000564` reads **PER 0.2143**
(3 edits, hyp 12 phones, 25 frames, not capped) in TRIM25P-S23, vs
0.2143 in TRIM23 and DEACQ-S23, 0.0000 in SEQSTEP3TRIM2-S23 and
0.2143 in TRIM25P-S11 (`B/de_anomaly_target.csv`, MEASURED). Panel
loop counts in the candidate are **PER>1 units 0,
hyp_len>2×ref_len units 0, Neon-Q3 catastrophic loops 0**. The
largest single-unit deterioration vs TRIM23 is
`de__5244_11039_000114` (+0.368; candidate PER 0.658, 25 edits/38
ref, vs parent 0.289 — 0.0037 of the +0.0069 mean Δ; unlike
TRIM17P-S23, where the same item read PER 1.000 and was a cap, it
does not cap here). The gated-form CIs from this sensitivity script
agree with the family analyzer's to ≤0.0002. No analog form is
needed or promoted: the gated form passes on its own, and the
analogs merely confirm the leg is not carried by any single unit
(excluding the anomaly item leaves +0.0070, CI-up +0.0178).

## B3. PT acquisition (vs floor/FS0, vs direct, vs full trimmed pool, vs 17% pool, cross-seed)

TRIM25P-S23 PT500: pooled PER **0.2312**, mean-utterance **0.2331**,
caps **0/100**, valid, COMPLETE. References measured here on native /
hash-verified copy files: SEQSTEP3TRIM2-S23 (full pool) pooled 0.2491 /
mean-utt 0.2488, caps 0; SEQSTEP3TRIM17P-S23 pooled 0.2389 /
mean-utt 0.2408, caps 1; PTACQ-S11 direct pooled 0.2255 / mean-utt
0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640,
caps 3; SEQSTEP3TRIM25P-S11 pooled 0.2223 / mean-utt 0.2239, caps 0;
real-speech floor **0.223–0.229** from §39's statement (underlying
receipt not re-derived here — NOT verified beyond §39; PTACQ's
measured 0.2255 on the same panel is corroboration, not the floor
itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps TRIM25P-S23/ref |
|---|---|---|---|
| vs SEQSTEP3TRIM2-S23 (full pool, single-variable compression) | **−0.0157 [−0.0296, −0.0029]** | −0.0157 [−0.0297, −0.0029], sign p = 0.461 | 0 / 0 |
| vs SEQSTEP3TRIM17P-S23 (17% pool, descriptive) | **−0.0077 [−0.0188, +0.0031]** | −0.0077 [−0.0186, +0.0030] | 0 / 1 |
| vs PTACQ11 direct reference | **+0.0062 [−0.0058, +0.0179]** | +0.0062 [−0.0060, +0.0179] | 0 / 1 |
| vs PTFS0 control | **−0.1309 [−0.1494, −0.1127]** | −0.1309 [−0.1494, −0.1124] | 0 / 3 |
| vs SEQSTEP3TRIM25P-S11 (cross-seed, descriptive) | +0.0091 [−0.0031, +0.0212] | +0.0091 [−0.0030, +0.0212] | 0 / 0 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2331 ≤ 0.223+0.05 = 0.273 (margin 0.0399; pooled margin
  0.0418). Paired vs FS0 CI entirely below 0 (−0.1309) ✓. Caps
  0/100 (both seeds, both trimmed compressions, and the full pool).
- **Compression costs no measurable PT PER at s23 either; nominally
  the 25% arm sits below the full pool:** the single-variable
  contrast vs the full trimmed pool is −0.0157 with both mean CIs
  just excluding 0 (sign test ns, p = 0.461 — mean/sign tension at
  n=100, no superiority claim either form; the benefit/harm bound
  is [−0.0296, −0.0029] on the mean form). Vs PTACQ direct +0.0062
  ∋ 0; vs TRIM17P-S23 −0.0077 ∋ 0; cross-seed vs TRIM25P-S11
  +0.0091 ∋ 0. PT acquisition to near-direct level is retained in
  point terms on the 706-row pool.

## B4. PV panel vs parent, vs full pool, vs anchor, vs 17% pool, cross-seed (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid TRIM25P-S23/base | caps all TRIM25P-S23/base |
|---|---|---|---|---|
| vs SEQTRIM-S23 (step-2 parent, valid 2) | **+0.0061**, CI-up **+0.0171** [−0.0056, +0.0171] | +0.0061 [−0.0065, +0.0186] | **2 / 2** | 12 / 13 |
| vs SEQSTEP3TRIM2-S23 (full pool, valid 4, descriptive) | +0.0074, CI-up +0.0179 [−0.0032, +0.0179] | +0.0074 [−0.0038, +0.0186] | 2 / 4 | 12 / 14 |
| vs DEACQ-S23 (step-0, valid 0, descriptive) | +0.0018, CI-up +0.0157 [−0.0128, +0.0157] | +0.0018 [−0.0129, +0.0162] | 2 / 0 | 12 / 12 |
| vs SEQSTEP3TRIM17P-S23 (17% pool, valid 2, descriptive) | +0.0020, CI-up +0.0124 [−0.0082, +0.0124] | +0.0020 [−0.0086, +0.0126] | 2 / 2 | 12 / 13 |
| vs SEQSTEP3TRIM25P-S11 (cross-seed, valid 3, descriptive) | +0.0119, CI-up +0.0251 [−0.0006, +0.0251] | +0.0119 [−0.0013, +0.0265] | 2 / 3 | 12 / 8 |

Per-language valid Δ vs TRIM23 (12 units each, own boot): cs
−0.0105, en +0.0019, it +0.0088, sw −0.0140, xh **+0.0443 [CI
excludes 0]**; STIT xh +0.0443 [+0.0091, +0.0794] — again the only
per-language interval excluding 0 on both methods, and the largest
single contributor to the macro point (+0.0089 of the +0.0061 macro
Δ, partly offset by cs/sw). Reading (MEASURED):

- **PV macro PER vs parent: PASS on the bound form.** CI-upper
  +0.0171 (own stratified) / +0.0186 (STIT pooled-valid) ≤ +0.020
  (margins 0.0029 / 0.0014), point +0.0061 inside, CI ∋ 0 — within
  bounds, not equivalence. The STIT margin is the thinnest gated
  margin on this seed. Descriptively the same pass-form holds vs
  the full pool (CI-up +0.0179 / +0.0186, CI ∋ 0) and vs TRIM17P-S23
  (+0.0020 ∋ 0), and vs the step-0 anchor. No superiority/
  cost-magnitude claim is made from the descriptive contrasts (all
  CIs ∋ 0); the gating statement is the vs-parent pass.
- **Caps: PASS on every form** (§B4.1). Pooled over the preserve's
  two generation seeds, valid caps **2** (it 1, sw 1) vs TRIM23
  parent 2, STEP3TRIM2-S23 4, TRIM17P-S23 2, DEACQ-S23 0 — under the
  ≤3 form with margin 1, and below the full pool's count on this
  chain (the full pool fails ≤3 pooled at s23, as in
  trim2s23prop17 §A4).

### B4.1 PV caps by generation seed (preserve seeds 11+29)

Preserve PV500 items carry generation seeds 11 and 29 (94
items/seed: 60 valid + 34 invalid; item sets and ordered lists
identical across seeds within every arm — MEASURED,
`B/pvseed_trim25p_s23.json`; valid languages = {cs,en,it,sw,xh} in
all five sources; condition `upb_true_cfg2` throughout). Per-seed
valid caps (MEASURED; `B/pv_per_seed_arm.csv`):

| arm | seed 11 valid caps | seed 29 valid caps | pooled (11+29) | seed-11 caps by lang | seed-29 caps by lang |
|---|---|---|---|---|---|
| **SEQSTEP3TRIM25P-S23 (candidate)** | **1/60** | **1/60** | **2/120** | it 1 | sw 1 |
| SEQTRIM-S23 (parent) | 1/60 | 1/60 | 2/120 | it 1 | xh 1 |
| SEQSTEP3TRIM2-S23 (full pool) | 0/60 | **4/60** | 4/120 | — | en 2, sw 1, xh 1 |
| DEACQ-S23 (anchor) | 0/60 | 0/60 | 0/120 | — | — |
| SEQSTEP3TRIM17P-S23 (17% pool ref) | 1/60 | 1/60 | 2/120 | it 1 | sw 1 |

Candidate detail: the two valid caps are distinct items, one per
seed — `it__6379_5411_000051` at generation **seed 11** (PER 0.135,
240 frames) and `sw__common_voice_sw_29791174` at generation
**seed 29** (PER 0.083, 240 frames); both v2 Type-A `A_silent` HIGH
(§B5); no valid item caps at both seeds. (The seed-29 sw item is
the same item×seed that caps in TRIM17P-S23 and in the full pool;
the seed-11 it item differs from TRIM17P-S23's
`it__6380_5411_000045`.) Exact McNemar seed11-vs-29 on valid caps
(candidate): 1 vs 1 discordant, p = 1.0 — no seed effect resolvable
at these counts (`B/pvseed_trim25p_s23.json`). Pooled valid rate
2/120 = 1.67%, Wilson 95% CI [0.46%, 5.87%] (precision summary only).
Per-seed PER macros were validated exactly against each file's
`by_condition_language` pooled-seed PER (max abs diff **0.0** over
all arm×language cells, `B/pv_per_validation.csv`); per-seed macros
(descriptive; candidate 0.2408@11 / 0.2496@29 vs TRIM23 0.2374@11 /
0.2406@29) are not gated here — no per-seed paired PER test was
tasked or run.

**Caps verdict, both forms:** the historical pooled form (≤3 valid
caps over the preserve) passes at 2, and the per-seed form ("≤3
seed29-form"; max ≤3 per seed) also passes — seed 29 = **1**
(margin 2) and seed 11 = 1. Contrast STEP3TRIM2-S23's 0@11 + 4@29:
fails the per-seed form at seed 29 and the pooled form at 4. On
this arm the caps leg is not the binding constraint at step 3 under
either counting convention; the binding legs (thin margins) are PV
macro (STIT) and DE gated retention.

## B5. ç recall on DE500 wavs + Type-A caps

Same chain as §A5 (S23 DE wavs are the hash-verified dgx2→dgx copies,
§0; `make_panels.py gen` join 100/100 → `contrast_export.py --pairs
"ç:x"` (coverage 296/296: 226 ç + 70 x) → `identity_calib.py apply
--one-vs-rest`, both calibrations):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM25P-S23** | real −3.8497 | **226/226** | **1.0000 PASS** | 2/70 |
| **TRIM25P-S23** | codec −3.7168 | **226/226** | **1.0000 PASS** | 1/70 |
| SEQSTEP3TRIM17P-S23 (reference, trim17ps23 §A5) | real / codec | 225/226, 225/226 | 0.9956 | 4/70, 2/70 |
| SEQSTEP3TRIM2-S23 (reference, trim2s23prop17 §A5) | real / codec | 224/226, 224/226 | 0.9912 | 2/70, 2/70 |

**ç recall PASS (≥0.95) under both rules at the full denominator** —
the acquired ich-Laut survives three steps on the 25% trimmed pool
at seed 23. (The §B2.1 anomaly item reads PER 0.2143 in this arm
with Q3 loop count 0; it is a selected-token measurement in any
case.)

Type-A (`B/caps.csv`, v2 rule): TRIM25P-S23 DE caps **6/6** v2
Type-A `A_silent` HIGH (trails 7.8–10.4 s, PERs 0.058–0.125); ES 1
cap v2 Type-A `A_silent` HIGH (`es__6201_4369_000102`, PER 0.093,
trail 10.7 s — the only ES cap in any arm read here); PT 0 caps;
PV valid caps **2/2** v2 Type-A `A_silent` HIGH (it PER 0.135 trail
12.6 s; sw PER 0.083 trail 14.9 s); invalid-language PV caps (hi 1
v2 B `incomplete_scattered` LOW, yo 9 LOW: 5 v2 Type-A, 4 v2 B).
References re-classified here: SEQSTEP3TRIM2-S23 PV valid caps 4/4
v2 Type-A (3 HIGH + 1 MEDIUM xh PER 0.475), TRIM17P-S23 PV valid
caps 2/2 v2 Type-A HIGH, TRIM23 DE caps 4/4 v2 Type-A HIGH,
SEQSTEP3TRIM2-S23 DE caps 5/5 v2 Type-A HIGH — pool size/seed change
the cap *count*, not the cap *type* (silent-after-completion
EOS-margin failures throughout).

## B6. Verdict — s23 (does the 25% pool hold at step 3 on this seed?)

| §49/§37-analog quantity | s23 result (this readout) | bound | verdict |
|---|---|---|---|
| DE retention vs parent (gated mean-utt form) | +0.0069, CI-up +0.0179 (STIT +0.0178) | point ≤+0.015, CI-up ≤+0.020 | **PASS (margin 0.0021)** |
| DE cumulative vs step-0 anchor (gated form) | +0.0042, CI-up +0.0139 (STIT +0.0138) | same analog | **PASS** |
| DE pooled/winsorized analogs (non-gating) | pooled +0.0030 CI-up +0.0111; wins5 +0.0043 CI-up +0.0111 | analog form | pass-analog (context only) |
| DE catastrophic loops (Neon Q3) | **0** (also PER>1: 0, hyp>2×ref: 0) | 0 = PASS-form | **PASS-form** |
| ES retention vs parent | −0.0044, CI-up +0.0043 | same analog | **PASS** |
| ES absolute PER | pooled 0.0889 / mean 0.0922 | ≤0.095 both forms | **PASS (both forms)** |
| PT acquisition | 0.2331 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1309 CI<0 ✓; vs full pool −0.0157 (mean CI<0, sign ns); vs PTACQ +0.0062 ∋0 | §39 gate form | **PASS** (caps 0) |
| PV macro vs parent | +0.0061, CI-up +0.0171 (STIT +0.0186) | CI-up ≤ +0.020 | **PASS (STIT margin 0.0014)** |
| PV caps valid-only, pooled (seeds 11+29) | **2** (TRIM23 2; full pool 4; 17% pool 2; anchor 0) | ≤3 | **PASS** |
| PV caps valid-only, per generation seed | **1@11 + 1@29** (full pool 0@11 + 4@29) | ≤3 per seed (seed29-form) | **PASS both seeds** |
| ç recall (DE500) | 226/226 both rules | ≥0.95 | **PASS** |

**Answer for s23: yes, as written on this seed — every gated leg
passes.** The PT donor is trimmed and the replay pool is compressed
to 706 effective rows (§B1); on this single-variable chain the
706-row pool (vs the full trimmed pool's 2824 and the 17% pool's
481) retains DE on the gated form against both parent and step-0
anchor (Q3 loop count 0; the anomaly item reads PER 0.2143),
retains ES paired and absolute on both forms, acquires PT to
near-direct level with 0 caps at no measurable PER cost vs the full
pool (nominally −0.0157 on the mean form, sign ns) or the 17% pool
(−0.0077 ∋ 0), keeps ç at 226/226 under both rules, and passes PV
macro and PV caps on every form (2 pooled; 1@11 + 1@29 — vs the full
pool's 4 pooled / 4@29 FAIL). Evidence class: MEASURED paired
contrasts on this single s23 chain (own bootstrap 20,000; STIT
cross-check 10,000 agreeing to ≤0.0015 on every gated CI-up).
Scope: (i) DE gated margin (0.0021) and PV-macro STIT margin
(0.0014) are single-chain, single-panel quantities — form verdicts
stand as written, seed-general claims do not follow; (ii) every
parity statement is within-bounds retention (CIs straddle 0),
equivalence established nowhere; (iii) the PV pass is xh-led in the
offsetting sense (xh +0.0443 the only per-language CI excluding 0 on
both methods; cs/sw negative); (iv) §39 nasal-cell block and §49
diagnostic label unchanged — no promotion follows from this readout
alone.

---

# C. Cross-seed verdict — does the 25% trimmed pool hold at step 3 on BOTH seeds?

| §49/§37-analog quantity | TRIM25P s11 (this readout §A) | TRIM25P s23 (this readout §B) | TRIM17P s11 (trim17pread §A6) | TRIM17P s23 (trim17ps23 §A6) | STEP3TRIM2 full s11 (prior) | STEP3TRIM2 full s23 (prior) |
|---|---|---|---|---|---|---|
| DE retention vs parent (gated) | **PASS** +0.0037/+0.0122 | **PASS** +0.0069/+0.0179 | PASS thin +0.0067/+0.0187 | **FAIL** +0.0120/+0.0302 | **FAIL** +0.0328/+0.1020 (1 Q3 loop) | PASS +0.0007/+0.0098 |
| ES paired retention | **PASS** +0.0007/+0.0094 | **PASS** −0.0044/+0.0043 | PASS | PASS-analog | PASS-analog | PASS-analog |
| ES absolute PER (≤0.095 both) | **FAIL both** 0.0955/0.0982 | **PASS both** 0.0889/0.0922 | PASS both | **FAIL both** | PASS both | **FAIL both** |
| PT §39-form | **PASS** 0.2239, caps 0 | **PASS** 0.2331, caps 0 | PASS, caps 0 | PASS, caps 1 | PASS, caps 0 | PASS, caps 0 |
| PV macro vs parent (CI-up ≤+0.020) | **PASS** −0.0003/+0.0102 | **PASS** +0.0061/+0.0171 (STIT +0.0186) | **FAIL** +0.0107/+0.0239 | PASS +0.0041/+0.0145 | PASS −0.0001/+0.0099 | PASS −0.0013/+0.0125 |
| PV caps pooled (≤3) | **3 PASS-at-bound** | **2 PASS** | 1 PASS | 2 PASS | 3 PASS-at-bound | **4 FAIL** |
| PV caps per-seed (≤3/seed) | **2@11+1@29 PASS** | **1@11+1@29 PASS** | 1@11+0@29 PASS | 1@11+1@29 PASS | 0@11+3@29 PASS-at-bound | 0@11+4@29 **FAIL** |
| ç recall (both rules) | **225/226 PASS** | **226/226 PASS** | 224/226 PASS | 225/226 PASS | 225/226 PASS | 224/226 PASS |

**Answer: no — not on both seeds as a package.** At s23 the 25% pool
passes every gated leg as written; at s11 it fails exactly one, the
ES absolute level on both forms (pooled by 0.0005). The pattern
relative to the other two pool sizes on this lineage is that the
binding leg keeps moving with seed and pool size:

- **Vs 17% (481 eff.):** 17% failed a different leg per seed — PV
  macro at s11 (+0.0239 CI-up, the leg 25% now passes at parity,
  −0.0003/+0.0102) and DE gated + ES absolute at s23 (DE +0.0302
  CI-up, ES absolute FAIL both — both now pass at s23 under 25%).
  But the leg 17% passed at s11 (ES absolute) is the leg 25% fails
  at s11, and the same-seed descriptive contrasts TRIM25P−TRIM17P
  straddle 0 on DE/PT/PV at both seeds (s11: DE −0.0030 ∋ 0, PT
  −0.0081 ∋ 0, PV macro −0.0110 ∋ 0 just; s23: DE −0.0051 ∋ 0, PT
  −0.0077 ∋ 0, PV +0.0020 ∋ 0), with ES the nominal exception at
  s23 (−0.0134, CI excluding 0). So 25% is neither vindicated over
  17% by the descriptive contrasts nor separable from it at this
  resolution: each pool size fails at least one leg in at least one
  seed, and no seed passes all three pool sizes.
- **Vs the full trimmed pool (2824 eff.):** the full pool also fails
  per seed on different legs (s11: DE gated FAIL via the single Q3
  loop unit, Q3 count 1 here vs 0 in both TRIM25P arms; s23: PV caps
  4 FAIL pooled and at seed 29, plus ES absolute FAIL both — caps
  **3/4** across seeds straddling the bound by ±1 item). TRIM25P
  PV caps are 3 pooled at s11 (at the bound pooled, margin 0; the
  full pool's 3 are concentrated 0@11+3@29 vs TRIM25P's 2@11+1@29)
  and 2 at s23 (full pool 4 FAIL). Single-variable compression
  contrasts (TRIM25P − STEP3TRIM2, same seed) straddle 0 on DE
  pooled, PT and PV macro at both seeds, with ES/PT nominally
  favourable to TRIM25P at s23 on the mean form (sign tests ns).
- **Cross-seed TRIM25P checkpoint contrasts** (descriptive, not
  gates) all straddle 0: DE s23−s11 +0.0013 [−0.0095, +0.0142], PT
  +0.0091 [−0.0031, +0.0212], PV macro +0.0119 [−0.0006, +0.0251]
  own / [−0.0013, +0.0265] STIT. (No ES cross-seed paired contrast
  was in either spec — NOT run; ES cross-seed levels are unpaired
  0.0955/0.0982 at s11 vs 0.0889/0.0922 at s23.) Form-verdict flips
  between seeds (ES absolute PASS→FAIL from s23 to s11 at 25%; the
  reverse at 17%) are MEASURED per seed, but whether any failing
  leg is a seed property or a pool-size property is **INCONCLUSIVE
  at n=1 seed pair** — the vs-parent legs also move with the
  different parents (TRIM11 vs TRIM23). What is MEASURED is that
  neither the 25% pool nor the 17% pool nor the full pool passes
  the full package on both seeds, and the binding leg is not stable
  across seeds or pool sizes.

Evidence class: MEASURED paired contrasts per seed (own bootstrap
20,000, seed 20261217; STIT 10,000 agreeing to ≤0.0015 on gated
CI-uppers; DE sensitivity 20,000, seed 20261218). No promotion
follows; §39 nasal-cell block and §49 diagnostic label unchanged.

---

# D. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** label-only reads this pass (§0, first read
  ~01:55 UTC); `recognition.complete` markers verified present this
  pass for every native file read (dgx: all S11/S23 baseline arms;
  dgx2: S23 candidate + PT references, the sources of the copied
  files). Checkpoint hashes beyond config parentage not re-verified
  (parent shas read from each arm's config: TRIM25P/TRIM parents
  `42ca04f8…` (s11) / `8ed03fa4…` (s23); TRIM parents-of-parents
  `540bfcdb…` / `657efc17…`; DEACQ parents `0eedf70c…`, all
  config-read in the worker summaries). PV recognition docs'
  PARTIAL status is the usual hi/rw/yo-invalid form, identical in
  all arms read. The S23 analysis ran on dgx from hash-verified
  dgx2 copies (§0 — recognition, config/telemetry, and the full
  generation tarball with per-panel wav-manifest hashes identical
  at source and destination); no dgx2-native recomputation was run.
- **n=1 seed pair for every cross-seed statement.** Cross-seed
  paired contrasts (DE +0.0013, PT +0.0091, PV macro +0.0119, all
  ∋ 0) are descriptive, not gates. Form-verdict flips between
  seeds/pool sizes are MEASURED per cell; any seed- or pool-property
  mechanism claim is INCONCLUSIVE/HYPOTHESIS. Every parity statement
  is retention *within the §37/§53 bounds*; CIs straddle 0 wherever
  parity is claimed and equivalence is established nowhere. No ES
  cross-seed paired contrast was run in either spec (NOT verified
  beyond the unpaired levels quoted in §C).
- **DE gated legs stand as written.** The mean-utterance form passes
  on both seeds (s23 margin 0.0021); pooled/winsorized/trimmed
  analogs and leave-one-out rows are labelled non-gating sensitivity
  context per the Neon Q3 companion and rescue/change nothing. The
  anomaly item reads PER 0.2143 in both candidates with **Neon-Q3
  catastrophic-loop count 0** in both (and 0 PER>1 / 0 hyp>2×ref
  units separately); the definition correctly reads 1 for
  SEQSTEP3TRIM2-S11. No attribution of any DE difference to a recipe
  element is made from this readout.
- **ES legs are different forms, reported separately.** s11: paired
  PASS vs absolute FAIL both forms (pooled breach 0.0005). s23:
  paired PASS and absolute PASS both forms. The two forms must not
  be conflated (as at STEP3TRIM2-S23 / TRIM17P-S23).
- **PV caps counting conventions are stated, not conflated.** The
  historical form counts pooled preserve items (both generation
  seeds): s11 candidate 3, s23 candidate 2. The per-seed form counts
  within each seed of 60 valid items: s11 2@11+1@29, s23 1@11+1@29.
  Both pass as written on both seeds (s11 pooled at the bound, zero
  margin); adopting either convention retroactively for other
  checkpoints is not done here. Pooled Wilson intervals treat
  items×seeds as independent and are precision summaries only.
- **ç legs:** eval100 recall only (296 tokens: 226 ç + 70 x read in
  both candidate arms; s11 225/226 both calibrations, s23 226/226
  both); x FA counts at n=70 carry no verdict by design (cxreview).
  EXP-scale FA cells were not run on these generations. The deployed
  `identity_calib.py` copy used for apply (worker
  `~/upb/experiments/r9/next/`, sha `4a9628a7…`, verified on dgx this
  pass) matches the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs); v1/v2
  disagreements are in the CSVs (s11 candidate en PV cap is v2-A /
  v1-B). Invalid-language caps (rw/yo/hi) are LOW-quality/
  INCONCLUSIVE everywhere. All candidate valid PV caps are HIGH
  quality on both seeds; the candidate DE caps are all HIGH; the
  single ES cap (s23) is HIGH. Per-seed PV macro PERs are descriptive
  (no per-seed paired PER inference was tasked or run); the
  pooled-seed PER recomputation validates exactly (max diff 0.0).
- **Pool prompt-drops:** per-row drop lists are not exported by the
  trainer. The total `dropped_prompt[2]` = 22 (of 728 pool rows) and
  the per-language effective counts (706; de 121, es 60) are
  config-read and match the tasked prediction exactly; the
  per-language drop split is NOT verified beyond those effective
  counts (no per-row record this pass).
- **PT floor** 0.223–0.229 taken from §39's statement; its underlying
  real-speech receipt was not located/re-derived here (measured
  PTACQ11 pooled 0.2255 on the same panel is corroboration, not the
  floor).
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed 20261217
  (sequential over pairs, as in every prior readout of this family);
  STIT cross-check 10,000 reps (paired_recognition default); DE
  gate-sensitivity 20,000 reps, seed 20261218 (deanomaly
  conventions). Gated DE/PV forms agree to ≤0.0015 between the two
  bootstraps.
- `de_gate_sensitivity.py` / `pv_caps_by_seed.py` (unified adaptations)
  and `organize_outputs.py` are new this pass and have no independent
  second-model review — status PROVISIONAL like the rest of this
  readout. Worker scratch `/tmp/trim25pread20261218/` on dgx
  (scripts, mirror, token extracts `gen_*.jsonl` /
  `genpanel_*.jsonl`, output dirs) and the transfer tarball
  `/tmp/trim25p_s23_gens.tar.gz` on dgx2/dgx left in place for
  reproducibility; nothing outside scratch + this dir was written.
  No commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh`
# after `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/trim25pread20261218/` (scripts + cx chain copies from
this repo, SHA-256 verified identical to local after copying:
`analyze_trim17pread.py 8d3da8d1…` (verbatim trim17ps23/trim2prop10p
copy), `caps_typea.py 63ccd0a7…`, `make_panels.py d34fd0b2…`,
`contrast_export.py 8c029a0b…`, `calib_codec_de_cx.json ee3ab2b5…`,
`calib_de_cx.json 4c1b232e…`, `de_gate_sensitivity.py 043b0d0e…`
(adapted this pass), `pv_caps_by_seed.py f722a02d…` (adapted this
pass), `spec_s11.json f8004ce0…`, `spec_s23.json 3a9e3a53…`,
`spec_caps.json 03c07b7c…`; deployed `identity_calib.py 4a9628a7…`
and `paired_recognition.py d34bebee…` verified on dgx this pass).
Cross-worker copies (§0) hash-verified at all three points
(dgx2 source / local staging / dgx scratch; generation tarball
`bfe74e6a…` identical at all three, per-panel wav-manifest hashes
identical at source and destination after unpack). Manifests hashed
in place (§0). Queue labels read once per worker at ~01:55 UTC
(§0); no manual scoring. One transparency note: the first local
scp loop for the S23 recognition copies failed on zsh word-splitting
(no files transferred); the explicit re-copy that followed is the
hash-verified one recorded in §0, and the first STIT s11 attempt
exited rc=3 with `STIT is not importable` (PYTHONPATH unset) writing
no usable output — the recorded STIT runs below export PYTHONPATH
explicitly. Outputs were fetched and split per arm locally by
`organize_outputs.py` (row filters only; `A/summary.json` /
`B/summary.json` are mechanical copies of the worker summaries; the
STIT JSON copies in A/B and the ç files in A/B are mechanical copies
of the fetched worker outputs).

```
# dgx (both arms; S23 candidate + PT references via hash-verified copies
#   in nc1mirror, native arms via symlinks): paired readouts
~/fable-upb-staging/cpu.sh analyze_trim17pread.py spec_s11.json nc1mirror outS11
~/fable-upb-staging/cpu.sh analyze_trim17pread.py spec_s23.json nc1mirror outS23
~/fable-upb-staging/cpu.sh de_gate_sensitivity.py nc1mirror out/de_gate_trim25p
~/fable-upb-staging/cpu.sh pv_caps_by_seed.py nc1mirror out/pvseed_trim25p
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit_s11.json \
  t25s11DE_vs_trim=... t25s11DE_vs_deacq=... t25s11DE_vs_s3trim2=... \
  t25s11DE_vs_s3trim17p=... t25s11DE_vs_s23=... \
  t25s11ES_vs_trim=... t25s11ES_vs_s3trim2=... t25s11ES_vs_s3trim17p=... \
  t25s11PT_vs_s3trim2=... t25s11PT_vs_ptacq=... t25s11PT_vs_ptfs0=... \
  t25s11PT_vs_s3trim17p=... t25s11PT_vs_s23=... \
  t25s11PV_vs_trim=... t25s11PV_vs_s3trim2=... t25s11PV_vs_deacq=... \
  t25s11PV_vs_s3trim17p=... t25s11PV_vs_s23=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit_s23.json \
  t25s23DE_vs_trim=... t25s23DE_vs_deacq=... t25s23DE_vs_s3trim2=... \
  t25s23DE_vs_s3trim17p=... t25s23DE_vs_s11=... \
  t25s23ES_vs_trim=... t25s23ES_vs_s3trim2=... t25s23ES_vs_s3trim17p=... \
  t25s23PT_vs_s3trim2=... t25s23PT_vs_ptacq=... t25s23PT_vs_ptfs0=... \
  t25s23PT_vs_s3trim17p=... t25s23PT_vs_s11=... \
  t25s23PV_vs_trim=... t25s23PV_vs_s3trim2=... t25s23PV_vs_deacq=... \
  t25s23PV_vs_s3trim17p=... t25s23PV_vs_s11=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps.json --nc1 nc1mirror --out caps_dgx_full.csv
# ç DE500, both seeds (S11 native wav dir; S23 hash-verified copied wav dir)
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S11DE-EMA/gen_de500/wav genpanel_de500_trim25ps11.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim25ps11.jsonl gen_de500_trim25ps11.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim25p_s11 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_trim25ps11.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_trim25ps11_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  trim25p_s11=/tmp/trim25pread20261218/gen_de500_trim25ps11.jsonl --one-vs-rest
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  nc1mirror/SEQSTEP3TRIM25P-S23DE-EMA/gen_de500/wav genpanel_de500_trim25ps23.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim25ps23.jsonl gen_de500_trim25ps23.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim25p_s23 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_trim25ps23.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_trim25ps23_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  trim25p_s23=/tmp/trim25pread20261218/gen_de500_trim25ps23.jsonl --one-vs-rest
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
