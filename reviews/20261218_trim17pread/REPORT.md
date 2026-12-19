# SEQSTEP3TRIM17P-S11 paired readout — CPU only (2026-12-19)

Paired readout of SEQSTEP3TRIM17P-S11 (dgx): the step-3 TRIM lineage
(DE→ES→PT from SEQTRIM-S11) with the prompt-aware ~17% compressed trimmed
replay pool (effective 481 predicted in `reviews/20261218_trim17prep/`),
§55 / Neon Q4 step-3 validation of the compressed pool. Mirrors
`reviews/20261218_trim2prop10p/REPORT.md` §A (SEQSTEP3TRIM2-S11), with the
DE gate-sensitivity companion of `reviews/20261218_trim2s23prop17/`
(deanomaly forms) and the PV caps-by-generation-seed split of
`reviews/20261218_multiseedread/`. No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file used here
was produced by a queue entry and read here — §0). All analysis Python
ran on dgx via `~/fable-upb-staging/cpu.sh` (the `$STAGE` root; the
`$STAGE` alias is unset there) after `cd ~/upb && . standalone/env.sh`.
Worker writes were scratch only (`/tmp/trim17pread20261218/` on dgx; left
in place for reproducibility). Scripts copied to scratch were SHA-256-
verified identical to the local copies (§Appendix). Cross-worker baseline
copies (dgx2→dgx for the PT direct/control references) were
hash-verified identical at source, locally, and at destination (§0).
Deliverables in this dir: this report; scripts `analyze_trim17pread.py`
(verbatim copy of `reviews/20261218_trim2prop10p/analyze_trim2prop10p.py`),
`caps_typea.py` / `make_panels.py` / `contrast_export.py` /
`calib_de_cx.json` / `calib_codec_de_cx.json` (verbatim copies),
`de_gate_sensitivity.py` (adapted from
`reviews/20261218_trim2s23prop17/de_gate_sensitivity_s23.py`, forms
verbatim), `pv_caps_by_seed.py` (new this pass),
`organize_outputs.py`, `spec_dgx.json`, `spec_caps_dgx.json`; full worker
summary `summary_dgx.json`, full caps file `caps_dgx_full.csv`, STIT
paired JSON `paired_stit_dgx.json` and top-level `out_*.csv` at top
level; per-arm outputs under `A/` (SEQSTEP3TRIM17P-S11): `summary.json`
(copy of the worker summary), `unpaired.csv`, `paired_de/es/pt/pv.csv`,
`telemetry_rows.csv`, `caps.csv`, STIT paired JSON copy, ç apply JSONs
and gen summary, `de_gate_trim17p.json`, `de_gate_sensitivity.csv`,
`de_anomaly_target.csv`, `pvseed_trim17p.json`, `pv_per_seed_arm.csv`,
`pv_per_seed_language.csv`, `pv_capped_items_by_seed.csv`,
`pv_item_caps_matrix.csv`, `pv_per_validation.csv`. Per-arm filtering is
mechanical row selection by `organize_outputs.py`, no recomputation.

**Status: PROVISIONAL.** Single-seed (train s11) screen on its
preregistered panels (§53–§55; §37-family bounds are the preregistered
gate form for this family, applied to step 3 by analogy as in the s11
step-3 readouts). Headline answer, stated up front:

- **The compressed trimmed pool does NOT hold at step 3 as a package —
  the PV macro PER leg fails.** DE retention PASS (thin: CI-uppers
  +0.0187 vs parent / +0.0194 vs step-0 anchor), ES PASS both forms,
  PT §39-form PASS, ç recall PASS both rules (224/226), and PV caps
  PASS on both the historical pooled form (1 valid cap over the two
  generation seeds) and the per-seed form (1@seed11 + 0@seed29).
  **But PV macro Δ vs the SEQTRIM parent is +0.0107 with CI-upper
  +0.0239 (own stratified; STIT pooled-valid +0.0246), exceeding the
  +0.020 bound** — the one failing leg, and it is the leg the full
  trimmed pool (SEQSTEP3TRIM2-S11) passed at parent parity on this
  same panel (trim2prop10p §A4). Everything else carries; PV PER does
  not.

## 0. Scoring state, cross-copy hashes

Label-only queue reads from dgx `~/upb-runtime/queues/standalone.json`
(read at 2026-12-19 ~00:06–00:11 UTC):

- **SEQSTEP3TRIM17P-S11 (dgx): all 9 entries PASS** — TRAIN
  2026-12-18T23:40:19Z, DE500-GEN 23:43:31Z, DE500-SCORE 23:46:18Z,
  ES500-GEN 23:49:15Z, ES500-SCORE 23:51:51Z, PT500-GEN 23:55:16Z,
  PT500-SCORE 23:58:05Z, PV500-GEN 2026-12-19T00:01:27Z, PV500-SCORE
  **00:03:32Z** (tasking said ~00:05 UTC; the queue label reads
  00:03:32Z). DE/ES/PT recognition docs are COMPLETE; PV docs are
  PARTIAL in the usual hi/rw/yo-invalid form (all baselines likewise).
  Every recognition file read here carries its `recognition.complete`
  marker on dgx (verified by listing this pass, including the sources
  of the copied baselines on dgx2 below); the family analyzer's
  `missing` list is empty. No manual scoring, no generation repeated,
  no queue polling loops (two label reads around the setup, §Appendix).

Cross-copy hashes (SHA-256, identical at dgx2 source / local staging /
dgx scratch destination): PTACQ-S11 PT recognition
`3e1182ff4fbedb61c726d05f25e70851209a5748eb042b8fda1a5af335b1d6d7`,
PTFS0-S11 PT recognition
`dfa59ad074dd62b820cb87a991c01daf7cdb9d200d78fafc655120bdfea0f30b`
— each matching the values on record in trim2prop10p §0. The mirror
root (`/tmp/trim17pread20261218/nc1mirror/`) holds symlinks to the
deployed tree for the native dgx arms and the two verified copies
above, so the PT numbers are bit-identical to running them on dgx2.

Manifests hashed **in place** this pass (dgx): compressed trimmed pool
`staging-trim17p/replay_dees_trim17p.jsonl` (511 lines)
`12a3446de856a4b3e71418485cf479e9ec13f20ed58aa7667ec6dbf010fd4de1`,
trimmed PT donor `staging-trim4/pt_dose/R1.jsonl` (196 lines)
`42e17ef4e82f9b7573b8c7bba82e998ced912f40682ce591b6a2f3fb6eeebb18`,
full trimmed replay `staging-trim3/replay_dees_trim.jsonl`
`b745ae4ed6b7ebb653f7a4ac83975e8993350db413d28fe553b46f7e160cbd2a` —
each identical to the corresponding arm config's `manifests_sha256`
(§A1) and to the hashes recorded in trim17prep §3.

---

# A. SEQSTEP3TRIM17P-S11 — step-3, trimmed PT donor + prompt-aware 17% compressed trimmed replay (dgx, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S11 (parent sha `42ca04f8…`), λ_vel=1.0 recipe, PT donor
**trimmed** (identical manifest to SEQSTEP3TRIM2-S11), replay = the
prompt-aware compressed trimmed DE+ES+PV pool
(`staging-trim17p/replay_dees_trim17p.jsonl`). Contrasts: retention vs
step-2 parent SEQTRIM-S11; cumulative anti-ratchet anchor DEACQ-S11
(step-0) for DE per §53; PT vs §39 floor/FS0, vs PTACQ direct and vs
SEQSTEP3TRIM2-S11 (full trimmed pool); PV vs SEQTRIM parent (primary),
vs SEQSTEP3TRIM2-S11 and vs DEACQ-S11 (descriptive). Vs SEQSTEP3TRIM2-S11
the **only** config difference is the replay manifest/effective counts
(§A1) — a single-variable compression contrast on this chain.

## A1. Config verify (from `SEQSTEP3TRIM17P-S11/train/config.json`, this run)

| field | TRIM17P actual | simulated / predicted (trim17prep §3) | full-pool reference (SEQSTEP3TRIM2-S11) |
|---|---|---|---|
| parent | `SEQTRIM-S11/train/checkpoint_000500.pt`, EMA, sha **`42ca04f8e6ae…`** (full `42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f`, config-read) | `42ca04f8…` ✓ | identical ✓ |
| `replay_rows` (trainer-effective) | **481** | **481 ✓ exact** | 2824 |
| `replay_rows_by_language` | cs58 **de82** en56 **es41** hi48 it64 sw61 xh12 yo59 | targets hit exactly, incl. **de 82 / es 41** ✓ | cs340 de484 es241 … |
| pool file | `staging-trim17p/replay_dees_trim17p.jsonl`, **511 lines**, sha **`12a3446d…`** (hashed in place) | 511 rows, same sha ✓ | `staging-trim3/replay_dees_trim.jsonl` sha `b745ae4e…` |
| `dropped_prompt` | **[2, 0, 30, 0]** | **30 ✓ exact** at index 2 (simulated split de13/es9/it8 — §C) | [2, 0, 1, 0] |
| `donor_rows` / language | **194** / pt | trimmed donor ✓ | 194 / pt (identical) |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` (196 lines), sha **`42e17ef4…`** (hashed in place) | trimmed PT donor, same sha ✓ | identical file, same sha ✓ |
| `donor_seconds` | **2820.604** | identical to STEP3TRIM2 trimmed donor ✓ | 2820.604 |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | ✓ | identical ✓ |
| share / seed / steps | 0.25 / 11 / 500 | ✓ | identical ✓ |

So the trainer-config effective counts match the trim17prep simulation
**exactly** (481 effective; de 82, es 41; `dropped_prompt[2]` = 30 of
511 pool rows): the simulation validated against SEQSTEP3TRIM2-S11 in
trim17prep §2 is confirmed by a trainer run a second time, now at the
compressed size. Vs SEQSTEP3TRIM2-S11 only the replay manifest and its
effective counts differ (481 vs 2824 rows; donor manifest, parent,
recipe, seed, steps identical) — §§A2–A5's STEP3TRIM2 contrasts are the
compression treatment effect at step 3 on this single chain.
Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.01164 (TRIM17P) vs 0.00781 (TRIM parent)
— same λ, higher realised ratio on the smaller pool, the same pattern
as the PROP family (trim2prop10p §B1).

## A2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | TRIM17P mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps TRIM17P/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM (step-2 parent) | 0.0924 (0.0852) | 0.0857 (0.0820) | **+0.0067 [−0.0036, +0.0187]** | +0.0067 [−0.0036, +0.0188] | 2 / 5 |
| DE500 | vs DEACQ-S11 (step-0 anchor) | 0.0924 (0.0852) | 0.0835 (0.0790) | **+0.0089 [−0.0002, +0.0194]** | +0.0089 [−0.0002, +0.0193] | 2 / 3 |
| DE500 | vs SEQSTEP3TRIM2 (full pool, descriptive) | 0.0924 (0.0852) | 0.1185 (0.0865) | −0.0261 [−0.0908, +0.0112] | −0.0261 [−0.0902, +0.0112] | 2 / 7 |
| ES500 | vs SEQTRIM (step-2 parent) | 0.0933 (0.0914) | 0.0974 (0.0940) | **−0.0041 [−0.0128, +0.0040]** | −0.0041 [−0.0127, +0.0039] | 0 / 0 |
| ES500 | vs SEQSTEP3TRIM2 (full pool, descriptive) | 0.0933 (0.0914) | 0.0938 (0.0908) | −0.0005 [−0.0092, +0.0075] | −0.0005 [−0.0088, +0.0076] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: PASS on the preregistered mean-utterance
  gated form, thinly** — point +0.0067 ≤ +0.015, CI-upper +0.0187 ≤
  +0.020 (margin 0.0013; STIT +0.0188 agrees to 0.0001; sign p = 0.916).
  The cumulative step-0 anchor contrast also passes on the gated form,
  thinner still: +0.0089, CI-upper +0.0194 (margin 0.0006; STIT
  +0.0193). Both CIs straddle 0 — retention within bounds, not
  equivalence, and both margins are at the panel's generation-noise
  scale on this single seed.
- **ES retention vs parent: PASS** on the paired analog bound (point
  −0.0041, CI-upper +0.0040). **ES absolute level also passes both
  forms**: pooled 0.0914 / mean-utt 0.0933, both ≤ 0.095 (margins
  0.0036 / 0.0017) — unlike STEP3TRIM2-S23, where the absolute leg
  failed on both forms (trim2s23prop17 §A2).
- Vs the full trimmed pool, DE shows no compression cost on the pooled
  form (−0.0013 ∋ 0, §A2.1) and a nominal mean-utterance advantage
  (−0.0261) that is entirely the s11 STEP3TRIM2 loop unit (§A2.1);
  ES vs full pool is −0.0005 ∋ 0. DE caps 2/100 vs TRIM 5, DEACQ 3,
  STEP3TRIM2 7 — an item-count improvement, all v2 Type-A HIGH (§A5).

### A2.1 DE gate-form sensitivity (non-gating analogs) + the anomaly item

The gated mean-utterance form **stands as written** above. Per the
Neon Q3 companion (deanomaly / trim2s23prop17 §A2.1 conventions,
B=20,000, seed 20261218; `A/de_gate_sensitivity.csv`), pooled /
trimmed / winsorized / clipped forms are **labelled non-gating
analogs**, reported as sensitivity context only:

| contrast | form | point Δ | 95% CI | analog reading |
|---|---|---|---|---|
| vs SEQTRIM parent | **mean-utt (preregistered, gated)** | **+0.0067** | [−0.0037, +0.0188] | **PASS (gated)** |
| vs SEQTRIM parent | pooled (1016 vs 977 edits / 11918) | +0.0033 | [−0.0046, +0.0119] | pass-analog |
| vs SEQTRIM parent | trimmed 5% / winsorized 5% / clip@1.0 | +0.0023 / +0.0037 / +0.0067 | CI-up ≤ +0.0141 / +0.0188 | pass-analog |
| vs SEQTRIM parent | mean-utt excl. target (n=99, LOO) | +0.0053 | [−0.0046, +0.0171] | sensitivity only |
| vs DEACQ anchor | **mean-utt (preregistered, gated)** | **+0.0089** | [−0.0002, +0.0194] | **PASS (gated)** |
| vs DEACQ anchor | pooled | +0.0063 | [−0.0013, +0.0152] | pass-analog |
| vs DEACQ anchor | winsorized 5% / trimmed 5% | +0.0040 / +0.0032 | CI-up +0.0177 / +0.0108 | pass-analog |
| vs SEQSTEP3TRIM2 (descriptive) | pooled | −0.0013 | [−0.0135, +0.0106] | ∋ 0 |

Every form agrees in sign and passes its analog bound because there is
no outlier in the candidate panel: the s11 STEP3TRIM2 loop unit
`de__5283_4428_000564` (14 phones, PER 3.143) reads **PER 0.2143**
(3 edits, hyp 13 phones, 25 frames, not capped) in TRIM17P, vs 0.0714
in TRIM and 0.2143 in DEACQ; panel loop counts in the candidate are
**PER>1 units 0, hyp_len>2×ref_len units 0** (`A/de_anomaly_target.csv`,
MEASURED). The gated-form CIs from this sensitivity script agree with
the family analyzer's to ≤0.0002 (bootstrap seed/method only). The
non-gating analogs are not needed to rescue the leg — the gated form
passes on its own — and they change no verdict either way.

## A3. PT acquisition (vs floor/FS0, vs direct, vs full trimmed pool)

TRIM17P PT500: pooled PER **0.2332**, mean-utterance **0.2320**, caps
**0/100**, valid, COMPLETE. References measured here on native /
hash-verified copy files: SEQSTEP3TRIM2-S11 (full pool) pooled 0.2354 /
mean-utt 0.2355, caps 0; PTACQ-S11 direct pooled 0.2255 / mean-utt
0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640, caps
3; real-speech floor **0.223–0.229** from §39's statement (underlying
receipt not re-derived here — NOT verified beyond §39; PTACQ's measured
0.2255 on the same panel is corroboration, not the floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps TRIM17P/ref |
|---|---|---|---|
| vs SEQSTEP3TRIM2 (full pool, single-variable compression) | **−0.0035 [−0.0148, +0.0084]** | −0.0035 [−0.0150, +0.0081] | 0 / 0 |
| vs PTACQ11 direct reference | **+0.0052 [−0.0084, +0.0187]** | +0.0052 [−0.0086, +0.0191] | 0 / 1 |
| vs PTFS0 control | **−0.1320 [−0.1510, −0.1128]** | −0.1320 [−0.1520, −0.1126] | 0 / 3 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2320 ≤ 0.223+0.05 = 0.273 (margin 0.041; pooled margin
  0.040). Paired vs FS0 CI entirely below 0 (−0.1320) ✓. Caps 0/100.
- **Compression costs no measurable PT PER:** the single-variable
  contrast vs the full trimmed pool is −0.0035 with CI ∋ 0 (benefit/
  harm of compression bounded by [−0.0148, +0.0084] — a
  small-difference statement, not equivalence), and vs PTACQ direct
  +0.0052 ∋ 0. PT acquisition to direct level is retained in point
  terms on a 481-row replay pool, with 0 caps in both trimmed arms.

## A4. PV panel vs parent, vs full pool, vs anchor (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid TRIM17P/base | caps all TRIM17P/base |
|---|---|---|---|---|
| vs SEQTRIM-S11 (step-2 parent, valid 0) | **+0.0107**, CI-up **+0.0239** [−0.0026, +0.0239] | +0.0107 [−0.0033, +0.0246] | **1 / 0** | 3 / 5 |
| vs SEQSTEP3TRIM2 (full pool, valid 3, descriptive) | +0.0107, CI-up +0.0217 [−0.0001, +0.0217] | +0.0107 [−0.0006, +0.0226] | 1 / 3 | 3 / 12 |
| vs DEACQ-S11 (step-0, valid 1, descriptive) | +0.0143, CI-up +0.0267 [+0.0018, +0.0267] | +0.0143 [+0.0015, +0.0271] | 1 / 1 | 3 / 8 |

Per-language valid Δ vs TRIM (12 units each, own boot): cs +0.0111,
en +0.0070, it +0.0118, sw −0.0202, xh **+0.0437 [CI excludes 0]**;
STIT xh +0.0437 [+0.0094, +0.0780], sign p = 0.0215 — the only
per-language interval excluding 0, and the largest single contributor
to the macro point (+0.0087 of the +0.0107 macro Δ). The other four
valid languages net +0.0019 of macro point (three nominally positive,
sw negative). Reading (MEASURED):

- **PV macro PER vs parent: FAIL on the bound form.** CI-upper
  +0.0239 (own stratified) / +0.0246 (STIT pooled-valid) exceeds
  +0.020 by 0.0039 / 0.0046, both bootstraps agreeing; the point
  (+0.0107 ≤ +0.015-form) is inside, the CI-upper is not. This is the
  primary PV contrast (candidate vs immediate parent), so the PV leg
  fails as written. Descriptively, the same breach appears vs the full
  trimmed pool (CI-up +0.0217 own / +0.0226 STIT, CI just including 0
  at its low end) and vs the step-0 anchor (+0.0267 / +0.0271) — i.e.
  on this chain the compressed pool's PV level sits nominally
  +0.011 above the full trimmed pool's (which was at parent parity,
  −0.0001 CI-up +0.0099, in trim2prop10p §A4). No superiority or
  cost-magnitude claim is made from the descriptive contrast (its CI
  ∋ 0); the gating statement is the vs-parent breach.
- **Caps: PASS on every form** (§A4.1 for the per-seed split). Pooled
  over the preserve's two generation seeds, valid caps **1** (it 1/24
  items) vs TRIM parent 0, STEP3TRIM2 3, DEACQ 1 — at/under the ≤3
  form with margin 2, and below the full pool's count on this chain.

### A4.1 PV caps by generation seed (preserve seeds 11+29)

Preserve PV500 items carry generation seeds 11 and 29 (94 items/seed:
60 valid + 34 invalid; item sets and ordered lists identical across
seeds within every arm — MEASURED, `A/pvseed_trim17p.json`; valid
languages = {cs,en,it,sw,xh} in all four sources; condition
`upb_true_cfg2` throughout). Per-seed valid caps, following
multiseedread's canonical split (MEASURED; `A/pv_per_seed_arm.csv`):

| arm | seed 11 valid caps | seed 29 valid caps | pooled (11+29) | seed-11 caps by lang | seed-29 caps by lang |
|---|---|---|---|---|---|
| **SEQSTEP3TRIM17P-S11 (candidate)** | **1/60** | **0/60** | **1/120** | it 1 | — |
| SEQTRIM-S11 (parent) | 0/60 | 0/60 | 0/120 | — | — |
| SEQSTEP3TRIM2-S11 (full pool) | 0/60 | **3/60** | 3/120 | — | en 2, xh 1 |
| DEACQ-S11 (anchor) | 1/60 | 0/60 | 1/120 | it 1 | — |

Candidate detail: the single valid cap is `it__6379_5411_000051` at
generation **seed 11** (PER 0.371, 240 frames — §A5 MEDIUM-quality
Type-A); no valid item caps at seed 29, and no valid item caps at both
seeds. Exact McNemar seed11-vs-29 on valid caps (candidate): 1 vs 0
discordant, p = 1.0 — no seed effect resolvable at these counts
(`A/pvseed_trim17p.json`). Pooled valid rate 1/120 = 0.83%, Wilson
95% CI [0.15%, 4.57%] (precision summary only; items×seeds are not
independent draws, per multiseedread's caveat). Per-seed PER macros
were validated exactly against each file's `by_condition_language`
pooled-seed PER (max abs diff **0.0** over all arm×language cells,
`A/pv_per_validation.csv`); per-seed macros (descriptive; candidate
0.2425@11 / 0.2459@29 vs TRIM 0.2438@11 / 0.2252@29) are not gated
here — no per-seed paired PER test was tasked or run.

**Caps verdict, both forms:** the historical pooled form (≤3 valid
caps over the preserve) passes at 1, and the per-seed form the tasking
invokes ("≤3 seed29-form"; cf. multiseedread form A, max ≤3 per seed)
also passes — seed 29 = **0** (margin 3 under the bound) and seed 11 =
1. Contrast STEP3TRIM2-S11's 0@11 + 3@29: at the bound on seed 29.
On this arm the caps leg is not the binding constraint at step 3
under either counting convention; the binding leg is PV macro PER.

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as trim2prop10p §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x) →
`identity_calib.py apply --one-vs-rest`, both calibrations). Recall
only is gated at n=226 ç (x FA at n=70 reported as counts, no verdict,
per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM17P** | real −3.8497 | **224/226** | **0.9912 PASS** | 2/70 |
| **TRIM17P** | codec −3.7168 | **224/226** | **0.9912 PASS** | 1/70 |
| SEQSTEP3TRIM2-S11 (reference, trim2prop10p §A5) | real / codec | 225/226, 225/226 | 0.9956 | 1/70, 0/70 |

**ç recall PASS (≥0.95) under both rules**, two tokens under the full
denominator — the acquired ich-Laut survives three steps on the
compressed trimmed pool. (The §A2.1 anomaly item reads PER 0.2143 in
this arm with no loop units panel-wide, so the recall leg is not
carried by that unit either way; it is a selected-token measurement.)

Type-A (`A/caps.csv`, v2 rule): TRIM17P DE caps **2/2** v2 Type-A
`A_silent` HIGH (trails 7.2/10.0 s, PERs 0.082/0.070; the
`de__5424_10388_000117` item is B under v1 and rescued to A by the v2
tail rule, exactly as in prior readouts); PT 0 caps; PV valid cap
**1/1** v2 Type-A `A_silent` MEDIUM-quality (it PER 0.371, trail
6.9 s — counted in the ≤3-form total, not in HIGH evidence);
invalid-language PV caps (rw 1 v2 Type-A LOW by language-validity,
yo 1 v2 B `incomplete_scattered` LOW). References re-classified here:
SEQSTEP3TRIM2 PV valid caps 3/3 v2 Type-A (2 HIGH en + 1 MEDIUM xh
PER 0.400), TRIM DE caps 5/5 v2 Type-A HIGH — compression changes the
cap *count*, not the cap *type* (silent-after-completion EOS-margin
failures throughout).

## A6. Verdict — does the compressed trimmed pool hold at step 3?

| §49/§37-analog quantity | result | bound | verdict |
|---|---|---|---|
| DE retention vs SEQTRIM parent (gated mean-utt form) | +0.0067, CI-up +0.0187 (STIT +0.0188) | point ≤+0.015, CI-up ≤+0.020 | **PASS (thin, margin 0.0013)** |
| DE cumulative vs DEACQ anchor (gated form) | +0.0089, CI-up +0.0194 (STIT +0.0193) | same analog | **PASS (thin, margin 0.0006)** |
| DE pooled/winsorized analogs (non-gating) | pooled +0.0033 CI-up +0.0119; wins5 +0.0037 CI-up +0.0141 | analog form | pass-analog (context only) |
| ES retention vs SEQTRIM parent | −0.0041, CI-up +0.0040 | same analog | **PASS** |
| ES absolute PER | pooled 0.0914 / mean 0.0933 | ≤0.095 both forms | **PASS (both forms)** |
| PT acquisition | 0.2320 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1320 CI<0 ✓; vs full pool −0.0035 ∋0; vs PTACQ +0.0052 ∋0 | §39 gate form | **PASS** (caps 0) |
| PV macro vs SEQTRIM parent | +0.0107, CI-up +0.0239 (STIT +0.0246) | CI-up ≤ +0.020 | **FAIL by 0.0039 (own) / 0.0046 (STIT)** |
| PV caps valid-only, pooled (seeds 11+29) | **1** (TRIM 0; full pool 3; anchor 1) | ≤3 | **PASS** |
| PV caps valid-only, per generation seed | **1@11 + 0@29** (full pool 0@11 + 3@29) | ≤3 per seed (seed29-form) | **PASS both seeds** |
| ç recall (DE500) | 224/226 both rules | ≥0.95 | **PASS** |

**Answer: no — not as a package. The compressed pool holds DE, ES, PT,
ç and PV caps at step 3, and fails the PV macro PER leg.** The PT donor
is trimmed and the replay pool is compressed to 481 effective rows
(exactly as simulated, §A1); on this single-variable chain the
481-row pool (vs the full trimmed pool's 2824) retains DE on the
gated form (thin margins on both the parent and the step-0 anchor
contrasts, no loop unit anywhere in the DE panel — the STEP3TRIM2 s11
loop does not recur), retains ES paired and absolute, acquires PT to
direct level with 0 caps at no measurable PER cost vs the full pool
(−0.0035 ∋ 0), keeps ç at 224/226 under both rules, and posts the
lowest step-3 PV cap count of the lineage (1 pooled; 1@11 + 0@29 per
seed, vs the full pool's 3 pooled / 3@29). The failing leg is general
PV PER: macro Δ vs parent +0.0107 with CI-upper +0.0239/+0.0246 —
breaching +0.020 where the full trimmed pool sat at parent parity
(−0.0001, CI-up +0.0099) on the same panel. Evidence class: MEASURED
paired contrasts on this single s11 chain (own bootstrap 20,000;
STIT cross-check 10,000 agreeing to ≤0.0007 on every gated CI).
Scope: (i) the PV breach margin (0.004) and the DE pass margins
(0.0013/0.0006) are all at single-seed generation-noise scale — the
form verdicts stand as written in both directions, and no
seed-general claim for either leg follows from one chain (no s23
readout of this arm exists in this pass); (ii) the PV failure is
xh-led (+0.0437, the only per-language CI excluding 0) with cs/en/it
nominally positive and sw negative — a broad small degradation, not a
single-item artifact, and not a caps artifact (the one valid cap is
an it item at PER 0.371); (iii) every parity statement is
within-bounds retention (CIs straddle 0), equivalence established
nowhere; (iv) §39 nasal-cell block and §49 diagnostic label unchanged
— no promotion follows from this readout, and on the PV macro leg the
form gate fails in any case.

---

# C. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** two label-only reads (§0); `recognition.complete`
  markers verified present this pass for every native file read and
  for the dgx2 sources of the copied PT baselines. Checkpoint hashes
  beyond config parentage not re-verified (parent shas read from each
  arm's config: TRIM17P/TRIM-parent `42ca04f8…`, TRIM's own parent
  `540bfcdb…`). PV recognition docs' PARTIAL status is the usual
  hi/rw/yo-invalid form, identical in all arms read.
- **Single s11 chain.** No seed-23 replication of this arm was read in
  this pass (a SEQSTEP3TRIM17P-23 chain was RUNNING on dgx at the
  §0 read; it is outside this readout's scope and was not touched).
  Every parity statement is retention *within the §37/§53 bounds*;
  CIs straddle 0 wherever parity is claimed and equivalence is
  established nowhere. The DE pass margins (0.0013 vs parent, 0.0006
  vs anchor) and the PV macro breach margin (0.0039) are all
  single-seed, single-panel quantities.
- **DE gated leg stands as written.** The mean-utterance form passes
  (thinly) on both bootstraps; pooled/winsorized/trimmed analogs and
  the leave-one-out row are labelled non-gating sensitivity context
  per the Neon Q3 companion and rescue/change nothing. The anomaly
  item and panel loop counts are MEASURED (item PER 0.2143, zero loop
  units); no attribution of the STEP3TRIM2 s11 loop to any recipe
  element is made from this readout.
- **PV caps counting conventions are stated, not conflated.** The
  historical form in this readout family counts pooled preserve items
  (both generation seeds): candidate 1. The per-seed form (§A4.1)
  counts within each seed of 60 valid items: candidate 1@11 + 0@29.
  The candidate passes both (≤3); adopting either convention
  retroactively for other checkpoints is not done here. Pooled
  Wilson intervals treat items×seeds as independent and are precision
  summaries only.
- **ç legs:** eval100 recall only (296 tokens: 226 ç read = selected;
  recall 224/226 under both calibrations); x FA counts at n=70 carry
  no verdict by design (cxreview). EXP-scale FA cells were not run on
  these generations. The deployed `identity_calib.py` copy used for
  apply (worker `~/upb/experiments/r9/next/`, sha `4a9628a7…`,
  verified this pass) matches the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (rw/yo/hi) are LOW-quality/INCONCLUSIVE
  everywhere. The candidate's single PV valid cap is MEDIUM-quality
  (it, PER 0.371) — counted in the ≤3-form totals, not in HIGH
  evidence. Per-seed PV macro PERs in §A4.1 are descriptive (no
  per-seed paired PER inference was tasked or run); the pooled-seed
  PER recomputation validates exactly (max diff 0.0).
- **Pool prompt-drops:** per-row drop lists are not exported by the
  trainer. The total `dropped_prompt[2]` = 30 and the per-language
  effective counts match the trim17prep simulation exactly; the
  per-language drop split (de13/es9/it8) is the simulation's, carried
  by the pool file's hash identity with the prep pool (§0), not a
  trainer-exported per-row record this pass.
- **PT floor** 0.223–0.229 taken from §39's statement; its underlying
  real-speech receipt was not located/re-derived here (measured
  PTACQ11 pooled 0.2255 on the same panel is corroboration, not the
  floor).
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed 20261217
  (sequential over pairs, as in every prior readout of this family);
  STIT cross-check 10,000 reps (paired_recognition default); DE
  gate-sensitivity 20,000 reps, seed 20261218 (deanomaly conventions).
  Gated DE/PV forms agree to ≤0.0007 between the two bootstraps.
- `pv_caps_by_seed.py` and `de_gate_sensitivity.py` (adapted) are new
  this pass and have no independent second-model review — status
  PROVISIONAL like the rest of this readout. Worker scratch
  `/tmp/trim17pread20261218/` on dgx (scripts, mirror, token extracts
  `gen_*.jsonl` / `genpanel_*.jsonl`) left in place for
  reproducibility; nothing outside scratch + this dir was written. No
  commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh`
# after `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/trim17pread20261218/` (scripts + cx chain copies from
this repo, SHA-256 verified identical to local: `analyze_trim17pread.py
8d3da8d1…` (verbatim trim2prop10p copy), `caps_typea.py 63ccd0a7…`,
`make_panels.py d34fd0b2…`, `contrast_export.py 8c029a0b…`,
`calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`,
`spec_dgx.json 293f6dfc…`, `spec_caps_dgx.json 081344fe…`,
`de_gate_sensitivity.py 5a723478…` (adapted this pass),
`pv_caps_by_seed.py 05d706ea…` (new this pass); deployed
`identity_calib.py 4a9628a7…` and `paired_recognition.py d34bebee…`
verified on dgx this pass). Cross-worker copies (§0) hash-verified at
all three points (dgx2 source / local staging / dgx scratch).
Manifests hashed in place (§0). Queue labels read at ~00:06Z and
~00:11Z on 2026-12-19 (§0); no manual scoring. Outputs were fetched
and split per arm locally by `organize_outputs.py` (row filters only;
`A/summary.json` is a mechanical copy of the worker summary).

```
# dgx (single arm): paired readout + DE gate sensitivity + PV caps by seed
#   + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh analyze_trim17pread.py spec_dgx.json nc1mirror out
~/fable-upb-staging/cpu.sh de_gate_sensitivity.py nc1mirror out/de_gate_trim17p
~/fable-upb-staging/cpu.sh pv_caps_by_seed.py nc1mirror out/pvseed_trim17p
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit_dgx.json \
  t17DE_vs_trim=... t17DE_vs_deacq=... t17DE_vs_s3trim2=... \
  t17ES_vs_trim=... t17ES_vs_s3trim2=... \
  t17PT_vs_s3trim2=... t17PT_vs_ptacq=... t17PT_vs_ptfs0=... \
  t17PV_vs_trim=... t17PV_vs_s3trim2=... t17PV_vs_deacq=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json --nc1 nc1mirror --out caps_dgx_full.csv
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQSTEP3TRIM17P-S11DE-EMA/gen_de500/wav genpanel_de500_trim17p.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim17p.jsonl gen_de500_trim17p.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim17p_s11 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_trim17p.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_trim17p_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  trim17p_s11=/tmp/trim17pread20261218/gen_de500_trim17p.jsonl --one-vs-rest
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
