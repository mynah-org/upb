# SEQTRIM-S23 + SEQPROP25L0-S11 paired readouts — CPU only (2026-12-18)

Two paired readouts in one CPU-only pass, mirroring
`reviews/20261218_trimprop/REPORT.md` §A (SEQTRIM) and §B (SEQPROP25R).
No GPU job queued; no queue entry created or modified; no manual scoring
(every recognition file used here was produced by a PASS queue entry and
read here — §0). All analysis Python ran on the workers via
`~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only
(`/tmp/trim23l020261218/` on dgx and dgx2; left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified
identical to the local copies (§Appendix). Cross-worker baseline copies
(dgx2→dgx for A S23C; dgx→dgx2 for B parent) were hash-verified identical
at source, locally, and at destination (§0). Native arms were read in
place through symlinks in a scratch mirror at identical relative paths.
Deliverables in this dir: this report; scripts `analyze_trim23l0.py`
(verbatim copy of `reviews/20261218_trimprop/analyze_trimprop.py`),
`caps_typea.py` (verbatim copy), `make_panels.py`, `contrast_export.py`,
`calib_de_cx.json`, `calib_codec_de_cx.json`, `spec_*.json`; per-arm
outputs under `A/` (SEQTRIM-S23) and `B/` (SEQPROP25L0-S11):
`summary.json`, `unpaired.csv`, `paired_de.csv`, `paired_es.csv`,
`paired_pv.csv`, telemetry, STIT cross-checks, caps CSVs, ç apply JSONs
and gen summaries. `B/caps_dgx2.csv` additionally carries the
dgx2-native SEQDIST-S23C reference rows used in §A5 (the S23C wavs live
on dgx2; its recognition copies on dgx have no wavs).

**Status: PROVISIONAL.** A is the §54 seed-23 confirmation of the s11
SEQTRIM screen (trimprop §A) under the §37 gate form; B is the §55
anchors-off control at the compressed (25%) pool, read against the §53
endpoint form and the full-pool SEQREPLAYC attribution (step3s11 §B).
λ1-family baselines: A-vs-S23C is **not** a trimming-only contrast
(§A1 — S23C is DE-excluded); B-vs-PROP25R **is** the single-variable
anchors contrast (vel+eos bundle, §B1).

## 0. Scoring state + cross-copy hashes

Queue states read label-only from each worker's
`~/upb-runtime/queues/standalone.json`:

- **SEQTRIM-S23 (dgx): all 7 entries PASS**
  (`SA-E1-DGX-SEQTRIM23-{TRAIN,DE500-GEN,DE500-SCORE,E500-GEN,E500-SCORE,PV500-GEN,PV500-SCORE}`,
  TRAIN 19:49:53Z … PV-SCORE 20:07:35Z, 2026-12-18 UTC).
- **SEQPROP25L0-S11 (dgx2): all 7 entries PASS**
  (`SA-E1-DGX2-SEQPROP25L0-11-{…same suffixes}`, TRAIN 20:10:59Z …
  PV-SCORE 20:28:35Z).
- Baselines on dgx2: **SEQDIST-S23C and SEQPROP25R-S11 chains
  all 7 entries PASS each** (queue-read).
- Parents: every recognition file read here carries its
  `recognition.complete` marker (DE/ES COMPLETE, PV PARTIAL — hi/rw/yo
  invalid in every arm, as in every readout of this family). DEACQ-S11
  file hashes match prior readouts exactly (DE `139f76f9…`, PV
  `7abe6287…`). DEACQ-S23 hashes match the cleanarms readout exactly
  (DE `676f0a0d…`, PV `1bdb701d…`); its PV queue entries are PASS, but
  its DE E500 queue labels read GEN INCONCLUSIVE / SCORE BLOCKED in the
  standalone queue despite the complete recognition file — flagged here
  as a provenance-label anomaly (NOT-verified, §D); the baseline numbers
  are bit-identical to those used in `reviews/20261217_cleanarms/`.

Cross-copy hashes (SHA-256, identical at source / local staging /
destination): dgx2→dgx S23C DE `c635f3b9…`, ES `d8a6fc59…`, PV
`5f94c801…`, config `b4407420…`, telemetry `60d0b32a…`;
dgx→dgx2 DEACQ-S11 DE `139f76f9…`, PV `7abe6287…`, config `f286a2cd…`.
Manifests hashed **in place** this pass: trimmed replay
`0ea6b94f…` (2824 lines) and trimmed ES donor `c047bd4d…` (241 lines)
on dgx; PROP25 pool `49b52473…` (647 lines) on dgx2 — each identical to
the corresponding arm config's `manifests_sha256` (§A1/§B1).

---

# A. SEQTRIM-S23 — trimmed step-2, seed-23 confirmation (dgx, §54)

Arm: SEQQDEREPLAY λ=1 recipe (parent DEACQ-S23@500 EMA, ES donor share
0.25, 500 steps, seed 23) with §44-trimmed donor+replay manifests — the
exact s11 SEQTRIM arm (trimprop §A) at seed 23. Contrasts per tasking:
vs DEACQ-S23 parent (dgx gens) and vs SEQDIST-S23C (dgx2, copied above).

## A1. Config verify (from `SEQTRIM-S23/train/config.json`, this run)

| field | TRIM23 actual | expected (tasking) | S23C reference |
|---|---|---|---|
| parent | DEACQ-S23@500 EMA sha `657efc17…` | DEACQ-S23 ✓ | identical ✓ |
| `anchor_vel_weight` (λ) | **1.0** | 1.0 ✓ | 1.0 |
| `anchor_vel_null_prob` / `anchor_eos_weight` / `anchor_z_weight` | 0.0 / 0.01 / 0.0 | ✓ | identical |
| `donor_share` / `seed` / `steps` | 0.25 / 23 / 500 | ✓ | identical |
| `replay_rows` (trainer-effective) | **2583** | 2583 (s11 TRIM value) ✓ | 2099 |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, hi 284, it 373, sw 360, xh 70, yo 345 | de present ✓ | de **absent** (DE-excluded; sum 2099) |
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de` (de included) | ✓ | `en,it,hi,xh,yo,sw,cs` (no de) |
| `donor_rows` / `donor_language` | 241 / es | ✓ | identical counts |
| replay manifest | `staging-trim2/replay_trim.jsonl` sha **`0ea6b94f…`** (2824 lines, hashed in place) | `0ea6b94f` ✓ | `seqrep_replay/replay_mixed.jsonl` sha `ebbbd45f…` |
| donor manifest | `staging-trim2/es_dose/R1.jsonl` sha **`c047bd4d…`** (241 lines, hashed in place) | `c047bd4d` ✓ | `exp/s1/es_dose/R1.jsonl` sha `849d1c47…` |
| `dropped_prompt` | [0, 0, 1, 0] | small ✓ | identical vector |

Coordinator's exposure_contract PASS is corroborated: de replay rows
present (484) and effective in TRIM23. **Bundle caveat (binding for
§A2):** TRIM23 − S23C is *not* trimming-only. It bundles three
differences — (i) trimmed replay+donor manifests vs untrimmed,
(ii) DE-included replay (2583 rows, de 484) vs DE-excluded (2099 rows),
(iii) trimmed donor seconds 3428.9 vs untrimmed 3520.8 (same 241 rows).
At s11 the trimming-only comparator existed (SEQTRIM vs the DE-included
untrimmed λ1 `SEQDEREPLAY-S11`, trimprop §A2); no DE-included untrimmed
λ1 contrast at s23 was run in this readout, so the trimming-only effect
at s23 is **not estimated here** (§A6). Telemetry (context, MEASURED):
late (step ≥50) median `anchor_vel_weighted_ratio` 0.0090 (TRIM23) vs
0.0096 (S23C) — same aggregate anchor dose class.

## A2. DE retention: vs parent AND vs S23C

| panel | TRIM23 pooled / mean-utt PER | baseline pooled / mean-utt | paired Δ 95% CI (own boot, 20000) | STIT tool CI | caps TRIM23/base |
|---|---|---|---|---|---|
| DE500 vs parent DEACQ-S23 | 0.0811 / 0.0838 | 0.0822 / 0.0866 | **−0.0028 [−0.0107, +0.0049]** | −0.0028 [−0.0108, +0.0050] | 4 / 3 |
| DE500 vs S23C (bundle, §A1) | 0.0811 / 0.0838 | 0.0958 / 0.0981 | **−0.0143 [−0.0222, −0.0062]** | −0.0143 [−0.0221, −0.0060] | 4 / 5 |

Units 100, coverage 1.000 throughout; W/T/B vs parent 42/13/45; vs S23C
66/8/26. Reading (MEASURED):
- **Vs parent: PASS under §37** (point ≤ +0.015 and CI-upper ≤ +0.020):
  point −0.0028, CI-upper +0.0049 (margins 0.0178 / 0.0151). DE retention
  intact on this panel/seed; CI straddles 0 (parity-within-noise, not
  proven equivalence; STIT sign p 0.83).
- **Vs S23C: TRIM23 removes the clean-s23 DE residual.** S23C vs its
  parent is the cleanarms MEASURED +0.0115 [+0.0033, +0.0191]
  (DE-excluded replay); TRIM23 sits at −0.0028 vs the same parent, and
  the direct paired contrast is −0.0143 with the whole CI below 0
  (STIT sign p 3.7e-05). Per §A1 this improvement is the
  (trimming + DE-replay-inclusion) bundle measured against the
  DE-excluded clean arm — consistent with the s11 decomposition in
  which DE-inclusion in replay (not pool identity) carried the gain
  (cleanarms §2, step3s11 §B). It must not be quoted as a
  trimming-only effect at s23.
- DE caps 4/100 vs parent 3, S23C 5 — item-count level (§A5).

## A3. ES acquisition (absolute leg + paired vs S23C)

| arm | ES pooled PER | ES mean-utt PER | caps |
|---|---|---|---|
| TRIM23 | **0.0948** | 0.0966 | 0/100 |
| S23C | 0.0874 | 0.0915 | 0/100 |

Paired TRIM23−S23C: **+0.0051 [−0.0026, +0.0131]** (own boot; STIT
+0.0051 [−0.0024, +0.0130] agrees), 42/14/44 better/tied/worse,
coverage 1.000, caps 0 vs 0. Reading (MEASURED): §37's ES leg is
"ES PER ≤ 0.095". On the pooled-PER form used for every prior ES
reading in this family (trimprop §A3 verified the form: the quoted
SEQDIST-S11 0.0883 is its pooled `per`), TRIM23 **passes by 0.0002** —
a sub-1-token-scale margin. On the mean-utterance form it reads 0.0966,
i.e. **fails by 0.0016**. This is exactly the s11 sensitivity pattern
(s11 TRIM: pooled 0.0940 PASS by 0.0010 / mean-utt 0.0974 fail by
0.0024): the leg is metric-sensitive at the margin in both seeds, and
is reported as such (§A6). The paired ΔCI vs S23C straddles 0, so
neither trimming nor the bundle measurably degrades ES acquisition
beyond S23C's 0.0874.

## A4. PV panel vs parent and vs S23C (macro + caps)

| contrast | macro Δ (own stratified boot) | STIT pooled-valid | caps valid-only TRIM23/base | caps all-lang TRIM23/base |
|---|---|---|---|---|
| vs parent DEACQ-S23 | **−0.0043**, CI-upper **+0.0083** [−0.0175, +0.0083] | −0.0043 [−0.0177, +0.0086] | **2 / 0** | 13 / 12 |
| vs S23C | **+0.0007**, CI-upper **+0.0131** [−0.0119, +0.0131] | +0.0007 [−0.0125, +0.0132] | **2 / 4** | 13 / 14 |

Per-language valid Δ vs parent (12 units each, all CIs straddle 0):
cs +0.0124, en −0.0135, it −0.0012, sw −0.0004, xh −0.0189. Vs S23C:
cs +0.0123, en −0.0084, it +0.0033, sw +0.0089, xh −0.0125.
Reading (MEASURED):
- **PV macro: PASS vs parent** (CI-upper +0.0083 ≤ +0.020, margin
  0.0117) and PASS-form vs S23C (CI-upper +0.0131; Δ ≈ 0).
- **Caps: valid-only 2 — passes the §37 ≤3 gate** (parent 0, S23C 4;
  tasking's "caps valid 4" for S23C verifies exactly). TRIM23's two
  valid caps are it 1 + xh 1 (§A5, v2 Type-A HIGH). All-lang caps 13
  (yo 10, rw 1 invalid) vs parent 12, S23C 14. Vs s11 TRIM's valid-only
  0 the s23 count is nominally worse (+2 items) but stays inside the
  bound; vs the s23 clean comparator it is fewer (2 vs 4).

## A5. ç recall on DE500 wavs (existing wavs, cxreview chain) + Type-A caps

Chain identical to trimprop §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` → `identity_calib.py apply
--one-vs-rest`, both calibrations; exporter coverage 296/296 tokens,
226 ç + 70 x read in TRIM23). Recall only is gated at n=226 ç (x FA at
n=70 reported as counts, no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / selected | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM23** | real −3.8497 | **225/226** | **0.9956 PASS** | 3/70 |
| **TRIM23** | codec −3.7168 | **225/226** | **0.9956 PASS** | 2/70 |
| S23C (reference, cleanarms §2) | real / codec | 217/226, 217/226 | 0.9602 | 6/70, 3/70 |

**ç recall PASS (≥0.95) under both rules, one token under the full
denominator** — the acquired ich-Laut is retained at selected-token
precision at seed 23 (s11 TRIM was 226/226 both rules). Nominally above
S23C's 217/226 under both rules (bundle contrast, §A1; no paired
token-level test run here).

Type-A check (`caps_typea.py`, triage v2 rule verbatim; continuous
metrics in `A/caps_dgx.csv`, S23C rows in `B/caps_dgx2.csv` from its
native dgx2 run): TRIM23 DE caps **4/4 v2 Type A** (all `A_silent`,
trails 6.5–10.5 s, HIGH evidence) — separable late-EOS, text complete.
TRIM23 PV valid caps **2/2 v2 Type A HIGH** (`A_silent`, trails 12.7 /
15.0 s). TRIM23 PV invalid-language caps (yo 10, rw 1): v2 A/B LOW —
**INCONCLUSIVE** (recogniser uncalibrated), excluded from the claim.
References re-classified here: parent23 DE 3/3 v2 Type-A HIGH; S23C DE
5/5 v2 Type-A HIGH (trails 7.1–10.9 s) and S23C PV valid caps 4 v2
Type-A (3 HIGH + 1 LOW-quality xh item, PER 0.625). Trimming did not
change the cap *type* — remaining caps are still silent-after-completion
EOS-margin failures.

## A6. Verdict vs §37 (incl. caps clause) + seed replication vs s11

| §37 quantity | s23 result (this readout) | bound | verdict |
|---|---|---|---|
| DE retention ΔPER vs parent | −0.0028 [−0.0107, +0.0049] | point ≤+0.015, CI-up ≤+0.020 | **PASS** |
| ç recall / x FA (QUOTABLE cell) | recall 225/226 both rules; x 3/70 real, 2/70 codec (counts only; EXP-scale cell not run on TRIM23 gens) | recall ≥0.95 | **PASS (recall leg)** |
| ES PER | pooled 0.0948 ≤0.095 (mean-utt 0.0966) | ≤0.095 | **PASS on pooled form (margin 0.0002); FAIL on mean-utt form — metric-sensitive** |
| PV macro Δ vs parent | −0.0043, CI-up +0.0083 | CI-up ≤+0.020 | **PASS** |
| PV caps valid-only | **2** (parent 0, S23C 4) | ≤3 | **PASS** |
| Bundle vs S23C (not trimming-only) | DE −0.0143 CI<0; ES +0.0051 CI∋0; PV caps 2 vs 4 | — | **Clean-s23 DE residual (+0.0115) removed; trimming-only effect NOT estimated at s23** |

**Overall §37 (s23): PASS** on the family's established pooled-ES form,
with the ES margin (0.0002 pooled; mean-utt 0.0966 would fail) stated
plainly as the one soft leg. Evidence class: MEASURED on this single
s23 chain.

**Seed-replication verdict vs SEQTRIM-S11 (trimprop §A): REPLICATES on
the §37 form.** Every leg takes the same verdict in both seeds:

| quantity | s11 TRIM (trimprop §A) | s23 TRIM23 (this readout) | same verdict? |
|---|---|---|---|
| DE Δ vs parent | +0.0022, CI-up +0.0110 | −0.0028, CI-up +0.0049 | YES — PASS both |
| ES pooled / mean-utt | 0.0940 / 0.0974 | 0.0948 / 0.0966 | YES — pooled PASS, mean-utt FAIL, both seeds |
| PV macro CI-up vs parent | +0.0146 | +0.0083 | YES — PASS both |
| PV caps valid-only | **0** (λ1 5) | **2** (parent 0, S23C 4) | YES — ≤3 both seeds (0→2 nominal worsening) |
| ç recall (DE500) | 226/226 both rules | 225/226 both rules | YES — PASS both |

Scope limits: (i) the replication is of the SEQTRIM arm's §37 screen
vs parent in both seeds; the s11 *trimming-vs-λ1* isolation (DE Δ
+0.0027 CI∋0, PV caps 5→0 vs λ1) does **not** have an s23 counterpart
here because the prescribed s23 comparator S23C is DE-excluded
(§A1) — a trimming-only s23 effect remains unestimated, and the s23
vs-S23C DE improvement (−0.0143) must not be attributed to trimming
alone; (ii) equivalence to parent is NOT established anywhere (CIs
straddle 0; retention is *within bounds*); (iii) the ç FA leg at
EXP scale was not run on TRIM23 generations (eval100 recall only, as
in s11); (iv) DE caps 4/100 are real item-level Type-A costs inside
clean PER numbers; (v) the ES pooled margin is thinner at s23
(0.0002 vs 0.0010) — the pooled-vs-mean-utt sensitivity is now a
two-seed measured property of this arm family, not a one-seed artefact.

---

# B. SEQPROP25L0-S11 — PROP25 pool, anchors OFF (dgx2, §55)

Arm: exact SEQPROP25R recipe (§53 screen 1, trimprop §B) with the
velocity+eos anchors **off**, on the identical deterministic 25%
proportional pool. Primary contrast per tasking: L0 − PROP25R at the
compressed pool = the marginal contribution of the anchoring bundle
under compression; parent contrast for the §37/§53 endpoint form
(§53: DE Δ CI-upper ≤ +0.020, ES ≤ 0.095, PV macro CI-upper ≤ +0.020,
caps valid-only ≤3 form, ç recall context).

## B1. Config verify (from `SEQPROP25L0-S11/train/config.json`, this run)

| field | L0 actual | PROP25R reference | expected |
|---|---|---|---|
| `anchor_vel_weight` (λ_vel) | **0.0** | 1.0 | vel 0 ✓ |
| `anchor_eos_weight` | **0.0** | 0.01 | eos 0 ✓ |
| `anchor_vel_null_prob` / `anchor_z_weight` | 0.0 / 0.0 | identical | ✓ |
| pool file `staging-prop25/replay_prop25.jsonl` sha `49b52473…` (hashed in place) | **647 lines**, per-lang cs85 de121 en82 hi71 it94 sw90 xh18 yo86 | identical file | ✓ |
| `replay_rows` (trainer-effective) | **629** | **629** | 629 (PROP25R effective) ✓ |
| `replay_rows_by_language` | cs85, **de111**, en82, hi71, it86, sw90, xh18, yo86 | identical, row for row ✓ | ✓ |
| `dropped_prompt` | [0, 0, **18**, 0] | identical [0, 0, 18, 0] | prompt-drop −18 both ✓ |
| share / seed / steps | 0.25 / 11 / 500 | identical | ✓ |
| parent | DEACQ-S11@500 EMA `540bfcdb…` | identical | ✓ |
| donor | es R1, 241 rows, `849d1c47…` | identical | ✓ |

So L0 vs PROP25R differs **only** in the two anchor weights (vel 1.0→0,
eos 0.01→0; z was already 0) — a clean single-variable (bundle)
contrast at exactly matched effective pool (629 rows, identical
per-language counts, same prompt-drop vector). Telemetry corroborates
the off state: L0's 20 rows carry **no anchor keys at all** (no anchor
pass logged), late (step ≥50) median `flow` 0.2945 vs PROP25R 0.2963 —
the plain continuation trains the same flow objective at the same late
magnitude; PROP25R's late median `anchor_vel_weighted_ratio` is 0.0106.

## B2. DE retention: vs parent AND vs PROP25R (distillation-marginal contrast)

| contrast | L0 pooled / mean-utt | baseline pooled / mean-utt | paired Δ 95% CI (own, 20000) | STIT CI | caps L0/base |
|---|---|---|---|---|---|
| vs parent DEACQ-S11 | 0.0907 / 0.0941 | 0.0790 / 0.0835 | **+0.0106 [+0.0025, +0.0190]** | +0.0106 [+0.0025, +0.0189] | 3 / 3 |
| vs PROP25R (λ1, 629 eff. rows) | 0.0907 / 0.0941 | 0.0824 / 0.0851 | **+0.0090 [+0.0019, +0.0163]** | +0.0090 [+0.0022, +0.0162] | 3 / 4 |

Units 100, coverage 1.000 throughout; W/T/B vs parent 39/13/48; vs
PROP25R 32/24/44. Reading (MEASURED):
- **Vs parent: PASS on the DE leg, thin** (point +0.0106 ≤ +0.015;
  CI-upper +0.0190 ≤ +0.020, margin 0.0010 — both bootstraps agree).
  The CI excludes 0: a small DE degradation at parent level is
  measured, not just noise-sized (but the STIT sign test is ns,
  p=0.391 — mean effect yes, median/sign effect not resolved).
- **Anchors-off cost at the 25% pool is measurable:** L0−PROP25R =
  +0.0090, whole CI above 0 on both bootstraps (sign p 0.207 ns).
  Equivalently the anchoring bundle (vel 1.0 + eos 0.01) buys
  **−0.0090 [−0.0163, −0.0019]** of DE PER at 629 effective rows.
  DE caps give no signal either way (3 vs 4; sentence-wise 1 worse /
  2 better, p=1.0, STIT).

## B3. ES + PV

ES: L0 pooled **0.0866** / mean-utt 0.0893, caps 1/100 — **both forms
≤0.095 PASS** (margins 0.0084 / 0.0057). Paired L0−PROP25R **−0.0049
[−0.0127, +0.0020]** (own boot; STIT [−0.0127, +0.0022] agrees),
38/20/42, coverage 1.000: nominally *better* without anchors, CI ∋ 0
(no superiority claim). ES caps debit 1 vs 0 (Type-A HIGH, §B4).

PV vs parent: macro **+0.0312, CI-upper +0.0465 FAIL** (exceeds +0.020
by 0.0265; own stratified CI [+0.0159, +0.0465] excludes 0; STIT
pooled-valid +0.0312 [+0.0158, +0.0477] agrees). Per-language valid Δ
vs parent all nominally positive: cs +0.0315, en +0.0099, it +0.0165,
sw +0.0341, xh +0.0642 (12 units each).
PV vs PROP25R: macro **+0.0243, CI-upper +0.0394 FAIL-form** (exceeds
+0.020 by 0.0194; CI [+0.0108, +0.0394] excludes 0; STIT [+0.0100,
+0.0406]). Per-language Δ vs PROP25R all positive nominal: cs +0.0199,
en +0.0116, it +0.0100, sw +0.0177, xh +0.0623.
Caps valid-only **1** (it 1) vs parent 1, PROP25R 0 — passes the ≤3
form; all-lang 6 (yo 5 invalid) vs parent 8, PROP25R 10.
Reading (MEASURED): at the compressed pool **without anchors, PV PER
retention measurably breaches the bound against both parent and the
anchored twin** — the PV leg, not the caps leg and not DE, is where
the anchors-off cost binds hardest. PROP25R itself passed this leg at
the same pool (macro CI-upper +0.0171 vs parent, caps 0; trimprop §B3).

## B4. ç recall (DE500 wavs) + Type-A caps

Same cxreview chain as §A5 (296/296 tokens read):

| arm | rule | ç judged / read | recall | x (counts only) |
|---|---|---|---|---|
| **L0** | real | **224/226** | **0.9912 PASS** | 2/70 |
| **L0** | codec | **224/226** | **0.9912 PASS** | 2/70 |
| PROP25R (reference, trimprop §B4) | real / codec | 223/226, 222/226 | 0.9867 / 0.9823 | 2/70, 2/70 |

**ç recall PASS (≥0.95) under both rules** — the acquired ich-Laut
survives anchors-off at the compressed pool at selected-token
precision; the failing legs are general PV (and marginally DE) PER,
not the contrast.

Type-A (`B/caps_dgx2.csv`, v2 rule): L0 DE caps **3/3 valid Type A HIGH**
(`A_silent`, trails 6.3–9.8 s); ES caps 1/1 Type A HIGH (trail 8.0 s);
PV valid caps 1/1 Type A HIGH (trail 12.5 s); invalid-language PV caps
(yo 5) LOW INCONCLUSIVE. PROP25R ref DE 4/4 v2 Type-A HIGH (re-classified
here; agrees with trimprop §B4). Cap *type* is unchanged in both arms —
silent-after-completion EOS-margin failures; counts do not drive the
PV verdict (L0 has *fewer* all-lang caps than PROP25R, 6 vs 10).

## B5. Verdict — marginal distillation contribution at the compressed pool

| quantity | result | bound / reference | verdict |
|---|---|---|---|
| DE Δ vs parent (L0) | +0.0106, CI-up +0.0190 | point ≤+0.015, CI-up ≤+0.020 | **PASS (thin, margin 0.0010)** |
| DE Δ L0−PROP25R (anchors-off cost) | **+0.0090 [+0.0019, +0.0163]** (STIT [+0.0022, +0.0162]) | 0 = no marginal value | **Cost measured > 0** — bundle benefit −0.0090, CI<0 |
| ES PER (L0) | pooled 0.0866 / mean-utt 0.0893 | ≤ 0.095 | **PASS (both forms)**; paired Δ ∋ 0 |
| PV macro vs parent (L0) | +0.0312, CI-up +0.0465 | CI-up ≤ +0.020 | **FAIL** |
| PV macro L0−PROP25R | +0.0243, CI-up +0.0394, CI>0 | 0-form | **FAIL-form — anchors-off PV cost measured** |
| PV caps valid-only | 1 (PROP25R 0, parent 1) | ≤3 | PASS-form |
| ç recall (DE500) | 224/226 both rules | ≥ 0.95 (context) | **PASS** |

**Answer: at the compressed (629-row) pool the anchoring bundle's
marginal contribution is MEASURED and no longer inconclusive.** On DE,
removing the anchors costs +0.0090 PER (CI [+0.0019, +0.0163], both
bootstraps exclude 0) — compare the full-pool (2583-row) matched
contrast SEQREPLAYC−λ1 = +0.0043 [−0.0031, +0.0124] (step3s11 §B2:
point benefit −0.0043, **CI includes 0 — inconclusive**). The point
estimate roughly doubles under compression (0.0043 → 0.0090) and, more
importantly, resolves: the benefit CI at 25% lies entirely below 0
whereas at full pool it straddled it. On PV the emergence is starker:
full-pool anchors-vs-plain macro Δ was −0.0059 (CI ∋ 0, step3s11 §B3),
whereas at 25% anchors-off costs +0.0243 macro PER with CI excluding 0,
and L0 fails the PV leg against the parent (+0.0312, CI-up +0.0465)
that PROP25R passed at the identical pool. ES shows no anchoring cost
in either pool size (full-pool +0.0054 ∋ 0 for plain-vs-λ1; 25% −0.0049
∋ 0 for L0-vs-PROP25R) — the marginal value of the bundle at 25% is
retention-side (DE/PV), not acquisition-side.

Binding qualifications: (i) **bundle** — L0 turns off vel *and* eos
jointly (z was 0 in both arms); the +0.0090 / +0.0243 costs cannot be
split vel-vs-eos, and the caps pathway (where an eos-anchor effect
would hide) shows no count signal (PV valid 1 vs 0; DE 3 vs 4) — so
"distillation" here means the vel+eos anchoring bundle exactly as in
the SEQREPLAYC full-pool definition; (ii) **single s11 seed/panel** —
DE sign tests are ns in both contrasts (p=0.391 vs parent, p=0.207 vs
PROP25R) despite mean-CI exclusion; the claim is a measured *mean*-PER
effect at n=100, median/sign unresolved; (iii) L0 overall **fails**
the §37/§53 form on the PV-macro leg, so this is an attribution result,
not a candidate arm: plain replay at 25% is not sufficient where the
anchored twin passed. Evidence class: MEASURED paired contrasts;
cross-pool comparison (full-pool residual quoted from step3s11
§B, MEASURED there, not recomputed here).

---

# C. NOT verified / limits (both readouts)

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** candidate-arm PASS verified by label read (§0),
  plus `recognition.complete` markers present for every file read.
  Baseline provenance: S23C/PROP25R chains queue-read PASS; DEACQ-S11
  hashes match prior readouts; DEACQ-S23 DE recognition is
  bit-identical to the file used in cleanarms but its E500 queue labels
  read INCONCLUSIVE/BLOCKED (§0) — its scoring provenance beyond the
  complete file + hash identity is NOT verified here. Checkpoint
  hashes beyond config parentage not re-verified (parent shas read from
  each arm's config: TRIM23/S23C `657efc17…`, L0/PROP25R `540bfcdb…`).
- **A: the s23 vs-S23C contrast bundles trimming + DE-replay inclusion
  + trimmed donor (§A1).** The trimming-only effect at s23 is NOT
  estimated; the s11 trimming isolation does not seed-replicate as a
  *contrast* here, only as an arm-level §37 screen vs parent. ES leg
  metric-sensitive in both seeds (pooled PASS / mean-utt FAIL).
- **B: vel+eos bundle** cannot be separated (both 0 in L0, both on in
  PROP25R; z=0 throughout) — identical bundle definition to the
  full-pool SEQREPLAYC contrast it is compared with. Single s11
  seed; DE sign tests ns (§B5).
- **Single-seed chains.** Every parity statement is retention *within
  the §37/§53 bounds*; CIs straddle 0 wherever parity is claimed
  (A vs parent) and equivalence is established nowhere.
- **ç legs:** eval100 recall only (296 tokens: 226 ç read = selected
  in both candidate arms); x FA counts at n=70 carry no verdict by
  design (cxreview). EXP-scale FA cells were not run on TRIM23 or L0
  generations. The deployed `identity_calib.py` copies used for apply
  (worker `~/upb/experiments/r9/next/`, sha `4a9628a7…` on both
  workers, verified this pass) match the local copy used in prior
  readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (yo/hi/rw) are LOW-quality/INCONCLUSIVE
  everywhere. S23C PV ref caps include one LOW-quality valid item
  (xh, PER 0.625) — counted in the ≤3-form total, not in HIGH evidence.
- **Pool prompt-drops:** per-row drop lists are not exported by the
  trainer; the −18 (B) attribution is config effective counts minus
  in-place-counted pool-file counts, identical in both B arms (§B1).
  A's [0,0,1,0] vector is config-read; `replay_rows` by-language sum
  to the full 2583 in TRIM23.
- Worker scratch `/tmp/trim23l020261218/` on dgx/dgx2 (scripts, mirror
  copies, token extracts `gen_*.jsonl`) left in place for
  reproducibility (no deployed tree touched); nothing outside scratch
  + this dir was written. No commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/trim23l020261218/` (scripts + cx chain copies from
this repo, SHA-256 verified identical to local: `analyze_trim23l0.py
8d3da8d1…`, `caps_typea.py 63ccd0a7…`, `make_panels.py d34fd0b2…`,
`contrast_export.py 8c029a0b…`, `calib_codec_de_cx.json ee3ab2b5…`,
`calib_de_cx.json 4c1b232e…`; deployed `identity_calib.py 4a9628a7…` and
`paired_recognition.py d34bebee…` identical on both workers, verified
this pass). Cross-worker copies (§0) hash-verified at all three points
(source / local staging / destination). Manifests hashed in place:
trimmed replay `0ea6b94f…` + donor `c047bd4d…` (dgx), PROP25 pool
`49b52473…` (dgx2). NO wait-check was needed (all recognitions already
complete at readout start); no manual scoring.

```
# dgx (A): own paired readout + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh analyze_trim23l0.py spec_dgx.json nc1mirror outA
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outA/paired_stit_A.json \
  trim23DE_vs_parent=... trim23DE_vs_s23c=... trim23ES_vs_s23c=... \
  trim23PV_vs_parent=... trim23PV_vs_s23c=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json --nc1 nc1mirror --out outA/caps_dgx.csv
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQTRIM-S23DE-EMA/gen_de500/wav genpanel_de500_trim23.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim23.jsonl gen_de500_trim23.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim23_s23 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out outA/gen_de500_trim23.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  outA/apply_de500_trim23_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  trim23_s23=/tmp/trim23l020261218/gen_de500_trim23.jsonl --one-vs-rest

# dgx2 (B): same forms, mirror = scratch (hash-verified dgx parent copies + native symlinks)
~/fable-upb-staging/cpu.sh analyze_trim23l0.py spec_dgx2.json nc1mirror outB
PYTHONPATH=... paired_recognition.py outB/paired_stit_B.json \
  l0DE_vs_parent=... l0DE_vs_prop25r=... l0ES_vs_prop25r=... \
  l0PV_vs_parent=... l0PV_vs_prop25r=...
PYTHONPATH=... caps_typea.py --worker dgx2 --spec spec_caps_dgx2.json \
  --nc1 nc1mirror --out outB/caps_dgx2.csv
# ç DE500 for L0 on dgx2 (make_panels gen on SEQPROP25L0-S11DE-EMA/gen_de500/wav →
# contrast_export --model-name de_gen_prop25l0_s11 → identity_calib apply ×2 rules,
# outputs outB/apply_de500_l0_{real,codec}.json + gen_de500_l0.summary.json;
# S23C-ref caps rows in outB/caps_dgx2.csv come from this same dgx2 caps run)
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
