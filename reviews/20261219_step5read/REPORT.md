# §58 factored Arabic arms readout (SEQSTEP5A1AR / SEQSTEP5A2AR, seed S23)

Diagnostic-only (§58 preregistration, `docs/SUPERVISED_TRACK.md` §58; Neon #13
reconciled). Neither arm is a promotion candidate by design. Gate forms are
the §56 forms: dual-bulk retention (pooled PER point
≤ +0.015 AND bootstrap CI-upper ≤ +0.020, both estimators) vs parent
TRIM25P-S23 and frozen anchors; joint PV caps pooled ≤5/180 AND each gen-seed
≤3/60 (valid-only); AR pooled/mean-utt PER ≤ floor+0.05 and paired
improvement vs ARFS0; q pass = recall ≥0.40 OR Δrecall ≥+0.30 (CI-lo ≥+0.20),
with FA ≤0.15 (point form) and AUC ≥0.75. First readout used the frozen
step-4 scripts (`step4_readout.py` + `probe_recompute.py`; arm files staged
under `step4_*.json` names — labels read STEP4AR_*). Independent review
(`REVIEW.md`, 2026-12-20) found the frozen winsor leg is NOT the registered
Q3 form and its PV leg pools invalid languages (F1–F3); all legs were then
recomputed under the registered forms (`corrected_readout.py`, Q3 winsor
inside resamples; PV valid-only unit-level; B=20000 seed 20261219) for
A1/A2/step-4 (`*_corrected.json`), and probe Δrecall CIs were recomputed
speaker-clustered (`probe_delta_cluster.py`). Verdicts below cite the
corrected forms; frozen-script numbers are kept in `a{1,2}_readout.json`
for provenance. Corrected code is coordinator-new: PROVISIONAL pending its
own independent review.

Arms: A1 = parent TRIM25P-S23 + 1000 steps natural donor mix (dgx2);
A2 = parent + 500 steps q-enriched donor slice (dgx). A1 is the pure-dose
arm, A2 the enrichment arm; both from the same parent/seed.

## 1. A2 (complete)

Retention dual-bulk vs parent (`a2_readout.json`):

| leg | pooled Δ [CI95] | winsor Δ [CI95] | gate |
|---|---|---|---|
| DE | −0.0056 [−0.0115,−0.0001] | −0.0064 [−0.0120,−0.0010] | PASS |
| ES | +0.0029 [−0.0035,+0.0094] | +0.0052 [−0.0006,+0.0109] | PASS |
| PT | **+0.0226 [+0.0078,+0.0389]** | +0.0216 [+0.0086,+0.0354] | **FAIL** |
| PV500 | −0.0071 [−0.0160,+0.0016] | −0.0083 [−0.0186,+0.0019] | PASS |

Vs frozen anchors: DEACQ-DE PASS, SEQTRIM-ES PASS, DEACQ-PV PASS.
PT pooled PER 0.2537 vs parent 0.2312 — the only retention failure.
Loops (Q3 form): 0 in all panels.

Caps: joint PV pooled **2/180 PASS** (≤5); per-seed PV500 s11 0/60, s29 0/60,
PV47 s47 2/60 (each ≤3 PASS). Seed-11 PV47-vs-PV500 replicate 94/94.

AR acquisition: pooled PER 0.2798 (floor bound 0.315) PASS; paired vs ARFS0
(0.3196) Δ −0.0398 [−0.0641,−0.0137] PASS.

Corrected forms (`a2_corrected.json`): DE/ES dual PASS (ES winsor-Q3
+0.0027 [−0.0036,+0.0094]); PT dual FAIL on both legs (pooled CI-up +0.0394;
winsor-Q3 +0.0158 [+0.0038,+0.0310]); PV valid-only unit-level PASS vs parent
(pooled-valid −0.0113 [−0.0225,−0.0010], winsor-Q3-valid −0.0137
[−0.0284,+0.0002], macro-valid −0.0137 [−0.0272,−0.0012]) and vs anchor.

**A2 verdict: DIAGNOSTIC — retention FAIL on PT; caps PASS; AR PER PASS;
q FAIL (below).**

## 2. A1 (complete)

Retention vs parent (`a1_readout.json`, corrected forms in
`a1_corrected.json`):

| leg | pooled Δ [CI95] | winsor-Q3 Δ [CI95] | dual gate |
|---|---|---|---|
| DE | −0.0003 [−0.0084,+0.0090] | −0.0032 [−0.0091,+0.0045] | PASS |
| ES | +0.0029 [−0.0044,+0.0099] | +0.0034 [−0.0033,+0.0091] | PASS |
| PT | **+0.0096 [−0.0027,+0.0234]** | +0.0056 [−0.0053,+0.0179] | **FAIL (pooled CI-up)** |
| PV (valid-only) | −0.0104 [−0.0219,−0.0001] | −0.0165 [−0.0324,−0.0013] | PASS |

Vs frozen anchors: DE PASS, ES PASS, PV valid-only PASS (macro-valid
−0.0156 [−0.0303,−0.0013]). PT pooled PER 0.2407 vs parent 0.2312: point
passes (+0.0096 ≤ +0.015) but CI-upper +0.0234 > +0.020 — the leg fails on
the pooled form alone (winsor-Q3 passes). Loops: 0 in all panels.

Caps: joint PV pooled **6/180 FAIL** (>5); per-seed s11 1/60, s29 2/60,
s47 3/60 (each ≤3 PASS). Seed-11 replicate 94/94. Unlike step-4 there is
no single-seed spike — the excess is spread 1/2/3.

AR acquisition: pooled PER 0.2708, mean-utt 0.2712 (bounds 0.315/0.322)
PASS both; paired vs ARFS0 Δ −0.0488 [−0.0756,−0.0202] PASS.

**A1 verdict: DIAGNOSTIC — retention FAIL on PT (pooled CI-up); caps FAIL
(6/180); AR PER PASS; q FAIL (below).**

Cross-arm reading (MEASURED facts; mechanism HYPOTHESIS): PT erosion
appears in both arms and is larger under enrichment (A2 pooled Δ +0.0226
CI-up +0.0394; A1 +0.0096 CI-up +0.0234; step-4 natural 500 steps +0.0055
CI-up +0.0196 PASS). Caps fail in A1 (6/180, spread) and pass in A2
(2/180) where step-4 failed on an s29 spike (5/60) — caps remain
generation-seed-sensitive tails; no arm-level caps claim is licensed by
one train seed.

## 3. Probe legs (frozen thr=0, Kabyle L12, generated tier)

Speaker-cluster bootstrap B=2000 (`probe_recompute.py`); AUC from continuous
token scores in `a1_tokens.jsonl`/`a2_tokens.jsonl` (`auc.py`, Mann–Whitney,
source=cv17 rows). Δrecall CIs below are the corrected speaker-cluster
paired bootstrap B=20000 (`probe_delta_cluster.py`; file-order parity vs
ARFS0 verified, 0 speaker mismatches). ARFS0 = parent zero-shot on the same
60-row AR500 panel.

| pair | arm | recall [CI] | FA | AUC | Δrecall vs ARFS0 [cluster CI] |
|---|---|---|---|---|---|
| q\|k (provisional-form) | A1 | 0.241 [0.132,0.349] | **0.091** | 0.663 | +0.185 [+0.080,+0.286] |
| q\|k | A2 | 0.241 [0.120,0.364] | 0.164 | 0.696 | +0.185 [+0.063,+0.318] |
| q\|k | ARFS0 | 0.056 | 0.036 | 0.485 | — |
| q\|k | step-4 (context) | 0.074 | 0.073 | — | +0.019 ns |
| ʕ\|ħ (quotable-form) | A1 | 0.892 [0.822,0.950] | 0.000 | 0.993 | 0.000 |
| ʕ\|ħ | A2 | 0.892 [0.795,0.958] | 0.036 | 0.976 | 0.000 |
| ʕ\|ħ | ARFS0 | 0.892 | 0.107 | 0.956 | — |

n: q marked 54 / plain 55; ʕ marked 65 / plain 28 (identical item sets both
arms). Diagnostic-only pairs (full tables in the recompute JSONs): ħ|h
A1 0.893/0.115, A2 0.893/0.128; sˤ|s A1 0.091/0.115, A2 0.091/0.115 (n=11).

Reading (MEASURED): both factored arms move generated q marking from
≈chance (ARFS0 AUC 0.485, recall 0.056; step-4 natural 500 steps 0.074) to
recall **0.241 in both arms (13/54)** with speaker-cluster Δrecall CI
excluding 0 in both arms (A1 lo +0.080, A2 lo +0.063) — a real
partial-acquisition signal, surviving the F6 correction. Neither arm meets
any §58 q-pass form: recall <0.40, Δ <+0.30 with CI-lo <+0.20, AUC <0.75
(0.663/0.696); A2 also exceeds FA ≤0.15 at point level (0.164 vs A1 0.091,
whose cluster CI-upper 0.167 exceeds it — the FA form is read at point
level here, an ambiguity §59 must declare). ʕ marking equals the parent
level in both arms (Δ 0.000, clean FA) but at 0.892 sits one token below
the literal §58 retained form recall ≥0.90 (58/65) — that literal leg
FAILs in both arms (REVIEW F9); "retained at parent level" is the accurate
statement, not a §58-form pass. The identical 13/54 count under two
different dose manipulations is consistent with a shared effective-exposure
→ marking response at this exposure level (HYPOTHESIS; single train seed,
n=54 tokens bound every probe number), still far below donor-real q recall
1.000 (Stage-A) and codec-tier real-audio 0.819.

## 4. Operational record (defects found and repaired, no gate touched)

1. A1 draft gens referenced `checkpoint_000500.pt`; the 1000-step run saved
   only `checkpoint_001000.pt` (sha `ac0a8f17…`). First six A1 gens FAILED
   fast (record preserved); corrected R2 entries (001000 + distinct
   `-R2-EMA` run dirs, output-uniqueness preflight enforced) PASS.
2. A2 AR500-GEN FAILED fast: `ar500_eval_manifest.jsonl` existed only on
   dgx2 (deployment asymmetry). Copied to dgx hash-identical
   (`aa618dc7…`, 60 rows); R2 retry PASS. Recorded as a rule-11 asymmetry
   to close (manifest now present on both workers).
3. dgx→dgx2 direct scp fails (connection closed); A1 files relayed via the
   development Mac with sha256 verification at each hop (recognition files
   and the 60 AR wavs: content aggregate `6e61ce8f…` identical on dgx2, Mac,
   dgx).

## 5. Provenance

- A1 checkpoint: `SEQSTEP5A1AR-S23/train/checkpoint_001000.pt` sha
  `ac0a8f17…` (dgx2). A2 checkpoint: `SEQSTEP5A2AR-S23/train/checkpoint_000500.pt`
  sha `5ba4dce0…` (dgx).
- Recognition files staged to dgx `/tmp/step5read/{a1,a2}` (hashes in
  `a{1,2}_readout.json:arms_sha256`; A1 DE `871cb5f3…`, ES `960e1cba…`,
  PT `5f4c11a7…`, AR `c5183dea…`, PV500 `624605f7…`, PV47 `b3f43165…`).
  Frozen readouts `a1_readout.json` sha `7a5cb343…`, `a2_readout.json`
  sha `c786ead3…`; corrected `corrected_readout.py` v1 sha `7ba5ba76…`
  outputs `a{1,2}_corrected.json`, `step4_corrected.json`. Neon #14
  review pinned the percentile convention (Type-7 symmetric) and the PV
  seed-matched contract; v2 `corrected_readout.py` sha `c4cb7d42…`
  (identical bytes on dgx) recomputes all gates UNCHANGED
  (`a{1,2}_corrected2.json`, `step4_corrected2.json` — these are the
  cited corrected forms; v1 kept for provenance).
- Parent/anchor/ARFS0 files: same hash-verified copies as step-4
  (`/tmp/step4read/files`, anchors native dgx).
- Probe: manifests `manifest_a1ar500.jsonl` sha `8b3c5e26…`,
  `manifest_a2ar500.jsonl` sha `a9ea5045…` (step-4 manifest
  `cd2d4cba…` audio-dir-rewritten; panel sha `aa618dc7…` asserted equal);
  scorer `ar_probe_score.py` sha `acaae40d…` (frozen Kabyle L12 probes,
  smoke 17 tokens = step-4 parity); tokens `a1_tokens.jsonl` sha `4c6ddce1…`,
  `a2_tokens.jsonl` sha `14a7ed6a…` (583 rows each); ARFS0 tokens archived
  `arfs0_tokens.jsonl` sha `ae22fd29…` (583 rows, from dgx
  `/tmp/step4probe/scored_arfs0/`); `probe_delta_cluster.py` sha
  `b8c202d9…`, output `probe_delta_cluster.json` sha `c62314ac…`.
- Budget (guard, `SA-` prefixes, local queues, 2026-12-20T01:3xZ): dgx
  63.675 h + dgx2 48.220 h = **111.9 h used / 380 h** (merged-guard reads
  with peer-stale charging historically read higher; per-worker queue-time
  guard remains authoritative). Disk free: dgx 631 G, dgx2 695 G.

## 6. Review reconciliation (`REVIEW.md` F1–F11)

- **F1 (winsor form) / F2 (PV scope) / F3 (PV units):** recomputed under
  the registered forms for A1/A2/step-4 — every previously-PASS leg still
  PASSes (incl. step-4 PT winsor-Q3 CI-up +0.0165 and PV valid-only dual
  in all three arms); recorded FAILs unchanged. Status: VALID as corrected.
  Retrospective: step-4 REPORT §5's disclosed form substitution is now
  superseded by `step4_corrected.json` for the gated legs.
- **F4 (caps fail-open):** no impact — denominators full in all readouts
  (A1 valid_n 60/60/60, replicate 94/94). Code fix owed before reuse.
- **F5 (AR gate label):** recorded AR PASSes satisfy the stricter §58 form
  manually (floor bounds + paired CI<0, this report); JSON `dual_bulk_gate`
  label on the AR contrast is misleading — owed fix. AR floor row-set
  identity (arflr vs 60-row panel) NOT verified.
- **F6 (probe Δ CI):** recomputed speaker-clustered — q Δ CI still excludes
  0 in both arms; FAIL verdicts unaffected. ARFS0 tokens now archived.
- **F7–F11 (LOW):** accepted as recorded; F8 (manifest-builder asserts),
  F9 (literal ʕ ≥0.90 leg FAILs — applied above; FA point-vs-CI ambiguity
  declared), F11 (staging script ≠ actual relay procedure — hashes in
  `arms_sha256` are the custody record).

## 7. NOT verified

- Single train seed (S23) both arms; n=54 q-marked tokens. Arm comparison
  is diagnostic, not an equivalence claim.
- Probe generated-tier readings carry the unmeasured TTS domain gap
  (codec tier was roundtripped real speech); threshold-0 frozen form only.
- `corrected_readout.py` v2 / `probe_delta_cluster.py` (fail-closed
  asserts patched per Neon #14) are coordinator-new — PROVISIONAL pending
  their own independent review. Percentile convention pinned Type-7
  linear (Neon #14 Q4(iii)); gates identical under v1 nearest-rank.
- AR floor (arflr) subset identity with the 60-row panel (F5).
- No listening; PER/probe numbers only.
