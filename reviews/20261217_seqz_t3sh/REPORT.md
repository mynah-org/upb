# SEQZ1-S11 (λ_vel=1.0 + anchor_z 0.5) + T3SH-S11 (frag share 0.5) — paired readouts (2026-12-17)

CPU-only readouts. SEQZ1 was trained/generated on dgx2; DE/ES were scored there and
PV generation (188/188 wavs, complete 22:04 UTC) was scored by the queue's own
`preserve_score.sh` step (started 22:04 UTC, preserve present by 22:07 UTC) — **no
manual scoring was needed or performed by this readout**. T3SH and all dgx controls
were read on dgx (`~/upb-runtime/exp/nc1/...`). SEQZ1 `recognition.json` (DE/ES/PV),
telemetry, config and calibration files were copied dgx2→dgx scratch
(`/tmp/seqz_t3sh/`) and hash-verified (7/7 SHA-256 identical, §Appendix). All
analysis Python ran via `$UPB_STAGE/cpu.sh`. No GPU job was queued; no worker
artifact was modified except scratch under `/tmp` (removed after readout).
Preliminary unpaired numbers in the tasking were treated as unverified and re-derived
(they all reproduced: SEQZ1 DE pooled 0.0931 caps 8, ES 0.0926 caps 2; T3SH FR
pooled 0.1228 caps 0).

**Status: PROVISIONAL** (single-seed s11 screens; ç|x exporter/calibration chain is the
provisional one of `reviews/20261217_contrasts/REPORT.md` §1 — unit-tested, not yet
independent-reviewed). See the replay confound below before reading any SEQZ1-vs-λ1
attribution.

## Headline caveats (read first)

1. **Replay confound in SEQZ1 (MEASURED from train configs; contradicts a premise of
   the tasking).** SEQZ1 does **not** share λ1's effective replay population. Full
   config diff (SEQZ1 vs SEQDIST-S11) shows exactly two intervention-relevant
   differences: `anchor_z_weight 0.0 → 0.5` **and** replay manifest
   `seqrep_replay/replay_mixed.jsonl` (2099 rows after the language filter) →
   `r9pool7s/train.jsonl` (2997 rows). Per-language rows: cs 340→602, en 327→523,
   hi 284→376, it 373→425, sw 360→623, xh 70→145, yo 345→303. Both arms exclude DE
   (identical `replay_languages=en,it,hi,xh,yo,sw,cs`; SEQ46-01 applies to both), so
   the DE-replay interpretation is void for both and the comparison is *not* void —
   but the SEQZ1-vs-λ1 Δ conflates anchor_z with a differently-drawn replay
   population (different rows, counts and sampler draws). Attribution of the Δ to
   anchor_z alone is therefore **INCONCLUSIVE**; the numeric Δ is MEASURED.
   (`config_compare_SEQZ1_vs_l1` in `summary.json`.)
2. **SEQZ1-as-run passes every §37 clause at s11** (DE tight, §1; ç at its FA bound,
   §4; ES pooled-only, §2; PV clean, §3) — but per caveat 1 this pass attaches to the
   *combined* change (anchor_z + replay population), not to anchor_z alone. Per the
   adopted Neon #9 branch rule ("either passes §37 outright → s23 confirmation of
   that arm"), SEQZ1-as-run triggers an s23 confirmation; a clean anchor_z verdict
   additionally needs a matched-replay control (λ1 manifest at z=0.5, or r9pool7s at
   z=0). Which s23 arm(s) to run is the coordinator's decision, not this readout's.
3. **B3 s11 PV caps = 10 valid-only verified from artifacts** (cs 2, en 2, it 1,
   sw 4, xh 1), matching the night-3 receipt; all-lang = 24. T3C2 s11 = 5 valid-only
   (all-lang 17), T3@1x s11 = 3 valid-only (all-lang 8) — both match night-3.

## Arm identity (verified from train config.json, not assumed)

| arm | worker | parent | donor | replay | anchors | steps/seed |
|---|---|---|---|---|---|---|
| SEQZ1-S11 | dgx2 | DEACQ-S11 ckpt500 EMA (`540bfcdb…`) | ES R1 share 0.25 | `r9pool7s/train.jsonl` 2997 rows, **no DE** | vel λ=1.0, eos 0.01, **z 0.5** | 500 / s11 |
| SEQDIST-S11 (λ1) | dgx | same | same | `seqrep_replay/replay_mixed.jsonl` 2099 rows eff., **no DE** (SEQ46-01) | vel λ=1.0, eos 0.01, z 0 | 500 / s11 |
| DEACQ parent | dgx | — | — | — | — | DE@500 / PV500 |
| T3SH-S11 | dgx | W2-HYBRID@8000 EMA (`0eedf70c…`) | FR frag share **0.5** | r9pool7s 2997 | all anchors 0 | 500 / s11 |
| B3-S11 (control) | dgx | same | FR full share 0.25 | r9pool7s 2997 | all 0 | 500-ckpt of 4000 / s11 |
| T3C2-S11 (control) | dgx | same | FR frag share 0.75 | r9pool7s 2997 | all 0 | 500 / s11 |
| T3@1x = T3FRAGQ-S11 | dgx | same | FR frag share 0.25 | r9pool7s 2997 | all 0 | 500 / s11 |
| T3C1-S11 (extra) | dgx | same | FR full share 0.0833 (seconds-matched) | r9pool7s 2997 | all 0 | 500 / s11 |

Generations at EMA 500, recognition `upb_true_cfg2`. DE/ES/FR panels: seed 11,
100 items = 100 units. PV: seeds 11+29 over 12 sentences/lang (rw 10), 188 items /
94 units; valid languages cs, en, it, sw, xh (hi, rw, yo invalid). Primary CIs are
the deployed STIT paired tool (`experiments/nc1/paired_recognition.py`, boot=10000,
pin `8b9631f`); an independent bootstrap in `analyze_seqz_t3sh.py` (20000 reps)
agrees to ≤0.0004 on every reported pair.

## Verdict summary

**A) SEQZ1-S11**

| gate (§37, seed-11 screen) | criterion | result | verdict |
|---|---|---|---|
| DE Δ vs parent (paired) | point ≤ +0.015 and CI-upper ≤ +0.020 | +0.0124 [+0.0055, +0.0191] STIT | **PASS** (both clauses; CI margin 0.0009 — tight) |
| ç recall / x FA | recall ≥ 0.95, FA ≤ 0.05 | 222/226 = 0.9823; 3/70 = 0.0429 (real rule) | **PASS** (FA at largest passing count; codec rule FA 2/70) |
| ES pooled PER | ≤ 0.095 | 0.0926 (caps 2/100) | **PASS** (margin 0.0024 pooled; mean-utt 0.0958 — §2 note) |
| PV macro / caps | macro CI-upper ≤ +0.020; caps ≤ 3 valid-only | +0.0036, CI-upper +0.0139 STIT; caps 0 valid-only (10 all-lang) | **PASS / PASS** |
| Overall §37 (as run) | conjunctive | all clauses above | **PASS at s11** (attribution confounded, caveat 1) |
| Branch vs λ1 (Neon #9) | improves Δ≤−0.008 / partial ≤−0.005 / stalls | DE Δ −0.0020 [−0.0088, +0.0050] | **STALLS on DE-vs-λ1 numeric band**; §37-pass branch (s23 confirmation) fires instead — see §1 reading |

**B) T3SH-S11 (§46 gates: PV caps valid-only ≤ 4 AND FR Δ vs B3 ≤ +0.010): FAIL** —
caps clause PASS (2 valid-only; 8 all-lang), FR clause FAIL (pooled Δ +0.0176;
paired mean Δ +0.0195 [+0.0093, +0.0317]). No share point on the measured s11 curve
satisfies both clauses (§6). The §46 falsifier thresholds (caps ≥8 or FR Δ >+0.020)
are not triggered at T3SH point estimates under either FR definition.

## 1. Paired DE (SEQZ1)

| pair | mean cand | mean base | Δ mean (STIT 95% CI) | sign p | W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| SEQZ1 vs DEACQ parent | 0.0959 | 0.0835 | **+0.0124 [+0.0055, +0.0191]** | 0.00045 | 26/15/59 | 8 / 3 |
| SEQZ1 vs SEQDIST λ1 | 0.0959 | 0.0979 | **−0.0020 [−0.0088, +0.0050]** | 0.58 | 44/18/38 | 8 / 8 |
| SEQDIST λ1 vs parent (recheck) | 0.0979 | 0.0835 | +0.0144 [+0.0051, +0.0237] | 0.0031 | 31/9/60 | 8 / 3 |

Reading (MEASURED for the Δs as run; attribution per caveat 1):
- Vs parent, SEQZ1 is the first SEQ-family arm to satisfy **both** §37 DE clauses on
  s11 (λ1: point pass / CI-upper fail; λ2 and NULL: fail both). The regression vs
  parent remains real (interval entirely >0, sign p 0.00045) and the CI-upper margin
  is 0.0009 — a one-item-scale margin, not a comfortable pass.
- Vs λ1 the point moves −0.0020 with CI including 0 and excluding neither −0.005
  (partial) nor, barely, −0.008 (lower bound −0.0088). Under the pre-committed
  numeric bands (improves ≤−0.008; partial ≤−0.005) the DE-vs-λ1 band is
  **STALLS**. Because the replay population also changed (caveat 1), this stall
  cannot be credited or debited to anchor_z specifically: the correct statement is
  "SEQZ1-as-run ≈ λ1-as-run on DE (Δ −0.0020, CI includes 0), with two simultaneous
  changes". The §37-vs-parent pass (above) is nevertheless real as-run, and it is
  driven jointly: DE improves only −0.0020 vs λ1 while PV improves materially
  (§3: pooled-valid −0.0109 vs λ1, caps 0 vs 4) — so the "passes §37 outright →
  s23 confirmation" branch fires on the combined arm even though the DE-vs-λ1
  band reads STALLS. Both statements are reported; neither is suppressed.
- DE caps: 8/100 vs parent 3 (5 candidate-only, 0 baseline-only, 3 both; STIT binary
  p=0.0625) and 8 vs λ1's 8 (4/4 split). No caps improvement on DE from either change.

## 2. ES acquisition (SEQZ1)

SEQZ1 ES500: pooled PER **0.0926**, mean-utt 0.0958, caps 2/100, COMPLETE/valid →
**PASS** ≤0.095 (margin 0.0024 pooled; mean-utt would also pass at 0.0958>0.095?
No — mean-utt 0.0958 exceeds 0.095 by 0.0008; the gate as historically applied is
on pooled PER, cf. λ1 ES pooled 0.0883 / mean 0.0910 both passing. Flagged here so
the pooled-only margin is not overstated.)
Paired vs λ1 (same 100 items): Δmean **+0.0047 [−0.0028, +0.0126]**, sign p 0.34,
units 39/12/49, caps 2 vs 0. Nominally worse, interval includes 0; no ES-rigidity
trigger fires (pooled ≤0.095; Δ point < +0.010). ES is essentially unchanged from λ1
within noise, with a 2-item caps cost.

## 3. PV panel (SEQZ1)

Preserve landed via the queue's own scoring (22:07 UTC; hash-verified copy §Appendix).
Valid languages cs, en, it, sw, xh; per-language items 24 (rw 20).

Per-language paired Δ SEQZ1 vs parent (mean-utt; STIT t-intervals at 12 units in
`paired_stit_pv.json`; own-bootstrap CIs in `paired_pv.csv`): cs +0.0004 (caps 0/0),
en −0.0159 (0/0), it +0.0121 (0/1), sw +0.0065 (0/0), xh +0.0148 (0/0) — valid langs;
invalid reference: hi +0.0050 (1/1), rw +0.0355 (0/0), yo +0.0032 (9/6).

Macro over valid languages vs parent: **+0.0036**, STIT ALL_CALIBRATED CI
[−0.0071, +0.0139]; own stratified macro bootstrap [−0.0069, +0.0135]
(`paired_pv.csv`). CI-upper ≤ +0.020 under either → **PASS** §37 PV-macro
clause (MEASURED). Vs λ1: pooled-valid Δ **−0.0109** [−0.0237, −0.00003] own
bootstrap ([−0.0237, +0.0001] STIT) — SEQZ1-as-run improves PV over λ1-as-run,
interval essentially excluding 0 (per-language: sw −0.0215, xh −0.0255, en −0.0076).

Caps: **valid-only 0/120** (parent 1, λ1 4) → **PASS** ≤3 with margin;
**all-lang 10/188** (yo 9, hi 1; parent 8, λ1 15). The valid-only historical
definition is the gate definition (§45/§37 quoted counts; cf. seqdist REPORT §3
discriminating check). SEQZ1 is the first SEQ-family arm with zero valid-only PV
caps at s11. Yo (invalid) accounts for 9/10 all-lang caps, as in every arm.

## 4. ç|x cell on SEQZ1 DE generations

Probe chain identical to the λ1 readout (`reviews/20261217_seqdist/REPORT.md` §6):
`make_panels.py gen` joined 100/100 SEQZ1 DE wavs (copied dgx2→dgx scratch,
spot-hash identical) to `de_dose/eval_manifest.jsonl`; `contrast_export.py
--pairs "ç:x"` (pinned recogniser snapshot `2c733782…`, STIT pin `8b9631f`) read
**296/296 tokens (coverage 1.000)** — ç 226/226, x 70/70; 89/100 files carry a token
(11 eval texts have none), 0 abstentions (`gen_de_seqz1.summary.json`).

Tier: primary = real-speech calibration `calib_de_cx.json` via
`identity_calib.py apply --one-vs-rest` (the QUOTABLE-transport rule, §6 of λ1
readout); sensitivity = codec-fitted threshold `calib_codec_de_cx.json`.

| system | ç judged-positive (recall) | x judged-ç (FA) |
|---|---|---|
| **SEQZ1 s11 @500 (real rule)** | **222/226 = 0.9823** | **3/70 = 0.0429** |
| SEQZ1 s11 @500 (codec rule) | 222/226 = 0.9823 | 2/70 = 0.0286 |
| SEQDIST λ1 s11 (real rule) | 216/226 = 0.9558 | 3/70 = 0.0429 |
| DEACQ parent s11 | 225/226 = 0.9956 | 5/70 = 0.0714 (FA fails) |
| zero-shot W2 | 71/226 = 0.3142 | 11/70 = 0.1571 |

Gate arithmetic: recall ≥0.95 needs ≥215/226 — 222 passes with 7 tokens of margin
(λ1 passed with 1). FA ≤0.05 allows ≤3/70 — 3 passes **at the largest passing
count** under the real rule (one more judged-ç x token would fail, the Neon #9
Q5.1 fragility); under the codec rule FA = 2/70, one token of margin. Verdict:
**PASS (MEASURED, FA fragile)** under both rules, and in that respect SEQZ1 matches
λ1's FA while improving recall (0.9823 vs 0.9558) — but the parent itself fails FA
(5/70), so the cell must not be branched on one-token flips (Neon #9 Q5.1). The
ich-Laut itself is retained: recall is well above the zero-shot floor either way.
Attribution of the recall gain to anchor_z vs replay population: confounded
(caveat 1), same as §1.

## 5. Training telemetry (SEQZ1: was anchor_z w=0.5 active?)

`train_telemetry.jsonl`: 20 rows (steps 1–10, then every 50 to 500), same schema
family as λ1. **No `anchor_z_ratio` / `anchor_z_weighted_ratio` fields exist** in
either arm's rows (key union checked) — the z weighted ratio below is derived here
as `0.5·anchor_z/flow` (and over `total`). `anchor_calibration.json` (step 0, fork
identity): anchor_z exactly 0.0 with `anchor_z_weight 0.5` recorded — the built-in
sanity zero, not a calibration.

Activity check (MEASURED):
- Config `anchor_z_weight=0.5`; telemetry `anchor_z` grows from 0 (step 1) through
  6.2e-5 (step 10), 7.4e-4 (step 50) to late (≥50) median **0.0038**, step-500
  0.0051. Loss reconstruction at step 500 closes: flow 0.3050 + 0.1·eos 0.0007 +
  0.01·anchor_eos 0.0010 + 1.0·anchor_vel 0.0024 + **0.5·anchor_z 0.0026** = 0.3117 =
  reported total. The z term was in the loss.
- Derived weighted share: `0.5·anchor_z/flow` late median **0.0063** (0.63% of flow;
  step-500 0.0084; max late 0.0084). This is below the §45 design band (0.01–0.02×flow
  projected from λ1's drift) because the anchor suppresses the drift it penalises:
  SEQZ1 late-median anchor_z 0.0038 vs λ1's (unpenalised) 0.0081 — a ~53% reduction
  in realised final-z drift (MEASURED, descriptive; the replay populations differ,
  caveat 1, so part of the gap could be replay-draw).
- Context (late medians): anchor_vel weighted ratio SEQZ1 0.0069 vs λ1 0.0090;
  anchor_eos SEQZ1 0.042 vs λ1 0.059; flow ≈0.30 both. Loss-magnitude shares only —
  no per-term gradient norms exist, so no gradient-share claim is made.

## 6. T3SH-S11 (B)

Unpaired table (FR pooled PER from recognition aggregates; PV caps both definitions;
s11 unless noted). FR Δ = pooled Δ vs B3 s11 (0.1052).

| arm | share/donor | FR pooled (mean-utt) | FR Δ vs B3 | PV caps valid-only | PV caps all-lang |
|---|---|---|---|---|---|
| B3 (full) | 0.25 full | 0.1052 (0.1047), caps 1 | — | 10 | 24 |
| T3@1x (FRAGQ) | 0.25 frag | 0.1458 (0.1447), caps 1 | +0.0406 | 3 | 8 |
| **T3SH** | **0.5 frag** | **0.1228 (0.1242), caps 0** | **+0.0176** | **2** | **8** |
| T3C2 s11 | 0.75 frag | 0.1157 (0.1158), caps 0 | +0.0105 | 5 | 17 |
| T3C2 s23 (extra) | 0.75 frag | 0.1273 (0.1288) | (vs B3 s11, cross-seed — not a gate) | 6 | 16 |
| T3C1 (extra) | 0.0833 full | 0.1305 (0.1348), caps 1 | +0.0253 | 13 | 23 |

Paired FR (mean-utt, STIT; 100/100 units every pair, 0 only-one-side):
- T3SH vs B3: **+0.0195 [+0.0093, +0.0317]**, sign p 0.0105, units 32/11/57.
- T3SH vs T3C2: +0.0085 [+0.0012, +0.0157] (T3SH FR worse than C2, CI excludes 0).
- T3SH vs T3@1x: −0.0205 [−0.0291, −0.0122] (T3SH FR better than 1x, CI excludes 0).
- T3SH vs T3C1 (extra): −0.0106 [−0.0200, −0.0013].

PV paired T3SH vs B3 (informative): pooled-valid Δ +0.0054 [−0.0130, +0.0218] STIT
(ALL_CALIBRATED; caps 2 vs 10, binary p=0.031); stratified macro +0.0054
[−0.0131, +0.0217] own bootstrap. Per-language caps T3SH: en 1, xh 1 (valid);
hi 1, yo 5 (invalid langs).

Verdict vs §46 (PV caps valid-only ≤4 **and** FR Δ vs B3 ≤+0.010):
- Caps clause: **PASS** (2 ≤ 4; under the all-lang definition it would be 8 — the
  gate's quoted controls (B3 10, C2 5/6, 1x 3/2) are valid-only counts, verified
  above, so valid-only is the consistent reading; both numbers are reported).
- FR clause: **FAIL** under pooled (+0.0176) and paired-mean (+0.0195) definitions.
- Overall: **FAIL §46 acceptance**. Falsifier (caps ≥8 under the gate definition, or
  FR Δ >+0.020): **not triggered** at T3SH point estimates (caps 2; FR +0.0176/+0.0195),
  though the paired CI [+0.0093,+0.0317] extends past +0.020.
- Dominance: **no share point dominates or passes both clauses on s11.** The curve
  is monotone in FR (1x +0.041 → SH +0.018 → C2 +0.011 pooled) while caps are
  non-monotone (3 → 2 → 5 valid-only). SH dominates 1x (better FR *and* fewer caps)
  but not C2 (worse FR by +0.0085 paired, better caps 2 vs 5) and not B3 (FR +0.0195
  paired worse, caps better). C2 itself fails both clauses narrowly (caps 5 > 4;
  FR pooled +0.0105 > +0.010 by 0.0005; mean-utt Δ vs B3 is +0.0110). Evidence:
  MEASURED (paired FR Δs); "no dominating point" is MEASURED for these four s11
  points, within the artifact-verified counts. Single seed — caps counts of 2/3/5
  differ by 1–3 items and must not be read as precise rates.

## 7. NOT verified / limits

- SEQZ1-vs-λ1 attribution (caveat 1): replay population changed with anchor_z.
  A clean anchor_z test needs λ1's exact seqrep manifest with z=0.5 (or SEQZ1's
  r9pool7s replay at z=0). The numeric Δs and both vs-parent Δs are unaffected.
- Single seed (s11) for every arm here; no s23 replication of SEQZ1 or T3SH.
  Seed-lottery precedent (§28: s11 rescue, s23 inert) applies.
- §37 DE pass for SEQZ1 rests on a 0.0009 CI-upper margin (STIT); own bootstrap
  upper +0.0193. Treat as measured-but-tight.
- ES mean-utt (0.0958) sits above the 0.095 line while pooled (0.0926) passes;
  historical gate application is pooled — stated, not silently chosen.
- ç cell: provisional exporter/calibration chain (no independent review yet);
  parent itself fails ç|x FA (5/70) per Neon #9 Q5 — do not branch on one-token
  flips. (Cell numbers §4 when complete.)
- PV invalid languages (hi/rw/yo) excluded from macro/gate caps; their PERs are
  descriptive only. PV per-language CIs at 12 units are STIT t-intervals.
- Telemetry is 20 aggregated rows; loss shares ≠ gradient shares. Derived z
  weighted ratios are computed here (no such logged field).
- Recognition files taken as produced on the workers (copied + hash-verified for
  SEQZ1 DE/ES/PV; not re-scored). Checkpoint hashes of scored EMA exports not
  re-verified beyond config parentage (parent sha in config = `540bfcdb…` both SEQ arms).
- dgx2 `SEQDIST-S11/train/checkpoint_000500.pt` (21:59, 5.0 GB) was noticed during
  inventory and **not** investigated (no config/results beside it); it does not enter
  any number here. NOT verified what it is.
- No listening; all measures are recogniser-mediated.

## Appendix — commands executed (analysis Python via $UPB_STAGE/cpu.sh on dgx unless stated)

Copies dgx2→dgx (hash-verified, §head): SEQZ1 DE/ES/PV `recognition.json`
(PV sha256 `2ba76b72…f67` both ends, copied after the queue's own preserve landed
22:07 UTC — no manual `preserve_score.sh` was run by this readout),
`train_telemetry.jsonl`, `config.json`, `anchor_calibration.json`, `results.json`
(SHA-256 identical both ends; DE `b1e491e9…`, ES `c44e83b3…`, telemetry `5304430c…`).
DE wavs dgx2→dgx scratch for the ç probe (tar pipe; 100/100 files, spot-hash identical).

```
$STAGE/cpu.sh analyze_seqz_t3sh.py ~/upb-runtime/exp/nc1 /tmp/seqz_t3sh/nc1 /tmp/seqz_t3sh/out
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/seqz_t3sh/out/paired_stit.json \
  seqzDE_vs_parent=... seqzDE_vs_l1=... l1DE_vs_parent=... seqzES_vs_l1=... \
  t3shFR_vs_B3=... t3shFR_vs_C2=... t3shFR_vs_1x=... t3shPV_vs_B3=...
$STAGE/cpu.sh check_caps.py ~/upb-runtime/exp/nc1
$STAGE/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  /tmp/seqz_t3sh/dewav/wav /tmp/seqz_t3sh/genpanel_de_seqz1.jsonl
$STAGE/cpu.sh contrast_export.py /tmp/seqz_t3sh/genpanel_de_seqz1.jsonl \
  /tmp/seqz_t3sh/gen_de_seqz1.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_seqz1_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/seqz_t3sh/gen_de_seqz1.summary.json
$STAGE/cpu.sh experiments/r9/next/identity_calib.py apply ... calib_de_cx.json / calib_codec_de_cx.json (see §4)
```

Outputs in this directory: `summary.json`, `unpaired.csv`, `paired_cells.csv`,
`paired_pv.csv`, `telemetry_rows.csv`, `paired_stit.json`, `paired_stit_pv.json`,
`analyze_seqz_t3sh.py`, `check_caps.py`, `apply_seqz1_de_cx_real.json`,
`apply_seqz1_de_cx_codec.json`, `gen_de_seqz1.summary.json`, this REPORT.md.
Worker scratch (`/tmp/seqz_t3sh/` on dgx) removed after readout; no audio retained
on the development machine.
