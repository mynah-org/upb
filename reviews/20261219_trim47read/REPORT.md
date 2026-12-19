# SEQTRIM-S47 paired readout — CPU only (2026-12-19)

Paired readout of SEQTRIM-S47 (dgx; trimmed step-2, seed 47, parent
DEACQ-S47@500 EMA sha `66ba6386…`), mirroring
`reviews/20261218_trimprop/REPORT.md` §A (s11) and
`reviews/20261218_trim23l0/REPORT.md` §A (s23) methods and the §37 gate
form (`docs/SUPERVISED_TRACK.md` §§37/52–55). No GPU job queued; no queue
entry created or modified; no manual scoring (every recognition file was
produced by a queue entry and read here; PV-SCORE was awaited by the
single allowed wait-check, §0). All analysis Python ran on the workers
via `~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only
(`/tmp/trim47read20261219/` on dgx and dgx2, left in place). Scripts
copied to scratch were SHA-256-verified identical to the local copies
(§Appendix). Cross-worker parent copies (dgx2→dgx) were hash-verified
identical at source, locally, and on dgx (§0). Native TRIM47 arms were
read in place through symlinks in a scratch mirror at identical relative
paths. Deliverables in this dir: this report; scripts `analyze_trim47.py`
(verbatim copy of `reviews/20261218_trim23l0/analyze_trim23l0.py`),
`trim47_extra.py`, `caps_typea.py`, `make_panels.py`, `contrast_export.py`,
`calib_de_cx.json`, `calib_codec_de_cx.json`, `spec_*.json`; outputs under
`A/`: `summary.json`, `unpaired.csv`, `paired_de.csv`, `paired_pv.csv`,
`paired_stit_A.json`, telemetry, `caps_dgx.csv`, `caps_dgx2.csv` (parent
reference, dgx2-native), `extra47.json`, `extra47_q3_items.csv`,
`extra47_pvseed.csv`, ç apply JSONs and gen summaries (candidate on dgx,
parent reference on dgx2).

**Status: PROVISIONAL.** Single seed-47 chain (train seed 47; generation
seeds 11/29 on PV as in every readout of this family), preregistered
panels (§37/§52 form). No λ1-contrast at seed 47 exists (no untrimmed
DE-included λ1 arm was run), so — as at s23 — the trimming-only effect
is **not** estimated here; all contrasts are vs the DEACQ-S47 parent.

## 0. Scoring state + cross-copy hashes

Queue states read label-only from each worker's
`~/upb-runtime/queues/standalone.json`:

- **SEQTRIM-S47 (dgx): all 7 entries PASS**
  (`SA-E1-DGX-SEQTRIM47-{TRAIN,DE500-GEN,DE500-SCORE,E500-GEN,E500-SCORE,PV500-GEN,PV500-SCORE}`).
  PV500-SCORE was RUNNING at readout start (started 03:24:49Z); the
  single allowed wait-check (one 180 s sleep, ≤600 s bound, read at
  03:29:35Z) found it **PASS** with `recognition.json` (310,798 B) +
  `recognition.complete` present — no manual scoring, no generation
  repeated, no further polling. Recognition SHA-256 on dgx: DE
  `aed20f56…`, ES `61007af9…`, PV `bc61b271…`.
- **Parent DEACQ-S47 (dgx2): TRAIN PASS, PV500-GEN/SCORE PASS; the E500
  (DE-panel) labels read GEN INCONCLUSIVE / SCORE BLOCKED** in the
  standalone queue despite a complete `recognition.json` +
  `recognition.complete` marker on disk. This is the same
  provenance-label anomaly pattern as DEACQ-S23 in
  `reviews/20261218_trim23l0/REPORT.md` §0. Per tasking the recognition
  file is taken as ground truth; its pooled PER **0.0804** and caps **3**
  agree with the coordinator's manual `preserve_score` figures
  (PER 0.080, caps 3) quoted in the tasking — file identity corroborated,
  scoring provenance beyond the complete file NOT-verified (§B).
- Every recognition file read here carries its `recognition.complete`
  marker (DE/ES COMPLETE, PV PARTIAL — hi/rw/yo invalid, as in every
  readout of this family).

Cross-copy hashes (SHA-256, identical at dgx2 source / local staging /
dgx mirror destination): parent DE recognition `db67821f…`, parent PV
recognition `acd2141a…`, parent config `ac740173…`. Manifests hashed
**in place** on dgx this pass: trimmed replay `0ea6b94f…` (2824 lines)
and trimmed ES donor `c047bd4d…` (241 lines) — identical to the arm
config's `manifests_sha256` (§A1).

---

# A. SEQTRIM-S47 — trimmed step-2, seed-47 third-seed screen (dgx, §52 form)

Arm: exact SEQQDEREPLAY λ=1 recipe (parent DEACQ-S47@500 EMA, ES donor
share 0.25, 500 steps, seed 47) with §44-trimmed donor+replay manifests
— the exact SEQTRIM-S11/S23 arms at seed 47. Contrasts: vs DEACQ-S47
parent (DE+PV paired; ES pooled/mean-utt absolute only, §A3).

## A1. Config verify (from `SEQTRIM-S47/train/config.json`, this run)

| field | TRIM47 actual | expected (tasking) |
|---|---|---|
| parent | DEACQ-S47@500 EMA sha `66ba6386…` (step 500, `checkpoint_000500.pt`) | DEACQ-S47 ✓ |
| `anchor_vel_weight` (λ) | **1.0** | 1.0 ✓ |
| `anchor_vel_null_prob` / `anchor_eos_weight` / `anchor_z_weight` | 0.0 / 0.01 / 0.0 | ✓ |
| `donor_share` / `seed` / `steps` | 0.25 / 47 / 500 | ✓ |
| `replay_rows` (trainer-effective) | **2583** | 2583 (s11/s23 TRIM value) ✓ |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, hi 284, it 373, sw 360, xh 70, yo 345 | de present ✓ |
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de` (de included) | ✓ |
| `donor_rows` / `donor_language` | 241 / es | ✓ |
| replay manifest | `staging-trim2/replay_trim.jsonl` sha **`0ea6b94f…`** (2824 lines, hashed in place) | `0ea6b94f` ✓ |
| donor manifest | `staging-trim2/es_dose/R1.jsonl` sha **`c047bd4d…`** (241 lines, hashed in place) | `c047bd4d` ✓ |
| `dropped_prompt` | [0, 0, 1, 0] | small ✓ (identical to s23 TRIM) |
| `donor_seconds` | 3428.86 (trimmed value; identical to s11/s23 TRIM) | ✓ |

DE replay rows present (484) and effective in TRIM47 — the §46
DE-excluded-replay defect does not apply. Telemetry (context,
MEASURED): late (step ≥50) median `anchor_vel_weighted_ratio` 0.0109,
`flow` 0.2947 (`A/telemetry_rows.csv`) — same aggregate anchor-dose
class as s11 (0.0078) / s23 (0.0090).

## A2. DE retention vs parent

| panel | TRIM47 pooled / mean-utt PER | parent pooled / mean-utt | paired Δ 95% CI (own boot, 20000) | STIT tool CI | caps TRIM47/parent |
|---|---|---|---|---|---|
| DE500 vs DEACQ-S47 | 0.0830 / 0.0869 | 0.0804 / 0.0859 | **+0.0009 [−0.0071, +0.0091]** | +0.0009 [−0.0071, +0.0092] | 4 / 3 |

Units 100, coverage 1.000; W/T/B 48/8/44 (better/tied/worse); STIT sign
p 0.755. Reading (MEASURED):
- **Vs parent: PASS under §37** (point ≤ +0.015 and CI-upper ≤ +0.020):
  point +0.0009, CI-upper +0.0091 (margins 0.0141 / 0.0109). DE retention
  intact on this panel/seed; CI straddles 0 (parity-within-noise, not
  proven equivalence).
- Parent pooled PER 0.0804 and caps 3 verify the tasking's manual
  preserve_score figures (0.080 / 3) against the complete recognition
  file (§0) — the anomaly item contributes −0.0714 to the paired mean
  (candidate *better* on it, §A5), so no single-unit artefact hides in
  either direction.
- DE caps 4/100 vs parent 3 — item-count level, same
  `de__5424_10388_*` family (§A5).

## A3. ES acquisition (absolute leg; paired vs parent NOT computable)

| arm | ES pooled PER | ES mean-utt PER | caps |
|---|---|---|---|
| TRIM47 | **0.0901** | **0.0928** | 0/100 |

Reading (MEASURED): §37's ES leg is "ES PER ≤ 0.095". TRIM47 passes on
**both** the pooled form (margin 0.0049) and the mean-utterance form
(margin 0.0022). This is the first SEQTRIM seed to pass both forms —
s11 (pooled 0.0940 PASS by 0.0010 / mean-utt 0.0974 FAIL) and s23
(pooled 0.0948 PASS by 0.0002 / mean-utt 0.0966 FAIL) were both
metric-sensitive at the margin (trimprop §A3, trim23l0 §A3). The
pooled-vs-mean-utt sensitivity is therefore a two-seed measured
property at s11/s23 and absent at s47 — i.e. seed-variable, not a
structural property of the trimmed arm.

**Paired ES vs parent: NOT computable, stated plainly.** DEACQ-S47 has
no ES generations anywhere: on dgx2 the parent exists only as
`DEACQ-S47E500-EMA` (DE panel, `gen_de500`, 100-row eval manifest) and
`DEACQ-S47PV500-EMA`; there is no ES gen/recognition directory. No
paired Δ, no parent ES level, and no ES caps baseline vs parent can be
formed. Cross-seed descriptive context only (NOT paired; different
train seeds, same ES eval100 panel family): s11 TRIM pooled 0.0940,
s23 TRIM 0.0948, s47 TRIM 0.0901 — s47 sits 0.004–0.005 below the other
two seeds on pooled PER.

## A4. PV panel vs parent (macro + caps)

| contrast | macro Δ (own stratified boot) | STIT pooled-valid | caps valid-only TRIM47/parent | caps all-lang TRIM47/parent |
|---|---|---|---|---|
| vs DEACQ-S47 | **+0.0074**, CI-upper **+0.0215** [−0.0076, +0.0215] | +0.0074 [−0.0089, +0.0227] | **0 / 0** | 8 / 2 |

Per-language valid Δ vs parent (12 units each): cs −0.0033, en +0.0036,
it −0.0019, **sw +0.0531 [own boot +0.0214, +0.0948; STIT t
[+0.0094, +0.0969], sign p 0.0117]**, xh −0.0143. Invalid-language Δ:
hi +0.0030, rw −0.0052, yo −0.0085 (all ∋ 0). Reading (MEASURED):
- **PV macro: FAIL-form on the §37 bound** — own stratified CI-upper
  +0.0215 exceeds +0.020 by **0.0015**; the STIT pooled-valid CI-upper
  (+0.0227) agrees in direction. The point estimate (+0.0074) is inside
  any ±0.02 band; the breach is an interval-width breach, and it is
  carried by a single language: sw (+0.0531, both interval forms exclude
  0 at 12 units, sign p 0.0117). The other four valid languages are
  nominally ≤ +0.004 with CIs straddling 0.
- **Caps: valid-only pooled 0 — passes the §37 ≤3 gate**, and the
  per-seed reading passes too: TRIM47 valid caps **0 @gen-seed-11 +
  0 @gen-seed-29** (parent 0 + 0; `A/extra47_pvseed.csv`), so the
  seed29-form reading (≤3 on seed 29 alone) also passes with the full
  margin. All-lang caps 8 (all yo, invalid; 7 of 8 at gen-seed 29) vs
  parent 2. Pooled-PER validation recomputed from items matches every
  `by_condition_language` aggregate (`extra47.json` validation rows).

## A5. ç recall (DE500 wavs) + Type-A caps + anomaly + Q3 loops

Chain identical to trimprop §A5 / trim23l0 §A5 (`make_panels.py gen` join
100/100 → `contrast_export.py --pairs "ç:x"` → `identity_calib.py apply
--one-vs-rest`, both calibrations; exporter coverage 296/296 tokens,
226 ç + 70 x read in TRIM47; 89/100 files ok, 11 no-token). Recall only
is gated at n=226 ç (x FA at n=70 reported as counts, no verdict, per
cxreview):

| arm (DE500 gens) | rule | ç judged / selected | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM47** | real −3.8497 | **225/226** | **0.9956 PASS** | 4/70 |
| **TRIM47** | codec −3.7168 | **225/226** | **0.9956 PASS** | 2/70 |
| parent47 (dgx2-native ref) | real / codec | 223/226, 223/226 | 0.9867 | 3/70, 3/70 |

**ç recall PASS (≥0.95) under both rules, one token under the full
denominator** — identical count to s23 TRIM (225/226 both rules; s11 was
226/226). Nominally +2 tokens vs its parent under both rules (descriptive;
no paired token-level test run here, as in s23).

Type-A check (`caps_typea.py`, triage v2 rule verbatim; continuous
metrics in `A/caps_dgx.csv` / `A/caps_dgx2.csv`): TRIM47 DE caps **4/4
v2 Type A** (all `A_silent`, trails 7.0–9.6 s, HIGH evidence) — separable
late-EOS, text complete; the familiar `de__5424_10388_*` set plus
`de__5324_3957_000547`. Parent DE caps 3/3 v2 Type-A HIGH (same set
minus the 5324 item). TRIM47 has **no valid PV caps** and no ES caps;
its 8 PV caps are all yo (invalid): v2 A_silent 5 / B
incomplete_scattered 3, quality LOW — **INCONCLUSIVE** (recogniser
uncalibrated), excluded from the claim. Parent PV caps 2 yo LOW.

**Anomaly item `de__5283_4428_000564`** (14 phones; the Neon-Q3
STEP3TRIM2-S11 loop item, PER 3.143 there): TRIM47 PER **0.2143**
(3 edits / 14 ref, hyp_len 15, 24 frames, `hit_max_frames=False`);
parent PER **0.2857** (4/14, hyp_len 14, 25 frames). No loop in either
arm; the candidate is nominally *better* on this unit (paired
contribution −0.0714/100). The catastrophic-loop pathology does not
occur on this item at seed 47 in either checkpoint (`A/extra47_q3_items.csv`
carries both rows verbatim).

**Catastrophic-loop count (Neon Q3 definition**, `reviews/20261218_neon11/`:
`non_capped_loop := not hit_max_frames AND (PER > 1.0 OR hyp_len >
2.0 × ref_len)`; gate form 0 = PASS, 1 on a single seed = PROVISIONAL,
≥2 on any single 100-item panel = FAIL): **0 loops on every panel —
TRIM47 DE 0/100, ES 0/100, PV 0/188; parent DE 0/100, PV 0/188.** The
companion raw counts are also 0 everywhere (PER>1: 0; hyp>2×ref: 0;
capped-with-loop-shape: 0; `extra47.json`). `total_pathologies =
valid_caps + non_capped_loops` therefore equals the caps count alone on
every panel of both arms. TRIM47 DE caps (4, all capped Type-A) are
counted in the caps leg, not here.

## A6. Verdict vs §37 + cross-seed replication (s11 / s23 / s47)

| §37 quantity | s47 result (this readout) | bound | verdict |
|---|---|---|---|
| DE retention ΔPER vs parent | +0.0009 [−0.0071, +0.0091] | point ≤+0.015, CI-up ≤+0.020 | **PASS** |
| ç recall / x FA (eval100 leg) | recall 225/226 both rules; x 4/70 real, 2/70 codec (counts only; EXP-scale cell not run on TRIM47 gens) | recall ≥0.95 | **PASS (recall leg)** |
| ES PER | pooled 0.0901, mean-utt 0.0928 | ≤0.095 | **PASS (both forms — first seed)** |
| PV macro Δ vs parent | +0.0074, CI-up +0.0215 | CI-up ≤+0.020 | **FAIL-form (over by 0.0015; sw-driven)** |
| PV caps valid-only | **0** pooled (0@11 + 0@29; parent 0) | ≤3 | **PASS (both pooled and seed29 readings)** |
| Q3 catastrophic loops | 0 on DE/ES/PV | 0 = PASS-form | **PASS-form** |

**Overall §37 (s47): FAIL on the PV-macro leg alone** (CI-upper
+0.0215 vs bound +0.020, exceedance 0.0015, carried by sw +0.0531 at
12 units); every other leg passes, and ES passes on both metric forms
for the first time. Evidence class: MEASURED on this single s47 chain.
No gate was weakened to reach this reading; the failed verdict stands
as written.

**Third-seed replication verdict vs SEQTRIM-S11 (caps 0) / S23 (caps 2):**

| quantity | s11 TRIM | s23 TRIM23 | s47 TRIM47 (this readout) | same verdict? |
|---|---|---|---|---|
| DE Δ vs parent | +0.0022, CI-up +0.0110 | −0.0028, CI-up +0.0049 | +0.0009, CI-up +0.0091 | YES — PASS all three |
| ES pooled / mean-utt | 0.0940 / 0.0974 | 0.0948 / 0.0966 | 0.0901 / 0.0928 | pooled PASS all; mean-utt FAIL s11/s23, PASS s47 |
| PV macro CI-up vs parent | +0.0146 | +0.0083 | **+0.0215** | PASS, PASS, **FAIL-form** |
| PV caps valid-only | **0** (λ1 5) | **2** (parent 0, S23C 4) | **0** (parent 0) | ≤3 all three (0→2→0) |
| ç recall (DE500) | 226/226 both rules | 225/226 both rules | 225/226 both rules | YES — PASS all three |
| Q3 loops (DE) | not counted then | not counted then | **0** | — (companion defined later) |

**The trimming caps cure at step 2 replicates at the third seed:**
PV valid-only caps are 0 (pooled and per-gen-seed), matching s11's 0
and inside the ≤3 gate with s23's 2 — three seeds, three passes on the
caps clause, with DE retention intact and ç recall passing in all
three. **The full §37 conjunction does not replicate at s47**: the PV
macro CI-upper breaches its bound by 0.0015, the first PV-macro failure
in the TRIM family, driven entirely by sw (+0.0531, 12 units, both
interval forms exclude 0). So the precise answer to the tasking
question is: *caps cure — third-seed replication YES; §37-as-written —
NO at s47, on the macro leg only.* Scope limits: (i) no trimming-only
contrast exists at s23 or s47 (no DE-included untrimmed λ1 comparator
at either seed) — the trimming isolation rests on s11 alone (§A2 of
trimprop); (ii) equivalence to parent is NOT established anywhere (CIs
straddle 0 on DE/PV-pooled; retention is *within bounds*); (iii) the
ç FA leg at EXP scale was not run on TRIM47 generations (eval100 recall
only, as in s11/s23); (iv) DE caps 4/100 are real item-level Type-A
costs inside clean PER numbers; (v) the sw macro driver rests on
12 units — real in both interval forms here, but a single-language
12-unit effect is exactly the granularity at which this family has
seen seed-variable swings (cf. caps 0→2→0 across seeds).

---

# B. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** candidate-arm PASS verified by label read (§0) plus
  `recognition.complete` markers for every file read. Parent DEACQ-S47
  provenance: complete recognition files + hash identity + pooled-PER/
  caps agreement with the coordinator's manual preserve_score figures —
  but its E500 queue labels read INCONCLUSIVE/BLOCKED (§0), so its
  scoring provenance beyond the complete file is NOT verified here.
  Checkpoint hashes beyond config parentage not re-verified (parent sha
  `66ba6386…` read from TRIM47's config; the checkpoint file on dgx was
  not re-hashed in this pass).
- **ES paired vs parent NOT computable** (§A3): no parent ES
  generations exist. ES is an absolute-leg reading only; the
  pooled-vs-mean-utt form sensitivity is reported per prior readouts.
- **No trimming-only contrast at s47** (and none at s23): a
  DE-included untrimmed λ1 comparator at seed 47 was not run. The
  s11 trimming-vs-λ1 isolation (DE Δ +0.0027 CI∋0, PV caps 5→0) remains
  the only direct trimming-effect estimate in the family.
- **Single-seed chain.** Every parity statement is retention *within
  the §37 bounds*; equivalence is established nowhere. The PV-macro
  FAIL-form rests on the sw 12-unit slice; the caps PASS rests on
  0-counts (absence evidence at n=120 valid items).
- **ç legs:** eval100 recall only (296 tokens: 226 ç read = selected in
  TRIM47 and in the parent reference); x FA counts at n=70 carry no
  verdict by design (cxreview). EXP-scale FA cell not run on TRIM47
  generations. The deployed `identity_calib.py` used for apply (worker
  `~/upb/experiments/r9/next/`, sha `4a9628a7…` on both workers,
  verified this pass) matches the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (yo/hi/rw) are LOW-quality/INCONCLUSIVE
  everywhere.
- **Q3 companion** is reported in the Neon #11 proposed form (count +
  0/≥1-single-seed/≥2 gate language); it is not a §37-locked gate, and
  no retroactive verdict depends on it — §37-form verdicts above use
  the preregistered macro/caps bounds only.
- Worker scratch `/tmp/trim47read20261219/` on dgx/dgx2 (scripts, mirror
  copies, token extracts `gen_*.jsonl`, parent ç outputs on dgx2) left
  in place for reproducibility (no deployed tree touched); nothing
  outside scratch + this dir was written. No commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/trim47read20261219/` (scripts SHA-256-verified
identical to local: `analyze_trim47.py 8d3da8d1…` (verbatim copy of
trim23l0's), `trim47_extra.py 11bc211f…`, `caps_typea.py 63ccd0a7…`,
`make_panels.py d34fd0b2…`, `contrast_export.py 8c029a0b…`,
`calib_de_cx.json 4c1b232e…`, `calib_codec_de_cx.json ee3ab2b5…`;
deployed `identity_calib.py 4a9628a7…` and `paired_recognition.py
d34bebee…` identical on both workers, verified this pass). Cross-worker
copies (§0) hash-verified at all three points (dgx2 source / local
staging `/tmp/trim47xfer/` / dgx mirror). Manifests hashed in place on
dgx this pass: trimmed replay `0ea6b94f…` (2824 lines) + donor
`c047bd4d…` (241 lines). Single wait-check: one 180 s sleep (≤600 s
bound) then one label+file read at 03:29:35Z found PV500-SCORE PASS +
`recognition.complete`; no manual scoring, no further polling.

```
# dgx (A): own paired readout + extras + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh /tmp/trim47read20261219/analyze_trim47.py \
  /tmp/trim47read20261219/spec_dgx.json /tmp/trim47read20261219/nc1mirror \
  /tmp/trim47read20261219/outA
~/fable-upb-staging/cpu.sh /tmp/trim47read20261219/trim47_extra.py \
  /tmp/trim47read20261219/nc1mirror /tmp/trim47read20261219/outA/extra47
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outA/paired_stit_A.json \
  trim47DE_vs_parent=... trim47PV_vs_parent=... --boot 20000
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json \
  --nc1 nc1mirror --out outA/caps_dgx.csv
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQTRIM-S47DE-EMA/gen_de500/wav genpanel_de500_trim47.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim47.jsonl gen_de500_trim47.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim47_s47 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out outA/gen_de500_trim47.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  outA/apply_de500_trim47_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  trim47_s47=/tmp/trim47read20261219/gen_de500_trim47.jsonl --one-vs-rest

# dgx2 (parent reference): caps Type-A + ç DE500, native wavs
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx2 --spec spec_caps_dgx2.json \
  --nc1 ~/upb-runtime/exp/nc1 --out /tmp/trim47read20261219/caps_dgx2.csv
# ç DE500 for parent47 on dgx2 (make_panels gen on DEACQ-S47E500-EMA/gen_de500/wav →
# contrast_export --model-name de_gen_parent47_s47 → identity_calib apply ×2 rules,
# outputs apply_de500_parent47_{real,codec}.json + gen_de500_parent47.summary.json
# in dgx2 scratch; copied to A/)
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
