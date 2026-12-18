# SEQQDEREPLAY follow-ups — SEQQDEREPLAY2-S11 (λ_vel=2.0) + SEQQDEREPLAY-S23 (λ=1.0 seed 23): paired readouts (2026-12-17)

CPU-only paired readouts of the two §48/§47 follow-ups to the corrected
DE-inclusive replay screen (`reviews/20261217_seqdereplay/REPORT.md`: λ1 s11 DE
vs parent −0.0005 [−0.0047,+0.0036], PV caps valid-only 5 FAIL — sole failing
§37 clause). All numbers below were recomputed from the artifacts; preliminary
numbers in the tasking were treated as unverified comparators. No GPU job was
queued; no queue entry was created or modified. No manual `preserve_score.sh`
was needed or performed: B PV was found scored by the one ≤600 s wait-check
(23:45:22 UTC, §4) and every score below came from a PASS queue entry.
Worker writes were scratch dirs only (`/tmp/dereplay2_readout/` on dgx and on
dgx2; removed after readout, Appendix). All analysis Python ran on the workers
via `$UPB_STAGE/cpu.sh` after `cd ~/upb && . standalone/env.sh`. Primary CIs
are the deployed STIT paired tool (`experiments/nc1/paired_recognition.py`,
percentile bootstrap over units, boot=10000, STIT pin `8b9631f`); the
independent bootstrap in `analyze_dereplay2.py` (seed 20261217, 20000 reps)
agrees to ≤0.0004 on every DE/ES contrast below.

**Status: PROVISIONAL** (one seed per arm; the ç|x exporter/calibration chain
is the provisional one of `reviews/20261217_contrasts/REPORT.md` §1 —
unit-tested, not yet independent-reviewed; see §5).

## Arm identity (verified from train config.json, not assumed)

Extracted by `analyze_dereplay2.py` directly from each arm's
`train/config.json` (`summary.json` → `configs`). Exact values:

| field | A: SEQQDEREPLAY2-S11 (dgx) | λ1-DEREPLAY: SEQDEREPLAY-S11 (dgx) | B: SEQQDEREPLAY-S23 (dgx2) |
|---|---|---|---|
| `anchor_vel_weight` (λ_vel) | **2.0** | 1.0 | **1.0** |
| `anchor_vel_null_prob` | 0.0 | 0.0 | 0.0 |
| `anchor_eos_weight` | 0.01 | 0.01 | 0.01 |
| `anchor_z_weight` | 0.0 | 0.0 | 0.0 |
| `replay_languages` | **`en,it,hi,xh,yo,sw,cs,de`** | same | same |
| `replay_rows` | **2583** | 2583 | **2583** |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, hi 284, it 373, sw 360, xh 70, yo 345 | same (de 484) | same (de 484) |
| parent | DEACQ-S11 ckpt500 EMA, sha `540bfcdb…` | same | DEACQ-S23 ckpt500 EMA, sha `657efc17…` |
| seed / steps / donor | 11 / 500 / ES R1 share 0.25 | same | **23** / 500 / same |
| replay manifest | `seqrep_replay/replay_mixed.jsonl`, sha256 `ebbbd45f…` | same sha | same sha |

So A is the exact λ1-DEREPLAY recipe with the single `--anchor-vel-weight`
1.0→2.0 change (§48); B is the exact λ1-DEREPLAY recipe at seed 23 on the
DEACQ-S23 parent. Generations at EMA 500: DE `gen_de500` (100 wavs), ES
`gen_es500` (100 wavs), PV `gen_pv` (188 wavs); recognition `upb_true_cfg2`,
DE/ES 100 items each (item keys incl. generation seed match the parents
100/100 in every pair below), PV seeds 11+29 × 12 sentences/lang
(rw 10) = 188 items / 94 sentence-units. Worker dir spellings: A train dir
`SEQQDEREPLAY2-S11*`; B train dir `SEQQDEREPLAY-S23*` with gen dirs
`SEQQDEREPLAY-S23{DE,ES}-EMA` / `SEQQDEREPLAY-S23PV500-EMA` (tasking spelling
"SEQQDEREPLAY"; the λ1 s11 arm's dirs are the single-Q `SEQDEREPLAY-S11*`).

## Verdict summary (§37 gates, per arm)

**No arm passes all §37 clauses.** A (λ2, s11) fails only ç FA (both rules);
B (λ1, s23) fails only ç FA under the primary real rule (codec passes). DE
retention at λ1-DEREPLAY replicates across seeds (−0.0005 s11, −0.0012 s23);
λ=2 fixes s11 PV caps (5→0) at a nominal, non-significant DE cost.

| §37 clause | criterion | A: SEQQDEREPLAY2 (λ2, s11) | B: SEQQDEREPLAY-S23 (λ1, s23) |
|---|---|---|---|
| DE retention vs parent | point ≤+0.015 and CI-upper ≤+0.020 | +0.0043 [−0.0013,+0.0103] — **PASS both** | −0.0012 [−0.0074,+0.0049] — **PASS both** |
| ç\|x cell | recall ≥0.95, FA ≤0.05 (primary real rule) | recall 0.9956 PASS; FA **0.0857 FAIL** (codec 0.0714 also FAIL) | recall 0.9956 PASS; FA **0.0714 FAIL** real (codec 0.0429 PASS) |
| ES acquisition | pooled ≤0.095 | 0.0928 — **PASS** (margin 0.0022) | 0.0868 — **PASS** |
| PV macro vs parent | CI-upper ≤+0.020 | +0.0026, upper +0.0163 — **PASS** | +0.0032, upper +0.0148 — **PASS** |
| PV caps (historical valid-only) | ≤3 | **0** — **PASS** (all-lang 12) | **3** — **PASS** (all-lang 12) |
| **Overall** | conjunctive | **FAIL** (ç FA only) | **FAIL** (ç FA, primary rule, only) |

## 1. A: SEQQDEREPLAY2-S11 — does λ=2 fix the caps clause at λ1's DE retention?

### Paired DE (primary retention quantity)

Per-item PER = edits/ref_len; units = sentences (100/100 both sides every
pair, coverage 1.000 vs candidate and vs baseline, 0 only-one-side items).

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQQDEREPLAY2 vs DEACQ-S11 parent** | 0.0878 | 0.0835 | **+0.0043 [−0.0013, +0.0103]** | 1.0 | 45/11/44 | 3 / 3 |
| SEQQDEREPLAY2 vs SEQDEREPLAY λ1 (single-variable: λ 1→2) | 0.0878 | 0.0830 | +0.0048 [−0.0009, +0.0110] | 0.219 | 46/20/34 | 3 / 2 |
| SEQDEREPLAY λ1 vs parent (recheck, same run) | 0.0830 | 0.0835 | −0.0005 [−0.0047, +0.0036] | 1.0 | 46/9/45 | 2 / 3 |

Own-bootstrap CIs: vs parent +0.0043 [−0.0013,+0.0104]; vs λ1 +0.0048
[−0.0009,+0.0110]; λ1-vs-parent recheck −0.0005 [−0.0046,+0.0036] — the
recheck reproduces the λ1 readout exactly (`paired_de.csv`, `paired_stit.json`).

Reading (MEASURED):
- **DE retention is kept, with a small nominal λ2 cost.** A sits +0.0043 above
  its parent (CI straddles 0, 44 better / 45 worse units) vs λ1's −0.0005.
  §37 DE gate: PASS both clauses (point margin 0.0107; CI-upper margin 0.0097)
  — a comfortable pass, though no longer parent parity at the point estimate.
- The single-variable λ contrast (+0.0048 vs λ1, CI mostly above 0 but
  including it; sign p 0.219) is a nominal worsening, **not** a measured
  regression: "λ2 costs DE" and "λ2 is DE-neutral" are both consistent with
  the interval. Equivalence to λ1 is not established; the gated fact is that
  A remains well inside the §37 DE bounds.

### ES acquisition

SEQQDEREPLAY2 ES500: pooled PER **0.0928**, mean-utterance 0.0938, caps 1/100,
COMPLETE, valid — **PASS** ≤0.095 pooled (margin 0.0022; mean-utt margin 0.0012;
MEASURED). Paired vs λ1-DEREPLAY ES (same 100 items, coverage 1.000): mean-utt
Δ **+0.0001 [−0.0084, +0.0091]** (STIT; own bootstrap +0.0001 [−0.0086,+0.0092]),
sign p 0.916, units 44 worse / 10 tied / 46 better, caps 1 vs 0. (λ1 ES for
reference: pooled 0.0899, mean-utt 0.0937, caps 0.)
Reading: no material ES cost of λ-escalation on the gated quantity; the pooled
margin over the bound is thin (0.0022) and both forms sit close to 0.095 —
gate PASS as written, flagged as a thin margin, not equivalence.

### PV panel (scored via queue, all PASS)

Valid languages (identical in all arms): **cs, en, it, sw, xh valid; hi, rw,
yo invalid**.

Per-language paired Δ SEQQDEREPLAY2 vs parent (mean-utt; STIT t-intervals at
12 units; caps SEQQDEREPLAY2/parent items):

| lang | valid | Δ (STIT 95% CI) | caps SEQQDEREPLAY2/parent |
|---|---|---|---|
| cs | ✓ | +0.0017 [−0.0208, +0.0242] | 0 / 0 |
| en | ✓ | −0.0115 [−0.0314, +0.0084] | 0 / 0 |
| it | ✓ | +0.0118 [+0.0029, +0.0207] | 0 / 1 |
| sw | ✓ | −0.0020 [−0.0660, +0.0620] | 0 / 0 |
| xh | ✓ | +0.0129 [−0.0236, +0.0493] | 0 / 0 |
| hi | ✗ | +0.0145 [−0.0119, +0.0409] | 1 / 1 |
| rw | ✗ | +0.0556 [−0.0124, +0.1236] | 0 / 0 |
| yo | ✗ | −0.0068 [−0.0280, +0.0144] | 11 / 6 |

Macro over valid languages vs parent: **+0.0026**, STIT ALL_CALIBRATED CI
[−0.0112, **+0.0163**]; stratified macro bootstrap +0.0026 [−0.0112, +0.0163].
CI-upper ≤ +0.020 → **PASS** §37 PV-macro clause (MEASURED; margin 0.0037 —
thinner than λ1's +0.0148-upper pass, still inside). Vs λ1-DEREPLAY: macro
+0.0001 [−0.0116, +0.0113] STIT — mean-PER indistinguishable between λ points.

Caps (historical **valid-only** definition; all-lang in parentheses):

| arm | valid-only caps | all-lang caps | composition (valid) |
|---|---|---|---|
| **SEQQDEREPLAY2 (λ2)** | **0** | 12 | — (yo 11, hi 1 invalid) |
| SEQDEREPLAY λ1 | 5 | 16 | en 4, it 1 |
| DEACQ parent | 1 | 8 | it 1 |

**The caps clause is fixed by λ=2.0 on the gated (valid-only) definition:
0 ≤ 3 PASS**, vs λ1's 5 FAIL. The λ1 failure was concentrated in en (4 caps);
A has zero en caps (vs λ1: 0 vs 4 valid caps, STIT sentence-wise 0 worse /
5 better units over valid languages, p=0.0625). Caveats stated exactly:
(i) all-lang caps are 12 (invalid yo 11 vs parent 6 — yo worsens nominally,
descriptive only, uncalibrated); under an all-lang reading of ≤3 every arm
including the parent fails, which is why the historical valid-only definition
is the gated one throughout this family (λ1 readout §3); (ii) a 0-count on
120 items is a small-count outcome — the MEASURED fact is "0 observed", the
interval statement is that the data are consistent with a low valid-cap rate,
not proof of zero rate.

### ç|x cell on SEQQDEREPLAY2 DE generations

Identical chain to the λ1-DEREPLAY readout: `make_panels.py gen` joins
100/100 SEQQDEREPLAY2 DE wavs to `de_dose/eval_manifest.jsonl`;
`contrast_export.py --pairs "ç:x"` (pinned recogniser xlsr-53 snapshot
`2c733782…`, STIT pin `8b9631f`, neutral ç→x timing token) reads **296/296
selected tokens (coverage 1.000)** — ç 226/226, x 70/70; 89/100 files carry a
token, 0 abstentions (`gen_de_dereplay2.summary.json`).

Primary rule = real-speech calibration `calib_de_cx.json` (threshold −3.8497,
one-vs-rest; real→real AUC 0.9562, validated), the certified QUOTABLE rule for
codec audio (`codec_compare_de_cx.json`: codec→codec AUC 0.9418/BA 0.9291;
cross real-rule-on-codec recall 0.9232, twin FA 0.0330, ΔFA −0.0045, coverage
0.9944). Codec-fitted rule (threshold −3.7168) as sensitivity.

| system / rule | ç recall | x FA | cell gate (≥0.95 / ≤0.05) |
|---|---|---|---|
| **SEQQDEREPLAY2, real rule (primary)** | **225/226 = 0.9956** | **6/70 = 0.0857** | recall **PASS** (10 tokens above the 215 minimum); FA **FAIL** (3 tokens over the 3/70 maximum passing count) |
| SEQQDEREPLAY2, codec rule (sensitivity) | 225/226 = 0.9956 | 5/70 = 0.0714 | FA **FAIL** (2 tokens over) |
| SEQDEREPLAY λ1, real rule (λ1 readout §4) | 224/226 = 0.9912 | 2/70 = 0.0286 | PASS both |
| DEACQ parent s11 (contrasts §4) | 225/226 = 0.9956 | **5/70 = 0.0714** | FA fail — baseline |

**Caveats, stated exactly:** (i) unlike λ1's one-token FA margin, A's FA fails
under **both** calibration rules (6 and 5 tokens), so this is not a
rule-choice flip; (ii) the parent itself fails FA at 5/70 (real rule), and A
is one token above the parent on that rule — per the standing do-not-branch
rule, no branch is taken on one-token FA differences vs the parent; the
cell verdict is **MEASURED-but-fragile: recall clearly retained at parent
level (0.9956, identical count), FA FAIL under both rules, nominally worse
than λ1-DEREPLAY by 4 tokens (6 vs 2, real rule)**. Whether λ-escalation
caused the FA move is INCONCLUSIVE at these counts (no paired token-level
test is claimed; the arms share the same 70 x tokens and the discordance is
a handful of tokens). Substantively the ich-Laut identity is retained —
concordant with DE PER staying inside the gate — but the FA clause as
written fails, and §37 is conjunctive. Any promotion relying on ç|x still
owes the independent exporter/calibration review.

### Training telemetry: λ2 dose vs λ1-DEREPLAY

`train_telemetry.jsonl` holds **20 recorded rows** (steps 1–10, then every 50
to 500) in both arms; no per-term gradient norms. Medians over steps ≥50
(n=10), matching prior readouts. Definitions (objective3.py):
`anchor_vel_weighted_ratio` = λ_vel·vel/flow; raw `anchor_vel` is the
unweighted drift.

| quantity | SEQQDEREPLAY2 (λ=2) late median | λ1-DEREPLAY late median | ratio | step500 λ2/λ1 |
|---|---|---|---|---|
| anchor_vel_weighted_ratio (λ·vel/flow) | 0.01119 | 0.00781 | **1.43×** | 0.01339 / 0.00848 = 1.58× |
| anchor_vel (raw) | 0.00158 | 0.00230 | 0.69× | 0.00214 / 0.00269 = 0.80× |
| anchor_vel_rel | 0.00107 | 0.00155 | 0.69× | 0.00157 / 0.00197 = 0.80× |
| anchor_eos_weighted_ratio | 0.842 | 1.132 | 0.74× | 0.517 / 0.551 = 0.94× |
| anchor_eos (raw) | 0.0446 | 0.0492 | 0.91× | 0.0398 / 0.0447 = 0.89× |
| flow | 0.3080 | 0.3073 | Δ +0.0007 | 0.3202 / 0.3174 = 1.01× |

Reading (MEASURED, loss-trajectory only): doubling λ_vel did **not** double
the realised anchor dose — the weighted term rises only 1.43× at the late
median (1.58× at step 500) because the stronger penalty suppresses the raw
velocity drift itself to 0.69× (0.80× at step 500). The student stays closer
to the parent in velocity space, but with diminishing returns in loss-share
terms (weighted vel ≈1.1% of flow at λ2 vs ≈0.8% at λ1). EOS-pathway medians
move modestly (0.74–0.91×) with wide row-to-row ranges in both arms
(λ2 range 0.049–10.48), so single-row step-500 EOS ratios are not interpreted.
Late `flow` is effectively unchanged (Δ +0.0007), concordant with the null ES
paired Δ. **Not measurable:** any DE-specific drift/dose (rows aggregate all
replay languages).

**A overall (§37 conjunctive): FAIL at s11 on the ç FA clause alone.** The
λ=2 escalation answers the §48 question directly: the PV caps clause is fixed
(0 valid-only vs λ1's 5) and DE retention stays inside both §37 bounds
(+0.0043, CI-upper +0.0103), with ES and PV-macro also passing — but the ç|x
FA fails under both calibration rules (6/70 real, 5/70 codec), where λ1
passed at 2/70. For the tested form this is a NEGATIVE only for "λ2-DE-replay
satisfies all §37 bounds jointly at s11"; the caps fix and the DE/ES/PV-macro
passes are MEASURED.

## 2. B: SEQQDEREPLAY-S23 — seed replication of DE retention + caps

### Paired DE vs parent (seed replication of the corrected form)

Parent gens are on dgx (`DEACQ-S23E500-EMA` / `DEACQ-S23PV500-EMA`); their
`recognition.json` files were copied dgx→local→dgx2 into the mirror with
SHA-256 verification at each hop (DE `676f0a0d…`, PV `1bdb701d…` — identical
to the hashes quoted in `reviews/20261217_cleanarms/REPORT.md` §6; parent
`config.json` `8c491d74…` likewise). B's own config names the parent
checkpoint sha `657efc17…` (DEACQ-S23 ckpt500 EMA), matching cleanarms.

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQQDEREPLAY-S23 vs DEACQ-S23 parent** | 0.0854 | 0.0866 | **−0.0012 [−0.0074, +0.0049]** | 0.741 | 39/18/43 | 1 / 3 |
| SEQQDEREPLAY-S23 vs SEQDIST-S23C λ1 DE-excluded (context: +DE replay at s23) | 0.0854 | 0.0981 | −0.0127 [−0.0205, −0.0043] | 0.0007 | 29/9/62 | 1 / 5 |

Own-bootstrap CIs: vs parent −0.0012 [−0.0075,+0.0050]; vs S23C −0.0127
[−0.0206,−0.0045] (`B_s23/paired_de.csv`). Coverage 1.000, 100/100 units.

**Seed-replication verdict (MEASURED deltas; cross-seed juxtaposition is the
interpretation, parents differ): DE retention replicates.** λ1-DEREPLAY vs
parent: s11 **−0.0005 [−0.0047,+0.0036]** (rechecked in the A run, §1) vs
s23 **−0.0012 [−0.0074,+0.0049]** — point estimates within 0.0007 of each
other, CIs overlapping almost completely, both straddling 0 (parity within
noise, not proven equivalence). The s23 single-variable contrast vs the
DE-excluded clean λ1 (−0.0127, CI entirely below 0) is the s23 counterpart
of the s11 −0.0149: adding DE rows to replay under distillation removes the
DE regression at **both** seeds. §37 DE clause: PASS at both seeds for λ1.

### ES acquisition

SEQQDEREPLAY-S23 ES500: pooled PER **0.0868**, mean-utterance 0.0896, caps
0/100, COMPLETE — **PASS** ≤0.095 (margin 0.0082; MEASURED). Paired vs
SEQDIST-S23C ES (context): Δ −0.0019 [−0.0093,+0.0058], sign p 0.594 — no
material ES difference between DE-inclusive and DE-excluded λ1 at s23.

### PV panel (scored via queue, all PASS; §4)

Per-language paired Δ B vs DEACQ-S23 parent (STIT; caps B/parent):
cs −0.0011 (0/0), en −0.0103 (1/0), it −0.0028 (1/0), sw +0.0124 (0/0),
xh +0.0178 (1/0); invalid descriptively: hi −0.0141 (0/1), rw −0.0396 (0/1),
yo −0.0106 (9/10).

Macro vs parent: **+0.0032**, STIT ALL_CALIBRATED CI [−0.0084, **+0.0148**]
(stratified +0.0032 [−0.0085, +0.0140]) → CI-upper clause **PASS**.

Caps: B **valid-only 3** (en 1, it 1, xh 1), all-lang 12 (yo 9); parent23
valid-only 0 (all-lang 12); SEQDIST-S23C valid-only 4. Against ≤3: **PASS**
on the historical valid-only definition — exactly at the bound, by three
single caps spread over three languages (vs parent STIT sentence-wise 3
worse / 0 better, p=0.25). **Caps by seed at λ1-DEREPLAY: s11 5 FAIL, s23 3
PASS** — the caps clause is seed-variable at λ=1 (and fixed at 0 by λ=2 at
s11, §1); no cross-seed caps claim beyond those two counts is made.

### ç|x cell on SEQQDEREPLAY-S23 DE generations (cheap chain, run here)

`make_panels.py gen` 100/100; exporter (pinned xlsr-53 `2c733782…`, STIT
`8b9631f`) reads **296/296 tokens (coverage 1.000)** — ç 226/226, x 70/70;
89/100 files, 0 abstentions (`B_s23/gen_de_dereplay23.summary.json`).

| system / rule | ç recall | x FA | cell gate |
|---|---|---|---|
| **SEQQDEREPLAY-S23, real rule (primary)** | **225/226 = 0.9956** | **5/70 = 0.0714** | recall **PASS**; FA **FAIL** (2 tokens over the 3/70 maximum) |
| SEQQDEREPLAY-S23, codec rule | 225/226 = 0.9956 | 3/70 = 0.0429 | PASS both |

Caveats, stated exactly: (i) the verdict **flips with the calibration rule**
(ΔFA = 2 tokens: 5 vs 3) — fragile, do-not-branch; (ii) **no s23-parent ç
cell was run** (the parent-FA reference 5/70 is the s11 DEACQ parent; whether
DEACQ-S23's own FA sits in the same failing band is NOT verified here — the
same stated gap as cleanarms B); (iii) recall 0.9956 matches the s11 parent
and λ1-DEREPLAY counts (225/226, 224/226). Cell: MEASURED-but-fragile;
FAIL as written under the primary rule.

Telemetry (context only, not a deliverable): B late-median
`anchor_vel_weighted_ratio` 0.0090 vs SEQDIST-S23C 0.0096 (0.94×) — DE
inclusion did not change the aggregate anchor dose at s23, concordant with
the s11 telemetry reading (`B_s23/telemetry_rows.csv`).

## 3. Joint §37 verdict and recommendation inputs

**Does any arm pass ALL §37 clauses incl. caps ≤3 valid-only? No.**
- A (λ2 s11): DE PASS, ES PASS, PV-macro PASS, **caps PASS (0 — fixed)**,
  ç FA **FAIL under both rules** (6/70 real, 5/70 codec). Overall FAIL.
- B (λ1 s23): DE PASS, ES PASS, PV-macro PASS, **caps PASS (3, at bound)**,
  ç FA **FAIL under the primary real rule** (5/70), PASS under codec (3/70).
  Overall FAIL as written.
- For reference λ1-DEREPLAY s11 (prior readout): FAIL caps only (5), ç PASS.
  So across the three DE-inclusive screen points, each fails a *different*
  single clause: λ1-s11 caps, λ2-s11 ç-FA, λ1-s23 ç-FA(primary). The clause
  that blocks every point is measured; no gate was weakened.

**What replicates:** DE retention of the DE-inclusive λ1 form across seeds
(−0.0005 / −0.0012 vs respective parents, CIs overlapping almost completely;
single-variable gain vs DE-excluded λ1 −0.0149 s11 / −0.0127 s23, both CIs
excluding 0). Capability replay under distillation is thus SUPPORTED at two
seeds for the combined corrected form (scope caveats of the λ1 readout §6
carry over: bundled mechanism, one panel per seed).

**Recommendation inputs for the coordinator (not a promotion decision):**
1. **Promotable parent candidate: none under §37 as written.** The closest
   recipe form is λ1-DEREPLAY (DE-inclusive, λ_vel=1.0): it passes DE/ES/
   PV-macro at both seeds and caps at s23, failing caps at s11 (5) and ç-FA
   primary at s23 (5/70, codec-passing). λ2 is **not** the candidate form:
   it buys the s11 caps fix (0) at a nominal DE cost (+0.0048 vs λ1) and a
   both-rules ç-FA failure at s11 — a worse joint profile than λ1.
2. **The blocking measurement is now ç FA**, at 5–6/70 against a ≤3/70 bound,
   in a band where the s11 parent itself sits (5/70) and where verdicts flip
   with calibration rule (B) or by 1–2 tokens (A vs parent). Before any
   λ/form decision is branched on it: (a) run the missing s23-parent ç cell
   (cheap, same chain); (b) the exporter/calibration chain still owes
   independent review — its FA resolution (±2 tokens between rules) is the
   size of the effect being gated on.
3. **Remaining gaps:** s23-parent ç cell (above); λ2 at s23 was not run and
   would be needed to test whether λ2's both-rules FA failure replicates or
   is s11-specific (seed-lottery precedent forbids assuming either); PV caps
   remain seed-variable at λ1 (5 vs 3) with yo/all-lang caps failing ≤3 in
   every arm incl. parents (uncalibrated language, descriptive); ES margins
   are thin at λ2-s11 (0.0022 pooled); no listening, no equivalence claims
   (all DE-vs-parent CIs straddle 0 — parity within noise).

## 4. Provenance, queue state, wait-check, copies

Queue entries (read from each worker's `queues/standalone.json` at readout):
**all PASS** for both arms — A `SA-E1-DGX-SEQDEREPLAY2-11-{TRAIN,DE500-GEN,
DE500-SCORE,E500-GEN,E500-SCORE,PV500-GEN,PV500-SCORE}` (23:05–23:34 UTC);
B `SA-E1-DGX2-SEQDEREPLAY23-{…same suffixes}` (23:15–23:45 UTC).

Wait-check narrative (the one ≤600 s watcher authorised by the tasking,
20 × 30 s label-only checks on dgx2): B PV500-GEN was RUNNING from
23:39:21 UTC with SCORE PENDING at first check. The watcher found
`SEQQDEREPLAY-S23PV500-EMA_preserve/recognition.json` at iter 12,
23:45:22 UTC — the second PV500-SCORE finished PASS (GEN 23:39:21–23:43:07,
SCORE 23:43:08–23:45:22). **No manual
`preserve_score.sh` was needed or performed for either arm.**

Cross-worker copies (hash-verified, SHA-256 identical on source dgx, local
copy, and dgx2 mirror): DEACQ-S23 DE recognition (`676f0a0d…`), PV
recognition (`1bdb701d…`), DEACQ-S23 `train/config.json` (`8c491d74…`).
dgx2-native B/S23C files were symlinked into the mirror; deployed trees
untouched; scratch `/tmp/dereplay2_readout/` on both workers removed after
readout (token-level exporter extracts remained only in scratch, as in prior
readouts).

## 5. NOT verified / limits

- **One seed per new arm.** A is s11-only; B is s23-only. The λ1-DEREPLAY
  DE-retention replication (§2) compares two single-seed estimates against
  *different* parents — MEASURED deltas, cross-seed reading is interpretation.
  λ2 has no s23 point; its both-rules ç-FA failure (§1) may be s11-specific
  (the §28 seed-lottery precedent: an anchor effect present at s11, inert at
  s23). Caps at λ1 are seed-variable (5 vs 3).
- **ç cells are provisional and fragile.** Exporter/calibration chain not yet
  independent-reviewed; generated-vs-real domain gap unmeasured even under
  the QUOTABLE codec tier. FA counts are 5–6/70 against a 3/70 bound, the
  s11 parent itself fails at 5/70, and B's verdict flips with the rule.
  Per the standing rule, 1–2-token FA differences (A vs parent) are not
  branched on; A's both-rules failure and +4-token Δ vs λ1-DEREPLAY are
  reported as MEASURED-but-fragile, mechanism INCONCLUSIVE. **No s23-parent
  ç cell was run** (stated gap, same as cleanarms B).
- **Mechanism bundle (carried from the λ1 readout):** DE-inclusive replay
  bundles native-flow-on-DE, vel/eos anchoring on DE, and PV-share dilution;
  no DE-replay-without-distillation control exists at either seed.
- **Telemetry is 20 aggregated rows per arm**, no per-step or per-term-gradient
  resolution; loss shares ≠ gradient shares. A's weighted-ratio reading
  (1.43×) is a loss-trajectory statement; there is no DE-specific dose.
- **PV caps:** gated definition is historical valid-only (cs/en/it/sw/xh,
  120 items). All-lang caps (12/12/16 for A/B/λ1) exceed ≤3 in every arm
  including both parents, driven by invalid yo (9–11) — descriptive only.
  A's 0 valid-only caps is a 0-count on 120 items, not a proven zero rate.
  PV per-language CIs at 12 units are STIT t-intervals; macro CI over 60
  valid units. B's caps PASS is exactly at the bound (3).
- **Recognition files taken as produced** (all via PASS queue entries, §4);
  not re-scored. Checkpoint hashes of scored EMA exports not re-verified
  beyond config parentage (parent shas `540bfcdb…`/`657efc17…` from train
  configs); generation provenance panel-join-verified for the ç cells
  (100/100 each) but not audited item-by-item beyond that. Cross-worker
  parent copies ARE hash-verified (§2/§6).
- **No listening performed**; PER/caps/posterior shares are recogniser-mediated.
- Rule-0 as originally designed remains void for DE (§46 addendum); its
  prepared in-pool panel is a secondary eval — not run here, not needed for
  the §37 verdicts above.

## Appendix — commands executed

## Appendix — commands executed (all analysis Python on the workers via
## $UPB_STAGE/cpu.sh after `cd ~/upb && . standalone/env.sh`; STIT pin
## ~/upb-runtime/stit/8b9631f/src)

Scratch: dgx `/tmp/dereplay2_readout/` (script + exporter + calib copies from
this repo; no deployed tree touched) and dgx2 `/tmp/dereplay2_readout/`
(mirror `nc1/` with symlinks + hash-verified copies; same script/calib
copies), both removed after readout. One ≤600 s watcher (30 s cadence) for
B PV recognition presence (§4) — no other polling, no manual scoring.
`seed_replication.csv` was assembled locally by `make_replication_csv.py`
(pure stdlib) from the two workers' `summary.json` outputs copied back.

```
$UPB_STAGE/cpu.sh /tmp/dereplay2_readout/analyze_dereplay2.py ~/upb-runtime/exp/nc1 /tmp/dereplay2_readout/out/A_s11 a_s11   (dgx)
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/dereplay2_readout/out/A_s11/paired_stit.json \
  dereplay2DE_vs_parent=... dereplay2DE_vs_dereplay1=... dereplay1DE_vs_parent=... \
  dereplay2ES_vs_dereplay1=... dereplay2PV_vs_parent=... dereplay2PV_vs_dereplay1=...   (B=~/upb-runtime/exp/nc1)
$UPB_STAGE/cpu.sh /tmp/dereplay2_readout/analyze_dereplay2.py /tmp/dereplay2_readout/nc1 /tmp/dereplay2_readout/out/B_s23 b_s23   (dgx2, mirror root)
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/dereplay2_readout/out/B_s23/paired_stit.json \
  dereplay23DE_vs_parent=... dereplay23DE_vs_seqdist23c=... dereplay23ES_vs_seqdist23c=... \
  dereplay23PV_vs_parent=... dereplay23PV_vs_seqdist23c=...   (B=/tmp/dereplay2_readout/nc1)
$UPB_STAGE/cpu.sh /tmp/dereplay2_readout/make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQQDEREPLAY2-S11DE-EMA/gen_de500/wav /tmp/dereplay2_readout/genpanel_de_dereplay2.jsonl   (dgx; dgx2: SEQQDEREPLAY-S23DE-EMA + genpanel_de_dereplay23)
$UPB_STAGE/cpu.sh /tmp/dereplay2_readout/contrast_export.py /tmp/dereplay2_readout/genpanel_de_dereplay2.jsonl \
  /tmp/dereplay2_readout/gen_de_dereplay2.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_dereplay2_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/dereplay2_readout/out/A_s11/gen_de_dereplay2.summary.json   (dgx2: de_gen_dereplay23_s23 → out/B_s23/)
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/dereplay2_readout/out/A_s11/apply_dereplay2_de_cx_real.json \
  /tmp/dereplay2_readout/calib_de_cx.json "ç,x" dereplay2_s11=/tmp/dereplay2_readout/gen_de_dereplay2.jsonl --one-vs-rest
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/dereplay2_readout/out/A_s11/apply_dereplay2_de_cx_codec.json \
  /tmp/dereplay2_readout/calib_codec_de_cx.json "ç,x" dereplay2_s11=/tmp/dereplay2_readout/gen_de_dereplay2.jsonl --one-vs-rest
(same apply pair on dgx2 for B: apply_dereplay23_de_cx_{real,codec}.json, system dereplay23_s23)
```

Outputs in this directory: `analyze_dereplay2.py`, `make_replication_csv.py`,
`seed_replication.csv`, this REPORT.md; per arm — `A_s11/` and `B_s23/`
(summary.json, unpaired/paired_de/paired_es/paired_pv/telemetry_rows.csv,
paired_stit.json, apply_*_de_cx_{real,codec}.json, gen_de_*.summary.json).
The token-level exporter extracts and scratch panels remained in the worker
scratch and were removed with it; reproducible from the commands above
(calib sources: `reviews/20261217_contrasts/calib/`; exporter sources:
`reviews/20261217_contrasts/make_panels.py`, `contrast_export.py`).
