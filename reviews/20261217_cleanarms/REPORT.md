# Clean arms — SEQZ2-S11 (A), SEQDIST-S23C (B), SEQREP-S23R (C): paired readouts (2026-12-17)

CPU-only paired readouts of the three §47 clean attribution arms. All numbers below were
recomputed from the recognition artifacts; preliminary unpaired numbers in the tasking were
treated as unverified and re-derived (they match: A DE pooled 0.0915 caps 4, ES 0.0897 caps 1,
PV valid-only caps 2; C DE pooled 0.1153, ES 0.0829 — §1–§3). No GPU job was queued and no
queue entry was created or modified. **No manual `preserve_score.sh` was performed**: every
score below came from a PASS queue entry (§6). The only worker writes were a scratch mirror
`/tmp/cleanarms_readout/` on dgx2 (symlinks to dgx2-native files; SHA-256-verified copies of
dgx files, hashes in §6), removed after readout except the copied outputs. All Python ran via
`$UPB_STAGE/cpu.sh` after `cd ~/upb && . standalone/env.sh`.

All three arms are the exact SEQDIST λ_vel=1.0 seqrep recipe unless stated, with **DE excluded
from `replay_languages` in all three** (SEQ46-01 caveat applies uniformly; these are not the
DE-included SEQDEREPLAY form). Primary CIs are the deployed STIT paired tool
(`experiments/nc1/paired_recognition.py`, percentile bootstrap over sentence-units, boot=10000,
STIT pin `8b9631f`); the independent bootstrap in `analyze_cleanarms.py` (seed 20261217,
20000 reps) agrees to ≤0.0004 on every DE/ES contrast and ≤0.0008 on PV macro.

**Status: PROVISIONAL** (one seed per arm; the ç|x exporter/calibration chain is the
provisional one of `reviews/20261217_contrasts/REPORT.md` §1 — unit-tested, not yet
independent-reviewed; see §7).

## Arm identity (verified from train config.json, not assumed)

Extracted by `analyze_cleanarms.py` (`summary.json` → `configs`). Exact values:

| field | A: SEQZ2-S11 (dgx2) | B: SEQDIST-S23C (dgx2) | C: SEQREP-S23R (dgx) | λ1 comparator: SEQDIST-S11 (dgx) |
|---|---|---|---|---|
| parent | DEACQ-S11 ckpt500 EMA, sha `540bfcdb…` | DEACQ-S23 ckpt500 EMA, sha `657efc17…` | same DEACQ-S23 sha | same DEACQ-S11 sha |
| `anchor_vel_weight` (λ_vel) | 1.0 | 1.0 | **0.0** | 1.0 |
| `anchor_vel_null_prob` | 0.0 | 0.0 | 0.0 | 0.0 |
| `anchor_eos_weight` | 0.01 | 0.01 | **0.0** | 0.01 |
| `anchor_z_weight` | **0.5** | 0.0 | 0.0 | 0.0 |
| `replay_languages` | `en,it,hi,xh,yo,sw,cs` (no de) | same (no de) | same (no de) | same (no de) |
| `replay_rows` | 2099 | 2099 | 2099 | 2099 |
| replay manifest | `seqrep_replay/replay_mixed.jsonl` sha `ebbbd45f…` | same sha | same sha | same sha |
| seed / steps / donor | 11 / 500 / ES R1 share 0.25 | 23 / 500 / same | 23 / 500 / same | 11 / 500 / same |

So A is λ1 + `anchor_z_weight` 0.5 **only** (clean anchor_z attribution vs λ1); B is the exact
λ1 recipe at seed 23 on the seqrep replay; C is the matched no-velocity **and** no-eos-anchor
control at seed 23 (hence B−C bundles vel+eos jointly, exactly as the s11 SEQDIST-vs-SEQREP
contrast did; there is no s23 SEQANCH-style vel-only isolation).

**Replay difference for B vs the earlier SEQDIST-S23-as-run (explicit):** the as-run arm
(`reviews/20261217_seqdist2/REPORT.md` §6) trained on the r9pool7s replay — config
`replay_rows` **2997**, manifest sha `44005561…` — because dgx2's deployed `run_train.sh`
hard-coded r9pool7s (SUPERVISED_TRACK §47 / SEQ46-02). B (SEQDIST-S23C) trains on the seqrep
replay — **2099 rows**, sha `ebbbd45f…`. Parent, seed, λ, eos, donor and steps are identical.
The B-vs-as-run paired contrast in §2 measures this replay-manifest/pool change at s23.

Generations at EMA 500 (`gen_de500`/`gen_es500`/`gen_pv`), recognition `upb_true_cfg2`; DE/ES
100 items, PV 188 items / 94 sentence-units (valid languages cs, en, it, sw, xh; hi, rw, yo
invalid in every arm). Every paired contrast below is on the full common item sets
(100/100 DE and ES, 120/120 valid-PV items, coverage 1.000 both sides, 0 only-one-side items).

## Verdict summary (§37 gates, per arm)

| §37 clause | criterion | A: SEQZ2 | B: SEQDIST-S23C | C: SEQREP-S23R (control, descriptive) |
|---|---|---|---|---|
| DE retention vs parent | point ≤+0.015 and CI-upper ≤+0.020 | +0.0108, CI-upper +0.0237 — **FAIL** (CI clause) | +0.0115, CI-upper +0.0191 — **PASS both** | +0.0299, CI-upper +0.0408 — FAIL |
| ES acquisition | pooled ≤0.095 | 0.0897 — **PASS** | 0.0874 — **PASS** | 0.0829 — PASS |
| PV macro vs parent | CI-upper ≤+0.020 | +0.0095, upper +0.0208 (STIT) — **FAIL** (borderline) | −0.0050, upper +0.0061 — **PASS** | +0.0072, upper +0.0225 — FAIL |
| PV caps (historical valid-only) | ≤3 | **2** — PASS (all-lang 11) | **4** — FAIL (all-lang 14) | 6 — FAIL (all-lang 14) |
| ç\|x cell | recall ≥0.95, FA ≤0.05 | recall PASS; FA **FAIL real rule** 4/70, PASS codec 2/70 | recall PASS; FA **FAIL real rule** 6/70, PASS codec 3/70 | NOT RUN |

Overall §37 screen: **A FAIL** (DE CI-upper, PV-macro CI-upper by 0.0008, ç FA under the primary
real rule); **B FAIL** (PV caps 4>3 and ç FA under the primary real rule — its DE, ES and
PV-macro clauses all pass). These are NEGATIVEs only for the conjunctive §37 form at the tested
seed/recipe; the clause-level deltas are MEASURED. Arm-specific attribution verdicts are in
§1 (A anchor_z: **STALLS**), §2 (B vs-parent residual replicates; clean replay vs as-run: no
material DE move) and §4 (s23 distillation gain replicates at s11 magnitude class).

## 1. A: SEQZ2-S11 — anchor_z attribution (λ1 + z0.5 vs λ1)

### Paired DE (primary attribution contrast)

| pair (candidate vs baseline) | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQZ2 vs SEQDIST λ1** (single-variable: +anchor_z 0.5) | 0.0944 | 0.0979 | **−0.0035 [−0.0134, +0.0092]** | 0.0060 | 29/16/55 | 4 / 8 |
| SEQZ2 vs DEACQ-S11 parent | 0.0944 | 0.0835 | +0.0108 [+0.0008, +0.0237] | 0.353 | 52/6/42 | 4 / 3 |
| SEQDIST λ1 vs parent (recheck, same run) | 0.0979 | 0.0835 | +0.0144 [+0.0051, +0.0237] | 0.0031 | 60/9/31 | 8 / 3 |

**Anchor_z attribution verdict: STALLS.** Against the pre-committed Neon bands referenced in
the tasking (IMPROVES requires point ≤ −0.008, and in the DESIGN §1.2 form also CI-upper < 0;
the ≤−0.005 band is the smaller practical-effect threshold): the observed point is −0.0035 —
it meets neither −0.008 nor −0.005 — and the CI [−0.0134, +0.0092] includes 0. That is the
STALLS cell (|point| < 0.008 with CI including 0), not IMPROVES and not REGRESSES (point is
negative; REGRESSES would need point ≥ +0.005/+0.008 by the same bands). Two honest nuances,
neither of which upgrades the verdict: (i) the sign test is significant (55 units better vs
29 worse, p=0.0060) — the *median* unit improves while the *mean* CI still includes 0, i.e.
a minority of larger worsenings offsets frequent small gains; (ii) DE caps nominally improve
4 vs λ1's 8 (STIT binary sign p=0.219, not significant). MEASURED for the paired deltas on
this panel/seed; "anchor_z stalls" is scoped to z=0.5 on this recipe/seed/panel.

Vs parent, SEQZ2 retains the λ1 shape: point +0.0108 passes ≤+0.015, CI-upper +0.0237 fails
≤+0.020 — §37 DE clause **FAIL** (MEASURED). Adding anchor_z removed ~0.0036 of λ1's +0.0144
point regression (~25%), not enough to bring the CI inside the gate.

### ES acquisition

SEQZ2 ES500: pooled PER **0.0897**, mean-utterance 0.0925, caps 1/100, COMPLETE, valid —
**PASS** ≤0.095 (MEASURED; prelim 0.0897/caps 1 verifies exactly). Paired vs λ1 ES (same 100
items): mean-utt Δ **+0.0014 [−0.0051, +0.0077]** (STIT), sign p 0.368, caps 1 vs 0 — no
material ES cost or gain; equivalence is not established (CI includes both −0.005 and +0.007).

### PV panel

Per-language paired Δ SEQZ2 vs parent (mean-utt; caps SEQZ2/parent items):

| lang | valid | Δ (STIT 95% CI) | caps |
|---|---|---|---|
| cs | ✓ | −0.0077 [−0.0258, +0.0104] | 0 / 0 |
| en | ✓ | +0.0060 [−0.0179, +0.0299] | 0 / 0 |
| it | ✓ | +0.0128 [−0.0012, +0.0268] | 1 / 1 |
| sw | ✓ | +0.0264 [−0.0079, +0.0607] | 0 / 0 |
| xh | ✓ | +0.0098 [−0.0333, +0.0530] | 1 / 0 |
| hi | ✗ | +0.0103 | 0 / 1 |
| rw | ✗ | +0.0202 | 0 / 0 |
| yo | ✗ | +0.0109 | 9 / 6 |

Macro over valid languages vs parent: **+0.0095**, STIT ALL_CALIBRATED CI
[−0.0020, **+0.0208**]; stratified macro bootstrap +0.0095 [−0.0017, +0.0204]. CI-upper exceeds
+0.020 under both instruments (by 0.0008 / 0.0004) → **FAIL as written, borderline**
(MEASURED). Vs λ1: macro −0.0050 [−0.0198, +0.0078] STIT (nominally better, CI includes 0).

Caps (historical valid-only; all-lang in parentheses): SEQZ2 **2 (11)** — it 1, xh 1 valid;
yo 9 invalid. λ1 4 (15), parent 1 (8). Against ≤3: SEQZ2 **PASS** valid-only (MEASURED);
the prelim "PV caps valid-only 2" verifies exactly.

### ç|x cell on SEQZ2 DE generations

Identical chain to the λ1/λ2/SEQDEREPLAY readouts: `make_panels.py gen` joins 100/100 SEQZ2 DE
wavs; `contrast_export.py --pairs "ç:x"` (pinned xlsr-53 `2c733782…`, STIT `8b9631f`) reads
**296/296 tokens (coverage 1.000)** — ç 226/226, x 70/70; 89/100 files carry a token,
0 abstentions. Primary rule = real-speech calibration `calib_de_cx.json` (the certified
QUOTABLE rule for codec audio); codec-fitted rule as sensitivity.

| system / rule | ç recall | x FA | cell gate (≥0.95 / ≤0.05) |
|---|---|---|---|
| **SEQZ2, real rule (primary)** | **222/226 = 0.9823** | **4/70 = 0.0571** | recall **PASS** (222 = 7 tokens above the 215 minimum); FA **FAIL** (one token over the 3/70 maximum passing count) |
| SEQZ2, codec rule (sensitivity) | 222/226 = 0.9823 | 2/70 = 0.0286 | PASS both |
| SEQDIST λ1 (λ1 readout §6, real) | 216/226 = 0.9558 | 3/70 = 0.0429 | PASS both |
| DEACQ-S11 parent (contrasts §4, real) | 225/226 = 0.9956 | **5/70 = 0.0714** | FA fail — baseline |

**Parent-FA caveat (binding reading):** the DEACQ parent itself fails the FA clause at 5/70,
so SEQZ2's primary-rule FA FAIL (4/70) is inside the parent's own failing band, and the two
calibration rules disagree on exactly 2 x tokens (4 vs 2). Per the standing do-not-branch
rule, no branch is taken on this one/two-token FA flip; the cell is reported as
**MEASURED-but-fragile: recall clearly retained (0.982), FA verdict rule-dependent**.
Substantively SEQZ2's ç recall is the highest of the SEQ arms (parent 0.996, SEQZ2 0.982,
λ2 0.978, λ1 0.956, zero-shot 0.314).

### Training telemetry (was anchor_z materially active?)

`train_telemetry.jsonl` holds **20 aggregated rows** (steps 1–10, then every 50 to 500) in
both arms; no per-term gradient norms. There is no logged `anchor_z` weighted-ratio field —
the weighted z contribution below is reconstructed as λ_z × raw `anchor_z` from the config
weight (0.5 for SEQZ2, 0.0 for λ1). Medians over steps ≥50 (n=10), matching prior readouts:

| quantity | λ1 (z=0) median ≥50 | SEQZ2 (z=0.5) median ≥50 | ratio | step500 λ1 → SEQZ2 |
|---|---|---|---|---|
| anchor_z (raw, unpenalised in λ1) | **0.00810** | 0.00338 | **0.42×** | 0.01070 → 0.00423 (0.40×) |
| λ_z · anchor_z (reconstructed) | 0 | 0.00169 | — | 0 → 0.00212 |
| anchor_vel_weighted_ratio (=ratio, λv=1) | 0.00902 | 0.00641 | **0.71×** | 0.01108 → 0.00808 (0.73×) |
| anchor_vel (raw) | 0.00272 | 0.00192 | 0.71× | 0.00333 → 0.00243 |
| anchor_vel_rel | 0.00181 | 0.00126 | 0.69× | 0.00219 → 0.00160 |
| anchor_eos_weighted_ratio | 1.185 | 1.092 | 0.92× | 1.426 → 1.172 |
| flow | 0.3012 | 0.3013 | Δ +0.0001 | 0.3010 → 0.3011 |

Reading (MEASURED, loss-trajectory only): the z anchor **was** materially active — penalising
z at 0.5 suppresses the realised z drift to 0.42× of λ1's unpenalised drift (late median;
0.40× at step 500), a larger-than-proportional response, while the velocity drift also falls
to 0.71× (partial feedback: the student stays closer to the parent in both function spaces).
In loss-magnitude terms the weighted z term (≈0.0017 median) plus the weighted vel term
(≈0.0019) total ~1.2% of flow (~0.30) vs λ1's vel-only ~0.9% — still small regularisers;
loss share ≠ gradient share. The outcome (§1: −0.0035, CI includes 0) is therefore not a
"term inactive" null: a realised ~2.4× reduction in z drift bought no mean-DE improvement
beyond the STALLS band on this panel/seed. Flow (the ES-rigidity proxy) is unchanged
(Δ +0.0001), concordant with the ES paired Δ +0.0014.

## 2. B: SEQDIST-S23C — clean λ1 at seed 23

### Paired DE vs parent (s23 replication of the λ1 residual)

| pair | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQDIST-S23C vs DEACQ-S23 parent** | 0.0981 | 0.0866 | **+0.0115 [+0.0033, +0.0191]** | 0.0017 | 62/7/31 | 5 / 3 |
| SEQDIST-S23C vs SEQDIST-S23-as-run (clean vs r9pool replay) | 0.0981 | 0.1005 | −0.0024 [−0.0110, +0.0052] | 0.914 | 42/14/44 | 5 / 7 |
| SEQDIST-S23-as-run vs parent (recheck) | 0.1005 | 0.0866 | +0.0139 [+0.0057, +0.0223] | 0.0055 | 58/11/31 | 7 / 3 |

Reading (MEASURED):
- **The λ1 vs-parent DE residual replicates at s23 on the clean recipe:** +0.0115
  (B-clean) vs +0.0144 (s11 λ1) vs +0.0139 (s23-as-run). All three intervals lie entirely
  above 0 and overlap heavily — the residual regression (~+0.012–0.014) is a stable property
  of this recipe family on this panel, across seeds and across the two replay pools.
  B is the first of the three to satisfy **both** §37 DE clauses (point +0.0115 ≤ +0.015;
  CI-upper +0.0191 ≤ +0.020) — PASS, with the CI-upper margin 0.0009.
- **The replay correction alone does not move the s23 DE residual:** clean-vs-as-run paired
  Δ = −0.0024 [−0.0110, +0.0052] (sign p 0.914; 44 better / 42 worse units). The seqrep-pool
  (2099 rows) and r9pool7s-pool (2997 rows) replays leave DE retention statistically
  indistinguishable at s23. This does **not** contradict SEQDEREPLAY-s11 (which added DE rows
  to replay_languages and removed the regression): B deliberately keeps DE excluded, so B
  tests the manifest/pool swap only, not DE-capability replay. The two statements are
  compatible: pool identity (both DE-excluded) is inert here; DE inclusion (SEQDEREPLAY) is
  the active ingredient at s11.

### ES acquisition

SEQDIST-S23C ES500: pooled PER **0.0874**, mean-utterance 0.0915, caps 0/100, COMPLETE —
**PASS** ≤0.095 (MEASURED). Paired vs as-run ES: Δ −0.0028 [−0.0101, +0.0044] (clean nominally
better, CI includes 0); vs control C below (§4).

### PV panel

Per-language paired Δ B vs DEACQ-S23 parent (valid langs; caps B/parent):
cs +0.0001 (0/0), en −0.0051 (1/0), it −0.0045 (1/0), sw −0.0093 (1/0), xh −0.0064 (1/0);
invalid descriptively: hi (0/1), rw (1/1), yo (9/10) caps.

Macro vs parent: **−0.0050**, STIT ALL_CALIBRATED CI [−0.0174, **+0.0061**] (stratified
−0.0050 [−0.0176, +0.0062]) → CI-upper clause **PASS** — B's PV mean PER is nominally
*better* than its parent, unlike s11 λ1 (+0.0145, FAIL). Vs as-run: macro −0.0039
[−0.0187, +0.0103], CI includes 0.

Caps: B **valid-only 4** (en/it/sw/xh 1 each), all-lang 14 (yo 9); parent23 0 (12);
as-run s23 9 (21). Against ≤3: **FAIL by one item** under the historical valid-only
definition (STIT sentence-wise 4 worse / 0 better vs parent, p=0.125 — four single caps
spread over four languages/sentences, not a concentration). The clean replay halves the
as-run caps count (4 vs 9) but does not bring B inside the bound. This caps clause (with
ç FA below) is what fails B's §37 screen.

### ç|x cell on SEQDIST-S23C DE generations (same exporter, cheap — run here)

`make_panels.py gen` 100/100; exporter reads **296/296 tokens (coverage 1.000)**, 89/100 files,
0 abstentions. Primary real rule + codec sensitivity:

| system / rule | ç recall | x FA | cell gate |
|---|---|---|---|
| **SEQDIST-S23C, real rule (primary)** | **217/226 = 0.9602** | **6/70 = 0.0857** | recall **PASS** (2 tokens above the 215 minimum); FA **FAIL** (3 tokens over the 3/70 maximum) |
| SEQDIST-S23C, codec rule | 217/226 = 0.9602 | 3/70 = 0.0429 | PASS both |

Caveats, stated exactly: (i) the verdict flips with the calibration rule (ΔFA = 3 tokens) —
fragile, do-not-branch; (ii) **no s23-parent ç cell was run** in this readout (the parent-FA
reference 5/70 is the s11 DEACQ parent from contrasts §4; whether DEACQ-S23's own FA sits in
the same failing band is NOT verified here); (iii) recall 0.960 is retained-class (cf. s11
λ1 0.956, SEQZ2 0.982, parent-s11 0.996). Cell: MEASURED-but-fragile.

Telemetry (context): B late-median `anchor_vel_weighted_ratio` 0.00961 vs as-run 0.00978
(0.98×), raw `anchor_z` 0.00797 vs 0.00847 — the pool swap did not change the aggregate
anchor dose, concordant with the inert DE contrast above. (Full rows in `B_s23c/telemetry_rows.csv`.)

**B verdict vs s11 λ1:** DE residual replicates (+0.0115 vs +0.0144, overlapping CIs, both
entirely >0); PV macro improves sign (+0.0115-family DE still regresses, PV now nominally
better than parent −0.0050 vs s11 +0.0145 — cross-seed PV comparison is descriptive, parents
differ); caps remain a failing clause at both seeds (s11 λ1 valid 4, B valid 4 — identical
count, different composition). §37 overall FAIL at s23-clean as at s11, but on different
clauses: B passes DE, PV-macro and ES and fails caps + ç-FA (real rule); s11 λ1 passed ç
(real rule) and ES and failed DE-CI, PV-macro and caps.

## 3. C: SEQREP-S23R — matched no-velocity control at s23

Config-verified: λ_vel 0.0 **and** eos anchor 0.0 (and z 0.0), same parent (DEACQ-S23
`657efc17…`), same seqrep replay (2099 rows, DE excluded), donor, seed 23, steps 500.
Telemetry `anchor_vel*`/`anchor_z` keys are absent (null) in all 20 rows, consistent with
both anchors off; late-median flow 0.2863.

| pair | mean PER cand | mean PER base | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps cand/base |
|---|---|---|---|---|---|---|
| **SEQREP-S23R vs DEACQ-S23 parent (DE)** | 0.1165 | 0.0866 | **+0.0299 [+0.0190, +0.0408]** | 7.3e-10 | 75/8/17 | 4 / 3 |

Unpaired: DE pooled **0.1153** caps 4 (prelim verifies); ES pooled **0.0829**, mean-utt 0.0868,
caps 0 — ES acquisition PASS ≤0.095 descriptively (the control acquires ES *better* than B
nominally; paired B−C ES in §4 includes 0). PV vs parent: macro **+0.0072** [−0.0086, +0.0225]
STIT — CI-upper exceeds +0.020 (**FAIL** clause, borderline); per-language Δ: cs +0.0116,
en −0.0134, it +0.0071, sw +0.0339, xh −0.0031. PV caps valid-only **6** (en 2, it 2, sw 1,
xh 1), all-lang 14 — FAIL ≤3. ç cell NOT RUN for C (not in deliverables; no ç claim made).

Reading (MEASURED): without vel/eos anchoring, the s23 continuation regresses DE by +0.0299 —
more than double B's +0.0115 residual and in line with the s11 SEQREP control's +0.0369
(different seed/parent, descriptive). C is the s23 matched control the earlier s23 readout
lacked; §4 uses it for the distillation-gain contrast.

## 4. Cross-arm: the s23 distillation gain (B−C) and the two-seed summary

### Paired contrasts B vs C (same parent, seed, replay, donor, steps; differ only in vel+eos anchors)

| contrast (B vs C) | Δ mean (STIT 95% CI) | sign p | units W/T/B | caps B/C |
|---|---|---|---|---|
| **DE (distillation gain, primary)** | **−0.0184 [−0.0266, −0.0103]** | 1.25e-06 | 22/10/68 | 5 / 4 |
| ES (acquisition cost check) | +0.0047 [−0.0010, +0.0108] | 0.576 | 43/20/37 | 0 / 0 |
| PV macro (valid) | −0.0122 [−0.0266, +0.0029] | 0.237 | 24/2/34 | 4 / 6 |

Reading (MEASURED): the s23 distillation gain is **−0.0184** with CI entirely below 0 —
velocity+eos anchoring removes ~62% of the control's DE regression (+0.0299 → +0.0115) at
seed 23, with no significant ES cost (+0.0047, CI includes 0; pooled ES both ≤0.095 PASS)
and a nominally better PV macro (−0.0122, CI includes 0). This closes the Neon #9 Q5.3 gap:
the s11 gain (−0.0226 vs SEQREP-S11) now has its s23 matched counterpart. Scope caveat,
stated once and binding: B−C bundles **vel + eos** (C has both off; B has vel 1.0 + eos
0.01), identically to the s11 SEQDIST-vs-SEQREP contrast; the vel-only isolation at s11
was SEQDIST-vs-SEQANCH (−0.0217), and no s23 SEQANCH exists, so "velocity alone at s23"
is **not** estimated here. DE caps show no gain (B 5 vs C 4).

### Cross-arm summary table (DE paired ΔPER vs parent / gain contrasts)

| contrast | Δ mean | 95% CI (STIT) | evidence |
|---|---|---|---|
| s11 λ1 vs DEACQ-S11 parent | +0.0144 | [+0.0051, +0.0237] | MEASURED (rechecked this run, §1) |
| **s23 λ1-clean (B) vs DEACQ-S23 parent** | **+0.0115** | [+0.0033, +0.0191] | MEASURED (§2) |
| s23 control (C) vs DEACQ-S23 parent | +0.0299 | [+0.0190, +0.0408] | MEASURED (§3) |
| **s23 gain (B−C)** | **−0.0184** | [−0.0266, −0.0103] | MEASURED (§4) |
| s11 gain (λ1 vs SEQREP-S11) | −0.0226 | [−0.0335, −0.0122] | MEASURED in `reviews/20261217_seqdist/REPORT.md` §1; quoted here, not recomputed (SEQREP-S11 was not in this mirror) |

(`cross_arm_summary.csv` carries the own-bootstrap values for the recomputed rows.)

Two-seed reading (MEASURED deltas; cross-seed generalisation is the interpretation, stated
as such): the vel+eos distillation gain replicates across seeds in both sign and magnitude
class (−0.0184 at s23 vs −0.0226 at s11; CIs overlap almost completely), and the residual
DE regression under distillation replicates too (+0.0115/+0.0144 vs parent). What does not
replicate-test here: A's anchor_z effect (s11 only, STALLS); ç FA (rule-flipping at
one-token resolution in both new cells); PV caps (seed/parent-variable: λ1-family valid
caps 4 (s11), 4 (B-clean), 9 (s23-as-run), 2 (SEQZ2), 6 (C)).

## 5. §37 gate-by-gate (conjunctive screens)

| clause | A: SEQZ2 (s11) | B: SEQDIST-S23C (s23) |
|---|---|---|
| DE retention (point ≤+0.015, CI-upper ≤+0.020) | FAIL (CI-upper +0.0237) | **PASS** (+0.0115, upper +0.0191) |
| ç\|x (recall ≥0.95, FA ≤0.05, primary real rule) | FAIL (FA 4/70; codec PASS) | FAIL (FA 6/70; codec PASS) |
| ES (pooled ≤0.095) | PASS (0.0897) | PASS (0.0874) |
| PV macro (CI-upper ≤+0.020) | FAIL (upper +0.0208 STIT / +0.0204 stratified — borderline) | PASS (upper +0.0061) |
| PV caps valid-only ≤3 | PASS (2) | FAIL (4) |
| **Overall** | **FAIL** | **FAIL** |

Neither arm promotes under §37 as written. The failures are clause-specific and measured;
no gate was weakened. Per §37 the s23 confirm-seed logic is pass-gated — B *is* the s23
clean replication (run under the §47 chain, not as a §37-triggered confirm), read here on
its own clauses.

## 6. Provenance, queue state, wait-check, copies

Queue entries (read from each worker's `standalone.json` at readout): **all PASS** for all
three arms — A `SA-E1-DGX2-SEQZ2-11-{TRAIN,DE500-GEN,DE500-SCORE,E500-GEN,E500-SCORE,PV500-GEN,PV500-SCORE}`;
B `SA-E1-DGX2-SEQDIST23C-{…same suffixes}`; C `SA-E1-DGX-SEQREP23R-{…same suffixes}`.

Wait-check narrative (one ≤600 s watcher, 30 s cadence, label-only state prints,
23:04:38–23:14:34 UTC): C PV recognition appeared at iter 3 (23:05:40), B ES at iter 11
(23:09:51); B PV was still absent at timeout (iter 20) with its SCORE entry RUNNING and
gen complete (188/188 wavs). One bounded post-watcher completion check followed (single
180 s sleep, one test): at 23:18:39 UTC B PV recognition was present and PV500-SCORE PASS.
**No manual `preserve_score.sh` was needed or performed for any arm** (B PV was scored by
its own queue entry; manual scoring while SCORE was RUNNING would have raced the queue lock).

Cross-worker copies (hash-verified, SHA-256 identical on source dgx, local copy, and dgx2
mirror; dgx2-native files symlinked into the mirror): SEQDIST-S11 DE/ES/PV recognition
(`ce315046…`, `33f7da98…`, `f0874174…`), DEACQ-S11 DE/PV (`139f76f9…`, `7abe6287…`),
DEACQ-S23 DE/PV (`676f0a0d…`, `1bdb701d…`), SEQREP-S23R DE/ES/PV (`926f1ad8…`, `9b42e492…`,
`971493cc…`), plus config/telemetry copies for SEQDIST-S11, DEACQ-S11/S23 parents and
SEQREP-S23R. Deployed trees untouched; scratch `/tmp/cleanarms_readout/` on dgx2 removed
after readout (token-level exporter extracts remained only in scratch, as in prior readouts).

## 7. NOT verified / limits

- **One seed per arm.** A is s11-only (anchor_z STALLS is scoped to this recipe/panel/seed;
  a different seed could sit outside the band). B/C are s23-only. Cross-seed replication
  claims in §4 compare two single-seed gain estimates — MEASURED deltas, interpretation as
  replication.
- **B−C bundles vel+eos.** No s23 SEQANCH (vel-only on eos-anchor) control exists; the s23
  gain is the joint vel+eos effect, matching the s11 SEQREP contrast definition. The s11
  vel-only isolation (−0.0217 vs SEQANCH) is not re-estimated at s23.
- **ç cells are provisional and fragile.** Exporter/calibration chain not yet
  independent-reviewed; generated-vs-real domain gap unmeasured even under the QUOTABLE
  codec tier. Both new cells flip FA verdict with the calibration rule (A: 4 vs 2 tokens;
  B: 6 vs 3); A’s parent (s11) itself fails FA (5/70) — do-not-branch applies. B's s23
  parent ç cell and C's ç cell were NOT run (C by deliverable scope; B-parent is a stated
  gap, only the s11-parent reference exists). Recall shares are measured at ±few-token
  resolution.
- **Telemetry is 20 aggregated rows per arm**, no per-step or per-term-gradient resolution;
  loss shares ≠ gradient shares. `anchor_z` has no logged weighted-ratio field — weighted z
  terms here are reconstructed (λ_z × raw). C's telemetry emits no anchor keys (null).
- **PV per-language CIs** at 12 units are STIT t-intervals; macro CI is over 60 valid units.
  Invalid languages (hi/rw/yo) are excluded from macro and historical caps; yo dominates
  every all-lang caps total. A's PV-macro FAIL is borderline by construction (CI-upper
  +0.0208 STIT / +0.0204 stratified vs bound +0.020) and flips within bootstrap noise; it
  is reported FAIL as written under both instruments.
- **Recognition files taken as produced** (all via PASS queue entries, §6); not re-scored.
  Checkpoint hashes of scored EMA exports not re-verified beyond config parentage (parent
  shas `540bfcdb…`/`657efc17…` from train configs); generation provenance panel-join-verified
  for the ç cells (100/100) but not audited item-by-item beyond that.
- **s11 gain row quoted, not recomputed:** SEQREP-S11 recognition was not mirrored into
  this readout; the −0.0226 [−0.0335, −0.0122] s11 gain is taken from
  `reviews/20261217_seqdist/REPORT.md` §1 (MEASURED there).
- **DE excluded from replay in all three arms** (SEQ46-01): every number here is scoped to
  the DE-excluded replay. The DE-included SEQDEREPLAY result (DE Δ −0.0005 at s11) is a
  different arm, read in its own report; nothing here re-tests it.
- No listening performed; PER/caps/posterior shares are recogniser-mediated measures.

## Appendix — commands executed (all analysis Python on dgx2 via $UPB_STAGE/cpu.sh after
## `cd ~/upb && . standalone/env.sh`; STIT pin ~/upb-runtime/stit/8b9631f/src)

Scratch: dgx2 `/tmp/cleanarms_readout/` (mirror `nc1/` + out dirs; scripts/calib copied from
this repo worktree; removed after readout). Cross-worker recognition copies dgx→local→dgx2
with SHA-256 verification at each hop (§6). One ≤600 s watcher (30 s cadence) for
B ES/PV + C PV recognition presence, then one 180 s post-watcher completion check for the
RUNNING B PV SCORE (§6) — no other polling, no manual scoring.

```
$UPB_STAGE/cpu.sh analyze_cleanarms.py /tmp/cleanarms_readout/nc1 /tmp/cleanarms_readout/out/A_seqz2 a_seqz2
$UPB_STAGE/cpu.sh analyze_cleanarms.py /tmp/cleanarms_readout/nc1 /tmp/cleanarms_readout/out/B_s23c b_s23c
$UPB_STAGE/cpu.sh analyze_cleanarms.py /tmp/cleanarms_readout/nc1 /tmp/cleanarms_readout/out/C_s23r c_s23r
$UPB_STAGE/cpu.sh analyze_cleanarms.py /tmp/cleanarms_readout/nc1 /tmp/cleanarms_readout/out/cross_bc cross_bc
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/cleanarms_readout/out/A_seqz2/paired_stit_a.json \
  seqz2DE_vs_parent=... seqz2DE_vs_seqdist1=... seqz2ES_vs_seqdist1=... \
  seqz2PV_vs_parent=... seqz2PV_vs_seqdist1=... seqdist1DE_vs_parent=...   (M=/tmp/cleanarms_readout/nc1)
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/cleanarms_readout/out/B_s23c/paired_stit_b.json \
  seqdist23cDE_vs_parent=... seqdist23cDE_vs_old23=... seqdist23oldDE_vs_parent=... \
  seqrep23rDE_vs_parent=... seqdist23cDE_vs_seqrep23r=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/cleanarms_readout/out/B_s23c/paired_stit_bpv.json \
  seqdist23cPV_vs_parent=... seqdist23cPV_vs_old=... seqdist23cPV_vs_seqrep23r=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/cleanarms_readout/out/C_s23r/paired_stit_c.json \
  seqrep23rPV_vs_parent=... seqdist23cES_vs_old=... seqdist23cES_vs_seqrep23r=...
$UPB_STAGE/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQZ2-S11DE-EMA/gen_de500/wav /tmp/cleanarms_readout/genpanel_de_seqz2.jsonl
$UPB_STAGE/cpu.sh contrast_export.py /tmp/cleanarms_readout/genpanel_de_seqz2.jsonl \
  /tmp/cleanarms_readout/gen_de_seqz2.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_seqz2_s11 --stit-src ~/upb-runtime/stit/8b9631f/src \
  --summary-out /tmp/cleanarms_readout/out/A_seqz2/gen_de_seqz2.summary.json
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/cleanarms_readout/out/A_seqz2/apply_seqz2_de_cx_real.json \
  /tmp/cleanarms_readout/calib_de_cx.json "ç,x" seqz2_s11=/tmp/cleanarms_readout/gen_de_seqz2.jsonl --one-vs-rest
$UPB_STAGE/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply /tmp/cleanarms_readout/out/A_seqz2/apply_seqz2_de_cx_codec.json \
  /tmp/cleanarms_readout/calib_codec_de_cx.json "ç,x" seqz2_s11=/tmp/cleanarms_readout/gen_de_seqz2.jsonl --one-vs-rest
(same chain for B: genpanel_de_seqdist23c / gen_de_seqdist23c / model de_gen_seqdist23c_s23,
 apply_seqdist23c_de_cx_{real,codec}.json in out/B_s23c/)
```

Outputs in this directory: `analyze_cleanarms.py`, `cross_arm_summary.csv`, this REPORT.md;
per arm — `A_seqz2/` (summary.json, unpaired/paired_de/paired_es/paired_pv/telemetry_rows.csv,
paired_stit_a.json, apply_seqz2_de_cx_{real,codec}.json, gen_de_seqz2.summary.json),
`B_s23c/` (same set with paired_stit_b.json + paired_stit_bpv.json,
apply_seqdist23c_de_cx_{real,codec}.json, gen_de_seqdist23c.summary.json),
`C_s23r/` (summary.json, unpaired/paired_de/paired_pv/telemetry_rows.csv, paired_stit_c.json),
`cross_bc/` (summary.json, unpaired/paired_de/paired_es/paired_pv.csv). The token-level
exporter extracts and scratch panels remained in the worker scratch and were removed with it;
reproducible from the commands above (calib sources: `reviews/20261217_contrasts/calib/`).
