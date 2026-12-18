# Neon #10 Q3/Q4/Q5 0-GPU-h triage bundle — CPU only (2026-12-18)

Existing wavs/manifests/dumps only; no new generations, no GPU work, no queue
entries created or modified, no edits outside this directory and worker
scratch `/tmp/triage20261218/` (dgx+dgx2, via `$UPB_STAGE/cpu.sh` after
`cd ~/upb && . standalone/env.sh`). Coordinator GPU chains were running on both
workers during parts of this pass (dgx EXP generations, dgx2 PROP25 pending);
all triage runs were the low-priority `cpu.sh` path and read artifacts in place.
STIT pin `8b9631f` (`~/upb-runtime/stit/8b9631f/src`) on both workers.
Script SHA-256 (local ≡ worker copies): `triage_caps.py 6a6386ff…`,
`triage_traj.py 74354267…`, `triage_manifests.py 258cf63d…`,
`eos_audit.py 779429d1…`. cx chain: `contrast_export.py 8c029a0b…`,
`make_panels.py d34fd0b2…`, `calib_de_cx.json 4c1b232e…`,
`calib_codec_de_cx.json ee3ab2b5…`, deployed `identity_calib.py 4a9628a7…`
(local ≡ both workers, the cxreview-verified hashes).

**Status: PROVISIONAL** (single panels/seeds; recogniser- and energy-mediated
quantities; no listening). Evidence classes per item stated explicitly.

| Item | Verdict (one line) |
|---|---|
| 1 Type-A/B caps | **Valid-language caps are overwhelmingly Type A** (53/53 primary valid caps complete-text + ≥2.6 s trailing silence; 0 Type B, 0 loops). Invalid-language caps INCONCLUSIVE (recogniser uncalibrated). |
| 2 EOS trajectories | **No monotonic shrinkage on non-cappers** (median Δtrail step3−step1 = 0.0 s in all panels; proxy margins flat). Future-cappers are already separated at step 1. Flat population + item-specific latent risk, not progressive decay. |
| 3 Manifest trails | **TRIM-relevant fraction is large everywhere**: dedup rows with trail >0.25 s = 69–97% per language (medians 0.36–1.22 s). Causal link to late EOS = HYPOTHESIS (trainer target-end handling not audited here). |
| 4 ç recall | **QUOTABLE**: SEQREPLAYC-S11 225/226 = 0.9956; SEQSTEP3-S11 and -S23 223/226 = 0.9867 (both rules). FA not gated/reported (n=70; EXP needed). |
| 5 eos_repair pooling | **BUG CONFIRMED** (`eos_repair.py:1197-1198`): FAIL regimes are excluded from the pooled block, so pooled = pv29 alone (26, 1 premature). Top-level FAIL verdict stands via regime proven harm; pooled section is wrong. Fix proposed, not applied. |

---

## 1. Type-A/Type-B cap decomposition

Arms (task-named, primary): SEQDIST-S11 DE+PV (dgx), SEQQDEREPLAY
s11 = worker `SEQDEREPLAY-S11` DE+PV (dgx) and s23 = `SEQQDEREPLAY-S23` DE+PV
(dgx2), SEQSTEP3-S11/S23 DE+PV. Supplementary (non-primary): ES/PT caps of the
step-2/step-3 arms, collected in the same CSVs with `primary=0`.
Sources per item: `recognition.json` (`hit_max_frames`, ref/hyp phones, edits),
gen `eos_traces.jsonl`, wav measured with `stit.speech_bounds.measure_file`.
Classification rules (pre-declared in `triage_caps.py`, thresholds disclosed so
any reader can re-cut from the emitted continuous metrics):
**v2 (primary):** `tail_complete2 := trailing_del_run ≤ 2 AND coverage=(match+sub)/len(ref) ≥ 0.85`;
Type A := tail_complete2 AND trail ≥1.0 s; Type B := not tail_complete2, or
loop repeat (≥8-phone inserted suffix repeating a ref chunk), or speech-to-cap
with heavy insertions; AMBIG otherwise. A stricter **v1** rule (last 5 ref
phones all match/sub) is kept as sensitivity (`type` column): it labelled 35/113
items B that v2 calls A — recogniser-scattered deletions, demonstrably not
truncation (spot-checked example: SEQSTEP3-S11 DE `de__5424_10388_000070`,
PER 0.088, hyp ends with the exact ref tail `…r e ː p u b l ɪ k`). Evidence
quality: LOW if language invalid in that arm's recognition file, or PER ≥0.50,
or no speech found; HIGH if valid, PER <0.35, trail ≥2.0 s or ≤0.10 s.

Counts (v2, primary arms; `caps_summary.csv`, per-item `caps_dgx.csv`+`caps_dgx2.csv`):

| arm (primary) | panel | valid caps: A / B / AMBIG | all-lang cases: A / B |
|---|---|---|---|
| SEQDIST-S11 | DE | **8 / 0 / 0** | 8 / 0 |
| SEQDIST-S11 | PV | **4 / 0 / 0** | 12 / 3 |
| SEQQDEREPLAY-S11 | DE | **2 / 0 / 0** | 2 / 0 |
| SEQQDEREPLAY-S11 | PV | **5 / 0 / 0** | 10 / 6 |
| SEQQDEREPLAY-S23 | DE | **1 / 0 / 0** | 1 / 0 |
| SEQQDEREPLAY-S23 | PV | **3 / 0 / 0** | 9 / 3 |
| SEQSTEP3-S11 | DE | **8 / 0 / 0** | 8 / 0 |
| SEQSTEP3-S11 | PV | **12 / 0 / 0** | 19 / 5 |
| SEQSTEP3-S23 | DE | **5 / 0 / 0** | 5 / 0 |
| SEQSTEP3-S23 | PV | **5 / 0 / 0** | 11 / 3 |

Valid-language totals (primary): **53 A (all `A_silent`), 0 B, 0 AMBIG**; 50/53
evidence HIGH. Supplementary ES/PT caps: 8/8 Type A (SEQSTEP3 PT 3+3, ES-S23 2).
Cap totals cross-check the source readouts exactly (e.g. SEQSTEP3-S11 DE 8,
PV-valid 12; SEQQDEREPLAY-S11 PV-valid 5, DE 2).

Mechanism facts (MEASURED, all 113 capped items): every wav's speech energy
ends **≥2.18 s** before the 19.2 s cap (valid-primary min trail 2.62 s, median
9.64 s; DE ≈5–12 s, PV ≈13–17 s); `speech_found` true for all 113; **0 loop
repeats ≥8 phones** (`loop_repeat_len`); EOS-trace max over valid-primary caps
median **−1.92**, max −1.08 — never crosses the −1.0 serving threshold, then
the model emits (near-)silence frames to the cap. The 20 all-lang "B" items
are exclusively invalid languages (hi/rw/yo; quality LOW, coverage 0.60–0.84
under an uncalibrated recogniser, trails 14–17 s): text completeness there is
**INCONCLUSIVE**, not evidence for Type B.

**Verdict Item 1: SUPPORTED — in valid languages these caps are separable
EOS-margin failures (Type A), not coupled content stalls/loops.** The v1
strict rule's B labels in valid languages were an artefact of scattered
recogniser deletions and should not be quoted. Scope: recogniser+energy
mediation (no listening, no forced-alignment timings in the artifacts);
invalid-language caps excluded from the claim.

## 2. Paired EOS-margin trajectories step1→step2→step3 (s11+s23, non-capping)

**Instrument check (pinned STIT 8b9631f, both workers):** `stit.eos_margin`
exists (`item_facts`/`analyze`), but its contract requires per-step EOS logits
**plus a verified speech_end** — its docstring forbids passing a single energy
estimate as verified. Logits ARE stored (`gen_*/eos_traces.jsonl`, all lineage
arms, 0 missing). Verified (recogniser/alignment) speech ends are **not**
stored: recognition items carry ref/hyp/edits/frames only. Therefore, per the
task's fallback clause: **primary = the labelled substitute** (`stit.speech_bounds`
trail-duration trajectories); **secondary = `stit.eos_margin.item_facts` with a
proxy end** (bounds end accepted only when the independently-thresholded
`stit.acoustic` end agrees within 0.5 s; agreement 84–91% per arm). Proxy
margins are censored (stopped items' margins are lower bounds) and must not be
read as recogniser-verified.

Complete-case paired trajectories (never capped at any of the 3 steps;
DE seed 11 both lineages, PV seeds 11+29; `trajectories_summary.csv`,
per-item `trajectories_per_item.csv`):

| lineage/panel (valid) | n | trail median s1/s2/s3 | Δmed s2−s1 [bootCI] | Δmed s3−s2 [bootCI] | Δmed s3−s1 | mono-up / mono-down / flat(\|Δ\|<0.1 s) |
|---|---|---|---|---|---|---|
| s11 DE | 92 | 0.57 / 0.60 / 0.59 | +0.02 [−0.04, 0] | 0.00 [−0.06, 0] | **0.00** | 16 / 15 / 33 |
| s11 PV | 107 | 0.78 / 0.86 / 0.84 | 0.00 [0, 0] | 0.00 [−0.02, 0] | **0.00** | 26 / 22 / 56 |
| s23 DE | 95 | 0.64 / 0.58 / 0.68 | −0.04 [−0.10, 0] | +0.06 [0, 0] | **+0.02** | 23 / 16 / 37 |
| s23 PV | 114 | 0.96 / 1.00 / 0.91 | 0.00 [0, 0] | 0.00 [−0.04, 0] | **0.00** | 25 / 29 / 44 |

All-lang PV scopes agree (Δmed 0.00 both lineages; per-language valid Δmed
CIs all include 0). Δ31 quantiles are symmetric noise (p10 ≈ −0.3…−0.6 s,
p90 ≈ +0.4…+0.6 s; share >+0.25 s 13–22% vs <−0.25 s 10–16%) — not bimodal
jumps with flat centre, and not monotonic drift. Proxy `eos_margin` paired
(complete cases with proxy margin at all 3 steps): median Δ(margin) s3−s1
+0.13 (s11 DE, n=79), −0.02 (s11 PV, n=91), +0.06 (s23 DE, n=84), +0.13 (s23 PV,
n=95), every bootstrap CI includes 0; monotone-nonincreasing margins in only
13–26 items per panel. Group level (`eos_dgx.json`/`eos_dgx2.json`): PV
proxy margin<0 share is **flat from the step-1 parent** (s11 lineage
0.54→0.53→0.51; s23 0.57→0.56→0.53) and DE flat (0.15–0.19) — the late-EOS
mass is inherited, not compounding per step on these measures.

Supplementary cap-transition items (valid scope; capped at step 3 only, not
task-primary, n=17): their step-1/step-2 trails are already 2–4× never-cappers'
medians (e.g. s23 PV step2 3.50 s vs 1.00 s; s11 PV 2.43 vs 0.86) and PV proxy
margins already ≈ −3.3 vs ≈ +0.2/+0.6 at steps 1–2 — i.e. **pre-separated at
the parent, not gradually eroding** (small n; DE transition margins stay
positive, n=4/2).

**Verdict Item 2: NEGATIVE for monotonic separable decay on non-capping
utterances; FLAT population.** Caps do not appear as the tail of a population
whose margin shrinks step by step; they concentrate in items already
late-EOS at step 1. Combined with Item 1, the pattern is: a stable,
item-specific late-EOS tail (present in the DEACQ parents) whose members trip
the cap stochastically/seed-dependently — separable at the item level, but
**not** progressive per-step erosion in steps 1→3 for these two lineages.
Caveats: proxy (energy-agreement) ends for the margin leg; censored margins;
complete-case conditioning (by construction excludes the cap events);
trail is a substitute instrument (energy estimate, not VAD-verified).

## 3. Manifest trailing-silence audit

`stit.speech_bounds` on the target audio of each manifest row (dgx2; the four
files are SHA-256-identical on both workers: replay_mixed `ebbbd45f…`,
replay_dees `b415a6e4…`, es_dose/R1 `849d1c47…`, pt_dose/R1 `e86516cf…`).
0 missing files of 6,326 rows (3,021 unique audios). Denominators: raw lines
and filename-deduplicated (= trainer-admitted; DE raw 724 → 484). replay_mixed
rows are an exact subset of replay_dees, so their fractions coincide.

Deduplicated fraction with trail >0.25 s (TRIM-relevant), median/p90 trail:

| manifest | lang | n_dedup | frac >0.25 s | >0.5 s | >1.0 s | median | p90 |
|---|---|---|---|---|---|---|---|
| replay_mixed / replay_dees | cs | 340 | 0.944 | 0.644 | 0.171 | 0.62 | 1.14 |
| | de | 484 | 0.742 (0.731 excl. 20 no-speech) | 0.347 | 0.083 | 0.39 | 0.91 |
| | en | 327 | 0.942 | 0.814 | 0.358 | 0.79 | 2.37 |
| | hi | 284 | 0.968 | 0.870 | 0.232 | 0.78 | 1.32 |
| | it | 374 | 0.840 | 0.460 | 0.166 | 0.47 | 1.50 |
| | sw | 360 | 0.833 | 0.542 | 0.169 | 0.53 | 1.26 |
| | xh | 70 | 0.971 | 0.671 | 0.129 | 0.62 | 1.12 |
| | yo | 345 | 0.951 | 0.910 | 0.580 | 1.22 | 2.94 |
| replay_dees only | es | 241 | 0.726 | 0.295 | 0.046 | 0.36 | 0.80 |
| es_dose/R1 | es | 241 | 0.726 | 0.295 | 0.046 | 0.36 | 0.80 |
| pt_dose/R1 | pt | 196 | 0.694 | 0.281 | 0.097 | 0.37 | 0.96 |

(Per-row data `manifest_rows.csv`; summary `manifest_summary.csv`.)

**Verdict Item 3: MEASURED — training-audio tails above 0.25 s are the norm,
not the exception (69–97% of admitted rows in every language).** Whether
those tails enter the training targets as post-speech silence frames (the
TRIM hypothesis proper) depends on the trainer's target-end construction,
which was **not** audited in this bundle — that causal step remains a
HYPOTHESIS. Caveats: `speech_bounds` is an energy estimate (recording tails
include natural pauses/breath before the recorder stops); 31 dedup rows
(de 20, en 9, it 2) have `speech_found=False` and their trail (=whole file)
inflates the >0.25 s fraction by ≤0.011 (sensitivity in table).

## 4. ç recall on existing DE500 wavs (recall-only)

Chain identical to the cxreview audit (`reviews/20261218_cxreview/REPORT.md`):
`make_panels.py gen` join 100/100 wavs per arm → `contrast_export.py --pairs "ç:x"`
(pinned xlsr-53 `2c733782…`, STIT pin `8b9631f`, neutral ç→x timing) →
`identity_calib.py apply --one-vs-rest` under both calibrations (real
`calib_de_cx.json` t=−3.8497; codec `calib_codec_de_cx.json` t=−3.7168).
Arms: SEQREPLAYC-S11 (dgx2), SEQSTEP3-S11 (dgx), SEQSTEP3-S23 (dgx2), all on
their existing DE500 (eval100) generations. Per Neon Q5.4 / cxreview, **only
recall is reported/gated here**; x FA at n=70 is operating-point-relative and
waits for EXP generations — raw apply JSONs are saved (`apply_*.json`) but no
FA verdict is drawn.

| arm (DE500 gens) | rule | ç selected = read | judged ç | recall | margin over ≥0.95 (≥215/226) |
|---|---|---|---|---|---|
| SEQREPLAYC-S11 | real | 226 = 226 | 225 | **0.9956** | +10 tokens |
| SEQREPLAYC-S11 | codec | 226 = 226 | 225 | **0.9956** | +10 |
| SEQSTEP3-S11 | real | 226 = 226 | 223 | **0.9867** | +8 |
| SEQSTEP3-S11 | codec | 226 = 226 | 223 | **0.9867** | +8 |
| SEQSTEP3-S23 | real | 226 = 226 | 223 | **0.9867** | +8 |
| SEQSTEP3-S23 | codec | 226 = 226 | 223 | **0.9867** | +8 |

Exporter coverage: 296/296 tokens read every arm, 89/100 files ok, 11 no-token
files, 0 abstentions (`gen_*.summary.json`); ç NO_EVIDENCE (p(ç)<0.001 in
window) = 0 (REPLAYC), 2 (STEP3-S11), 1 (STEP3-S23) — inside the selected
denominator, never judged positive. **Verdict Item 4: QUOTABLE recall PASS
(≥0.95) for all three arms under both rules** — the acquired ich-Laut is
retained at PER-level-selected-token precision on eval100. Scope per cxreview
§1.5/§7: realised allophone identity in licensing contexts, recogniser-mediated,
no listening; generated-vs-codec domain gap unmeasured. Parents for reference
(cxreview, not re-measured here): DEACQ 225/226 (s11), 224/226 (s23).

## 5. eos_repair pooling audit (code reading, no fix applied)

Subject: `experiments/prosody/eos_repair.py` at SHA `1671dd29…` — byte-identical
to the `tool_sha256` recorded in `reviews/20261217_eospipe2/validate.json`, so
line citations below apply to the run that produced that receipt. Reproduction:
`eos_audit.py` (pure-local, output `eos_audit_synthetic.txt`) + receipt arithmetic.

**Confirmed bug — pooled block excludes FAIL regimes.** In `evaluate_validate`,
the pooled accumulator is status-gated:

```python
# eos_repair.py:1197-1198
if status in ("PASS", "INCONCLUSIVE"):
    pooled_raw.extend(raw_items)
```

Regimes whose status is FAIL contribute **zero** items to `pooled_raw`, hence
to `aggregate_clusters(pooled_raw)` (:1233) and every pooled gate
(:1234-1264, :1361-1375). In the eospipe2 receipt, pv11 (FAIL, proven harm)
and de11 (FAIL, proven harm) vanish; only pv29 (INCONCLUSIVE) remains →
`pooled n_unique_judged = 26`, premature `1/26 = 0.0385`,
`hard_fail_reasons: []` — exact pv29 values, as Neon suspected. The same
receipt's coverage section (computed in `run_validate` over *all* paired items,
:2338, :2399) says `n_pooled_unique_judged_replay = 58` with 8 premature
unique clusters (languages de 4 + it 3 + yo 1; duration buckets 7+0+1):
correct pooled premature = **8/58 = 0.1379**, CP-upper 0.2351, CP-lower 0.0705
(vs recorded 0.0385 / CP-upper 0.1698). Two compounding defects:
(i) pooled coverage `<60` routes pooled point/CP failures to
*inconclusive* reasons only (:1248-1253), so `pooled.hard_fail_reasons`
stays empty even though the recorded point (0.0385 > 0.03) already fails —
and with the correct n=58 the pooled block is still <60, so this routing is
not itself wrong, but it hides the magnitude above;
(ii) `any_path_improvement` requires per-regime `coverage_ok` (:1171), so the
receipt claims "no pathological regime with significant paired gain" while
pv11 (McNemar gain p=0.0009) and pv29 (p=5e-06) both have significant gains —
the same survivor/coverage gating conflates "gain not certifiable at covered
n" with "no significant gain".
My synthetic 3-regime reproduction through `evaluate_validate` reproduces the
receipt exactly (pooled n=26, prem=1, hard=[], same inconclusive strings).
Existing tests do not catch it because the pooled tests use single-regime or
PASS-regime setups (`test_validate_pooled_premature_fails_at_covered_n` is
single-regime PASS; multi-regime bias tests use covered regimes).

**Impact assessment:** the eospipe2 top-level verdict (FAIL) is **not** changed
by the bug — it is already FAIL via regime-level proven harm
(`any_fail`, :1323), which is computed per regime correctly. But the pooled
section is materially wrong (survivor-only denominators): smallest premature
rate, smallest n, empty hard reasons, and a false "no significant gain"
sentence. In other configurations the same gating can flip outcomes: a FAIL
regime's harm is removed from the pooled premature/CP gates, and the
bias-only comparison (:1272+) also runs over the survivor-pooled cluster set.

**Exact fix proposed (NOT applied — diagnosis first, per tasking):**
```python
# replace :1197-1198 status-gated accumulation with unconditional pooling
# (status is determined just above; accumulate every regime with judged items,
#  FAIL included; keep SKIPPED_ALLOW_UNJUDGED excluded only if it has items,
#  and record the choice in the receipt):
pooled_raw.extend(raw_items)
```
and, separately, report the descriptive gain flag without the coverage gate,
e.g. compute `any_significant_gain_descriptive` from `gain_ok_` regardless of
`coverage_ok` (keep the coverage-gated `any_path_improvement` for verdict
logic), so the pooled reason can say "significant paired gain present but
regime coverage <30 (uncertifiable)" instead of "no pathological regime with
significant paired gain". Regression test to add: two regimes, one FAIL with
proven harm (n=23, 4 premature) + one INCONCLUSIVE (n=26, 1 premature) →
assert pooled `n_unique_judged == 49` clusters-basis and
`refit_counts.premature == 5` (cluster-merged), and pooled premature rate
equals the all-regime value, not the survivor's.

**Verdict Item 5: BUG CONFIRMED with line-level evidence; eospipe2 FAIL
verdict stands on regime proven harm, but every pooled number in that receipt
(and any sibling receipt with a FAIL regime) must be recomputed after the fix
before use. No code was changed in this bundle.**

*Concurrency note (observed at bundle close, not part of this audit):* during
this session the working tree of `experiments/prosody/eos_repair.py` was
modified by a concurrent session (uncommitted at close; SHA `759e3e8c…` vs the
audited `1671dd29…`) with a "#6c fix 3" change making exactly the unconditional
`pooled_raw.extend(raw_items)` proposed above (now at line ~1204, plus
`included_regimes`/`recorded_hard_reasons` receipt fields). Line numbers in
this section refer to the audited revision `1671dd29…` (the receipt's
`tool_sha256`); `eos_audit.py` output in this directory was produced against
that revision — re-running it against the newer working tree will (correctly)
no longer reproduce the survivor-pooled numbers. The concurrent fix itself
was not reviewed here.

---

## NOT verified / limits (whole bundle)

- No listening anywhere; Items 1–2 are recogniser- (`hyp` phones) and
  energy-estimate-mediated. No forced-alignment timings exist in the stored
  artifacts, so "text complete" is alignment-of-sequences evidence, not
  acoustic word-end evidence.
- Item 1: invalid languages (hi/rw/yo) caps are LOW-quality/INCONCLUSIVE;
  v2 thresholds (coverage ≥0.85, trailing run ≤2) are disclosed operators —
  valid-primary items sit comfortably inside them (coverage min 0.855 is one
  cs item; trailing-run max 1), but a different cut can be applied from the
  CSVs. ES/PT caps are supplementary, not task-primary.
- Item 2: `eos_margin` leg uses energy-agreement proxy ends (not
  recogniser-verified), censored margins, and complete-case conditioning;
  trail trajectories are the prescribed substitute instrument. Cap-transition
  supplement n=17 valid items — descriptive only. Two lineages/panels only;
  nothing about SEQDIST/SEQREPLAYC trajectories (not in the task's lineage).
- Item 3: manifest audio tails ≠ proven trainer targets (trainer target-end
  handling unaudited); speech_bounds trail is an energy estimate on corpus
  recordings (breath/pause tails included); audio presence verified on dgx2
  (files SHA-identical on dgx).
- Item 4: eval100 n=226 ç tokens; recall QUOTABLE per cxreview, FA
  deliberately not assessed; parents' recalls cited from cxreview, not
  re-exported here; token extracts stayed in worker scratch (summaries +
  apply JSONs retained here; regenerable from Appendix commands).
- Item 5: diagnosis only — no patch applied, no re-run of the eospipe2
  pipeline; corrected pooled arithmetic (8/58) is from the receipt's own
  coverage block, not from re-deriving paired items (dumps on dgx2 untouched).
- Checkpoint/generation provenance taken as produced by the PASS queue
  entries of the source readouts; arm identity re-verified only via the
  recognition/config paths named in those readouts.

## Deliverables (this directory)

`REPORT.md` (this file); scripts `triage_caps.py`, `triage_traj.py`,
`triage_manifests.py`, `analyze_local.py` (+`analyze_local.txt`),
`eos_audit.py` (+`eos_audit_synthetic.txt`); data `caps_dgx.csv`,
`caps_dgx2.csv`, `caps_summary.csv`, `traj_dgx.csv`, `traj_dgx2.csv`,
`trajectories_summary.csv`, `trajectories_per_item.csv`, `eos_dgx.json`,
`eos_dgx2.json`, `manifest_rows.csv`, `manifest_summary.csv`, `cx_recall.csv`,
`gen_*.summary.json`, `apply_*_{real,codec}.json`.

## Appendix — commands executed

Workers (dgx/dgx2): `cd ~/upb && . standalone/env.sh`, then
`PYTHONPATH=~/upb-runtime/stit/8b9631f/src $UPB_STAGE/cpu.sh <script>` with
scripts in `/tmp/triage20261218/` (SHA-verified copies):
```
triage_caps.py       --worker dgx|dgx2 --nc1 ~/upb-runtime/exp/nc1 --out /tmp/triage20261218/out/caps_<w>.csv
triage_traj.py       --worker dgx|dgx2 --nc1 ~/upb-runtime/exp/nc1 --out .../traj_<w>.csv --eosjson .../eos_<w>.json
triage_manifests.py  --out .../manifest_rows.csv --summary .../manifest_summary.csv            (dgx2)
make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl <ARM>DE-EMA/gen_de500/wav genpanel_<arm>.jsonl
contrast_export.py genpanel_<arm>.jsonl gen_<arm>.jsonl --pairs "ç:x" --condition generated --role generated \
  --model-name de_gen_<arm> --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out gen_<arm>.summary.json
~/upb/experiments/r9/next/identity_calib.py apply apply_<arm>_{real,codec}.json calib_{,codec_}de_cx.json \
  "ç,x" <arm>=gen_<arm>.jsonl --one-vs-rest
``` 
Local (dev machine, pure): `python3 reviews/20261218_triage/eos_audit.py`,
`python3 reviews/20261218_triage/analyze_local.py`. Worker scratch
`/tmp/triage20261218/` left in place with token extracts (not deployed trees);
nothing was queued, committed, or edited outside this directory + scratch.
