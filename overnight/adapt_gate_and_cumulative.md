# Full adaptation gate + cumulative acquisition Tamil -> Kabyle (worker B, 2026-12-04 night)

## Frozen continuation contract (2026-12-05)

This document remains the gate specification for the existing adaptation and
cumulative queue; it is not replaced by a new gate. New runs must record the
actual source-identity manifest, imported origins, parent checkpoint, tokenizer
and feature-schema hashes, G2P/manifest identity, seed and optimizer, and the
STIT/evaluator calibration revision in their existing `provenance.json` and
ledger entry. A missing or uncalibrated evaluator yields `INCONCLUSIVE` or
`UNSUPPORTED`, never a scientific PASS. CER/WER, G2P agreement and latent
probes remain exploratory unless their relevant real-speech calibration cell
and controls qualify them. Failed, missing and excluded observations remain in
the attempted denominator.

Historical gate verdicts and thresholds are immutable. If a source, evaluator
or accounting defect is found, append a corrected readout with its own hashes
and provenance; do not rewrite the old result or silently rerun a completed
arm. A queue dependency may block only its dependent arm, not an unrelated
eligible experiment.

Unattended agent session on worker B (`ssh dgx2`), host time 02:55 -> see end. Evidence = recogniser + probes only;
**no listening**. Everything below is on worker B under `~/fable-upb-staging/` unless a full path is given.

## 1. The full adaptation gate (Deliverable 1)

Files (new): `regression/adapt_gate.py` (rule in the docstring), `jobs/adapt_gate.sh` (queue wrapper),
`regression/adapt_gate_work/stit_prep.sh` (STIT `observe-audio` on an evaluation, via the audit's `b3_to_stit.py`).
The rule was written and frozen before the first run on any data: `regression/adapt_gate_work/RULE_FROZEN_sha256.txt`
(sha256 `dd3d752c…`, host time 03:06). It was not changed after seeing results.

Rule (reference = `base` = immutable Mixed23; first model decides; paired on (role, filename, seed); 95 % cluster
bootstrap over items; generic harm rule: FAIL if mean > F and lo > 0, PASS if hi <= P, else INCONCLUSIVE):

| dim | what | deciding rows / cells | limits |
|---|---|---|---|
| 1 content | `preserve_gate.py` unchanged (subprocess) | eval_replay, recogniser-valid languages | its own rule |
| 2 completeness / EOS | empty output; cap; STIT `trail_s_est` > 0.6 s; last ref phone not reached; frames (replay rows, relative) | all rows; last phone on cs de en es fr it | F=P=.01; .02; .05; F=.05 P=.15; abs(frames) .10 |
| 3 leakage | prefix echo (audit `prompt_prefix_echo.py` logic, prompt content = phone_string of the prompt's own IPA) and STIT `leak` > .2 | clean-prompt rows only (independent same speaker, continuation); overlapping rows excluded and counted | FAIL if delta > .05 and lo > 0; otherwise `NOT_DETECTED (lower bound)`, never PASS |
| 4 onset | first ref phone substituted / deleted or leading insertion | calibrated languages, >= 10 items; others exploratory | F=.05, P=.15 |
| 5a twin confusion | unmarked member judged marked, model - base | Tamil USABLE probes (t d l n r, n >= 30 tokens); Kabyle `validated` cells, member plain, pooled cell if validated else validated positions (n_items >= 10) | F=.05, P=.10 |
| 5b prior acquisitions | marked-rate drop and twin rise vs the ORIGINAL acquisition checkpoint (`--prior ta:ta_orig`) | as 5a | F=.05, P=.10; NOT_APPLICABLE without `--prior` |
| 5c 23 original languages | no validated probe | — | always NOT_MEASURED |

Verdict: FAIL if any dimension FAILs (leakage increase included); PASS only if 1, 2, 4, 5a PASS, 3 is
`NOT_DETECTED (lower bound)` and 5b PASS / not applicable — and a PASS always carries the flags
`leakage_evaluator_uncalibrated`, `contrast_original_languages_not_measured`; everything else INCONCLUSIVE.
`results.json` lists every dimension with numbers, n, CI, evaluator status and a `limitations` list.

### Results on the finished evaluations (`regression/night/adapt_gate_<run>.{json,txt}`)

| evaluation / deciding model | 1 content | 2 completeness | 3 leakage | 4 onset (cal.) | 5a twin | verdict |
|---|---|---|---|---|---|---|
| B9-ta3-eval lora1500 (Tamil 1500) | PASS −.021 [−.037, −.006] | **INCONCLUSIVE**: empty +.008 [.000, .019] (limit .01) | NOT_DETECTED (echo −.006, leak flag −.011) | PASS −.083 [−.208, +.042] n 24 | PASS (all 5 twins fall: t .055→.018, d .10→.013, l .18→.12, n .097→.053, r .035→.011) | **INCONCLUSIVE** |
| B9 lora500 | FAIL (cap +.057) | FAIL: empty +.029, frames +59 % | NOT_DETECTED | PASS | PASS | FAIL |
| B9 replay1500 | PASS +.007 | FAIL: empty +.106 [.073, .140] | NOT_DETECTED | PASS | PASS | FAIL |
| K1-kab1b-eval-1 lora4000 (Kabyle 4000) | PASS +.009 [−.002, +.021] | INCONCLUSIVE: frames −5.1 % [−10.3, +0.4] | NOT_DETECTED (echo −.006) | PASS −.107 [−.214, .000] n 28 | **FAIL: h judged ħ .40 → .63, d +.23 [+.03, +.43], 44 items** (all other validated twins fall: χ→ħ .86→.02, ħ→ʕ .63→.03, k→q .12→.00, z .14→.04, s .07→.05, ð final .11→.03, ʁ .29/.22→.02) | **FAIL** |
| K1 lora1500 | PASS | INCONCLUSIVE (frames) | NOT_DETECTED | PASS | INCONCLUSIVE (h +.17 [−.02, +.35]) | INCONCLUSIVE |
| B3-ta2-eval-all-r1 lora4000 (known bad) | **FAIL +.068 [+.048, +.087]**, 8 valid languages > +.10 | PASS | NOT_DETECTED | PASS | PASS | **FAIL** |
| B3 replay4000 (known bad) | **FAIL +.225** | **FAIL** empty +.023 | **FAIL**: prefix echo +.151 [+.102, +.201] (model .163 vs base .012), STIT leak flag +.054 [+.026, +.082] | INCONCLUSIVE +.061 | **FAIL**: every Tamil twin rises (t .06→.33, d .08→.42, l .20→.53, n .09→.26, r .03→.18) | **FAIL** |
| B3 table4000 (reported) | PASS −.017 | PASS | NOT_DETECTED | PASS | PASS | PASS + flags |

Readings (recogniser / probes only):
- Both known-bad references FAIL; the replay-only one fails on four independent dimensions, including the leakage
  detectors on the clean (independent-prompt) Tamil rows. Table-only (frozen backbone) passes with the two flags.
- **New finding, Tamil:** the corrected adapters produce near-empty outputs (1–2 frames, immediate stop) on some Tamil rows
  that Mixed23 renders: lora1500 5 of 620 pairs (3 items, 2 speakers), lora500 18, replay1500 66 (all Tamil rows). The
  preservation gate does not see it (Tamil is not in its pooled languages' decision and PER of an empty output is
  bounded). This is what makes B9 lora1500 INCONCLUSIVE under the fixed .01 limit. Kept as is (no rule change).
- **New finding, Kabyle:** the 4000-step adapter over-applies the pharyngeal: plain h is judged ħ in 63 % (Mixed23 40 %,
  real speech ~.10 in the validated medial cell). Pooled ħ|h cell is validated but small (44 items). It is the only
  twin that rises; it rises monotonically with steps (500 +.08, 1500 +.17, 4000 +.23). Under the fixed rule: FAIL.
- Leakage: on corrected data no detector moves (both lower bounds, uncalibrated) -> every non-FAIL verdict above can only
  be `NOT_DETECTED (lower bound)`.
- Base onset-bad rate in calibrated rows is .25; adapters lower it (−.08 to −.11), intervals reach 0.

Job-path test: `jobs/adapt_gate.sh` was run once by hand on B9 with `WAIT_S=0 SELECT_FALLBACK=lora500` (test outputs
`regression/adapt_gate_work/test_job_b9/`, `regression/night/adapt_gate_B9-ta3-eval-20261203T221345Z*`; same numbers).

## 2. Queue entries appended (worker B, `persistent_dgx2.json`, append-only via `/tmp/qadd.py`)

Gate entries (`regression/cumulative/entries_gates.json`), each `pass_statuses ["PASS"]`, `fail_statuses ["FAIL"]`:
- `AG11-ta3-lora4000-fullgate` after `G11-ta3-lora4000-gate` (any terminal status): full gate on B11-ta3-eval, lora4000
  decides (lora2500, lora1500 reported). Waits up to 2.5 h for G11's detached Tamil probe file.
- `AGTA-select-fullgate` after AG11 (any terminal): Tamil checkpoint for Milestone C, order fixed in advance: lora4000 if
  its full gate is PASS, else lora1500 (the B9 checkpoint on the same B11 rows) with ITS full gate deciding; status = the
  selected checkpoint's verdict, `selected` in results.json. This implements "B11 4000, or B9 1500 if B11's full gate
  fails" without an OR-dependency (the worker has none).
- `AGK2-kab1b-lora4000-fullgate` after `GK2-kab1b-arms-gate`: full gate on K1-kab1b-eval-2, lora4000 decides.
  NOTE: K1-eval-2 is a genuine second sample, not a copy of eval-1: base audio is bit-identical between the two runs
  (950/950 files) but lora4000 is identical in only 7/950 (probably the in-place delta add / remove of the models
  generated before it leaves float residue; not investigated), so its h cell can come out differently.

Cumulative chain (`regression/cumulative/entries_cum.json`, all CPU dry-run checked, see §3):

| id | depends (allow) | est. GPU |
|---|---|---|
| CUM-prep | AGTA-select-fullgate + AGK2-kab1b-lora4000-fullgate (**PASS only**) | 0 (CPU merge) |
| CUM-seqR-train | CUM-prep (PASS) | ~38 min |
| CUM-seqR-eval | CUM-seqR-train (PASS) | ~45 min |
| CUM-joint-train | CUM-prep, CUM-seqR-eval (any terminal) | ~70 min (8000 steps; ~50 if B9 selected) |
| CUM-joint-eval | CUM-joint-train (PASS) | ~45 min |
| CUM-seqN-train | CUM-prep, CUM-joint-eval (any terminal) | ~35 min |
| CUM-seqN-eval | CUM-seqN-train (PASS) | ~45 min |

Total ≈ 4.6 GPU-h (≈ 4.2 if the B9 checkpoint is selected). Train / eval / prep jobs: `pass_statuses ["COMPLETE"]`,
`fail_statuses ["PREFLIGHT_FAILED", "INCOMPLETE"]`; each has an in-job preflight (prep: gate results + statuses + delta +
merge provenance + row checks; train: uncapped GPU `--dry-run`, 1800 s timeout; eval: 1-item generation, 900 s) that writes
`{"status": "PREFLIGHT_FAILED"}` and exits 0 (failure paths tested by hand). Every eval job starts a detached CPU readout
(`regression/cumulative/cum_chain.sh`, flock-serialised, 6 threads): combine -> preservation -> STIT audio -> Tamil probes ->
Kabyle probes -> full gate with `--adapted ta,kab --prior ta:ta_orig` -> `regression/night/adapt_gate_cum_<arm>.{json,txt}`
-> cost table -> `regression/night/cumulative_summary.{json,txt}`.

**Can the chain unlock?** Only if AGTA-select AND AGK2 are PASS. On tonight's static readouts the Kabyle 4000 adapter
FAILS 5a (h -> ħ) and the Tamil 1500 checkpoint is INCONCLUSIVE (empty outputs); B11 4000 and the K1-eval-2 replicate are
not read yet (see §6 for what was known when the session ended). If it unlocks, it is unlocked WITH the limitations
`leakage_evaluator_uncalibrated` (leakage only ever "not detected, lower bound") and
`contrast_original_languages_not_measured`; these flags are written into `run/cum_tk/selection.json` (`unlocked_with_flags`).
No unmeasured dimension is relabelled as passed.

## 3. Cumulative acquisition design (Deliverable 2)

Start from an existing adapter: `train_r1.py --resume` requires the same plan hash (and arm / base model), so a Kabyle
stage cannot resume a Tamil run; the base-model + plan binding was NOT weakened. Method used (as on worker A,
`mk_realign.py`): **merge** the Tamil delta into a NEW research copy of Mixed23 (`regression/cumulative/merge_delta.py`;
refuses a delta whose `base_model_sha256` is not the source model, records the delta's plan hash in `MERGED_FROM.json`),
then train a fresh Kabyle LoRA (+ table) on that copy with its own plan; the new delta is bound to the merged model's sha
and the arm's plan, and the evaluation (`generate_acquisition.py --model-dir <merged> --plan <arm plan> --delta`) passes
the same guard. Combined plans: `regression/cumulative/mk_cum.py` unions the roles of the two PASS plans `run/ta3` and
`run/kab1b` (no new `plan_acquisition.py` run), re-checks segmentation identity, no eval row / speaker in training,
every row resolvable; `run/cum_tk/{seqR,seqN,joint}/{plan,train,eval}.json[l]`, `run/cum_tk/build_summary.json`.

- **seqR** (first): merged Tamil backbone -> Kabyle (1843 target + 4351 twin rows), replay = kab1b replay (1407) + 700
  Tamil rehearsal rows (seeded draw from Tamil target + twin; ≈ 1/3 of the replay pool), 4000 steps.
- **joint**: Mixed23 -> one adapter, target pool = Tamil rows listed twice (4542) + Kabyle (6194) (Tamil share of target
  draws 42 % instead of 27 %, closer to the sequential exposure), replay = kab1b replay, steps = Tamil steps + 4000.
- **seqN** (forgetting control): merged Tamil backbone -> Kabyle with the kab1b roles verbatim (no Tamil), 4000 steps.
- **Evaluation roles identical in the three plans**: all Tamil eval items (72 seen / 91 twin / 27 novel), the first 120
  Kabyle items per role (= the K1-eval items), the first 120 kab1b replay items (23 languages, continuation prompts),
  seeds 11 / 12; prompts depend only on (seed, filename) and same-speaker mates, which are unchanged. Tamil items carry
  no recogniser target fields (spec is Kabyle's); probes are the readout.
- **Readout per arm** (`combine.py`): one directory with `base` (Mixed23; reused from B11-ta3-eval / K1-kab1b-eval-2, or
  the joint run's own base), `ta_orig` (the merged ORIGINAL Tamil checkpoint generated as base of the sequential runs),
  `kab_orig` (K1 lora4000 from K1-kab1b-eval-2) and the arm; parity checks recorded (Mixed23 joint run vs earlier runs;
  merged vs delta-applied Tamil checkpoint). Full gate vs Mixed23 + 5b vs `ta_orig` (cumulative forgetting = original −
  current, acquired ɻ and access ɖ ʈ ɭ ɳ), twin confusion in both languages, Kabyle level vs `kab_orig`, cost.

Checks done tonight (CPU): `check_rows.py` on all three arms — every role row resolves except 87 replay rows (reader
languages with no same-speaker mate) and 1 Kabyle twin row, **the same 88 rows K1-kab1b-lora itself dropped**
(`counters.no_prompt_or_missing = 88`; B9 dropped 82); all 700 rehearsal rows resolve. `train_r1.py --dry-run --device cpu`
(24 + 24 rows, as for kab1b): seqR / seqN on the merged B9-1500 copy (`run/cum_tk/models/ta_lora1500_B9`, sha a34ccfb8…),
joint on Mixed23 — all `DRY_RUN_OK`, restoration self-test PASS, step-0 parity PASS. CPU generation smoke with the seqR
dry-run delta on the merged copy (1 item / role): COMPLETE. `combine.py` + `preservation.py` + `adapt_gate.py` smoke on
existing runs (`regression/cumulative/test_combine2/`): plumbing OK; Mixed23 replay transcripts identical between B9 and
K1 runs (paired delta exactly 0). NOT tested: `cum_chain.sh` end to end and `cum_summary.py` on a real arm (no arm exists).

## 4. Cost table (`regression/night/acquisition_costs.{txt,json}`, `regression/cumulative/costs.py`)

Training (GPU s = training loop from `progress.jsonl`; wall = queue job incl. caching and GPU dry-run):

| run | arm | steps | loop s | wall s | audio fed h | unique target h |
|---|---|---|---|---|---|---|
| B3-ta2-lora | lora | 4000 | 2117 | 2318 | 65.7 | 3.78 |
| B3-ta2-replay_only | replay | 4000 | 2331 | 2424 | 78.1 | 0 |
| B3-ta2-table_only | table | 4000 | 1552 | 1742 | 65.7 | 3.78 |
| B3s2-ta2-lora / table | lora / table | 1500 | 825 / 572 | 1026 / 756 | 24.6 | 3.78 |
| B8-ta2-table_only | table | 4000->16000 | 4624 | 4715 | 197 | 3.78 |
| B9-ta3-lora | lora | 1500 | 712 | 886 | 21.2 | 3.78 |
| B9-ta3-replay_only | replay | 1500 | 749 | 822 | 22.4 | 0 |
| K1-kab1b-lora | lora | 4000 | 1746 | 2018 | 46.8 | 6.59 |
| K1-kab1b-replay_only | replay | 4000 | 2026 | 2108 | 59.6 | 0 |
| K1-kab1b-table_only | table | 4000 | 1367 | 1658 | 46.8 | 6.59 |

Evaluations (wall s / pure generation s): B3-eval-1 1212 / 1094, B3-eval-2 1246 / 1130, B3-eval-all-r1 4453 / 4160,
B3s2 2144 / 1981, B8 long 2905 / 2722, B9-ta3 2449 / 2264, K1-eval-table 3747 / 3532, K1-eval-1 2881 / 2674,
K1-eval-2 3093 / 2870 (≈ 0.7–1.1 s per generated utterance incl. scoring).

Acquisition level per checkpoint (probe rate judged marked): Tamil adapter reaches ɻ .69 at 500 steps (≈ 5 GPU-min),
.81–.85 at 1500, .88–.93 at 4000 (defective-replay run); ɖ/ʈ .93/.88 at 1500; table-only ɻ .56–.68 even at 16000 steps
(4624 GPU-s). Kabyle adapter: ħ|h .81 / .89 / .98, q .12 / .46 / .72, zˤ .30 / .69 / .95, sˤ 0 / .35 / .55, ðˤ medial
.31 / .82 / .95 at 500 / 1500 / 4000 steps (4000 = 1746 GPU-s, 46.8 h of audio fed, 6.6 h unique); table-only stays near
base (ħ|h .44, q .15, ðˤ .19). The full table is in the txt; the re-run of `costs.py` at the end of each cumulative
readout adds B11 and the CUM-* runs. dgx1 (worker A) Tamil encoder realignments are NOT in this table.

## 5. NOT VERIFIED / limitations

- No listening anywhere; all verdicts are recogniser / probe readouts.
- Leakage detectors are uncalibrated lower bounds; "NOT_DETECTED" is not evidence of absence.
- Onset and last-phone decide on 24–41 calibrated items per run; wide intervals.
- Tamil probe interval treats tokens as independent (anti-conservative); Kabyle interval combines two unpaired
  item-bootstrap intervals (conservative). For B3 the Tamil probe file is the text-disjoint subset (`ta_acq/B3_all_disjoint_L12.json`).
- 5c (the 23 original languages' contrasts) NOT_MEASURED by design.
- The cumulative chain itself has never run (GPU path tested only by CPU dry runs and a CPU 1-item generation);
  `cum_chain.sh` / `cum_summary.py` end to end NOT VERIFIED.
- Merged-copy evaluation vs delta-applied evaluation is not bit-identical (float residue); parity is reported, not assumed.

## 6. State at the end of the session

Host time 04:10. Queue: B11-ta3-lora4000 done (02:13–02:49 UTC), B11-ta3-eval RUNNING, then G11 -> AG11 (waits ~45 min
for the Tamil probes) -> AGTA-select -> AGK2 -> CUM-prep … all PENDING.

**AGK2 preview** (same script, same inputs the queue job will use, computed by hand once GK2's probe file was complete;
`regression/adapt_gate_work/preview_AGK2.{json,txt}`): **FAIL** again on 5a — h judged ħ .396 -> .625, d +.23
[+.04, +.42], 44 items (the replicate gives the same rate as eval-1 although only 7/950 lora4000 files are identical;
NOT investigated whether the h tokens fall in the identical files). Content PASS +.008 [−.004, +.020], completeness
INCONCLUSIVE (frames −5.5 % [−10.5, 0.0]), leakage NOT_DETECTED, onset PASS. replay4000 FAIL (content +.068, empty +.132,
twins), table4000 FAIL (completeness: trailing silence > 0.6 s +.057 [+.030, +.084] vs limit .05) — reported only.

Consequence (by construction of the dependencies): **CUM-prep and the whole cumulative chain will stay PENDING**,
whatever AG11 / AGTA-select give, unless the owner decides otherwise. No GPU time will be spent on Milestone C tonight.
The B11 4000 Tamil full gate (AG11) was not read in this session (NOT VERIFIED).

Decisions for the owner (not taken):
1. Kabyle h -> ħ over-application: confirm by listening / a larger h set (44 items; cell validated pooled, real speech
   medial ~.10). If real, candidates: Kabyle 1500 (h +.17, INCONCLUSIVE), h-containing twin rows weighted up, or accept
   with a documented limitation — any of these needs a new gate decision; to unlock the prepared chain unchanged, append a
   CUM-prep variant depending on whatever gate replaces AGK2 (entries in `regression/cumulative/entries_cum.json`).
2. Tamil empty outputs (1–2 frames) on a few Tamil items after adaptation: check the items
   (taf_06796_02020380744, taf_06796_00019711287, tag_05632_01741948007 for lora1500) and whether B11 4000 shows the same.

Files touched on worker B (all new): `regression/adapt_gate.py`, `jobs/adapt_gate.sh`, `regression/adapt_gate_work/`,
`regression/cumulative/` (mk_cum.py, check_rows.py, merge_delta.py, combine.py, cum_jobs.sh, cum_chain.sh, cum_summary.py,
costs.py, entries_*.json, test_* smoke dirs), `run/cum_tk/` (plans, manifests, dry runs, merged research copy
`models/ta_lora1500_B9`), `regression/night/adapt_gate_*`, `regression/night/acquisition_costs.*`. Nothing existing was
edited, nothing deleted, nothing pushed.
