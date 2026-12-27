# Research tools — verified guide

How UPB's research instruments (`experiments/prosody/`, `experiments/nc1/`) work,
how to run them, what they emit, and where they stop being evidence. Every flag
was verified from source + `--help` on the development machine; every quickstart
command was executed on synthetic fixtures made for this document. Receipt
numbers are quoted from the cited files, not recomputed.

Labels: **Stable-in-UPB-use** (exercised in receipts / normal workflow),
**Experimental** (pure core tested; GPU path smoke-validated only),
**Diagnostic-only** (exploratory input to a judgement elsewhere, never a gate).

**Concepts in 60 seconds** (for readers new to UPB). A *segment* is one encoder
IPA unit; a *host* is a base segment and a *modifier* (e.g. pharyngealized ˤ)
turns it into a marked segment (`t` → `tˤ`). The *twin* of a marked segment is
its plain counterpart (`t`): acquiring a capability means producing the marked
sound on demand **and** not producing it on the twin (recall + false alarm,
always reported together). *Symbolic coverage* counts segments/combos present
in training labels; *exposure* counts how often rows were actually drawn in
training; *competence* is only ever measured by generating speech from a
trained checkpoint and scoring it with a calibrated recogniser/probe.
*PER* is phone error rate (lower is better); a generation stopped by the frame
cap instead of the EOS (stop) head is a *cap*. A cell is *calibrated* for a
language when the recogniser's error on real speech there is low enough for
its verdicts to mean anything; uncalibrated cells are INCONCLUSIVE, never
passes. STIT (pinned separately, see `docs/INDEX.md`) supplies the generic
statistics (paired bootstrap core) — UPB tools never reimplement them.

| Tool | Status | One line |
|---|---|---|
| `phonetic_coverage.py` | Stable | Inventory/hosts/combos of a pool; greedy gain of candidates over a base |
| `dataset_profile.py` | Stable | Reproducible pool card: provenance, gap vs base, context, scenarios, exposure |
| `dataset_selection.py` | Stable | Minute-budgeted micro-pool by five deterministic strategies |
| `dataset_registry.py` | Stable | Fail-closed licence/dataset registry from `sources.json` |
| `weight_delta.py` | Diagnostic-only | Group deltas, task-vector cosines, merges; numbers only, no verdict |
| `retention_curves.py` | Stable | Paired retention/acquisition tables + pre-registered fail-closed gates |
| `eos_offline_roc.py` | Diagnostic-only | EOS-stop triggers replayed on logged traces; no model run |
| `cfg_tomography.py` | Experimental | Decoupled `cfg_flow`/`cfg_eos` passes; GPU path smoke-validated |
| `split_loss_eval.py` | Experimental | Teacher-forced flow/EOS split losses + pattern classifier; full-chain runs done, constants uncalibrated |
| `stage0_audio.py` | Diagnostic-only | Exploratory energy audit of target audio (`vad_ground_truth=false`) |
| `paired_recognition.py`, `preserve_score.sh` | Stable | Paired PER/cap comparison (STIT core); preservation scoring workflow |
| `run.sh` (nc1) | Stable | Queue steps: `smoke/train/gen/read/score/preserve/...` |
| `capability_atlas.py` | Stable | Per-checkpoint evidence join: coverage + exposure + recall/FA with CIs + Manski bounds + grade |
| `transfer_matrix.py` | Experimental | Forward/backward trait transfer vs parent; matched-trait Pareto (no scalar anchor) |
| `acquisition_cost.py` | Stable | Cost curves + first candidate vs first promotion pass over a checkpoint series |
| `exposure_replay.py` | Stable | Offline expected/bounded realised-exposure audit (never relabelled realised) |
| `challenge_generator.py` | Experimental | Labelled challenge panels: minimal pairs, unseen combos, prompt pairs; synthetic IPA partitioned |
| `eos_temporal_stress.py` | Experimental | Temporal failure classification from recognition artifacts (abstains without audio/decomposition) |
| `artifact_index.py` | Stable | Read-only deterministic index over a runtime root; standard/intervened classification |
| `activation_analysis.py` | Diagnostic-only | Saved-activation geometry incl. contrast-Δ alignment; no causal claim |
| `codec_ceiling.py` | Experimental | Mimi roundtrip + three-regime codec tiers for probe calibration |
| `activation_capture.py` | Experimental | Layer + attention-routing capture (pair and single-row modes); GPU smoke-validated |
| `grad_audit.py` | Experimental | Instantaneous per-group gradient cosines at a checkpoint (raw + PV-projected-out, bands, optional activation drift); GPU smoke-validated, drift path pending |
| `boundary_gaps.py` | Experimental | Boundary-aligned inter-word gaps: reference `words[]` (+source/sidecar joins) or generated wav forced alignment / energy proxy |

Linked, not restated: `AGENTS.md` (rules; symmetric deployment §11), `STATE.md`,
`PLAN.md`, `docs/SUPERVISED_TRACK.md` (track + gates), `docs/STANDALONE.md`
(worker queues/launchers), `docs/testing.md` (pure vs torch tests).

## Where tools sit in the workflow

```
discovery    dataset_registry.py      sources -> registry.json / REGISTRY.md
audit        phonetic_coverage.py     inventory, hosts, greedy gain
             dataset_profile.py       card, gap vs base, context, scenarios, exposure
selection    dataset_selection.py     charged-minute micro-pool; --holdout-combo split
training     run.sh smoke|train       gated continuations (sampler realises exposure;
                                      the profile estimate does not)
evaluation   run.sh gen|preserve -> preserve_score.sh -> recognition.json
             paired_recognition.py    paired PER + cap counts (STIT core)
             retention_curves.py      tables + gates file -> verdicts
             capability_atlas.py      per-checkpoint evidence grades (join)
             transfer_matrix.py       forward/backward trait transfer (Pareto)
             acquisition_cost.py      cost curves, first candidate/promotion
             artifact_index.py        runtime-root index for rescoring/packs
             challenge_generator.py   labelled panels incl. prompt pairs
             eos_temporal_stress.py   temporal failure modes (abstaining)
mechanism    weight_delta.py          where weights moved
             activation_analysis.py   contrast-Δ geometry on saved captures
             exposure_replay.py       expected/bounded exposure audit
diagnostics  eos_offline_roc.py       would another EOS trigger have stopped?
             cfg_tomography.py        flow-CFG vs EOS-CFG decoupling
             split_loss_eval.py       memorisation vs drift vs replay failure
             stage0_audio.py          was target audio/contract well-formed?
```

Coverage/profile/selection measure **annotated** manifest coverage only.
Competence is measured solely by generation + recognition + probes on a trained model.

## Quickstart (synthetic fixtures, actually executed)

From a directory holding `base.jsonl` (4 rows it/en), `donor.jsonl` (4 rows fr,
one `tˤaka`), `pool.jsonl` (base+donor+2), rows with
`filename/language/ipa/speaker/duration(s)/text`. Run as
`python3 experiments/prosody/...` from the checkout root (= what was run with
the checkout path prefix):

```bash
python3 experiments/prosody/phonetic_coverage.py base.jsonl donor.jsonl > coverage_summary.json
# base: 7 bases, 0 combos; donor: 8 bases, 1 combo (t, pharyngealized)
python3 experiments/prosody/phonetic_coverage.py --base base.jsonl --candidates donor.jsonl > coverage_greedy.json
# gain: +3 bases (y,z,ø), +1 combo (t,pharyngealized)
python3 experiments/prosody/dataset_profile.py donor.jsonl --base base.jsonl \
  --exposure-steps 500 --batch-size 32 --donor-share 0.5 \
  --source-name "demo donor fixture" --licence cc-by-4.0 --diagnose-trait ˤ \
  --out-json profile_donor.json --out-md profile_donor.md --out-csv profile_donor.csv
python3 experiments/prosody/dataset_profile.py --scenarios base.jsonl donor.jsonl \
  --out-json profile_scenarios.json
python3 experiments/prosody/dataset_selection.py pool.jsonl --strategy coverage_greedy \
  --budget-minutes 0.2 --out selected_greedy.jsonl --report report_greedy.json
# selected fr3,fr5,it1,en1,it2 (0.158 min, 10 segments, 0 combos); report has all strategies
python3 experiments/prosody/dataset_selection.py pool.jsonl --strategy coverage_greedy \
  --budget-minutes 0.35 --holdout-combo "t|pharyngealized" --no-compare-all \
  --report report_holdout.json
# without holdout at 0.35 min, fr4.wav (tˤaka) is selected; with it, it is eval-only
```

Also verified on fixtures (details per tool): `dataset_registry.py` on a synthetic
`sources.json`; `weight_delta.py --base base.npz --arms a1=arm1.npz --arms
a2=arm2.npz --weights ema`; `eos_offline_roc.py eos_traces.jsonl --reference
eos_ref.json --trigger all`; `stage0_audio.py` on two synthetic WAVs;
`paired_recognition.py --boot 200 --condition upb_true_cfg2 ARM500=rec_arm.json:rec_parent.json`
(production default `--boot 10000`); `retention_curves.py` with a demo gates file.
`cfg_tomography.py`/`split_loss_eval.py` verified via `--help` + pure-helper imports only.

## Checkpoint-evaluation recipe (B1 pattern)

Authoritative queue/launch rules: `docs/STANDALONE.md`, `AGENTS.md`. This is the tool-level pattern.

1. **Gen and score are separate entries.** `run.sh gen` (GPU, where the checkpoint
   is), `run.sh score` (probe scoring of an existing dir), `run.sh read` (both).
   Parent preservation: `run.sh preserve` (generates `panel_test8`, 12/lang,
   seed 29, into `ARM/gen_pv`; panel SHA-256 checked in `run.sh`) then
   `preserve_score.sh` on the scoring machine (CPU via `cpu.sh`).
2. **One entry first.** A never-run wrapper is released as ONE entry; read its
   output files before releasing the rest — exit 0 is not a pass. Hash-verify
   deployed scripts before queueing (AGENTS.md rule 10).
3. **EMA discipline enforced by `run.sh`:** raw weights by default;
   `UPB_GEN_WEIGHTS=ema` only with an arm named `*-EMA`; each generation dir's
   `results.json` must record the expected `weights` or the step refuses it.
4. **`{{ }}` brace rule.** The worker interpolates entry commands with
   `str.format(**ctx)` (`standalone/queue_worker.py:interpolate`). `{run_dir}`
   single-braced is the intended placeholder (`result_file: {run_dir}/results.json`).
   Any *literal* brace (e.g. inline `python3 -c '{"status":...}'`) must be
   doubled `{{"status":...}}` or `format` fails/substitutes wrongly.
   `experiments/nc1/entries.py` writes `{{run_dir}}` in its f-string, yielding
   single braces in emitted JSON — hand-written entries must apply the rule.
5. **Completion is a file, with artifact checks.** `run.sh` writes `RESULT.json`
   (`COMPLETE|FAILED`, rc, commit, log tail). Dependents use
   `depends`+`allow_dependency_status:["PASS"]`, and `expect` should assert
   producer artifacts (generation `results.json`, audio count, markers), not
   only the status mirror (see `reviews/20261215_research/NEON_R0_RETRY_REVIEW_20261215.md`).
6. **Readout:** candidate+parent `recognition.json` → `retention_curves.py` with a
   gates file written *before* results are read (thresholds only from the file).
   Direct arm-vs-arm: `paired_recognition.py`. Floor gate: parent real-speech
   floor PER ≤ `--calibrated-floor-max` (default 0.40, read from the file).

Template (fill in arm/checkpoint/panel/rev; not runnable as-is):

```bash
UPB_STAGE_ESTIMATE_H=0.3 UPB_GEN_WEIGHTS=ema \
  bash $HOME/upb/experiments/nc1/run.sh gen {run_dir}/results.json <ARM>-EMA \
  $HOME/upb-runtime/exp/nc1/<ARM>/train/checkpoint_000500.pt <PANEL_NAME> <PANEL.jsonl> <REV>
```

## 1. `phonetic_coverage.py` — pool coverage + greedy gain — Stable

**Problem.** Hours don't say what a pool teaches. Count annotated segments,
modifier hosts and combos per manifest, and rank candidates by marginal gain.

**How.** Pure CPU (stdlib + torch-free `upbn.phonetics_v2/schema_v3`).
Segmenter: `stress="attach", keep_punctuation=True, feature_version=2`.
Inventory keys stress-stripped; tied tokens (`t͡ʃ`, U+0361-joined) are one base;
punctuation/unknown counted in inventory, never bases. Modifiers = spacing +
non-tone combining markers (`ᵑ`→`click_nasal` before a click else
`prenasalized`; `ᶢ`→`voiced_diacritic`); stress/tone excluded from hosts/combos.
Greedy (`--base/--candidates`): each round picks best remaining candidate
lexicographically by **(new bases, new (base,modifier) combos, new (modifier
char,host) pairs)**, ties by label then input order; zero-gain pools still
ranked last. Third criterion is character-level (`ˁ` vs `ˤ` on a known host
gains there, not at name level). Bad rows skipped with reason codes, never
fatal; row usable iff some token parses to base/unknown; `duration` only exact
key, non-bool finite ≥0; blank lines counted separately.

**Usage.** `phonetic_coverage.py POOL.jsonl [...]` → JSON stdout;
`--base B --candidates A B ...` → greedy rounds; `--help`.

**I/O.** In: JSONL with `ipa,language` (+`speaker,duration`). Out: schema
`upb-phonetic-coverage/1`, sorted keys; summary `{pools:[{rows_used,
rows_skipped, skipped_reasons, languages, pooled:{...}}]}` or greedy
`{base, rounds:[{selected,gain,new_*,cumulative,gain_table}], selected_order}`.

**Limits.** Symbolic **host-count proxy, not orthogonal rank**: collinear hosts
count like orthogonal ones (D-optimality is `mpi_lite`'s job). Host count ≠
token mass (1 host × 13k tokens vs 3 hosts × 20 tokens). Counts follow IPA
labels, recogniser-blind in both directions; upstream G2P errors pass through.

**Tests.** `python3 -m pytest -q tests/test_phonetic_coverage.py` (19).

**Example.** `reviews/20261215_research/PHONETIC_COVERAGE_G1_20261215.md`: G1
11,412 rows, 70 bases/70 combos, **pharyngealized 0 hosts/0 tokens**, ≥3-host
fails for 6/13 modifiers; greedy ranks Kabyle (+5 bases, +20 combos) over French
(+2, +3). **Place:** discovery/audit, before profiling/selection.

## 2. `dataset_profile.py` — per-pool dataset card — Stable

**Problem.** A reproducible card per pool: provenance, quality, inventory, gap
vs base, context — keeping coverage layers apart so none reads as another.

**How.** Pure; imports sibling `phonetic_coverage` by path. Four layers
(`coverage_layers`): `theoretical` (segmenter vocabulary, 106 bases/31 modifiers
— *not* a per-language inventory), `annotated` (measured from used rows),
`expected_exposure` (below), `demonstrated_competence` (always null here —
needs calibrated model evaluation). Inventory/gaps reuse coverage tool + within-word
biphone/triphone counts; single-host traits listed. Context: nearest-vowel
(prev/next, same word; height/backness of first base) per consonant, tone-marker
inventory per language, phonotactic `onset/intervocalic/coda/final/other` and
segment positions (definitions emitted in `context_coverage.definitions`;
word-final post-vocalic = `final`, not `coda`). Scenarios
(`--scenarios BASE P1 P2...` or comma `--base`): merged **in given order,
never reordered**; per stage cumulative-vs-original-base + incremental gain;
merge dedups by `filename` (first wins, incl. within-manifest repeats; no-filename
rows kept, counted) — ordinary gap does not dedup. **Exposure** (only if steps+
batch+donor-share all given, else error):

```
expected(item) = steps * batch_size * donor_share * token_count(item)/total_tokens
```

`--diagnose-trait T`: why-absent counts per language (raw, stress-stripped,
surviving-as-base vs unknown) — **manifest-only**, cannot see G2P/tokenizer/filter
effects. Provenance flags verbatim; missing = `null` + `provenance.missing`.
Effective speakers = exp(Shannon entropy of token shares) (+ row analogue).

**Usage.** `dataset_profile.py POOL [--base B] [provenance flags]
[--exposure-steps N --batch-size B --donor-share S] [--diagnose-trait T]
[--out-json F --out-csv F --out-md F]`; `--scenarios ...` replaces positional/`--base`.
No `--out-json` → JSON to stdout. `--help` verified.

**I/O.** Schema `upb-dataset-profile/1`: `provenance, size_quality,
phonetic_inventory, gap_vs_base, context_coverage, coverage_layers,
cumulative_scenarios, exposure, trait_diagnosis`. CSV rows `kind,name,pool_count,base_count,new`.

**Limits.** **Exposure is expected, not realised**: uniform-token assumption;
real sampler (rows, caching, cropping, replay, prompts, length weighting)
differs — caveat embedded in every block. Theoretical layer ≠ language phonology.

**Tests.** `tests/test_dataset_profile.py` (29).

**Example.** `reviews/20261215_research/DATASET_CUMULATIVE_SCENARIOS_20261215.md`:
G1→FR→Kabyle→Tamil cumulative new segments 2→7→16; 473 duplicate filenames
dropped at Tamil merge; G1 effective speakers ≈5,157 (10,256 ids). **Place:**
pool audit/training-exposure receipt feeding selection.

## 3. `dataset_selection.py` — minute-budgeted micro-pool — Stable

**Problem.** Buy phonetic information per charged minute, not per hour, and
compare strategies at identical budget.

**How.** CPU/no-torch (numpy for `mpi_lite`); reuses coverage segmentation.
Charge `duration/60` min; invalid/missing duration = `--default-duration`
(default 10 s), never free. Budgets `--budget-minutes/--max-rows/
--max-per-speaker` bind all strategies; ties filename→index. Strategies:
`random_matched` (control: `sha256("<seed>\x00<filename>")` shuffle, skip
infeasible); `coverage_greedy` (max marginal bases/combos/char-hosts **per
minute**, stop at zero gain); `host_balanced` (maximin: raise minimum host
count across modifiers, then #minimal modifiers gaining a host, then gain/min);
`contrast_dense` (static co-occurrence score: combo with plain/different-modifier
counterpart in pool +1, plain base with modified counterpart +1, per minute —
explicitly *not* same-context minimal pairs); `mpi_lite` (miniature D-optimal:
per modifier `A_m=I+X_mᵀX_m` over token axis vectors, gain factor
`1+xᵀA_m⁻¹x` via determinant lemma, α=1,W=I; + log-saturated combo term
`log(1+(n+1)/τ)−log(1+n/τ)`, τ=1; summed over modifier tokens ÷ minutes; plain
segments gain 0). `mpi_lite` drops QC/phonotactic/speaker/anti-Zipf terms of
full MPI (`reviews/20261215_research/NEON_MISSION_20261215.md` Q2) — a scorer,
not the objective; collinear hosts gain ≪ orthogonal ones.
`--holdout-combo BASE|MODIFIER` (repeatable; name or unambiguous glyph)
removes those rows from eligibility = eval-only compositionality split; pool
stats computed on eligible pool only.

**Usage.** `dataset_selection.py POOL --strategy NAME --budget-minutes M
[--max-rows/--max-per-speaker/--seed/--default-duration] [--holdout-combo ...]
[--out selected.jsonl --report report.json]` (`--no-compare-all` to skip the
all-strategy block). Aliases `--pool/--input`, `--max-minutes`, `--output` verified.

**I/O.** `--out`: selected rows verbatim, sorted keys, selection order,
byte-deterministic. Report `upb-dataset-selection/1` (stdout default): budget,
pool stats, selected coverage incl. per-modifier hosts + minimum,
`holdout_combos`, `stats_by_strategy` for all five at same budget. No timestamps.

**Limits.** Combo space saturates in ~minutes at pool scale; beyond that
strategies differ on depth, not combos — compare small budgets/depth metrics.
`mpi_lite` is the expensive strategy at full scale (receipt: 8m47s wall).

**Tests.** `tests/test_dataset_selection.py` (29 collected).

**Example.** `DATASET_CUMULATIVE_SCENARIOS_20261215.md` (G1, 30 min):
`coverage_greedy` saturates 3.43 min/49 rows, `host_balanced` 3.39/44,
`mpi_lite` full 30 min/341 rows on depth; `contrast_dense` 683 rows/44 combos,
`random_matched` 274/47. **Place:** pool → trainable micro-pool / eval split.

## 4. `dataset_registry.py` — dataset/licence registry — Stable

**Problem.** One reviewed record of what may be used, under which licence/revision,
with gaps stated — never re-derived per session, never invented.

**How.** Pure stdlib/offline. Validates `data/datasets/sources.json`
(`upb-dataset-sources/1`) fail-closed; optional `--profiles DIR` merges
`<id>.json` (unknown id/non-object/non-dir ⇒ fail). Records carry exactly:
`id,name,status,source_url,revision,licence_exact,commercial_use,
commercial_use_basis,sha256,split,transforms,languages,hours_or_rows,speakers,
restrictions_notes,gaps_filled,gaps,local_locations`. Rules: status
`verified|candidate|excluded`; use `compatible|conditional|incompatible|unknown`
+ basis always; `verified` needs licence+compatible/conditional; `candidate`
≠ incompatible; `sha256` 64-hex or 40-char HF revision sha as stated (never
padded); dup ids/items rejected; workers `dgx|dgx2`. Unknown facts `null`+`gaps`.

**Usage.** `dataset_registry.py [--sources F --profiles DIR --out-json F --out-md F]`
(defaults: `data/datasets/sources.json`, `data/datasets/registry.json`,
`docs/datasets/REGISTRY.md`); exit 2 on validation error.

**I/O.** `registry.json` (`upb-dataset-registry/1`: counts, sorted datasets with
`profile: null|{file,data}`, `worker_asymmetries` = single-worker datasets);
`REGISTRY.md` grouped verified→candidate→excluded→asymmetries. No timestamps/paths.

**Limits.** Records assessments/stated checksums; does not fetch or re-verify
licences live — acquisition receipt does. `candidate` listing ≠ cleared for training.

**Tests.** `tests/test_dataset_registry.py` (20, synthetic only).

**Example.** Generated `data/datasets/registry.json`/`docs/datasets/REGISTRY.md`:
3 verified/25 candidate/14 excluded (42); verified incl. `g1_fleurs_slice`,
`fr_donor_mls_french_r3`. **Place:** discovery gate before profiling/selection.

## 5. `weight_delta.py` — weight-space diagnostics — Diagnostic-only

**Problem.** Where did acquisition/degradation move weights, and are two task
vectors mergeable? Numbers only — no capability verdict (by design).

**How.** Pure numpy core over `dict[str,ndarray]`. `group_deltas`: per-tensor
‖Δ‖, relative ‖Δ‖/‖base‖, cosine; group = prefix before first `.`; aggregates
over *compared* tensors only. Structural diffs (`only_in_base/other`,
`shape_mismatch`, e.g. grown vocab) reported and excluded from both sides —
never mixed into a norm; nothing comparable ⇒ `ValueError`; zero denominator ⇒
`null`, not 0. `make_task_vector` = Δ over compared tensors.
`task_vector_cosines`: pairwise per-group+overall cosine of caller vectors.
`merge(base, deltas)`: `base+Σw·δ` (map/pairs/triples; sparse δ = 0-fill;
absent/shape-mismatched key ⇒ fail closed; dtype cast back, non-float base may
return float64). `norm_ratio_report`: sorted norms + group/conditioning summary.
Torch loader (torch inside function): flat `model.`/`cpe.` float32 dict;
`ema` overlays `ck["ema"]["<group>.<name>"]` on raw (acquire3 `weights_of`
semantics, stricter: unknown group/absent/shape-mismatch ⇒ error);
`mmap=True`, only model/cpe(/ema) touched; `weights_only=False` ⇒ trusted
checkpoints only; int/bool buffers become 0.0/1.0 floats. `.npz` CLI path =
synthetic fixture only (`--weights` ignored, `weights_applied: null`).

**Usage.** `weight_delta.py --base CKPT --arms NAME=CKPT [...] [--weights ema|raw]
[--top-n 10] --out OUT.json` (arms repeatable/comma-list; names unique, checked pre-load).

**I/O.** `upb-weight-delta/1`, atomic write only on full success: per arm
`overall,groups,top10_tensors_by_relative_delta,only_in_*,shape_mismatch,
tensors_compared` + `task_vector_cosines.pairs`.

**Limits.** Movement ≠ capability (large benign drift, small decisive Δ both
possible); cosine mergeability ≠ merged model works. Torch loader validated via
`.npz`/injected loaders in tests + one worker smoke below.

**Tests.** `tests/test_weight_delta.py` (27).

**Example.** `DATASET_CUMULATIVE_SCENARIOS_20261215.md` smoke: cos(FX4000−W2,
FX500−W2)=0.549 (model .580/cpe .526), ‖Δ‖ 20.13 vs 5.24 (×3.8), 314 tensors,
no mismatches — "no architectural conclusion from the smoke alone." **Place:**
post-training mechanism audit, never a promotion gate.

## 6. `retention_curves.py` — retention/acquisition + gates — Stable

**Problem.** One fail-closed report over parent+arm readouts replacing hand B1/Gate-0 tables.

**How.** Pure; paired math via STIT through `nc1/paired_recognition.py`
(imported by path; `UPB_PAIRED_RECOGNITION_PATH` overrides; STIT importable or
stub injected). Inputs: `score_recognition.py` `recognition.json` (items with
edits/ref_len/hit_max_frames, `by_condition_language`, `real_speech_floor`).
Per arm/lang: corpus PER (Σedits/Σref_len) + caps; paired Δ vs parent (mean,
95% CI, sign p over sentences) from `stit.paired.compare` via
`paired_recognition.pair` — not reimplemented. Calibrated set = parent floor
≤ `--calibrated-floor-max` (0.40; file-read, never hardcoded); aggregate =
`pair()` restricted to it (unit lang+sentence, genuine interval) + descriptive
macro point without fabricated CI. **Gates file** (all thresholds from file;
aliases echoed canonically; unknown keys ⇒ one INCONCLUSIVE):

```json
{"acquisition":[{"arm":"A","language":"fr","point_max":-0.18,"ci_upper_max":-0.15}],
 "retention_macro":[{"arm":"A","point_max":0.008,"ci_upper_max":0.015}],
 "retention_per_language":[{"arm":"A","languages":["cs"],"point_max":0.025,"ci_lower_max":0.010}],
 "cap":[{"arm":"A","scope":"calibrated","count_delta_max":2}]}
```

Pass requires point+bound met; FAIL on point breach or interval wholly beyond;
straddle/missing ⇒ INCONCLUSIVE. Per-language retention uses CI *lower* (+
`significant_degradation_flag`). Probes: `cells MODEL|pair|phone|pos|novelty`,
marked=recall/plain=FA; unvalidated cells (`rate_not_for_conclusions`) never enter rates.
Exits: 0 pass/no-gates, 1 gate FAIL/INCONCLUSIVE, 3 STIT missing (nothing written),
4 incomplete input (report still written), 2 usage.

**Usage.** `retention_curves.py OUT.json --parent N=F --arms N=F [...] [--probe N=F]
[--gates gates.json --md OUT.md --boot 10000 --condition C --calibrated-floor-max 0.40]`.

**I/O.** `upb-retention-curves/1`: `parent,arms,calibrated_languages,gates[thresholds,
observed,verdict],gates_summary,probes,errors,unusable_pairs`; `--md` table.

**Limits.** CI containing 0 ≠ equivalence; INCONCLUSIVE ≠ pass (12 units/lang
straddles by design). Corpus PER (length-weighted) ≠ paired mean (sentence-weighted).
Quote calibrated sets with threshold+languages. PER gates ≠ full acquisition
where contrast cells are also pre-registered.

**Tests.** `tests/test_retention_curves.py` (9, fake STIT injected).

**Example.** `reviews/20261215_research/B1_D1_READOUT_20261215.md`: FR paired
−0.2476/−0.2426 @500 (PER gates PASS); retention @500 INCONCLUSIVE both arms,
caps FAIL (+9 CTRL/+6 BAL); @4k macro FAIL both — drives D1. **Place:** verdict stage.

## 7. `eos_offline_roc.py` — offline EOS-trigger ROC — Diagnostic-only

**Problem.** On logged traces only: would another stop trigger have fired correctly?

**How.** No model/torch (numpy only `.npz` loader). Inputs: tomography `.npz`
or evaluator `eos_traces.jsonl` (`eos` guided logit aliased to `eos_cond` if no
cond trace — only signal present). Triggers: `crossing` (`eos[t]>thr`, strict);
`running_median` (`eos[t]−median(history W, strictly before t)>δ`);
`energy_gated` (median-δ AND `x_lat_step_norm` below abs ceiling and/or trace
quantile — quantile is whole-trace/offline, abs is causal; **no step norms ⇒
falls back ungated**). Reference: `--reference` map > `speech_end_frame` >
`primary_stop_frame` (−1 capped ⇒ none). Detected `|t−ref|≤tol` (3), premature
>5 early, miss/late/early-off-window taxonomy; no-reference items counted.
Timing error over detected + all-triggered both reported.

**Usage.** `eos_offline_roc.py TRACE... --reference REF.json [--trigger all|crossing|
running_median|energy_gated --thresholds=-1,-2 | --threshold X ... --field/--window/
--energy-thr/--energy-quantile/--tol/--premature-frames --include-items]`.
Defaults: crossing −1…−6, delta 1…6. Exit 2 if no item has a reference.

**I/O.** `upb-eos-offline-roc/1` stdout: per trigger/threshold detection,
premature, miss, late rates + timing errors (+items with `--include-items`).

**Limits.** **Reference moves with trajectory**: cfg=1 traces vs cfg=2 stops is
counterfactual — failure there neither proves nor refutes in-loop usefulness
(motivates tomography). Quantile gate non-causal; don't quote as R=1 trigger.

**Tests.** `tests/test_eos_offline_roc.py` (12).

**Example.** Stage-0 in `PHONETIC_COVERAGE_G1_20261215.md`: 100 cfg=1 items,
crossing detects 0–1% ±3f (miss 54%→8% as thr −1→−6, ≈50f error), median-delta
premature-dominated, energy gate inactive on jsonl. **Place:** pre-change EOS diagnostic.

## 8. `cfg_tomography.py` — decoupled CFG tomography — Experimental

**Problem.** cfg=2 stops, cfg=1 caps: is EOS guidance load-bearing (direct) or
does flow guidance keep trajectories in-distribution (indirect)? Coupled cfg can't say.

**How.** Five matched passes/item: **TF** (teacher-forced real Mimi latents,
training-normalised, no decode/countdown), **C22, C11** (1/1, R=2 forced for
logging), **C21** (flow2/eos1), **C12** (flow1/eos2). Affine algebra (exact to
rounding): `z_flow=z_uncond+cfg_flow·Δz` feeds flow; `eos_eos=eos_uncond+
cfg_eos·Δeos` stops; `eos_flow` logged only (`eos_decompose`). **Shadow
frames** (+8 past primary crossing): logged in `.npz` only, never alter kept
latents/waveform/record; primary decided by prefix (`shadow_stop`). **Parity
guard:** pinned evaluator loaded unmodified, only `generate` replaced; its
contract+journal+cfg=2 parity probe (coupled, no shadow/`.npz`, unrecorded)
run first. Schedule mode: sentinel cfg 9001–9005 via evaluator `--cfg` list
(distinct journal/wav names). `rows_for`: R=2 iff either cfg≠1 or forced —
decoupling never saves the R=2 cost. Per-frame logs: `eos_cond/eos_uncond`
(R=1: alias, NaN norms), `eos_flow/eos_eos/delta_eos`, z norms/cos,
`x_lat(_step)_norm`, latents, stop/kept/logged frames (`FIELD_DESCRIPTIONS`).

**Usage.** `cfg_tomography.py --checkpoint CKPT --panel PANEL.jsonl --items ITEMS.json|inline
--passes TF,C22,C11,C21,C12 --out-dir DIR --model-dir/--pocket-root/--phoneme-root DIR
[--evaluator/--cpe-root/--seed 11/--shadow-frames 8/--temp/--eos-threshold/--eos-countdown/
--max-frames/--voice-sec/--lang-mode/--weights/--unknown-language/--device]`.

**I/O.** `<out>/panel_items.jsonl`, per item/pass `.npz`, `instrument.json`
(SHA-256s, specs+sentinels, field/shadow/teacher semantics), `<out>/evaluator/`.

**Limits (honest).** GPU loop smoke-validated at Stage-1 scale only (below);
new checkpoint/panel/boundary mode = new smoke. Fragile/unverified generally:
prompt-ID (`CAPTURE`/IPA index; ambiguous IPA dropped, unidentifiable schedule
pass refuses), `boundary_events` encoder rejection, TF resample 16k→codec-rate
path, R=1 NaN-norm aliasing. **TF caps=0 is structural**, not a result. C11 cost
is logging-forced, not cfg=1 serving cost.

**Tests.** `tests/test_cfg_tomography.py` (12 pure: specs, affine identity,
shadow/countdown, rows, teacher indexing).

**Example.** `reviews/20261215_research/CFG_TOMOGRAPHY_READOUT_20261215.md`:
FX3-500 EMA, 28 FR items×5 passes, caps TF 0*/C22 0/C11 16/C21 1/C12 8; TF
`eos_cond` @true-end mean +1.099, crossed 64.3%. Hybrid reading (direct boost
+ drift); Stage-2 = coupled frontier first. **Place:** stopping-mechanism diagnostic;
its `.npz` feed §7. **GPU path: smoke-validated only — say so wherever cited.**

## 9. `split_loss_eval.py` — teacher-forced split losses — Experimental

**Problem.** Separate donor memorisation vs generation drift vs replay failure
from frozen-slice losses, without trainer changes (Neon Q6).

**How.** Reuses real loss path (`upbn.objective3.native_loss3` flow/EOS terms,
dropout 0, `fbm` default 4 = acquire3 eval reporting, `fix_flow_weight`,
eval RNG discipline, row-weighted means); model/encoder mirror acquire3 eval
construction; EMA overlay replicated (unknown group ⇒ fail). Slices
`--slices train=/dev=` + `--per-language-parent` by `language` (+ optional
`--slice-language` exact filter). `--max-rows` hash-caps every slice pre-prompt
(stated deviation from acquire3's dev head-slice); prompts per slice, realpath guard.
Missing/empty slice fails **before torch import/output**. **Parent-results
semantics:** `--parent-results` deltas require identical `train/dev` slice names,
identical parent language set, and identical row counts per slice/language, else
error (composition confound). Parent = macro mean over languages. **fr-encoder
limitation:** featurizes `unknown_language="error"` and does not reproduce
acquire3 step-0 `add_language` — a checkpoint whose encoder lacks a slice
language fails closed; usable baseline = encoder already knows all slice
languages (e.g. same-run step 0). **Classifier:** band `max(0.005,0.05|base|)`,
<20 rows/non-finite ⇒ INCONCLUSIVE; flow precedence T↓D↑→`DONOR_MEMORISATION`,
T↓D↓→`GENERATION_DRIFT_PATTERN` (needs external PER-up too), P↑→
`PARENT_RETENTION_LOSS`, T↓D=P=flat→`RETENTION_PRESERVED_ACQUISITION`, else
`NO_CLEAR_PATTERN`; EOS never overrides. Constants stated, **not calibrated**.

**Usage.** `split_loss_eval.py --checkpoint CKPT [--weights raw|ema] --slices train=F
--slices dev=F --per-language-parent F [--parent-results F] --model-dir MD
--pocket-root PR --out F [--max-rows/--batch-size/--seed/--eval-seed/--eos-weight/
--fbm/--max-seconds/--prompt-seconds/--device]`. Verified pure demo: Δflow
train −0.2/dev +0.2 (100 rows) → `DONOR_MEMORISATION`; 5-row train → INCONCLUSIVE.

**I/O.** `upb-split-loss-eval/1`: per-slice/lang flow+EOS means/counts; with
parent-results, deltas + verdict/flags.

**Limits.** Docstring unverified list governs: real-checkpoint eval-model
reproduction, batch-size harmlessness, classifier constants vs slice noise,
`progress.jsonl` agreement (needs identical grouping/batching). Teacher-forced
losses miss autoregressive/cfg feedback by construction. GPU path now exercised
on full checkpoint chains (BAL + CTRL, 2026-12-15); numbers are pattern labels,
not gates.

**Tests.** `tests/test_split_loss_eval.py` (33 collected, faked loss; CLI fails pre-torch).

**Example.** BAL full chain (2026-12-15): BAL-500 `RETENTION_PRESERVED_ACQUISITION`;
BAL-4000 `DONOR_MEMORISATION` (train flow 0.2881→0.1909, dev 0.2890→0.3378,
parent macro flow down 0.2479→0.2258) — addendum in `B1_D1_READOUT_20261215.md`.
Classifier constants remain uncalibrated; quote the JSON magnitudes, treat the
label as pattern-classified. **Place:** mechanism discriminator before designing
next arm; pattern label, not a gate.

## 10. `stage0_audio.py` — exploratory audio audit — Diagnostic-only

**Problem.** Cheap receipt check of target audio + G1 continuation contract fields.

**How.** 20 ms RMS frames, thr `max(0.05·peakRMS,1e-4)`; active/leading/trailing
estimates, internal pauses ≥40 ms; invalid (silent/short/non-finite) counted,
means over valid only. Contract: `self_prompt` bool-or-null (fraction over
*known* rows; unknown≠false); `split` structured-dict/legacy-string/null/missing
all counted (`split_formats`); `boundary_events` list-or-null counted by name;
bad types raise naming the row. Paths relative to manifest dir. Via worker `cpu.sh`.

**Usage.** `stage0_audio.py --manifest F --out F`.

**I/O.** `upb-prosody-stage0/2`, `status:EXPLORATORY`, `instrument:energy_20ms_peak5pct`,
**`vad_ground_truth:false` hardcoded**, manifest SHA, self-prompt/boundary counts,
overall+by-language aggregates, records.

**Limits.** Peak-relative energy ≠ calibrated VAD/completeness (quiet finals read
as silence). For calibrated QC use STIT instruments (AGENTS.md §dataset-selection)
and state calibration per instrument. Low self-prompt fraction over few known
rows = annotation gap.

**Tests.** `tests/test_stage0_audio.py` (4).

**Example.** Verified synthetic: 2 WAVs (structured+legacy split) →
`self_prompt_fraction=1.0` (known rows), both split formats counted. **Place:** stage-0 receipt check, gates nothing alone.

## 11. `paired_recognition.py` + `preserve_score.sh` — scoring — Stable

**Problem.** Compare same-panel readouts per sentence (not corpus PERs), and score
preservation generations reproducibly with unforgeable completion markers.

**How — paired.** Needs importable `stit.paired` (no local copy; exit 3 otherwise,
6 if output exists). Per pair/lang + `ALL` (+`ALL_CALIBRATED`): items/units,
mean Δ per-sentence error (candidate−baseline, + = worse) with bootstrap
(≥30 sentences) else t interval, sign test; same for at-cap binary (two-sided;
STIT one-sided `verdict` unused). Discipline: multi-condition readout requires
`--condition`; missing `hit_max_frames`/dup keys error; `PARTIAL` readouts
mark floor-failing languages uncalibrated (`*`, excluded from ALL_CALIBRATED).
No margin declared — verdicts are pre-registration's. Exit 4 = no paired item
(output still written). **How — preserve_score.** `preserve_score.sh ARM|ARM@DIR|NAME=DIR...`
(tmux): fetch peer `gen_pv` if needed; campaign prep+scorer unchanged (hashes
recorded, CPU, `--max-real-per 0.40`, condition `$UPB_PRESERVE_CONDITION`
default `upb_true_cfg2`); **one condition only** tabled; scorer JSON must have
finite PER for every input language in that condition or arm fails.
**Markers:** reuse only if `recognition.complete` binds condition/CTC snapshot/
max_real/input+results SHA **and** `source_hashes.sha256` matches prep/scorer/
results **and** JSONs re-validate; else stale output → `recognition.partial.<stamp>`
(kept, never reused), rescore staged, atomic commits, marker last; `flock`
per dir. Table prints own-readout floors; floor mismatch >0.01 ⇒ NOTE "not one panel".

**Usage.** `PYTHONPATH=<stit>/src paired_recognition.py OUT NAME=CAND.json:BASE.json [...] [--boot 10000 --condition C]`;
`bash experiments/nc1/preserve_score.sh ARM [...]` (worker/tmux).

**I/O.** Paired `upb-paired-recognition/2 {pairs:{lang:{per,at_cap,only_*,
recogniser_calibrated}},unusable_pairs}`. Preserve per arm:
`recognition_input.json, recognition.json, recognition.complete,
source_hashes.sha256, *.log` + stdout table (PER + floor + cap counts).

**Limits.** Paired Δ over paired items only (one-sided counts shown); per-item
mean ≠ length-weighted corpus PER. `ALL` mixes uncalibrated langs when PARTIAL —
quote ALL_CALIBRATED. Script exit ≠ table verdict: read NOTEs/markers.

**Tests.** `tests/test_nc1_paired_recognition.py` (9, skips w/o STIT);
`test_nc1_run_weights.py`, `test_nc1_paired_weights.py` for queue side.

**Example.** B1 direct BAL−CTRL: FR500 +0.0050[−0.004,+0.014] ns, PV500 calibrated
−0.0006[−0.012,+0.011] ns (`B1_D1_READOUT_20261215.md`). Verified synthetic paired
run: fr −0.1, it 0, ALL −0.05[−0.107,+0.007]. **Place:** scoring backbone; retention_curves reuses `items_of/pair`.

## 12. `run.sh` (nc1) — gated queue steps — Stable

**Problem.** One auditable command per train/eval step: gated, panel/weights-checked, one result file.

**How.** `run.sh STEP RESULT.json ARGS...`; all under `$UPB_RUNTIME/exp/nc1/ARM`;
`RESULT.json{status:COMPLETE|FAILED,rc,commit,log_tail}` + `.log`. Steps needed
for B1/Gate-0: `smoke ARM PARENT` (6-step, no gate, weights removed after),
`train ARM PARENT` (fresh ledger gate `$UPB_GATE_STAGE` default NC1 → train;
requires COMPLETE train results), `gen ARM CKPT PANEL_NAME PANEL [REV]`
(generation only, reuses complete dir subject to recorded-weights check),
`read` (gen+score), `score ARM PANEL_NAME`, `preserve ARM CKPT [REV]`
(panel_test8 SHA-checked, 12/lang seed29 → `gen_pv`), `gen-lang`, `retain/cleanup`.
Header also lists diagnostic `chimera/modscale/merge/infer-parity/matched/export-parity`.
CFG fixed 2; evaluator REV default = deployed commit (record it — mixed revs ≠ one panel).
EMA: `UPB_GEN_WEIGHTS=ema` ⇔ arm `*-EMA`, checkpoint by path; recorded
`contract.checkpoint.weights` must match. Entries generated by
`experiments/nc1/entries.py SPEC.json` (SA- ids, deps, estimates).

**Limits.** `gen` reuse: verify producing ckpt/weights/rev in dir's `results.json`,
not the pointing entry. Train gate fresh only at dispatch. COMPLETE mirrors exit
code — artifact `expect` checks are the entry's job (recipe point 5).

**Tests.** `tests/test_nc1_entries_env.py`, `test_nc1_queue_final.py`,
`test_nc1_run_weights.py`, `test_nc1_paired_weights.py` (synthetic; real validation = one-entry-first).

**Example.** B1 trains/evals PASS via queue, one manual-score recovery after known
template bug (`B1_D1_READOUT_20261215.md`) — recover by preserving artifacts +
retrying failed stage only (AGENTS.md rule 10). **Place:** sole sanctioned door to GPU work in this lane.

**Entry preflight (mandatory gate at generation and enqueue).**
`experiments/nc1/entry_preflight.py` validates a batch of entries against the
live queue before anything is appended: explicit `PENDING` status, id
uniqueness, no duplicated `--seed` values (including `run_generate.sh`'s own
hardcoded seed 11), expect-cardinality vs panel rows × distinct seeds where
derivable, generation output-path uniqueness, arm/`-EMA` weights coherence
for `run.sh` steps, scoring-condition match against the generation entry's
cfg, GEN↔SCORE path/dependency correspondence, and unique panel filenames.
`entries.py` runs it at generation (refuses to emit on errors);
`experiments/nc1/add_entries.py` runs it at enqueue on the worker (manifests
resolvable there) and refuses without touching the queue. Regression tests
per production incident: `tests/test_nc1_entry_preflight.py`. Run manually:
`python3 experiments/nc1/entry_preflight.py ENTRIES.json [--queue QUEUE.json]`
(exit 1 on any error; warnings name underivable checks, never silent passes).
Deploying patched copies onto a tree with queued history is safe only via
the normal hash-verified symmetric path — never edit a live queue by hand
outside the flock’d `add_entries.py` flow.

## 13. `capability_atlas.py` — per-checkpoint capability evidence — Stable

**Problem.** Competence evidence for one checkpoint was scattered across
coverage cards, identity-calibration outputs, joint verdict tables and
receipts, with symbolic coverage repeatedly at risk of being read as skill.

**How.** Joins four layers that are never merged into one number: (a) symbolic
coverage from `phonetic_coverage`/`dataset_profile` JSON, (b) exposure with a
mandatory `kind` (`expected|realised|unknown` — expected is never relabelled),
(c) target recall and (d) twin false alarm, each with Wilson 95% CI plus
Manski missing-sample bounds `[hit/read, (hit+unscored)/read]` when read-counts
exist. Grades fail-closed: `MEASURED` / `INCONCLUSIVE_SAMPLE` /
`UNSUPPORTED_INSTRUMENT` (cell explicitly `calibrated: false`) /
`NO_EVIDENCE` (coverage or exposure present, no cell). Optional gates:
`--coverage-min-fraction 0.9`, `--coverage-min-count 20`, `--min-speakers`,
`--twin-preserved-min` (from optional `twin_preserved_hit` cells).

**Usage.** `capability_atlas.py --cells CELLS.jsonl --coverage COV.json \
[--profile CARD.json] [--exposure EXP.json] --checkpoint LABEL(u) --out atlas.jsonl [--summary S.json]`.
Cells schema (JSON/JSONL): required `checkpoint,segment,language,target_scored,
target_hit,twin_scored,twin_marked`; optional `host,modifier,context,trait,
calibrated,target_read,twin_read,n_speakers,n_utterances,prompt_speaker_kind`.
`marked_and_identity` is the only accepted joint hit definition (marking-only
refused); an `identity_calib apply` adapter exists and is lossy by design
(never MEASURED: no twin/language fields).

**Limits.** Wilson intervals assume iid tokens and *understate* uncertainty
under speaker/utterance clustering (cluster bootstrap needs token-level rows;
not fabricated). `MEASURED` is an evidence grade, not a capability verdict —
verdicts stay with `verdicts.py`/`retention_curves.py`. Coverage never
fabricates competence: segments with coverage but no cell read `NO_EVIDENCE`.
Two schema guards (Neon final check): a cell reaches `MEASURED` only with a
joint hit definition (`marked_and_identity_joint`, or the generic-schema
contract; an explicit opaque `target_hit_as_supplied` or identity-rule hits
cap at `INCONCLUSIVE_SAMPLE`), and segment-only exposure (e.g. a profile
exposure block) records `exposure_segment_in_pool` with `exposure_present`
false and count null — it never masquerades as scoped checkpoint/language
exposure.

**Tests.** `tests/test_capability_atlas.py`. **Example.** Kabyle-shaped smoke:
16 rows (MEASURED=4, INCONCLUSIVE_SAMPLE=1, NO_EVIDENCE=11). Gap analysis +
Neon reconciliation: `reviews/20261215_infra/`. **Place:** the join between
pool cards (§§1–4), identity/joint readouts (§11) and transfer/cost tools.

## 14. `transfer_matrix.py` — trait transfer matrix — Experimental

**Problem.** Forward/backward transfer was implicit in receipts; a smaller
donor–host gap caused by worse donor performance could be misread as
voice/language independence (AGENTS rule 3).

**How.** Pivots atlas rows into per-(stage, trait, recipient) rows with
`transfer_axis` (`host_composition` | `cross_language` | `cross_speaker`,
never pooled), `donor_host_recall` beside every `gap`, and optional
backward rows from `retention_curves` paired deltas. Output rows split
`evidence_grade` (atlas) from `transfer_grade` (`grade` is its alias):
with `--parent-checkpoint`, forward rows carry `delta_vs_parent` and
MEASURED requires a parent row (else `INCONCLUSIVE_FORWARD`); without a
designated parent they are emitted as `DESCRIPTIVE_NO_PARENT` — the schema
itself refuses the transfer reading, not just the prose. Every row also
carries `donor_floor_applied` (null when unset, so rows cannot be read as
floor-cleared by default) and the atlas `target_hit_definition`.
`--donor-floor` tags `DONOR_NOT_ACQUIRED` (gap interpretation forbidden).
`--anchor-scores` emits a matched-trait Pareto summary over the trait
intersection across compared checkpoints (min/median Δ, worst backward,
twin-damaged cells) — deliberately **no scalar anchor score** (unmatched
subsets, collinear hosts and small-n make one unsafe; Neon Q3).

**Usage.** `transfer_matrix.py ATLAS.jsonl [--parent-checkpoint L] \
[--donor-floor F] [--retention R.json] --out M.jsonl [--anchor-scores A.json]`.

**Limits.** Sparse calibrated cross-host cells today: most summaries are
small-n and labelled as such. Axes are descriptive keys, not causal channels.

**Tests.** `tests/test_transfer_matrix.py`. **Place:** donor/anchor choice for
future acquisitions, retrospective over §13 atlases.

## 15. `acquisition_cost.py` — acquisition cost profiler — Stable

**Problem.** `retention_curves` checks gates per checkpoint and profiles
estimate exposure, but nothing joined quality/retention/caps to *cost*, or
named the first checkpoint that is actually usable — minimum PER is not it.

**How.** One arm's checkpoint series (JSONL: `arm,checkpoint,step,
unique_donor_minutes,exposure_rows,gpu_seconds`, optional `unique_donor_rows,
eval_gpu_s,budget_minutes,strategy,queue_id`, retention pointers) joined to
`retention_curves` reports; gates evaluated **only** through
`retention_curves.evaluate_gates` with the same gates-file format. Two
milestones, never conflated: `first_candidate_step` (screening knee:
acquisition PASS + zero FAIL + no gate missing its evaluation — an
INCONCLUSIVE from a never-run report/cell disqualifies and is listed under
`inconclusive_missing_evaluation_gates`; only evaluated CI straddles earn
the `underpowered_screening_panel` tag; explicitly not a pass) and
`first_promotion_pass_step` (all gates PASS, zero INCONCLUSIVE), plus the
contiguous `promotion_pass_window`, `donor_passes =
exposure_rows/unique_donor_rows` (the memorisation axis: B1 4k ≈ 22 passes),
cumulative train+eval GPU-seconds, marginals between adjacent checkpoints.
Physical units only; no currency conversion.

**Usage.** `acquisition_cost.py --series S.jsonl --retention R.json(u) \
--gates G.json --out C.json [--md C.md]` (exit 0 = promotion pass exists).

**Limits.** Queue-derived durations are wall-clock, not metered GPU-seconds
(series `gpu_seconds` wins when present). Missing report/cell ⇒ INCONCLUSIVE
⇒ blocks promotion (fail-closed).

**Tests.** `tests/test_acquisition_cost.py` (B1-shaped: candidate @100,
promotion @500, FAIL again @4k). **Place:** titration readouts (§22-style
arms) — "cheapest checkpoint that passes", with the screening/promotion
split kept honest.

## 16. `exposure_replay.py` — offline exposure auditor — Stable

**Problem.** `dataset_profile` exposure is *expected* (uniform-token formula);
`exposure_audit2` audits static manifests. What a finished run actually
sampled per segment was unrecorded — and offline RNG replay cannot recover it
honestly (fragile to code/resume/cropping drift; Neon Q5).

**How.** Imports `exposure_audit2` counting by path (encoder segments, every
phone field; its spelling table is now modifier-driven from
`upbn.phonetics_v2` equivalence classes, pharyngealisation behaviour
unchanged). From trainer `--config` + donor/replay manifests it computes
EXPECTED draws (`round(batch×share)` donor rows/step à la `acquire3`), and
BOUNDS labelled `epoch_bounds_from_checkpoint_state` from an extracted
sampler state (`passes`/`pos`: each eligible row drawn k..k+1 times).
REALISED values are emitted **only** from a validated counter dump
(`upb-exposure-realised-segments/1` / `-rows/1`; anything else refused) —
the word never appears otherwise. Row dumps yield ESS `(Σc)²/Σc²` + repeat
histogram. Cropping uncertainty flagged when config carries
`max_seconds`/`prompt_seconds`.

**Usage.** `exposure_replay.py --config CONFIG.json --donor NAME=F \
[--replay NAME=F] [--sampler-state S.json] [--realised R.json] --out O.json`.
Sampler-state extraction one-liner (worker, checkpoint `acq_sampler`) is in
the docstring.

**Limits.** Bounds are subset-extremes (the sampler `order` list is not
trusted offline: pool-index identity unverifiable). Contrast pool is modelled
from config markers, flagged as such. Future trainer counters
(`row_draw_counts`, opt-in flag) are specified in
`reviews/20261215_infra/NEON_INFRA_RECONCILIATION_20261215.md`, not built.

**Tests.** `tests/test_exposure_replay.py`, `tests/test_exposure_audit2.py`.
**Place:** holdout/exposure receipts for every acquisition arm, beside §2.

## 17. `challenge_generator.py` — phonetic challenge panels — Experimental

**Problem.** Twin/combo panels existed as one-off builders with hardcoded
pharyngealisation; there was no general, reliability-labelled panel source.

**How.** From manifest(s) (encoder-segment IPA via `upbn.phonetics_v2`):
`minimal_pairs` (real rows differing in exactly one segment),
`unseen_combos` (`--holdout-combo BASE|MODIFIER` absent from an exclusion
manifest — fail-closed exit 3 if present there), `prompt_pairs`
(contrast row × donor/parent/unseen-speaker prompt pools; unseen speakers
disjoint from contrast speakers, fail-closed; prompt fields per
`build_prompt_variants.py`/`select_prompt` conventions), and `synthetic_ipa`
(Experimental: substitution/graft/phonotactic-OOD/stress-insertion strings,
written to a **separate** file labelled `SYNTHETIC_IPA_DIAGNOSTIC_ONLY`,
scoreable only where a calibrated evaluator exists for the stratum).
Every row carries `stratum`, `reliability`, length bucket, stress stratum;
deterministic seeded sampling; refuses overwrite.

**Usage.** `challenge_generator.py MANIFEST.jsonl --mode minimal_pairs \
--out P.jsonl [--exclude-manifest M] [--holdout-combo t|pharyngealized] \
[--prompt-pool donor=F parent=F unseen=F] [--max-per-stratum N] [--report R.json]`.

**Limits.** REAL_ROW rows are real audio+IPA selected by rule (ground-truth
adjacent); synthetic rows have no audio claim. Prompt donor cleanliness is
not verified (no audio read; flagged in report).

**Tests.** `tests/test_challenge_generator.py`. **Place:** eval panels for
§13 cells and the Gate-0/B1 contrast batteries; prompt_pairs feeds the
voice-invariance protocol (designed, generation rides the queue).

## 18. `eos_temporal_stress.py` — EOS/temporal failure protocol — Experimental

**Problem.** EOS failures were read per-receipt from cap counts and traces;
categories (premature vs missing stop, truncation, repetition) were conflated
— in particular cap+tail-deletions is budget truncation, *not* premature stop.

**How.** Classifies per item from existing `recognition.json` artifacts only
(no audio, no model): `cap_hit`, `premature_stop` (non-cap + deletions
dominate — needs an edits decomposition), `budget_truncation_suspect`
(cap + deletions dominate), `missing_stop` (cap + not deletions-dominate),
`truncation` (recognised-length deficit, needs hyp fields), `repetition`
(excess over reference repeats when `ref` tokens exist, absolute fallback
labelled), `duration_drift` (needs reference frames). `silent_tail` /
`spoken_tail` **always ABSTAIN** here (audio measures live in STIT
`speech_bounds`/`ctc_tail`). Aggregation over decided items only; optional
`--compare A=B` restricts to common `(language,filename,seed)` keys via
`paired_recognition.items_of` (no paired statistics reimplemented).

**Usage.** `eos_temporal_stress.py REC.json(u) [--compare NAME=A:B] \
[--reference-frames F] --out O.json`.

**Limits.** Current in-repo scorers emit no edits decomposition and usually
no hyp tokens: most temporal categories abstain on today's readouts. That is
the honest output, not a gap to paper over. Generic measures stay in STIT.

**Tests.** `tests/test_eos_temporal_stress.py`. **Place:** §23 CFG/EOS battery
readouts beside `eos_offline_roc.py` (§7) and `cfg_tomography.py` (§8).

## 19. `artifact_index.py` — evaluation artifact index — Stable

**Problem.** Run provenance/metrics were scattered over per-arm directories;
rescoring, comparisons and listening packs each re-derived paths ad hoc.

**How.** Read-only walk of caller-given roots: run dirs (`gen_*` ∪
recognition parents), recognition files (status, valid languages, conditions,
n_items, streamed sha256 always), provenance direct-children (allowlist
captured verbatim, missing→null), checkpoints (stat always; sha256 only with
`--hash-checkpoints`, streamed). Runs are classified
`standard|intervened` mirroring `intervene.standard_readout_guard` marker
names (the index records; the guard raises) with a `quarantined` subset flag,
plus `recognition.complete`/`source_hashes.sha256` presence. Optional
`--queue` joins entry status/`gpu_h`/expected artifacts. Deterministic
sorted JSONL, byte-identical reruns, no audio ever read, no timestamps.

**Usage.** `artifact_index.py ROOT(u) [--queue Q.json] [--hash-checkpoints] \
--out INDEX.jsonl [--summary S.json]`.

**Limits.** Index records what files declare; it validates nothing (scoring
validity is `paired_recognition`/`retention_curves` + status fields).
Provenance keys not in the allowlist are inventoried (`present_keys`) but not
captured — extend `--provenance-keys` deliberately.

**Tests.** `tests/test_artifact_index.py`. **Place:** rescoring and
listening-pack assembly (§11) without GPU regeneration; feeds §§13–15.

## 20. `activation_analysis.py` — saved-activation geometry — Diagnostic-only

**Problem.** Probe P2 (encoder output retains the base after modifier
projection) localises collapse downstream, but the available similarity
tools were weight-space (§5) or single-condition.

**How.** Pure numpy over saved captures (`.npz`, token-aligned matrices):
centred linear CKA (seeded token bootstrap), orthogonal Procrustes residual
(scale penalised by default), per-token cosine summaries; unmatched/skipped
arrays are reported, never dropped; differing token hashes refuse metrics.
`--contrast A_HOST A_MOD B_HOST B_MOD` computes tokenwise
Δ = host+mod − host alignment between captures (Procrustes on Δ matrices,
mean-Δ cosine with gauge caveat, Δ norm ratio, and within-capture
mean-Δ-vs-host-mean cosines — whether Δ rotated onto the host subspace) — the measurement that
discriminates "modifier direction preserved" from "rotated onto the base
axis" where global CKA (>0.99 possible) cannot.

**Usage.** `activation_analysis.py A.npz B.npz --out O.json [--boot 200] \
[--contrast KH KMH KB KMB] [--tokens-equal]`.

**Limits.** Geometry ≠ causation: informative PCs dominate global metrics;
token bootstrap treats correlated in-utterance tokens as independent
(descriptive CIs). Causal localisation is the preregistered GPU diagnostic
(backbone layer × flow-timestep probes, cross-attention routing audit,
backbone patching beyond `intervene.py`'s encoder hooks) — designed in
`reviews/20261215_infra/`, not implemented or queued here.

**Tests.** `tests/test_activation_analysis.py`. **Place:** P2 follow-up
mechanism work beside §§5, 8, 9; diagnostic only, never a gate.

**Status of the eight infrastructure tools (§§13–20).** Complete = the
documented behaviour is implemented, pure-tested and smoke-run on real
artifacts; Partial = a designed subset works and the rest abstains by design;
Planned = specified here/receipts, deliberately not built yet.

| Tool | Status | Planned (not built) |
|---|---|---|
| `capability_atlas.py` | Complete (pure) | speaker-cluster bootstrap CIs (needs token-level rows) |
| `transfer_matrix.py` | Complete pivot, Experimental | anchor policy once ≥3–4 calibrated cross cells exist |
| `acquisition_cost.py` | Complete | cumulative-vs-root deltas for multi-hop chains |
| `exposure_replay.py` | Complete offline | trainer `row_draw_counts` (opt-in; preregistration + parity test + review first) |
| `challenge_generator.py` | Complete incl. `prompt_pairs` | running prompt-pair panels through generation (own preregistration) |
| `eos_temporal_stress.py` | Partial by design | decidable categories only until scorers emit edit decompositions |
| `artifact_index.py` | Complete | — |
| `activation_analysis.py` | Partial (pure Δ geometry) | backbone layer×timestep probes + patching (preregistered GPU diagnostic) |

Design rationale, Neon High critique and reconciliation:
`reviews/20261215_infra/GAP_ANALYSIS_20261215.md`,
`NEON_INFRA_RECONCILIATION_20261215.md`.

## 21. End-to-end: guiding one new capability acquisition

A complete miniature of the intended workflow on synthetic fixtures (8 base
rows en/it, 8 donor rows with `q` and pharyngealised hosts; every command
below was executed, outputs quoted). The question: *does the donor add
anything, what would we train on, what exposure would that buy, and how would
we prove acquisition + transfer + cheapest passing checkpoint?*

```bash
# fixtures (python): base.jsonl, donor.jsonl, pool.jsonl (base+donor),
# config.json {steps:500,batch_size:32,donor_share:0.5,contrast_batch:4,twin_weight:0,max_seconds:20},
# cells.jsonl (parent W2 / child K1 probe cells incl. a zero-shot fr cell for q),
# parent_fr.json / arm500_fr.json / arm4000_fr.json (30-item recognition readouts),
# gates.json (acquisition fr point_max -0.18 ci_upper_max -0.15; cap delta <=1),
# series.jsonl (K1 steps 500/4000 with retention_arm pointers),
# exposure_scoped.json {"kind":"expected","entries":[{segment,count,language:"kab"}...]}
```

1. **Profile + coverage — what does the donor add?**
   `dataset_profile.py donor.jsonl --base base.jsonl --exposure-steps 500 --batch-size 32 --donor-share 0.5`
   → new segment `q`, new trait `pharyngealized`;
   `phonetic_coverage.py --base base.jsonl --candidates donor.jsonl`
   → gain **+1 base segment, +2 combos [(d,pharyngealized),(t,pharyngealized)], +2 hosts**.
2. **Select — cheapest informative pool, with a composition holdout.**
   `dataset_selection.py pool.jsonl --strategy coverage_greedy --budget-minutes 0.2`
   → 6 rows incl. `kb7` (the `dˤ` donor row); adding
   `--budget-minutes 0.35 --holdout-combo "t|pharyngealized"` → 7 rows and
   **no `tˤ` row** (the held-out combo stays eval-only for a composition test).
3. **Exposure audit — what would 500 steps actually sample?**
   `exposure_replay.py --config config.json --donor kab=donor.jsonl`
   → donor EXPECTED 8,000 draws (500 × 32 × 0.5); output contains no REALISED
   label (no counter dump exists) and flags cropping uncertainty (`max_seconds`).
4. **Retention curves — did a checkpoint pass, at what PER?**
   `retention_curves.py retention.json --parent W2=parent_fr.json \
     --arms K1_500=arm500_fr.json --arms K1_4000=arm4000_fr.json --gates gates.json`
   → calibrated Δ −0.250 (500) / −0.210 (4000), gates PASS 4/4
   (uniform synthetic edits ⇒ collapsed intervals; real panels do not).
5. **Atlas — join coverage/exposure/competence per checkpoint.**
   `capability_atlas.py --cells cells.jsonl --profile profile_donor.json \
     --exposure exposure_scoped.json --checkpoint W2 --checkpoint K1`
   → 28 rows: MEASURED=6 (incl. zero-shot `q` in fr for both checkpoints),
   NO_EVIDENCE=22. Coverage alone never upgrades a row.
6. **Transfer — is the fr `q` gain transfer or pretraining leakage?**
   `transfer_matrix.py atlas.jsonl --parent-checkpoint W2 --donor-floor 0.5 \
     --twin-fa-max 0.15 --retention retention.json --anchor-scores anchors.json`
   → forward MEASURED on axis `cross_language`: K1 `q`@fr
   **Δvs parent +0.364**, donor-host recall 0.515 (`DONOR_MEETS_FLOOR`),
   gap +0.061 read beside the donor value; matched-trait Pareto
   `matched_n=1` (no scalar anchor score).
7. **Cost — cheapest checkpoint that passes everything.**
   `acquisition_cost.py --series series.jsonl --retention retention.json --gates gates.json`
   → first candidate = first promotion pass = **step 500** (300 train-s +
   60 eval-s cumulative; donor_passes at 4000 = 8,000 because this fixture
   donor has only 8 unique rows — a real 722-row pool at B1's batch 8 /
   share 0.5 reads ≈22 passes at 4k steps, the memorisation regime of §9/§15).

Reading the chain: steps 1–3 decide *whether and on what* to train before any
GPU hour is spent; steps 4–7 prove (or refute) acquisition, transfer and the
operating point afterwards, each tool abstaining loudly where its inputs run
out. On real pools the same commands consume the worker receipts
(`profile_*.json`, `b1_d1_*.json`, `recognition.json` trees — §19 indexes them).

## 22. `codec_ceiling.py` — Mimi codec-ceiling calibration — Experimental

**Problem.** Identity probes are calibrated on real recordings only ("no codec
condition"), but everything measured downstream of generation has passed
through the Mimi codec. If the codec attenuates a contrast, real-only
calibrations misjudge generated speech.

**How.** Two modes. Roundtrip: real panel audio → Mimi encode/decode through
the pinned evaluator's own serving API (lazy torch; whole-file encode per row,
streaming over rows) → roundtripped WAVs + manifest with every other field
preserved verbatim and source SHA-256 recorded; refuses overwrites and double
roundtrips. Compare: two `identity_calib` calibrate outputs (real vs codec)
plus an optional cross-regime apply output (real calibration applied to
roundtripped audio) → AUC/BA/threshold deltas and the three-regime tiers
`QUOTABLE` (cross operating point passes: recall ≥0.80, twin FA ≤0.15,
ΔFA ≤+0.05, coverage ≥0.95, AUC drop ≤0.05) / `CODEC_CALIBRATED` (only
codec-to-codec passes — recalibrate before use) / `CODEC_FRAGILE`
(codec-to-codec fails the 0.90/0.85 gates — excluded from confirmatory gates).

**Usage.** `codec_ceiling.py --manifest PANEL.jsonl --out-dir OUT \
--model-dir M --pocket-root P --phoneme-root R --device cuda [--limit N]`,
then existing `identity_calib` calibrate/apply on real and roundtripped
manifests, then `codec_ceiling.py --compare REAL.json CODEC.json \
--apply-cross APPLY.json --out REPORT.json` (exit 0 PASS / 1 FAIL / 4 INCONCLUSIVE).

**Limits.** Per-panel/per-language ceiling only; PASS does not validate
generated-speech probes (roundtripped real ≠ generated). The loader passes
`n_bins=0` where the evaluator derives it from a checkpoint — Mimi identity
vs the evaluator's is smoke-verified only (4-row DGX smoke PASS, 2026-12-16,
receipt hashes match the donor manifest). AUC tolerance 0.05 stated, not calibrated.

**Tests.** `tests/test_codec_ceiling.py`. **Place:** §27 D1 prerequisite for
§17 panels and §13 atlas cells scored on generated audio.

## 23. `activation_capture.py` — layer/routing capture — Experimental (GPU smoke-validated)

**Problem.** Probe P2 localised modifier collapse downstream of the encoder,
but no tool captured backbone-internal activations or attention routing:
weight deltas (§5) and loss splits (§9) cannot say where a representation is
lost or whether the attention cursor stalls, skips, or parks cleanly.

**How.** Monkeypatched pinned-evaluator loop (cfg_tomography pattern, parity
probe first with hooks inert): captures encoder output, resolved transformer
layers, flow_net probe outputs at flow timesteps {0.1,0.5,0.9} (observational
side-band probe along the generated path; backbone/z captures are
t-independent by construction and stored once at t0.00), z_pre_eos, plus
SDPA side-band routing summaries per frame — cursor centre-of-mass, entropy,
final-token mass, target-token mass and value norm (head-mean; real SDPA
result delegated unchanged, failures counted never fatal). Two modes:
pair (host/mod matched rows → `<layer>@t<tt>__host|mod` + `@attn__` keys,
tokens_hash over ordered pair segments) and single (`--mode single`,
unpaired rows → `__single` keys, own-row hash; no contrast-Δ reading).
Layer names are discovered at runtime and recorded in `instrument.json`
(fail-closed listing when resolution fails); frame-count mismatches skip
counted layers, never silently truncated.

**Usage.** `activation_capture.py --checkpoint CKPT --panel PANEL.jsonl \
--items ITEMS.json --out-dir DIR --evaluator PINNED.py --model-dir M \
--pocket-root P --phoneme-root R [--mode single] [--timesteps 0.1,0.5,0.9] \
[--layers PATTERN] [--weights ema]`. Analysis: `activation_analysis.py` (§20)
loads these npz files directly (contrast-Δ Procrustes/cosine, compare).

**Limits.** GPU path smoke-validated only (pair smoke: 11,376 routing events,
0 errors after the singleton-dimension fix; single smoke: 18,672 events).
Routing wrap target in deployed pocket_tts is the one unverified seam —
`routing_status`/`routing_events` in instrument.json say so plainly if it
misses. Observational only: patching is a separate tool (§27 D3) and causal
claims need its same-checkpoint controls.

**Tests.** `tests/test_activation_capture.py`. **Place:** §26/§27 mechanism
work beside §§5, 8, 9, 20; measured runs so far in `D3_CAPTURE_FIRST_20261216.md`.

## 24. `speaker_leakage.py` — F6 speaker-leakage check — Experimental

**Problem.** §27.1 F6 (`docs/SUPERVISED_TRACK.md`): no voice-invariance claim
may be quoted from a PER prompt gap alone — a model that ignores the prompt
and snaps back to a donor voice passes the phonetic gap while covertly
switching voice. The first descriptive readout
(`reviews/20261215_research/VOICE_INVARIANCE_FIRST_20261216.md`) has no
leakage instrument; STIT pin `8b9631f` ships no packaged speaker evaluator
(only research runners, below).

**How.** Embedder-agnostic and pure (stdlib + numpy core; no audio, no
model). For each generated wav it computes cosine of unit embeddings:
`sim_prompt_wav`, sim to the prompt-speaker centroid, sim to
same-speaker-other-utterance controls (`sim_prompt_other`, plus
`prompt_self_sim_other` = prompt wav vs its speaker's other utterances, an
embedder sanity measure), and sim to donor-voice references (max over donor
speaker centroids, prompt speaker identity excluded; target-speaker centroid
reported beside it). Item verdicts on
`gap = sim_prompt_wav − sim_donor_best` vs `--margin` (default 0.05, stated
placeholder, not calibrated): `gap < −margin` → `LEAKAGE_SUSPECTED`,
`gap > margin` → `PROMPT_FAITHFUL`, else `AMBIGUOUS`; no donor references →
`INCONCLUSIVE`. Condition verdicts fail closed: `INCONCLUSIVE` when no item
is decidable, a supplied calibration fails, or no same-speaker-other
prompt control exists at all; `LEAKAGE_SUSPECTED` when the median gap is
below −margin; `NO_LEAKAGE_DETECTED` only when the median gap exceeds
+margin and the leakage fraction of decided items is ≤
`--max-leakage-fraction` (default 0.25); otherwise `MIXED_OR_AMBIGUOUS`.
With no calibration the evidence level is `DESCRIPTIVE_UNCALIBRATED`.

**Embedding source (recommended default, with limits).** Precompute one
vector per wav and feed `--embeddings` (the pure, testable path), or embed
through `--manifest/--embedder`. The documented default is STIT's research
RawNet3 recipe (`mynah-stit/examples/runners/direct_runner.py`
`stit-direct:speaker`): ESPnet
`espnet/voxcelebs12_rawnet3@153240190990fb4120e0aceafaa3ef57773f830d` via
VERSA `speaker_model_setup`, 16 kHz resample — built in as
`--embedder builtin:rawnet3` (lazy imports; linear-interp resampling instead
of direct_runner's `resample_poly`, a stated deviation; **Experimental**,
unverified without the VERSA/espnet env). Licence per STIT's whitelist:
code Apache-2.0, weights CC-BY-4.0 (VoxCeleb1+2 training). Limits: cosine
scales are embedder-specific (mixed embedder identities in one manifest are
refused); RawNet3-class embedders are trained mostly on English celebrity
speech, so per-language calibration cells are required — supply STIT
`pair_cell` output (`stit.calibration.pair_cell`: same/different real-speech
pairs → AUC/EER; AUC < `--calibration-min-auc` 0.90 or <30 pairs of a kind →
every condition INCONCLUSIVE). Any other embedder plugs in as
`--embedder module:function` (`function(path) → 1-D vector`) or
`module:Class` with `embed(path)`.

**Usage.** `speaker_leakage.py --embeddings EMB.jsonl|EMB.json|EMB.npz
[--calibration CAL.json] [--margin 0.05] [--max-leakage-fraction 0.25]
[--out REPORT.json] [--no-items]`; embedder mode:
`--manifest ROWS.jsonl --embedder module:fn|builtin:rawnet3
[--rawnet3-cache-dir DIR]`. Exit 0 = all conditions `NO_LEAKAGE_DETECTED`,
1 = leakage/mixed, 4 = inconclusive present, 2 = validation error,
6 = `--out` exists. `--help` verified by tests.

**I/O.** In (JSONL/JSON rows; NPZ arrays `embeddings,keys` + optional
`speakers,roles,conditions,prompt_keys,prompt_speakers,target_speakers,
items,paths,pools,embedder`): `key, embedding, speaker, role
(generated|prompt|reference), condition (donor|unseen_speaker|parent,
aliases accepted), prompt_key, prompt_speaker (must match the prompt row),
target_speaker, pool (donor default|parent|other), item, embedder`. Fail
closed: duplicate keys, zero/non-finite/mixed-dimension embeddings, mixed
embedder identities, unknown condition, missing/mismatched prompt. Out:
`upb-speaker-leakage/1` — `conditions{...}` (counts, sim/gap stats, control
coverage, verdict, evidence level) + per-item records (all sims, gap,
verdict) unless `--no-items`; sorted keys, no timestamps/paths. Full schema
in the module docstring.

**Limits.** Geometry ≠ perception: an uncalibrated or language-biased
embedder, or the generated-vs-real domain gap (generated wavs are
codec output, references real), can manufacture or hide a gap — calibrate
per language/scope before quoting, ideally on codec-roundtripped real
speech (§22). Centroids average within-speaker variation (per-utterance max
reported beside). Controls required for a quotable verdict do not calibrate
the margin. This gates whether a PER prompt gap may be quoted as voice
invariance; it replaces no PER/cap/duration reporting.

**Tests.** `python3 -m pytest -q tests/test_speaker_leakage.py` (25, pure):
known-geometry cosines/centroids; mutation tests — swapping prompt/donor
embedding labels flips `PROMPT_FAITHFUL`→`LEAKAGE_SUSPECTED`, swapping
condition labels swaps the condition verdicts; prompt-speaker
self-exclusion; missing donor refs / missing controls → INCONCLUSIVE;
calibration pass/fail labelling; all validation refusals; JSONL/JSON/NPZ
loaders; embedder mode (fake function/class, builtin RawNet3 with faked
VERSA/soundfile); CLI exit codes 0/1/2/4/6 and `--help`.

**Example (executed, synthetic).** One target speaker D, unseen U, parent P;
generations sit on D (donor prompt), on U (unseen prompt), and on D despite
the P parent prompt: `speaker_leakage.py --embeddings emb.jsonl` → exit 1;
donor/unseen `NO_LEAKAGE_DETECTED` (gap mean +0.993796), parent
`LEAKAGE_SUSPECTED` (sim_prompt 0.004969 vs donor-best 0.996265, gap
−0.991296) — the covert voice-switch the PER gap cannot see.

**Activation on the first voice-invariance artifacts (no regeneration).**
On the worker holding `readout-input-r0r5/voiceinv/` and
`VI-BAL1000-EMA/gen_voiceinv2` (120 generated wavs, 40 targets × donor /
unseen / parent): build one embeddings manifest — generated wavs (condition
from the prompt-pair filename suffixes / `prompt_condition`), the prompt
wavs per row (`prompt_key`), ≥1 other utterance per prompt speaker and donor
reference utterances per target speaker (`target_speaker` from the target
row's `speaker`, refs tagged `pool=parent` for the Italian pool, donor refs
untagged) — embed via the STIT direct_runner RawNet3 feature path in its
VERSA env (CPU through `cpu.sh`, `builtin:rawnet3` or the runner cache), add
fr/it `pair_cell` calibrations from real same/different pairs, pre-register
`--margin`, run this tool on CPU. Cost ≈0 GPU-h; the blocker to a quotable
verdict is the per-language calibration cells, not compute. **Place:** F6
gate beside §17 prompt_pairs panels and §11 paired PER — PER-by-condition
stays descriptive until a condition reads `NO_LEAKAGE_DETECTED` here.

## 25. `cross_trajectory_audit.py`, `derive_transplant.py`, `activation_patching.py` — E1 seam/causal tools — Experimental (GPU smoke-validated; guided mode smoke pending)

Three tools built for §26/§27 Stage-A locus work. All failures fail closed;
see each module docstring for the full contract (the docstrings are part of
the specification and were the Neon-reviewed design surface).

- **`derive_transplant.py`** — builds a derived checkpoint by copying named
  tensor subsets (`--swap` fnmatch patterns, e.g. `model.flow_lm.transformer.*`,
  `out_eos.*`, `cpe.*`) from a donor into a base, writing a provenance receipt
  (`<out>.transplant.json`: per-tensor shapes/hashes). Refuses shape mismatches
  (this is how `cpe.lang_film.w` — child adds the fr row — stays with the base
  unless sliced explicitly). Never modifies inputs. GPU-free (CPU, mmap load).
- **`cross_trajectory_audit.py`** — teacher-forces parent and child checkpoints
  on {GT, parent-generated, child-generated} trajectories of the same panel
  items, recording EOS traces + flow losses per (evaluator × trajectory) cell.
  The discrete reading table (H1/H2/H3/H4) is implemented by
  `classify_reading`; measured caveat (2026-12-16): on generated trajectories
  the conditional-logit/threshold criterion saturates (parent "broken" on own
  trajectories 46/50), so read the continuous paired end-margins, not the
  labels, there. `--guided-cfg 2.0` additionally records the unconditional
  trace (text+voice dropped, exactly as serving) and `l_guided =
  l_uncond + cfg·(l_cond − l_uncond)` (serving blends z; `out_eos` is affine,
  so logit blending is equivalent — verified in source), with per-branch
  summaries and capped/uncapped strata via `--child-capped`. Off by default;
  legacy reports unchanged. GPU loop is SMOKE_UNVERIFIED: release one small
  entry first and read the sidecar.
- **`activation_patching.py`** — same-checkpoint counterfactual patching:
  declared spec JSON (`upb-activation-patch/1`), donor capture `.npz` from
  `activation_capture.py`, sites `{layer, alpha, frame_range}`, both
  directions; `PATCHED.json` marker (spec + hashes) written before the
  evaluator starts, output dir must not pre-exist. Mandatory discipline:
  α=0 null must reproduce the clean generation bit-exact before any α>0
  result is read. A site whose live run exceeds the donor frame count refuses
  the item (no silent truncation) — bound `frame_range` per donor when
  batching pairs of unequal length.

Verified example (2026-12-16, dgx2, K0L pair `kab_24280028`): α=0 null and
L23 both directions bit-exact vs clean wavs (`8a387082…`/`16dbc226…`);
host→mod at L0–L18 attenuated the `zˤ|z` probe score +4.34 → +0.61…+1.77 and
mod→host created +4.2…+8.4 from clean host −1.88 (n=1 pair, descriptive;
receipt `reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`).

Limits: TF-only audits cannot see free-running exposure bias; patching one
layer leaves the prefix KV cache untouched (seam/shortening confound — read
both directions + α dose before claiming a site); transplants carry seam
risk that only the S1/BB0-style clean-base graft control can bound.

## 26. `gem_interval.py` — Italian stop-gemination interval extractor — Experimental (provisional calibration)

Problem: quantity/gemination had no usable localiser (CTC spans collapse to
one frame; label-timed cues are circular). `gem_interval.py` locates the
intervocalic stop interval (closure+burst) from waveform energy only: word
timings + phone position place search windows, the span closure valley and
boundaries are acoustic, and the singleton/geminate label is read only after
measurement (label-swap mutation is test-pinned). Primary feature
`rate_norm` = interval_s × word phones/sec, fixed before calibration;
secondary features (raw interval, closure, utterance-rate and vowel-ratio
normalisations, speaker median) are emitted for audit.

Usage (verified by `--help`; run measured panel on dgx2 via `cpu.sh`):

```
gem_interval.py PANEL.jsonl OUT_TOKENS.jsonl [--audio-root DIR]
                [--summary-out SUMMARY.json] [--max-items N] [--stit-src DIR]
```

Input panel rows need filename/audio/word timings/token indices as built in
`reviews/20261216_measurers_panels/panel_it_gem.jsonl`; output is one token
row per planned token (measured features or counted abstention reason).
Refuses to overwrite outputs. Calibration: STIT pin `contrast.validate` per
consonant on `rate_norm`, plus `identity_calib --feature` speaker-disjoint
cross-check (placeholder symbols `tL|t` etc. because `sym()` strips `ː`).

First calibration (2026-12-16, provisional — boundary rule settled on the
same panel): STIT route validates **t** (AUC 0.880, unseen-word BAcc 0.738),
rejects p (permutation-null failure) and k (unseen-word 0.679);
identity_calib rejects t on BA (0.8252 < 0.85) and k, p not_tested. No joint
F8-gate cell and no codec tier yet. Limits: 5 ms hop/20 ms window smearing;
word-timing (not phone-timing) windows; lenited stops yield short
non-vowel gaps (flagged `weak_closure`); within-word intervocalic stratum
only. Report: `reviews/20261216_measurers_panels/REPORT.md` §5.

## 27. `listening_gallery.py` — verified listening-gallery packs — Experimental

**Problem.** Listening packs were ad-hoc: per-session HTML builders
(`build_milestone_pack.py`, `tools/listening_lab/`) copied audio with no QC
gate, no licence discipline for prompts, and verification limited to
reference resolution. One reusable, fail-closed builder now owns the whole
contract: candidate pool + checkpoint identity in, verified offline pack
out.

**How.** Pure-ish (numpy/soundfile; STIT when importable). (1) Every
candidate audio (reference/prompt/generated) is measured first:
decodability, duration, RMS/peak/clipping via STIT `audio.level_stats`,
level-invariant speech span via STIT `speech_bounds.measure_file` (energy
estimate, never VAD), prompt-window activity via STIT
`prompt_quality.measure`; thresholds are pack-hygiene gates recorded in
`QC_REPORT.json` (silent/no-speech/clip>1%/too-short = FAIL; long
lead/trail silence and low dynamic range = WARN). Without STIT the tool
falls back to internal energy measures labelled `NOT_STIT` in every record
and marks the pack `FALLBACK_UNCALIBRATED` — `--require-stit` refuses that
case. EOS-margin/ASR are not run by the tool (they need decoder logits or a
recogniser pass); caller-supplied `hit_cap`/`measures` pass through with
their source. (2) Dispositions: reference-QC-fail or unverifiable licence
→ diagnostic section; generated-QC-fail/cap/challenge rows → challenge
section (listed, never hidden); the rest compete for the per-language
demonstration quota (held-out preferred, category round-robin:
isolated_word/short_sentence/natural_sentence/phonetic_contrast/prosody,
hash order within category — a demo panel, not a benchmark). (3) Audio is
copied raw; a loudness-normalised **playback copy** (target RMS default
−20 dBFS, peak ceiling −1 dBFS) is written separately only when the gain
exceeds 0.5 dB, and becomes the player source — originals are read-only
(re-hashed at the end; a changed source aborts). No trim/denoise ever.
Prompt players appear only with `prompt_rights="redistributable"`;
corpus prompts stay metadata-only. **Redistributable-licence allowlist
(fail-closed, 2026-12-16 rights pass):** a reference player/ZIP embedding
requires the row licence to pass `licence_redistributable` — CC0,
public domain, CC BY or CC BY-SA only; missing/unknown/NC/ND/ARR or
unrecognised strings send the row to diagnostic metadata-only at build
time (CC BY-SA rows get a share-alike notice in `ATTRIBUTION.md`). A
recorded `prompt_licence` must pass the same allowlist in addition to
`prompt_rights="redistributable"`; corpus prompt audio is never a player
on licence grounds alone (no voice-cloning consent is inferred). (4) The finished pack is verified
before acceptance (every HTML ref resolves, no external refs, every audio
decodes at duration > 0, `SHA256SUMS` matches, no filename collisions);
failure exits non-zero and removes staging. Identity JSON must carry
name + checkpoint/export SHA-256 (fail-closed); rows carry their own
used-IPA/route/frontend — missing values mark the row, never substitute.
(5) **Content-alignment gate** (added 2026-12-16 after the owner found a
reference speaking two sentences while TTS spoke the last — root cause
was gallery reference selection pointing at the full source recording of
a self-split pool row, not the model/dataset/splice): rows distinguish
reference transcript vs target text vs expected/used/recognised IPA, and
carry four separated verdicts — `audio_qc`, `content_match`,
`prompt_qc`, `tts_completion` (an audio PASS never implies a semantic
PASS). `content_match` is structural transcript identity against the
pool metadata (extra/missing content → FAIL → diagnostic section), or
STIT `asrtext.wer_cer` on a recognised reference transcript when the row
records the language/condition as calibrated; uncalibrated or missing
evidence is INCONCLUSIVE, never a silent PASS. `tts_completion` is FAIL
on frame cap, else recognised-IPA/PER only when calibrated (exact →
PASS, error → WARN with the metric). Reference playback may be cropped
only via `reference_crop {start_s, end_s, reason, alignment_evidence}`
(mandatory documented alignment, fail-closed otherwise; raw full copy
always retained). Prompt provenance (speaker/text/IPA/rights) is always
displayed; the player still requires redistributable rights.

**Usage.** `listening_gallery.py --manifest POOL.jsonl --identity ID.json
--out PACK [--zip PACK.zip] [--per-lang 10] [--seed N]
[--target-rms-dbfs -20] [--stit-src DIR] [--require-stit]`; `--help`
verified. Worker runs go through `$STAGE/cpu.sh` after
`. standalone/env.sh`, with `--stit-src ~/upb-runtime/stit/8b9631f/src`.

**Canonical pipeline (separable stages; 2026-12-27 UX overhaul +
round-2 structural layout).** The page uses a full-width container
(~1240px; mobile stacks the same bordered containers vertically) and
opens with a compact single-UPB-node diagram (input text → IPA frontend
→ UPB → generated speech; voice prompt → acoustic conditioning →
the same UPB node, bypassing the IPA frontend; human reference is a
comparison-only strip). Players are horizontal rows (label cell |
native controls | waveform from the played file + recorded-duration
chip), not a vertical stack. Cloning cards show a target-text/IPA strip
and the human reference once at the head, then bordered per-voice boxes
(identity rail left) pairing that voice's prompt player (with its
recorded transcript/IPA expandable only when the manifest carries one)
with its generated player and a target reminder; a cloning group whose
rows disagree on text or sent IPA is split into per-row cards, never
presented as same-text. Sentence (generalization/prosody) cards are
two-column (input text/IPA left, player rows right) with an
observed-lines footer and evidence-only attention chips (frame-cap /
reference mismatch / ASR possible-missing — never from shortness alone). Generalization/prosody rows sharing a verified
identical prompt (prompt-audio SHA-256 + compatible recorded prompt
speakers) render as one same-voice group with the prompt shown once;
different prompts are never grouped by speaker name alone, and
held-out is labelled as a manifest flag only. Recognition state is one
plain line per recording (measured evidence with provenance, else a
single discreet “not measured” line); length/silence/frame-limit lines
are observed-only — shortness is never classified as premature EOS.
File paths/hashes are hidden in standard mode (Technical details,
collapsed per generation) and shown under Research / Advanced.
Playback is one-audio-at-a-time; waveforms are rendered from the exact
file each player loads. Stages and commands (all `--help`-verified):

- *Full build (worker side; generation interface unchanged — wavs are
  inputs produced outside this tool):* the Usage command above.
- *HTML-only regen (offline, any machine, no model):*
  `listening_gallery.py --from-pack PACK --out NEWPACK
  [--identity-overlay OVERLAY.json] [--no-zip]` — copies the pack audio
  tree, verifies every manifest player + SHA-256, re-renders with the
  current template; rows/verdicts/QC carried verbatim and recorded
  under `html_rebuild` in the new manifest.
- *Metrics update:* re-score on the worker, write the new
  `measures`/recognised fields into the candidate-pool JSONL, then a
  full build (the pack manifest is the scoring record; do not hand-edit
  `index.html`).
- *Coverage audit / missing-generations manifest (for the worker):*
  `gallery_coverage.py --manifest PACK/manifest.json --out coverage.json
  [--md coverage.md]` — expected-vs-present over the 12 anchor
  languages (AR CS DE EN ES FR HI IT PT SW XH YO) with per-row
  reusable/missing/metrics/blocker actions; absent languages are
  `absent`, never validated.
- *Add a language:* licence-clean pool selection → worker generation →
  pool JSONL rows → full build → coverage audit must show the language
  present with no licence/route blockers before it is presented.
- *Build + verify ZIP:* full builds and `--from-pack` write
  `<out>.zip` by default (`--zip PATH` to place it, `--no-zip` to skip);
  verify with `python3 -c "from experiments.prosody.listening_gallery
  import verify_pack; from pathlib import Path; print(verify_pack(Path('PACK')))"`
  (must print `[]`) and `unzip -l`. The generated pack is never
  hand-edited.

**I/O.** Pack dir: `index.html` (static, offline; language nav +
language/category/text-search filters; compact rows, reference and TTS
side by side), `audio/raw__*` (+ `norm__*` playback copies),
`manifest.json` (`upb-listening-gallery/1`: identity verbatim, selection
criterion, every candidate row with disposition + pack-relative hashes),
`QC_REPORT.json` (`upb-listening-gallery-qc/1`), `ATTRIBUTION.md`,
`SHA256SUMS`, and a deterministic (fixed-timestamp) self-contained ZIP.

**Limits.** Demonstration packs only — selection is recorded, never a
benchmark claim and never cherry-picking evidence. QC is energy-based
hygiene, not intelligibility: a PASS row can still be unintelligible.
Licences are only as good as the manifest's `reference_source` records;
the tool refuses players for missing licences but cannot verify them.
EOS/ASR verdicts stay with their own calibrated tools (§§10–11).

**Tests.** `python3 -m pytest -q tests/test_listening_gallery.py
tests/test_gallery_coverage.py` (51 synthetic, 2026-12-27: the original
verification/ZIP/sums, fake-STIT, disposition, licence, content-gate and
selection tests, plus semantic regressions — cloning group with
mismatched IPA split fail-closed, prompt↔generated pairing inside each
voice container, same-voice grouping only on identical prompt SHA-256
(never on speaker name), no invented prompt transcript and no EOS claim
from shortness, verify_pack detecting a missing manifest player,
waveform rendered from the played file, intro-diagram topology +
one-audio JS + hidden standard-mode paths, HTML-only
`rebuild_html` round-trip, and round-2 structural tests (full-width
page, single-UPB diagram, horizontal player rows with duration chips,
voice-box rails/target strips, two-column sentence cards,
evidence-only issue chips); coverage tests for absent languages never
validated, reusable rows, licence/route blockers and missing files).

**Example.** Synthetic CLI verified on the development machine (3 rows,
quiet generated audio): players point at `audio/norm__*`, raw copies and
raw RMS retained in `QC_REPORT.json`; with a fake STIT package on
`--stit-src` the records carry `stit.audio.level_stats`. Real packs:
`reviews/20261216_gallery/REPORT.md` (G1.1 A0 public pack + experimental
ANCHORXL2K pack, built on dgx with the pinned STIT). **Place:** the only
sanctioned way to build a shareable listening pack; supersedes ad-hoc
builders for new packs (historical packs stay as recorded).

## 28. `prefix_rollout.py` — F4 prefix-rollout stop-time diagnostic — Experimental (v2 loop SMOKE_UNVERIFIED)

**Problem.** §26.1 F4's secondary diagnostic (`docs/SUPERVISED_TRACK.md:1679-1682`): the primary cross-trajectory audit (§25) teacher-forces whole trajectories, so it cannot say *where in horizon* a stop failure appears. Does the child stay stop-ready when the last Δ frames of GT history are replaced by its own free-running continuation (end-anchored Δ∈{1,3,8,20,T}), and how long does it then take to stop?

**v2 change (dgx smoke finding, 2026-12-16).** v1 forced exactly T steps and read EOS-at-T: baselines clean (+8.7) but Δ=1 "broken" for every generator/evaluator (≈−2.4) — a generated final frame replaces the GT terminal frame carrying the end cue, so EOS-at-T saturates by construction. v2 therefore continues free-running **beyond T** until the guided EOS countdown completes or step `T+--extra-frames` (default +90, censored), and the F4 statistic is **stop-time error** `stop_frame − T` (countdown semantics; negative premature, positive late, censored = None, never 0). End margin at T and margin at stop are kept for continuity. Schema bumped to `upb-prefix-rollout/2` / `...-record/2`: **v1 sidecars are refused fail-closed** (fresh `--out` required); Δ=0 baseline and paired-noise design unchanged.

**How.** Per panel item: GT Mimi latents encoded once and reused. Each of child, **W2 and CTRL@2000 (dual nulls)** generates an end-anchored extended hybrid — TF GT to `T−Δ`, free frames to `T` (steps 0..T always forced), then extension past T until countdown completion (breaking latent discarded) or the cap — in pinned serving semantics (pinned `eval_e1108354.../eval_upb_native.py:216-285`, identical on dgx+dgx2), with **paired noise** per absolute frame `paired_noise_seed(noise_seed, filename, j)` (extension frames included). Every checkpoint teacher-forces every extended hybrid + GT baseline (`native_loss3` + conditional EOS trace, §25 plumbing), evaluator-free `flow_loss_seed` pairing Lp. Statistics: stop-time error + censoring per generator×evaluator, margin at stop, end margin at T, **ΔLp** (W2 flow on hybrid − W2-on-GT; per-frame means over different lengths), `z`/`x_lat` norm growth (extension in the free segment; no cursor — §23 owns that). Δ>T clamps to T flagged per record.

**Reading (`classify_rollout` on stop errors).** A cell fails iff censored, premature (<0), or late beyond `--stop-tolerance-frames` (default 20, stated uncalibrated). Child fails teacher-forced on GT → `BASELINE_TF_FAILURE`; **child fails at Δ=1 while both nulls stop near T at Δ=1 → `ZERO_HORIZON_FAILURE_AT_DELTA1`** (falsifier 1; a null also failing at Δ=1 → `SHARED_HORIZON_EFFECT` with the near-clean-null harness sanity flagged failed); first failure at observed Δ≤5 with clean nulls → `EARLY_FAILURE_BY_5`; clean through 5, failure later, nulls clean → `HORIZON_DEPENDENT_CHILD_SPECIFIC` (onset-vs-5 `unresolved_between_3_and_8` on the default grid — add `5`); no failure → `NO_ROLLOUT_FAILURE`; non-monotone/coarse grid → `INCONCLUSIVE`. ΔLp gates nothing.

**Usage.** `prefix_rollout.py --child CHILD.pt --null-w2 W2.pt --null-ctrl2000 CTRL2000.pt --panel PANEL.jsonl --out OUT.json --model-dir MD --pocket-root PR [--weights ema] [--deltas 1,3,8,20,T] [--cfg 2.0] [--temp 0.3] [--extra-frames 90] [--eos-countdown 1] [--stop-tolerance-frames 20] [--fbm 4] [--max-items N]` (`--help`-verified; three distinct checkpoints; panel rows need `filename/audio/ipa/language/prompt_audio` as written).

**I/O.** Report `upb-prefix-rollout/2` (refused if `--out` exists); sidecar `<out-stem>.items.jsonl`, records carrying `record_schema` + stop fields (`hybrid_frames`, `rollout_stop_frame`, `rollout_censored`, …; generator stop recomputed from the stored trace in validation), torn-tail resume, fingerprint now including `eos_threshold/eos_countdown/extra_frames` (generation-determining) but not tolerance/margin. Summary adds mean stop-time errors + censored counts beside label/broken counts and ΔLp.

**Limits.** TF/free-running mismatch by construction (GT prefix is real speech); evaluator stop-times are TF conditional logits on the extended hybrid (discrete labels can still saturate — read errors/margins/ΔLp). Paired noise pairs initial per-frame noise only. Norm growth has no TF reference at Δ=T. Tolerance 20 stated, not calibrated — quote it with any label. Unknown panel language fails closed.

**Tests.** `python3 -m pytest -q tests/test_prefix_rollout.py` (78 pure: countdown semantics, late/censored/premature summaries, tolerance boundary, extended growth, stop-time truth table incl. both falsifiers + Δ=1 harness-sanity-shared case, label-swap mutation, v1-schema refusal + stop recomputation tamper refusals, aggregation, CLI fail-closed).

**Example.** Synthetic verified (T=10 fixture): child late stop at Δ=8,10 (error +21 > 20) with clean nulls → `HORIZON_DEPENDENT_CHILD_SPECIFIC`, ΔLp(child@8)=+0.8, W2 copy censored. **v2 smoke (coordinator queues; read sidecar):**

```bash
head -n 2 PANEL.jsonl > /tmp/rollout_smoke2.jsonl
python3 experiments/prosody/prefix_rollout.py \
    --child CHILD.ckpt --null-w2 W2.ckpt --null-ctrl2000 CTRL2000.ckpt \
    --panel /tmp/rollout_smoke2.jsonl \
    --model-dir MODEL_DIR --pocket-root POCKET_ROOT \
    --out /tmp/rollout_smoke2_v2.json
```

Harness sanity before any reading: baselines stop at T for all evaluators, and **W2/CTRL Δ=1 own-rollout stop errors are near T** (within tolerance, not censored) — otherwise suspect the construction, not the child. **Place:** §26.1 F4 secondary, beside §25's primary audit.

## 29. `blend_subset.py` — subset linear blend between two checkpoints — Experimental

Problem: backbone grafts (`derive_transplant.py`) prove *where* drift lives
but only at α∈{0,1}; whole-checkpoint interpolation refuses parent↔child
(`cpe.lang_film` shape). BB-INTERP (§32) needs interior α on one module only.

```bash
blend_subset.py --base CHILD.pt --donor PARENT.pt --alpha 0.5 \
    --blend 'model.flow_lm.transformer.*' --out DERIVED.pt   # receipt: DERIVED.pt.blend.json
```

Semantics: `out = (1−α)·base + α·donor` on pattern-matched tensors in every
container (raw model/cpe + EMA); everything else (incl. `cpe.lang_film.*`)
child-verbatim; optimizer carried stale — derived files are inference-only,
never training parents. α=0 is tensor-equal to base, α=1 to the transplant;
shape mismatch on a matched tensor refuses; missing patterns/donor tensors
are reported in the receipt (a clean reading requires both empty).
Refuse-to-overwrite, atomic write, streamed source hashes in the receipt.

Limit: blending is weight-space linear only — a Pareto knee is a hypothesis
tested by generation (§32 gates), not implied by the tool. Verified:
`tests/test_blend_subset.py` (10 pure tests, endpoints/subset discipline);
worker tensor-equality smoke vs the BB1 graft required before panel
generations (exit 0 is not a pass).

## 29b. `boundary_gaps.py` — boundary-aligned pause/gap measurer (M2) — Experimental

**Problem.** The prosody audits (`reviews/20261216_prosody_audit/REPORT.md` §A3,
`reviews/20261216_night_prosody/REPORT.md` (i)) found no boundary-aligned pause
measurer at the STIT pin: `stit.alignment` only validates existing `words[]`,
`stit.acoustic` gives pause totals, and generation-side gaps had no instrument.
This tool is that measurer: inter-word gaps at labelled sites vs control sites,
continuous seconds first, B-class second.

**How.** One gap definition (`next.start − prev.end`), three timing sources.
*Reference:* rows with `words[]` directly, or pool rows joined by
`split.source_audio` to a `--source` data_N manifest (the `build_g1_sidecar`
join; bounds checked on the source clock), optionally labelled by a `--sidecar`
(`filename`-keyed `boundary_events` + `boundary_known` bool-or-per-word-list,
target-aligned; unknown stays unknown, never a negative). *Generate `--mode
forced`:* CTC Viterbi forced alignment of the requested phones — wav2vec2
log-posteriors → pinned `stit.ctc_tail.expected_phones` (per word) →
`map_phones` → `viterbi_states` (the `fr_nasal_export.py` pattern; the pin ships
no packaged wav→word-times function, and the recognition runner's `times` are
greedy spans of heard phones, not an alignment to the request). Word = aligned
iff every phone gets ≥1 frame (20 ms); coverage < `--min-coverage` (0.95)
refuses the item with no gap classes emitted; unmapped phones refuse;
`fit`/`p_complete`/`k_hat` from `ctc_tail.verify` are recorded, not gated
(uncalibrated at the pin). *Generate `--mode proxy`:* unattributed internal
energy gaps from pinned `stit.speech_bounds.frame_levels` (same threshold rule
as `speech_bounds.measure`), `boundary_attributed: false`,
`vad_ground_truth: false` — bounds on internal silence, never word attribution.
Classes B0 <0.10 s / B1 0.10–0.30 s / B2 ≥0.30 s (Neon #3 Q2, fixed pre-calibration).
Pre-boundary lengthening `sec_per_phone_ratio` = (word dur/phones) ÷ utterance
(dur/phones), emitted per word and on the following gap. Gap math never reads
boundary labels (label-swap mutation test-pinned). Fail-closed throughout:
missing/inverted/non-monotonic times, negative gaps, IPA mismatch, malformed
joins all abstain with counted reasons.

**Usage.** `--help`-verified (worker CPU via `cpu.sh` for real audio):
`boundary_gaps.py reference MANIFEST.jsonl --out OUT.json [--source DATA_N.jsonl]
[--sidecar SIDECAR.jsonl] [--summary-out S.json] [--max-items N] [--stit-src DIR]
[--no-segment]`; `boundary_gaps.py generate MANIFEST.jsonl --out OUT.json
--mode {forced,proxy} [--model-dir SNAPSHOT] [--min-coverage 0.95] [--threads 3]
[...]`. Exit 0 = ≥1 measured item, 4 = none measured, 6 = output exists.

**I/O.** `upb-boundary-gaps/1`: mode, input SHA-256s/row counts, STIT module,
recogniser identity (forced), constants + limits, summary (measured/abstained/
reasons/gaps-by-class), items (per-word times/durations/ratios; per-gap
seconds/class/label/lengthening; forced coverage + align features; proxy span
+ unattributed gaps).

**Limits.** Continuous `gap_s` is the measurement; B-classes near an edge within
one timing-source resolution step are unreliable. Reference gaps inherit the
data_N aligner bias (+0.4…0.5 s word-end on CV material, `stit.alignment`);
generation gaps inherit CTC frame-span compression (20 ms frames, peaky spans)
— never pool raw gaps across sides without stating the source. Forced spans
exist even for wrong content (forced alignment always aligns): quote gaps only
where the recogniser cell is calibrated on real speech of that language.
**This tool proves no pause-relocation claim** without coverage + calibration +
paired site-vs-control design (the A1 causal readout's NEGATIVE-for-tested-form
untouched). Proxy gaps are energy estimates, not VAD ground truth.

**Tests.** `python3 -m pytest -q tests/test_boundary_gaps.py` (24 pure: class
edges, gap/lengthening arithmetic, label-swap + unknown-not-negative, all
validation defects, split/source join incl. source-clock bounds regression,
sidecar bool/list formats, Viterbi→words + coverage gate, proxy gaps/refusals,
CLI end-to-end on a fake STIT + synthetic WAV, refuse-overwrite).

**Example (worker CPU smokes, 2026-12-17; `reviews/20261217_m2/REPORT.md`).**
Reference: one G1 pool row joined pool→data_N→g1-a01 sidecar → measured, 5 words,
gaps B0×3/B1×1, boundary labels carried. Generate proxy and forced on
ANCHORXL2KPV500 item `en__14449439516409895989` seed 11 → proxy speech span
[0, 3.62 s]; forced coverage 13/13, gaps B0×10/B1×2, last word ends 3.58 s
(the two independent instruments agree; `verify` recorded `fit −0.255`,
`p_complete 0.38`, verdict `missing` — recorded, not gated, thresholds
uncalibrated). **Place:** §26-adjacent prosody measurement; calibration input
for any future boundary panel (night-report N2 step 0), never a gate alone.

## `grad_audit.py` — instantaneous gradient-cosine audit (ARCH-02 Phase A)

**Problem.** Weight-delta cosines (e.g. DE-vs-ES step `+0.0555`) cannot show
whether gradients conflict at the sequential branch point: shared AdamW
weight decay, the common W2→finetune shift and adaptive rescaling all inject
positive common-mode cosine. `grad_audit.py` (Neon #5 Q4,
`reviews/20261217_neon5/`) computes, at ONE checkpoint with zero weight
updates and no optimiser (hence no weight decay anywhere), the per-group
gradients of the trainer's flow+Eos loss on named batches, their raw cosine
matrices and their `PV_replay`-projected-out matrices, plus band summaries
and (optionally) per-layer activation drift to a second checkpoint. Numbers
only: the PCGrad verdict (dead while `cos(g_DE, g_ES) > -0.05` across L0–17;
promoted at `< -0.10` in ≥4 blocks) lives in the calling pre-registration.

**How it works.** Pure core (numpy, no torch at import): batch-spec parsing
(`NAME=MANIFEST[:mask=tokens]`), `objective3.group_of`-mirrored grouping
(`bb_L00`…`bb_L23`, `encoder_cpe`, `flow_net`, `out_eos`, …; subgroups split
blocks `_attn`/`_mlp`/`_other`), gradient flattening, cosine/projection math
(zero vectors → `None`, never 0), band concatenation
(`L0_5`/`L6_11`/`L12_17`/`L18_23`), mean-activation + drift stats, and the
uniform-segment token-frame mask. Torch runner (lazy): loads model/encoder
exactly like `upbn/acquire3.py` (`make_model`, base-sha check, EMA overlay,
`fix_flow_weight`), prepares batches like the trainer (prompt assignment,
`cache_audio_rows`, featurized packs, `collate`/`assemble`), and computes
gradients of `objective3.native_loss3` (eval mode, no dropouts, fbm=1) with
matched noise draws per micro-batch position; micro-batch gradients are
frame-count weighted. Masked batches mirror `native_loss3`'s body with both
terms restricted to the token frames (see Limits).

**Usage.** `--help`-verified on the dev machine and on dgx2 (2026-12-17):
`grad_audit.py --checkpoint CKPT --batch NAME=MANIFEST[:mask=tok,...] ...`
(repeatable) `--model-dir DIR --pocket-root DIR [--phoneme-root DIR]
[--evaluator FILE] [--weights ema|raw] --out JSON [--drift-checkpoint CKPT2]
[--drift-batch NAME] [--project-reference NAME] [--rows 64]
[--micro-batch-size 8] [--seed 11] [--eos-weight 0.1] [--device cuda]`.
`--phoneme-root`/`--evaluator` are recorded (existence-checked) for CLI
symmetry with `activation_capture.py`; v1 loads via the trainer path and
does not use them. Failures (missing files, unknown encoder language, zero
rows/frames/gradient, shape mismatches, non-finite values) exit nonzero with
no output; an existing `--out` is refused.

**I/O.** `upb-grad-audit/1`: checkpoint identity (path/sha/step/weights),
batch metadata (manifest sha, mask tokens, rows, selected frames, weighted
losses, `params_without_grad`), per-group norms, raw and projected cosine
matrices at group + subgroup level, band members + cosines (raw/projected),
optional activation drift (`rel`/`cos`/norms per block + `encoder_output`),
config, and the limits below. Deterministic sorted JSON, atomic write.

**Limits.** A gradient at a point is not a training trajectory (no
optimiser/clipping/schedule/curvature; the `⟨g_DE, dESstep⟩` proxy needs the
realised step as input, not in v1). Masked frames use uniform per-segment
duration attribution — no forced alignment exists in the trainer — and rows
without a mask token are dropped from masked batches. Common-mode removal
subtracts only the reference (`PV_replay`) direction. Drift is the mean
hidden state over batch+frames (no subspace/covariance overlap in v1).
Status: Experimental — pure core tested (`tests/test_grad_audit.py`), one
tiny GPU smoke run on dgx2 (2026-12-17, `reviews/20261217_gradaudit/REPORT.md`);
the `--drift-checkpoint` capture path has not yet run on a worker.

**Tests.** `python3 -m pytest -q tests/test_grad_audit.py` (35 pure:
import discipline, spec parsing/refusals, grouping/banding edges, cosine and
projection arithmetic incl. zero→`None`, common-mode removal, grouped-set
validation, band/summary JSON, activation mean/drift incl. zero-reference,
token-frame mask incl. exact-match rules, CLI `--help`/fail-closed paths).

**Example (dgx2 GPU smoke, 2026-12-17).** 4 rows × (DE_all, DE_cx masked to
`ç,x`, PV_replay) at DEAR2-S11@500 EMA → JSON written; losses
`0.287/0.335/0.242`, DE_cx selected 28 frames, all parameters received
gradients, 31 groups. Plumbing evidence only — no scientific reading at
4 rows (see the report).

## 30. `eos_repair.py` — gated post-training EOS (D1) repair — Experimental

**Problem / scientific basis.** A checkpoint can run to the frame cap with
long trailing silence even though its backbone states still separate
"speaking" from "done": training moved the backbone, so the linear EOS
head (`flow_lm.out_eos`) is calibrated to states the model no longer
produces free-running. The historical **D1** repair refits ONLY that head
(item-balanced logistic regression, L2 towards the original head, bias set
on the fit split at early ≤ 2%) on the checkpoint's own head-silenced
free-running states and swaps the two tensors into a copy — no acoustic
weight changes (`reviews/20261217_eosrepair/REPORT.md` §§2–3, §7 mapping;
November R2h: caps AFR 15–20% → 0, wasted 2.5–3.5 s/item → 0.01–0.02 s).
December multi-regime screens (`reviews/20261217_night3/RECEIPT.md`;
EOSDUMP-B3500/DEACQ worker artifacts) showed the refit is regime-specific
and can harm a healthy checkpoint (DE control), so this tool is gated:
`diagnose → (skip if healthy) → label → fit → validate → export`,
fail-closed at the first failed gate. Gates are the Neon #6a Q2 two-level
paired design (below). **Experimental until independent review closes** —
pure core tested, worker CPU smokes run (§Example; `fit` smoke reproduces
coordinator `fit2`, `validate` of fit2 reads INCONCLUSIVE under the new
gate); no GPU path is run by this tool except via optional `dump`/`label`
subprocesses (coordinator-queued entries).

**How (reuse, no reimplemented fit maths).** Dumps:
`experiments/r9/next/eos_dump.py` (head silenced at threshold 1e9, states
via forward hook). Labels: `eos_label_dump.py` (`ctc_prefix` content ends;
rejected items stay in denominators). Fit: the unchanged historical
`tools/eos/eos_head_refit.py fit --branch cfg --cfg 1 --l2 1e-3
--neg-rejected` as a subprocess — bias selection inside that tool on the
fit split only. Replay/screen: `eos_replay.py` (`replay`/`table`/`screen`).
Splits: speaker-disjoint `eos_fit_adapter.split_of` (join-verified,
enforced in diagnose/validate by `_prepare` over the merged universe:
valid_for agreement across regime metas, duplicate-id failures, strict
adapter-join semantics) PLUS text-disjoint filtering (a text in >1 split
drops ALL its items and their dump rows, reported; any other missing
label fails closed). **Confirm split is never read offline** (diagnose
and validate evaluate fit+replay only; confirm is reserved for
free-running confirmation). Presentation follows `eos_fit_adapter.py`
with the 2026-12-17 staging fix: presented `.npz` carry `zc` AND `zu`
AND `cfg` with `zu = zc = z`; at fit `--cfg 1`, `features =
zu+1·(zc−zu) = zc` for any `zu`, so `zu=zc` is inert but required by the
fit tool. Presentation is proved: the original head on presented `zc`
must reproduce dumped logits within 2e-3. `--neg-rejected` is always
passed (continue-only frames; rejected items are never made positives —
the current labeller's reject vocabulary rarely triggers negative-only
items: fit2 smoke had 0). Export reuses `derive_eos_ckpt.py`
(`replace_head`/`tree_diff`): whole-checkpoint bit-exact proof outside
the two EOS tensors (optimiser carried verbatim), head tensors checked
against the INPUT head dict (values + both dtypes), source sha256
before/after. Adapter/replay/derive modules are located via
`--eos-next-dir` / `$UPB_EOS_NEXT_DIR` / repo `experiments/r9/next`
(small pure mirrors of the adapter helpers are the single-file fallback;
replay and derive are required, never reimplemented). `DEFAULT_SHIFTS`
sign **verified in `eos_replay.stop_frame`**: the shift is ADDED to
every logit (`v+shift > threshold`), positive = earlier stop; the grid
is extended to +4.0 (0.5 steps) to cover refit-scale bias moves.

**Usage (verified by `--help` + the smokes below; CPU via worker `cpu.sh`,
dumps are coordinator-queued GPU entries).**

```bash
# 0) optional: build a dump entry command (or use --dry-run to print it)
eos_repair.py dump --evaluator EVAL.py --checkpoint CKPT --panel PANEL.jsonl \
  --out DUMP_DIR --cfg 2 --seed 11 --lang-mode true --cpe-root CPE \
  --weights ema --model-dir M --pocket-root P --phoneme-root PH [--dry-run]
# 1) diagnose the served head, fit+replay only
#    (exit 0 HEALTHY/SKIP-REPAIR, 3 PATHOLOGY, 4 inconclusive/integrity)
eos_repair.py diagnose --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head head_orig.pt --out diagnose.json
# 2) label dumped items if needed (eos_label_dump subprocess)
eos_repair.py label --dump DUMP_S11 --dump DUMP_FR --out ITEMS.jsonl
# 3) fit (new --out-dir; head_refit.pt + fit_receipt.json)
eos_repair.py fit --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head head_orig.pt --out-dir FIT_DIR --l2 1e-3
# 4) validate refit vs served (two-level paired gate; exit 0 PASS / 4 otherwise;
#    --head-orig proof required for PASS; --regime-pathological from diagnose)
eos_repair.py validate --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head-refit FIT_DIR/head_refit.pt --head-orig head_orig.pt \
  --regime-pathological s11r --out validate.json
# 5) export the derived checkpoint — REQUIRES fit + passing validate receipts
#    bound by head sha256 and cfg (source never overwritten)
eos_repair.py export --checkpoint CKPT --out-dir DERIVED_DIR --head-refit FIT_DIR/head_refit.pt \
  --weights ema --fit-receipt FIT_DIR/fit_receipt.json \
  --validate-receipt validate.json --diagnose-receipt diagnose.json
#    (INCONCLUSIVE candidates: --allow-inconclusive-candidate; hard FAILs:
#     diagnostic --override-validate-fail only, stamped into valid_for)
# or all of it: pipeline (label stage ONLY when --items is not given; an
# explicit missing --items path exits 2; --weights/--head-set validated
# upfront against each other and the dump metas; head extracted from
# --checkpoint when --head is absent)
eos_repair.py pipeline --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --checkpoint CKPT --weights ema --out-dir WORK
```

**I/O.** Every JSON/text output this tool writes (receipts,
derivation/config/index, fit labels/stems/log, extracted heads) refuses
to overwrite (exit 6) and is written atomically (tmp + fsync + replace);
receipts carry streamed sha256 of inputs/outputs, this tool, and
`eos_replay.py`/`eos_fit_adapter.py`/`derive_eos_ckpt.py` from the
resolved next dir. Worker receipts carry host paths and phase timings —
runtime artifacts, not files to commit raw to the public repo.
`diagnose` → `upb-eos-repair-diagnose/1` (per-regime dump/index/meta
hashes + enriched valid_for, head proof, tables all/by-language,
labelled share, items-filter drops, pooled raw **and**
unique-by-filename counts, gates, verdict). `fit` →
`FIT_DIR/{head_refit.pt, fit_receipt.json (upb-eos-repair-fit/1: dump
dirs + index/meta hashes, enriched valid_for, l2, items per
split/language, crossing drops, labelled shares, presented-by-language,
prove maxima, fit-tool command/log/meta, head cosine/biases, pooled
screen, phase costs), d1/{dump,labels_fit.json,stems.json},
fit_tool.log}`. `validate` → `upb-eos-repair-validate/1` (per-regime
screens verbatim, pooled screen + pooled bias shift, paired gate table,
coverage by language + duration range). `export` → derived dir
`{checkpoint_NNNNNN.pt, config.json, checkpoint_NNNNNN.json,
derivation.json (upb-eos-head-derivation/2), receipt.json
(upb-eos-repair-export/1: parent→repaired lineage, valid_for incl.
coverage contract, gate summaries with receipt hashes, phase costs)}`.
`pipeline` → `WORK/{pipeline_receipt.json, diagnose.json, items.jsonl?,
head_orig.pt?, fit/, validate.json, export/}`.

**Gates** (`premature = early+empty`, disjoint classes in
`eos_replay.classify`; verdict precedence FAIL > INCONCLUSIVE >
USE_BIAS_ONLY > PASS; all comparisons paired on the common judged replay
clusters by (language, filename), aggregated worst-seed-safety /
mean-good — repeat seeds are clustered trials).

| mode | gate | pass | fail |
|---|---|---|---|
| diagnose | every regime (fit+replay): judged ≥ 20 AND labelled_share ≥ 0.35 AND never-rate ≤ 0.01 AND premature-rate ≤ 0.02 (caps-equivalent reported; `pathology_kind` splits caps vs premature) | `EOS_HEALTHY` exit 0 | `EOS_PATHOLOGY` exit 3 (any rate fail); floor-only fail → `EOS_INCONCLUSIVE` exit 4 |
| fit | strict join clean after drops, head reproduces dumped AND presented logits ≤ 2e-3, fit rc 0 finite non-zero head; `--l2` fixed beforehand (default 1e-3, recorded) | `COMPLETE` exit 0 | exit 4 `FAILED` (failed head moved aside) |
| validate coverage | per regime unique judged ≥ 30 AND labelled_share over covered languages ≥ 0.50 AND raw share ≥ 0.35 (low-share languages quarantined, still in raw); pooled unique ≥ 60 | — | `INCONCLUSIVE` exit 4 (distinct status, checked before hard gates) unless `--allow-unjudged-regime` recorded |
| validate premature | per regime: point ≤ 0.05 AND CP-lower(95%) ≤ 0.02 AND paired non-regression vs served (net new ≤ max(1, ⌈0.03n⌉), exact McNemar harm p > 0.05); pooled: point ≤ 0.03 AND CP-upper ≤ 0.08 (single monotone ceiling at every covered n ≥ 60; the n=79→80 step cliff was removed) | — | hard FAIL (catastrophe/paired; proven harm FAILs even below coverage), pooled point/CI hard-fail only at covered n |
| validate never/good | per regime never-rate ≤ 0.01 AND refit never ≤ served never; caps-pathological: paired Δgood ≥ +0.10 + McNemar gain p < 0.05; premature-pathological: premature reduction + Δgood ≥ −max(0.02, 1/n); healthy: Δgood ≥ −max(0.02, 1/n); ≥1 pathological improvement required | `PASS` exit 0 (also needs `--head-orig` proof) | `FAIL` exit 4 |
| validate bias-only | ONE pooled shift on the deterministically sorted DE-DUPLICATED pooled fit split (`min_judged=60`, `max_unjudged_share=0.65` aligned with the 0.35 raw floor, grid to +4); compared only if bias-only passes pooled AND per-regime premature/never safety; refit must lead by pooled Δgood ≥ +0.02 | — | `USE_BIAS_ONLY` exit 4, precedence FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS |
| export | fit (status COMPLETE) + validate receipts required with full valid_for binding (checkpoint/weights/cfg/threshold/countdown, head sha256 vs both); PASS → `CANDIDATE_PENDING_FREE_RUNNING_CONFIRM`; hard-fail-free INCONCLUSIVE + `--allow-inconclusive-candidate` → `CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM`; other non-pass needs diagnostic `--override-validate-fail` → `DIAGNOSTIC_OVERRIDE_DO_NOT_PROMOTE`; held-out guardrail failure refuses unless `--closed-language-scope` declared; whole-checkpoint diff outside EOS tensors empty | `COMPLETE` exit 0 | refusal exit 4 before/without publishing config+index |

**Limits.** Repeat seeds are aggregated per (language, filename) cluster
for every gate (worst-seed safety, mean good; order-independent, filename
None never collapses). A refitted head is valid for ONE checkpoint sha256, ONE
weight set, ONE serving cfg/threshold/countdown/lang-mode — recorded in
`valid_for` (null + reason where dump metas do not record a field),
`never_a_training_parent`; regenerating it needs a fresh fit per
checkpoint/weights/regime from that generation's own dumps and head
(Neon Q4: branch from the un-repaired anchor, never from a repaired
checkpoint). **Coverage contract:** `valid_for.covered_languages` lists
only languages with judged_replay_unique ≥ 15, labelled_share ≥ 0.50,
per-language catastrophe guard passing and never_rate ≤ 0.01; the rest
are `unvalidated_languages` with reasons (`LOW_LABEL_COVERAGE` etc.).
`held_out_languages_checked` names held-out-from-fit languages passing
the guardrail (judged ≥ 30, share ≥ 0.50, never == 0, Δpremature ≤
+0.02, Δgood ≥ −max(0.02, 1/n)); ANY held-out-from-fit language at
judged ≥ 15 / share ≥ 0.50 that regresses stamps
`scope=HELD_OUT_GUARDRAIL_FAILED` and export refuses unless a
`--closed-language-scope` subset of `covered_languages` is declared.
`validated_duration_range_s=[p05,p95]` (judged replay items; duration =
item `end_max`, fallback dump frames/12.5) bounds claimed lengths, and
`export_stage` is one of three stamps (PASS →
`CANDIDATE_PENDING_FREE_RUNNING_CONFIRM`; proven hard-fail-free
INCONCLUSIVE + `--allow-inconclusive-candidate` →
`CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM`; diagnostic
`--override-validate-fail` → `DIAGNOSTIC_OVERRIDE_DO_NOT_PROMOTE`) —
offline gates never promote. Repeat-seed pooled counts in `fit2`-style
screens (`n=83` judged) double-count one panel: honest pooled
denominators are (language, filename) clusters — fit2 across
s11r+s29r+fr11 is 58 unique judged replay clusters (union by filename
across the repeat seeds; 55 was the s11r+fr-only count).
Labeller selection bias is gated, not just reported (labelled_share
floors above; hi/xh ≈ 5% in the smoke). Offline replay is a screen, not
a result: free-running confirmation remains a separate coordinator step.
Diagnose gates on never-rate (late-but-always reads HEALTHY, reported as
caps-equivalent). Wrappers must evaluate derived dirs with the recorded
`--weights` (the pinned evaluator does not read `valid_for`).

**Costs.** Dump (GPU, coordinator entry): historical Mixed23 rate
≈70 GPU-min per 1,242 trajectories (≈3.4 GPU-s/item); measure per entry.
Label: CPU recogniser minutes per panel. Fit+validate+export: CPU
seconds-to-minutes (smoke fit total 9.0 s for 504 trajectories).

**Tests.** `python3 -m pytest -q tests/test_eos_repair.py` (77: import
without torch; CLI help incl. new flags; adapter import/mirror agreement;
crossing/duplicate/split_of/language `_prepare` failure modes; presented
identity + proof; CP/McNemar anchors; diagnose floors, premature/caps
kinds, confirm exclusion incl. corrupt confirm npz; validate branches —
empty-as-premature, paired non-regression alone, McNemar-vs-delta,
pooled tiers, never-not-worse, denominator parity, B1 coverage
precedence, covered/raw shares, healthy 1/n floor, precedence
FAIL>INCONCLUSIVE>USE_BIAS_ONLY, extended-grid pooled bias CLI;
pipeline exit-2/upfront checks + synthetic PATHOLOGY→export E2E;
export binding mismatches (head/fit/validate/diagnose sha, weights, cfg,
threshold, countdown, fit status) + CLI + dtype/NaN head; extract-head
CLI; coverage-contract failure branches incl. HELD_OUT_GUARDRAIL_FAILED).

**Example (worker CPU smokes, 2026-12-17, dgx;
`reviews/20261217_eosrepair_tool/REPORT.md` §8).** Full `pipeline` on
EOSDUMP-B3500 dumps + items_all + B3DONOR25-11@500 (staging out dir):
diagnose **EOS_PATHOLOGY** → fit COMPLETE (reproduces fit2) → validate
**INCONCLUSIVE exit 4** (no hard fails; coverage floors unmet: unique
29/28/26 < 30, pooled unique clusters 58 < 60, CP-upper 10.5% recorded
underpowered; covered-language shares 0.76–0.84 pass once hi/xh/yo are
quarantined, raw shares 0.45–0.47 pass the 0.35 floor) → pipeline stops
fail-closed before export. A separate staged `export
--allow-inconclusive-candidate` then **COMPLETE exit 0** on the real
checkpoint (bit-exact proof), stamped
`CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM`, scope
`CLOSED_LANGUAGE_SET_ONLY`, covered=`[fr]`, hi/xh/yo
`LOW_LABEL_COVERAGE`, duration range [1.86, 11.17] s. fit2 is eligible
for widened panels or free-running confirmation of the candidate, not
auto-PASS and not FAIL. **Place:** the sanctioned end-of-training EOS
repair for a promoted checkpoint candidate, after ordinary generation
readouts and before any release export; never a training parent, never
a substitute for free-running confirmation.

## Developer guide

**Pure vs torch.** Dev-machine pure: §§1–4, core of 5–7, 9–11 paired (needs `stit.paired`
importable), pure cores of 8–9. Worker/queue: `cfg_tomography` GPU loop,
`split_loss_eval._run_gpu`, real-checkpoint torch loading in 5, all `run.sh` work.
Run tests by file (`docs/testing.md`, never bare pytest on dev):

```bash
python3 -m pytest -q tests/test_phonetic_coverage.py tests/test_dataset_profile.py \
  tests/test_dataset_selection.py tests/test_dataset_registry.py tests/test_weight_delta.py \
  tests/test_retention_curves.py tests/test_eos_offline_roc.py tests/test_cfg_tomography.py \
  tests/test_split_loss_eval.py tests/test_stage0_audio.py tests/test_nc1_paired_recognition.py \
  tests/test_capability_atlas.py tests/test_transfer_matrix.py tests/test_acquisition_cost.py \
  tests/test_exposure_replay.py tests/test_exposure_audit2.py tests/test_challenge_generator.py \
  tests/test_eos_temporal_stress.py tests/test_artifact_index.py tests/test_activation_analysis.py
```

**Conventions.** Docstring-first (contract, formulas, deviations, unverified list
in docstring+`--help`; update here in same commit). Deterministic sorted output,
no timestamps/host paths; fail closed (reason codes, `null`≠0, INCONCLUSIVE≠pass).
Reuse: sibling coverage segmentation, STIT paired core, `objective3` loss, pinned
evaluator monkeypatched never edited. Synthetic fixtures first (`.npz`, fake
loss/STIT, tiny manifests/WAVs); real weights/audio on workers only via queues.

**Deploy.** Symmetric deployment + hash/fingerprint verification + idle-tree rule:
AGENTS.md §11/`docs/STANDALONE.md` (linked, not restated). Versioned specs live in
`reviews/<date>_.../`; first worker run of any wrapper = ONE entry, read outputs.

**Change a tool:** docstring contract → code → tests failing on defective form →
verify flags by `--help`, examples by running → update this file (label, how,
usage, schemas, limits, tests, quoted receipt example, place) in same commit.
Plans elsewhere (`PLAN.md`/`STATE.md`); substantive trainer/evaluator/selection
changes need independent source-reading review (`docs/REVIEW_POLICY.md`).
