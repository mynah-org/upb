# UPB - Neon High confirm review #6c (2026-12-17, read-only)

Confirm review of the B1-B7 fix pass only. Read-only. First line: confirm END OF INPUT + file count (2). Verdict per item: ADDRESSED / PARTIAL / NOT ADDRESSED, then overall SHIP-EXPERIMENTAL-OK or BLOCKED.

Fix pass claims (verify in FILE 1 docs/report + FILE 2 gate table): export bindings fail-closed (cfg, sha matches, diagnose pathology, override stamps); confirm excluded from diagnose and fit proof; _prepare hardening (valid_for agreement, duplicate refusal, split_of/language enforcement, missing-label fail-closed, head-orig required for PASS); two-level paired gates (premature=early+empty verified disjoint in eos_replay.classify; coverage floors -> INCONCLUSIVE; pooled CP-upper tiers 0.08@>=60 / 0.06@>=80; per-regime CP-lower catastrophe + McNemar non-regression; pathological Δgood>=+0.10 McNemar, healthy >=-max(0.02,1/n); bias-only pooled single shift grid -3..+4 (shift added to logits, verified), safety-filtered, USE_BIAS_ONLY precedence FAIL>INCONCLUSIVE>USE_BIAS_ONLY>PASS); coverage contract (covered languages judged>=15+share>=0.50+catastrophe, LOW_LABEL_COVERAGE quarantine, held-out-from-fit guardrail judged>=30 else CLOSED_LANGUAGE_SET_ONLY, duration buckets + p05-p95); receipts with dump/index/meta shas + eos_replay/eos_fit_adapter/derive shas + serving fields; pipeline missing-items exit 2; atomic writes everywhere. Tests 67 pass. Worker smoke: pipeline diagnose PATHOLOGY -> fit -> validate INCONCLUSIVE (unique 29/28/26<30, pooled clusters 58<60, shares pass 0.35 floor but <0.50 covered-language floor for hi/xh/yo) -> export --allow-inconclusive-candidate COMPLETE bit-exact, scope CLOSED_LANGUAGE_SET_ONLY, covered=[fr], hi/xh/yo LOW_LABEL_COVERAGE, duration [1.86,11.17]s.

Q1: Any B1-B7 item still wrong in a way that can silently produce a wrong PASS?
Q2: Gate thresholds now principled? Any remaining cliff/statistical hole at n=20..120 clustered?
Q3: Overall: may this ship as Experimental (not Stable) with the §30 docs as-is?

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 tool report sec8+smoke: reviews/20261217_eosrepair_tool/REPORT.md (sec8) =====
## 8. Second fix pass (Neon #6b, 2026-12-17) — B1–B7 + Q2/Q3

Authoritative: `reviews/20261217_neon6/NEON_RAW6B_20261217.txt`. Tests:
**67 passed**. Staged script sha256 `1705b82a…` (dgx staging; re-staged
after the final bias-applicability fix the sha in receipts is the staged
one — local/staged identical at smoke time).

| bug | fix |
|---|---|
| B1 n==0 precedence | Coverage floors checked **before** hard gates in `evaluate_validate`: uncovered regimes are INCONCLUSIVE/SKIPPED even with recorded hard reasons (`recorded_hard_reasons_uncovered`). Regression: n=0 and n=3-pathological now INCONCLUSIVE, not FAIL. |
| B2 dedup keys | All dedup/clustering keyed `(language, filename)`; `filename=None` never collapses (singleton clusters). Order-independent `aggregate_clusters`: worst-seed safety (premature/never if any seed), mean-good fraction; pooled/regime/coverage denominators all cluster-based. |
| B3 coverage false scope | `guard_ok` is now AND (`CP-lower≤0.02 AND (point≤0.05 OR count≤1)`); covered also requires Δgood ≥−0.05 and Δpremature ≤+0.05; `fit_langs` from **`fit_labelled_by_language`** (rejected presented items excluded — recorded in fit receipt, pipeline passes it to validate); ANY held-out-from-fit regression stamps `HELD_OUT_GUARDRAIL_FAILED` and export refuses unless `--closed-language-scope` declared; held-out checked needs judged ≥30; subtypes in/out-of-checkpoint from dump-meta training languages; per-language CP bounds recorded. |
| B4 export bindings | Non-null required matches for validate checkpoint/weights/cfg/threshold/countdown vs fit+source; fit `status==COMPLETE`; diagnose checkpoint/weights must match when supplied. Regression tests for every mismatch + CLI export. |
| B5 typo'd regime names | `--regime-pathological`/`--regime-premature-pathological` names validated against specs (unknown → exit 2 CLI / ValueError API); pipeline derives kinds from diagnose receipt instead of replay-only fallback. |
| B6 bias-only | Per-regime **and** pooled safety required; pooled fit deduped before `choose_shift` with `min_judged=60`; precedence **FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS**. |
| B7 diagnose floor | HEALTHY requires judged ≥20 and labelled_share ≥0.35 per regime (thin evidence ⇒ INCONCLUSIVE); pathology kinds split caps vs premature (diagnose + validate gates differ accordingly). |
| Q2 recalibration | Paired limit `max(1, ceil(0.03n))`; healthy Δgood floor `−max(0.02, 1/n)`; pooled CP ceiling 0.08 at n≥60, tightened 0.06 at n≥80 (genuinely binding); regime labelled_share over **covered languages** + raw ≥0.35 selection-bias floor (hi/xh/yo quarantine no longer permanently traps multi-lang regimes); `empty` gated via premature in validate (tested). |
| Q3 duration | Buckets (short<3s / medium 3–8s / long>8s judged counts + premature) and per-regime + fit/replay duration ranges recorded in validate coverage and export valid_for. |
| Two-stage export | `--allow-inconclusive-candidate` (INCONCLUSIVE + zero hard fails + PROVEN proof only) → `CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM`; `--override-validate-fail` reserved diagnostic → `DIAGNOSTIC_OVERRIDE_DO_NOT_PROMOTE`; PASS → `CANDIDATE_PENDING_FREE_RUNNING_CONFIRM`. |
| fit confirm leak | `run_fit` proof loop excludes confirm trajectories entirely (never loaded offline); regression test corrupts confirm npz (diagnose) and fit proof path is split-filtered. |

### Worker verification (dgx CPU staging, 2026-12-17)

Staging copy `~/upb-runtime/staging-eosrepair/eos_repair.py` updated
(sha256 `1705b82a…`); all outputs under `~/upb-runtime/staging-eosrepair/`
(new dirs only; no `exp/nc1` derived checkpoint touched):

- **pipeline** (s11r+s29r+fr11 dumps, items_all, B3DONOR25-11@500 ema,
  out `pipeline_smoke2`): head extract COMPLETE → diagnose
  **EOS_PATHOLOGY** → fit COMPLETE (fit2 reproduction) → validate
  **INCONCLUSIVE exit 4** (pipeline status FAILED, exit 4; export not
  reached — correct fail-closed). Validate detail: per-regime unique
  29/28/26, covered-language shares 0.757/0.767/0.839 (raw 0.468/0.452/
  0.839 — hi/xh/yo quarantined from covered denominator), pooled unique
  clusters 58 < 60, pooled premature 2/58 CP-upper 10.5% recorded
  underpowered, zero hard fails, Δgood +0.66/+0.64/+0.23, pooled bias
  shift None (deduped fit judged <60 qualifying).
- **export --allow-inconclusive-candidate** (out `export_smoke2`):
  **COMPLETE exit 0** on the real checkpoint — bit-exact derivation
  proof passed; derived sha256 `6d402f11…`; valid_for:
  `export_stage=CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM`,
  `scope=CLOSED_LANGUAGE_SET_ONLY`, covered=`[fr]`,
  unvalidated hi/xh/yo=`LOW_LABEL_COVERAGE`, cs/en/it/rw/sw=
  `INSUFFICIENT_JUDGED_REPLAY`, duration range [1.86, 11.17] s, buckets
  short 12 / medium 14 / long 32 judged.

This satisfies Neon Q4.3 partially: real-checkpoint `export` and full
`pipeline` now executed on dgx. **Still coordinator's deploy step:**
dgx2 staging + symmetric fingerprint verification (AGENTS rule 11), and
Neon re-review before Stable. The `label`/`dump` subprocess paths were
still not worker-executed (pipeline smoke supplied items + dumps);
`--neg-rejected` remains inert with the current labeller vocabulary.

===== FILE 2 RESEARCH_TOOLS sec30: docs/RESEARCH_TOOLS.md (sec30) =====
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
`eos_replay.classify`; verdict precedence FAIL > USE_BIAS_ONLY >
INCONCLUSIVE > PASS; all comparisons paired on the common judged replay
set, de-duplicated by filename — repeat seeds are clustered trials).

| mode | gate | pass | fail |
|---|---|---|---|
| diagnose | every regime (fit+replay): judged ≥ 20 AND labelled_share ≥ 0.35 AND never-rate ≤ 0.01 AND premature-rate ≤ 0.02 (caps-equivalent reported; `pathology_kind` splits caps vs premature) | `EOS_HEALTHY` exit 0 | `EOS_PATHOLOGY` exit 3 (any rate fail); floor-only fail → `EOS_INCONCLUSIVE` exit 4 |
| fit | strict join clean after drops, head reproduces dumped AND presented logits ≤ 2e-3, fit rc 0 finite non-zero head; `--l2` fixed beforehand (default 1e-3, recorded) | `COMPLETE` exit 0 | exit 4 `FAILED` (failed head moved aside) |
| validate coverage | per regime unique judged ≥ 30 AND labelled_share over covered languages ≥ 0.50 AND raw share ≥ 0.35 (low-share languages quarantined, still in raw); pooled unique ≥ 60 | — | `INCONCLUSIVE` exit 4 (distinct status, checked before hard gates) unless `--allow-unjudged-regime` recorded |
| validate premature | per regime: point ≤ 0.05 AND CP-lower(95%) ≤ 0.02 AND paired non-regression vs served (net new ≤ max(1, ⌈0.03n⌉), exact McNemar harm p > 0.05); pooled: point ≤ 0.03 AND CP-upper ≤ 0.08 at n ≥ 60 (≤ 0.06 at n ≥ 80) | — | hard FAIL (catastrophe/paired), pooled point/CI hard-fail only at covered n |
| validate never/good | per regime never-rate ≤ 0.01 AND refit never ≤ served never; caps-pathological: paired Δgood ≥ +0.10 + McNemar gain p < 0.05; premature-pathological: premature reduction + Δgood ≥ −max(0.02, 1/n); healthy: Δgood ≥ −max(0.02, 1/n); ≥1 pathological improvement required | `PASS` exit 0 (also needs `--head-orig` proof) | `FAIL` exit 4 |
| validate bias-only | ONE pooled shift on the DE-DUPLICATED pooled fit split (`min_judged=60`, grid to +4); compared only if bias-only passes pooled AND per-regime premature/never safety; refit must lead by pooled Δgood ≥ +0.02 | — | `USE_BIAS_ONLY` exit 4, precedence FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS |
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
the guardrail (judged ≥ 20, share ≥ 0.50, never == 0, Δpremature ≤
+0.02, Δgood ≥ −0.02); without one, `scope=CLOSED_LANGUAGE_SET_ONLY`.
`validated_duration_range_s=[p05,p95]` (judged replay items; duration =
item `end_max`, fallback dump frames/12.5) bounds claimed lengths, and
`export_stage=CANDIDATE_PENDING_FREE_RUNNING_CONFIRM` always — offline
PASS is a candidate, never promotion. Repeat-seed pooled counts in
`fit2`-style screens (`n=83`) double-count one panel: pooled honest
denominators are unique-by-filename (fit2 pooled replay unique = 55).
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

**Tests.** `python3 -m pytest -q tests/test_eos_repair.py` (67: import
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


END OF INPUT
