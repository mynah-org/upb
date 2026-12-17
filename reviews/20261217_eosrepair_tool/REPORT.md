# `eos_repair.py` — gated D1 EOS repair tool: build + smoke report

**Date:** 2026-12-17 · **Status:** Experimental (pure core tested, worker CPU
smokes run; Neon review #6a received 2026-12-17 and its blocking fixes
applied in the fix pass of §7 below — **re-review still pending**, promotion
of any result from this tool waits for it per `docs/REVIEW_POLICY.md`).
**Corrections to the original text below (Neon #6a):** the original
"all outputs written atomically" claim was false for derivation/config/
index/labels/stems/extract writes (now fixed, §7.8); original `diagnose`
read the confirm split offline (now excluded, §7.2); `fit2`'s pooled
`n=83` screen double-counts repeat seeds s11r/s29r of one panel (honest
unique pooled replay n = 55–58, §7.4); `DEFAULT_SHIFTS` sign is now
verified in `eos_replay.stop_frame` (shift ADDED to logits) and the grid
extended to +4 (§7.4). §4's validate FAIL is superseded by §7.9.
**Ownership honoured:** only `experiments/prosody/eos_repair.py` (new),
`tests/test_eos_repair.py` (new), one appended section (§30) in
`docs/RESEARCH_TOOLS.md`, and this report. No GPU entries queued, no worker
trees modified (one staging copy on dgx, below).

## 1. What was built

`experiments/prosody/eos_repair.py` — the official post-training EOS repair
tool implementing the D1 mechanism (refit ONLY the linear EOS head on the
checkpoint's own free-running states) as a gated pipeline:
`diagnose → (skip if healthy) → label → fit → validate → export`.

| mode | contract (detail in the module docstring + RESEARCH_TOOLS §30) |
|---|---|
| `diagnose` | Offline replay of the original head per regime/language (`eos_replay.table`/`replay`); `EOS_HEALTHY` exit 0 / SKIP-REPAIR iff every regime judged never-rate ≤ 1% and early ≤ 2%; `EOS_PATHOLOGY` exit 3 otherwise; no-judged/head-proof failure exit 4 |
| `fit` | Present+prove+fit via the unchanged `tools/eos/eos_head_refit.py` subprocess (`--branch cfg --cfg 1 --l2 1e-3 --neg-rejected`); speaker-disjoint splits (`eos_fit_adapter.split_of`/`join`) plus text-disjoint drops; outputs `head_refit.pt` + `fit_receipt.json` |
| `validate` | `eos_replay.screen` refit vs served per regime on the replay split: judged ≥ 20, good-rate >, early ≤ 0.02, never == 0, beats bias-only when present; exit 0 PASS / 4 FAIL |
| `export` | Derived checkpoint via imported `derive_eos_ckpt` logic (one weight set, whole-checkpoint bit-exact proof incl. optimiser, `valid_for {checkpoint_sha256, weights, cfg}`); standalone dir + `receipt.json` lineage |
| `pipeline` | All of the above, label stage when items missing, head extracted from `--checkpoint` when `--head` absent; fail-closed, healthy ⇒ skip exit 0 |
| `label` / `dump` / `extract-head` | Command builders + subprocess wrappers (dump is optional; coordinator queues GPU dumps) |

Cross-cutting: refuse-overwrite everywhere (exit 6), atomic writes
(tmp+fsync+replace), streamed sha256 receipts, phase timings. Pure core
(filtering, gates, presented-array builder, command builders, receipt
assembly) imports numpy+stdlib only; torch is lazy inside head-load /
extract / export / fit-proof IO. Fit maths is **not** reimplemented — the
historical fit tool, `eos_replay`, `eos_fit_adapter` helpers and
`derive_eos_ckpt` are reused by import/subprocess (located via
`--eos-next-dir` / `$UPB_EOS_NEXT_DIR` / repo `experiments/r9/next`; small
pure mirrors of the adapter helpers are the fallback for a staged
single-file copy, pinned by tests against the real module).

## 2. Design decisions and deviations from `eos_fit_adapter.py`

1. **Presentation fix (required, 2026-12-17 staging discovery).** Repo
   `eos_fit_adapter.py` still writes presented npz with only `zc`, which
   the fit tool rejects (`_load` reads `zc`,`zu`,`cfg`). The dgx staging
   copy (`~/upb-runtime/staging-night3/eos/eos_fit_adapter.py`) patched it
   to `zc=zu=z, cfg=2.0` + `--neg-rejected` (sha256 `9ce9589f…` vs repo
   `54b8775a…`). This tool always presents `zc` AND `zu` AND `cfg`
   (`zu=zc=z`, `cfg` = serving cfg stored for provenance) and **proves it
   explicitly** twice: original head vs dumped logits for every joined
   pair, and original head on presented `zc` vs dumped logits for every
   presented item (both ≤ 2e-3, recorded). At fit `--cfg 1`,
   `features = zu + 1·(zc−zu) = zc` for any `zu`, so `zu=zc` is inert —
   tested directly (`cfg_features` identity, incl. with a random `zu`).
2. **`--neg-rejected` always passed.** Repo adapter does not pass it; the
   staged copy does. Labels are never converted to positives here. Honest
   limit, recorded in docs: the fit tool's `negative_bound` only fires for
   `why="ends_disagree"` + CER<0.5 labels, which the current labeller
   (`eos_label_dump.py`) does not emit — fit2/smoke both got
   `n_neg_only_items=0`. The flag is wired and recorded, not claimed
   effective.
3. **Text-disjoint filtering drops dump rows with items (bug found by smoke,
   then fixed).** First fit smoke on dgx refused: dropping crossing-text
   *items* left their trajectories in the index, failing the adapter's
   strict join ("dumped trajectories have no labelled item"). Fix: the
   dropped ids' index rows are dropped too (`n_index_rows_dropped_with_items`
   in the fit receipt) — the tool now does itself what the coordinator did
   manually with `*_filt` dump dirs / `items3.jsonl` exclusions. Regression
   test `test_fit_cli_drops_crossing_text_rows_and_items` pins it.
4. **Per-regime subset joins for diagnose/validate** (adapter `join` is
   strict-equality over one merged index). Diagnose/validate join each
   regime's rows to the kept items and count missing labels; fit keeps the
   adapter's strict join over the merged, row-filtered index (fail-closed
   on universe mismatches — demonstrated by the first smoke refusal:
   items_merged vs only s11r+fr dumps → exit 4, nothing written).
5. **Diagnose gate uses the never-rate** (≤1%), with late+never reported as
   caps-equivalent but not gated — per the task spec's "caps-proxy
   (never)". A late-but-always-stopping checkpoint reads HEALTHY; this is
   documented as a limit, not hidden. No-judged regimes give
   `EOS_INCONCLUSIVE` exit 4 (repo fail-closed convention), not pathology.
6. **Validate bias-only gate is vacuous when no shift qualifies.** If
   `eos_replay.screen`'s fit-split selection chooses no shift (e.g. fit2:
   `chosen=None`), there is no bias-only candidate to beat; the gate is
   recorded `NOT_APPLICABLE_NO_QUALIFYING_SHIFT` instead of failing the
   refit for the baseline's refusal. When a candidate exists, refit must
   beat its replay good-rate (else `BIAS_ONLY_AT_LEAST_AS_GOOD_AS_REFIT`
   is recorded). All-skipped regimes (allow-unjudged) never PASS.
7. **Export replicates `derive_eos_ckpt`'s publish/config/index steps with
   its imported `replace_head`/`tree_diff`** rather than shelling to its
   CLI, because export must additionally record `valid_for {sha,weights,cfg}`
   (checked against source sha and fit receipt), embed gate summaries, and
   write our `receipt.json`. The derivation proof itself is the imported
   code path, unchanged.

## 3. Tests (dev machine)

`python3 -m pytest -q tests/test_eos_repair.py` → **28 passed** (12.5 s):
import-without-torch; CLI help for all 8 subcommands; adapter
import/mirror agreement (split_of/item_id/d1_label/valid_for/join);
crossing-text + invalid-split filtering (both occurrences dropped,
dump-index IPA precedence, null/'' texts kept); labelled-share/counts;
presented-npz cfg-1 identity for arbitrary `zu` + proof math (incl.
non-finite ⇒ None); diagnose gates (healthy/pathology per regime,
inconclusive on unjudged, per-language rows reported-not-gated);
validate gates (pass, bias-beats-refit, good/early/never failures,
unjudged + allow-unjudged semantics); command builders (label/fit/dump,
single-valued cfg/seed/lang-mode, threshold 1e9); refuse-overwrite
(receipt + diagnose CLI exit 6); synthetic end-to-end diagnose
(healthy/pathology/wrong-head), pipeline healthy-skip, validate PASS,
fit (presented keys, proof maxima, receipt schema), fit crossing
regression, export (ema-only replacement, optimiser carried, source sha
unchanged, cfg/sha refusals). One bug was caught by these tests during
development (`eos_replay.table` with a language key has no `"all"` row —
diagnose now calls `table` twice exactly as `screen` does).

## 4. Worker CPU smokes (dgx, via `~/fable-upb-staging/cpu.sh`, staging copy only)

Staged copy: `~/upb-runtime/staging-eosrepair/eos_repair.py`
(final sha256 `652611d1…`, identical local/staged/receipt-recorded).
No deployed tree was modified; `--eos-next-dir ~/upb-runtime/staging-night3/eos`
(read-only) supplied `eos_replay`/`eos_fit_adapter`. Artifacts:
`~/upb-runtime/staging-eosrepair/{diagnose.json,validate.json,fit_smoke/,head_orig.pt,items_all.jsonl}`.

- **`extract-head`** on `B3DONOR25-11/train/checkpoint_000500.pt` ema →
  sha256 `3e6a7ff9…` (matches dump metas), head sha `08d62279…`.
- **`diagnose`** (s11r + s29r + fr11 dumps, union items 504 = `items.jsonl`
  + `items_fr.jsonl`): filter dropped the 2 crossing texts / 8 items
  (en×2, yo×2 across seeds — the same 8 the coordinator marked `excluded`
  in `items3.jsonl`). **Verdict `EOS_PATHOLOGY`, exit 3**:
  s11r judged 79, never 0.0886, early 0.038, caps-equivalent 0.7468;
  s29r judged 82, never 0.122, early 0.0122, caps-eq 0.7927;
  fr judged 88, never 0.0114, early 0.0455, caps-eq 0.4318.
  Head proof ≤ 2.8e-6 in all regimes. Per-language tables in the receipt
  (e.g. s11r cs late 13/15, yo never 1/2 judged, hi labelled 2/30).
- **`fit`** (same universe): first attempt refused correctly (exit 4,
  mismatched items/dumps — §2.4); after the row-drop fix,
  **COMPLETE exit 0, exactly reproducing the coordinator's `fit2`**:
  161 presented items, 82 labelled fit items, 19,181 frames / 12,686 pos,
  cosine-to-original 0.64468 (fit2: 0.64467), bias −0.2942 → 1.9313
  (fit2: 1.9306), `n_neg_only_items=0`, phase costs prove 0.9 s +
  present 0.9 s + fit 7.0 s + screen 0.2 s. Replay screen identical to
  fit2's: served good 33/83 (never 7) → refit good 76/83 (never 0,
  early 2/83). Labelled shares (kept): fr 0.88, it 0.89, cs 0.65, en 0.54,
  sw 0.57, rw 0.60, yo 0.16, hi 0.05, xh 0.05.
- **`validate`** of `fit2/head_refit.pt` per regime (s11r + fr11,
  `items_merged.jsonl`, head proof PROVEN): **FAIL, exit 4** —
  refit early-rate 1/29 (s11r) and 1/26 (fr) both > 0.02, while
  good-rate improves (0.24→0.90, 0.73→0.96), never == 0 both regimes,
  bias gate not-applicable (`chosen=None`). So under the pre-registered
  gates this particular refit must **not** be exported without a
  coordinator decision (e.g. wider per-regime panels, an `allow` recorded
  with reasons, or a different fit universe) — the tool's job is to say so
  fail-closed, which it does. (Denominators are smaller than fit2's pooled
  83 because validate here used s11r+fr only, per regime.)

## 5. Coordinator commands for a full pipeline run on a fresh checkpoint

Deploy first (symmetric, hash-verified per AGENTS rule 11): this script +
`tools/eos/eos_head_refit.py` + `experiments/r9/next/{eos_dump,eos_label_dump,eos_fit_adapter,eos_replay,derive_eos_ckpt}.py`
at the same sha256 on both workers; record fingerprints. Then, per regime
panel (GPU dump entries — one entry first, read its `eos_dump.json`):

```bash
# GPU dump (per seed/panel; --cfg/--seed/--lang-mode single-valued, head silenced)
python3 eos_repair.py dump --dry-run --evaluator <EVAL> --checkpoint <CKPT> \
  --panel <PANEL.jsonl> --out <DUMP_DIR> --cfg 2 --seed 11 --lang-mode true \
  --cpe-root <CPE> --weights ema --model-dir <M> --pocket-root <P> --phoneme-root <PH>
# (drop --dry-run to actually run it as the queued entry's command)
```

CPU stages (worker, `cpu.sh`, after dumps COMPLETE):

```bash
STAGE_OUT=~/upb-runtime/exp/nc1/EOSREPAIR-<ARM>
# one-shot (diagnose exit 3 = pathology = proceed; healthy exits 0 with SKIP-REPAIR):
~/fable-upb-staging/cpu.sh eos_repair.py pipeline \
  --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --checkpoint <CKPT> --weights ema --out-dir $STAGE_OUT
# staged equivalents (each exit code is the gate):
~/fable-upb-staging/cpu.sh eos_repair.py diagnose --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head head_orig.pt --out $STAGE_OUT/diagnose.json   # 0 healthy / 3 pathology
~/fable-upb-staging/cpu.sh eos_repair.py fit --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head head_orig.pt --out-dir $STAGE_OUT/fit --l2 1e-3
~/fable-upb-staging/cpu.sh eos_repair.py validate --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head-refit $STAGE_OUT/fit/head_refit.pt \
  --head-orig head_orig.pt --out $STAGE_OUT/validate.json                              # 0 PASS only
~/fable-upb-staging/cpu.sh eos_repair.py export --checkpoint <CKPT> --out-dir $STAGE_OUT/export \
  --head-refit $STAGE_OUT/fit/head_refit.pt --weights ema --cfg 2 \
  --fit-receipt $STAGE_OUT/fit/fit_receipt.json --validate-receipt $STAGE_OUT/validate.json \
  --diagnose-receipt $STAGE_OUT/diagnose.json
```

Exported dirs are inference-only (`valid_for` recorded; evaluate with the
recorded `--weights`); free-running confirmation generations on the derived
checkpoint remain a separate coordinator-queued step before any release.

## 6. NOT verified

- Independent/Neon review of this tool (Experimental until then); the
  `pipeline` label stage and `dump` subprocess path were **not** executed
  on a worker (label needs the recogniser env + dumped wavs; dump is GPU) —
  only their command builders + `dump --dry-run` were tested.
- `export` on a real worker checkpoint (tested on synthetic checkpoints on
  the dev machine + via the imported derive proof; the dgx smokes stopped
  at validate FAIL, correctly).
- `fit`/`validate`/`diagnose` on dgx2 (only dgx staged); symmetric
  deployment hashes are the coordinator's step.
- Whether `--neg-rejected` can ever fire with the current labeller's reject
  vocabulary (smoke: 0 negative-only items — the hard-negative path is
  wired but effectively inert until labeller/tool vocabularies meet; needs
  a labeller-side decision, not a silent mapping invented here).
- Any scientific claim about a specific checkpoint: the smokes reproduce
  `fit2`'s screen and diagnose B3500's pathology; free-running behaviour of
  a refit head was not measured here.

## 7. Fix pass (Neon #6a, 2026-12-17) — fix-by-fix mapping

Authoritative source: `reviews/20261217_neon6/NEON_RAW6A_20261217.txt`
Q1–Q5. Tests: **45 passed** (`python3 -m pytest -q tests/test_eos_repair.py`).
Verified in `eos_replay.py` source before redesigning: `stop_frame` adds
the shift to every logit (`v + shift > threshold`, positive = earlier
stop), and `classify` assigns exactly one of empty/early/good/late/never
per judged item (empty checked before early), so `premature = early +
empty` is disjoint and well-defined.

| # | Neon item | Fix |
|---|---|---|
| 7.1 | Export fail-closed (Q1.1, Q5.1.1/1.2) | cfg must equal fit valid_for.cfg (mismatch refuses, tested); `--fit-receipt` + `--validate-receipt` required, validate `pass is True` required unless `--override-validate-fail` (stamped `valid_for.validate_override` + `validate_binding`); head sha256 must match BOTH receipts; supplied diagnose receipt must be EOS_PATHOLOGY (pipeline always supplies); head check vs INPUT head dict reshaped/cast, both tensors values+dtypes. Tests: `test_export_fail_closed_bindings` (9 refusal/override cases). |
| 7.2 | Diagnose reads confirm (Q1.2.1) | Diagnose evaluates fit+replay only (tables, proof loop, labelled shares); `n_confirm_excluded` recorded. Test pins healthy verdict with confirm nevers present. |
| 7.3 | `_prepare` hardening (Q1.2.2–4) | Enforces valid_for agreement across regime metas (missing meta = refusal), duplicate item/row ids raise (no silent overwrite; malformed rows propagate), merged-universe speaker/`split_of`/language agreement via the real `adapter.join(verify_split=True)`; only crossing/invalid drops explain missing labels — everything else fails closed. Validate PASS additionally requires `--head-orig` proof (missing ⇒ INCONCLUSIVE). Tests: duplicate-id diagnose CLI, confirm exclusion, wrong-head integrity. |
| 7.4 | Two-level paired gate (Q2, Q1.3–4) | New `evaluate_validate`: premature=early+empty; per-regime unique judged ≥30 + labelled_share ≥0.50 and pooled unique ≥80 (dedupe by filename, first wins) else INCONCLUSIVE; pooled premature ≤0.03 + CP-upper ≤0.08; per-regime premature ≤0.05 + CP-lower ≤0.02 + paired non-regression (net ≤ max(1,⌊0.02n⌋), exact McNemar p>0.05 via pure-python binomial tails); never ≤1% and ≤ served; pathological Δgood ≥+0.10 + McNemar gain p<0.05, healthy Δgood ≥−0.02, ≥1 pathological significant gain; ONE pooled bias shift on pooled fit split, grid extended to +4 (sign verified), compared only if bias-only passes pooled premature/never safety, refit must lead by Δgood ≥+0.02 else USE_BIAS_ONLY. Precedence FAIL > USE_BIAS_ONLY > INCONCLUSIVE > PASS. Denominator parity vs screen asserted. CP/McNemar pure functions tested at Neon anchors (CP-upper(2,55)=11.0%, CP-lower(1,29)=0.18%, CP-lower(3,29)=2.9%, CP-upper(0,20)=13.9%). |
| 7.5 | Coverage contract (Q3) | Export `valid_for` gains `covered_languages` (unique judged ≥15 + share ≥0.50 + catastrophe guard + never ≤1%), `unvalidated_languages` with reasons (LOW_LABEL_COVERAGE first), `held_out_languages_checked` (held-out-from-fit guardrail passers; else `scope=CLOSED_LANGUAGE_SET_ONLY`), `validated_duration_range_s=[p05,p95]` (item end_max, fallback frames/12.5), `export_stage=CANDIDATE_PENDING_FREE_RUNNING_CONFIRM`. Pure `coverage_contract` + test. |
| 7.6 | Receipt provenance (Q4) | fit_receipt records dump dirs + index/meta sha256; ALL receipts record eos_replay/eos_fit_adapter/derive sha256 (`next_sources`); valid_for gains threshold/countdown/lang_mode/unknown_language (explicit null+reason when metas don't record them — serving threshold is the production −1, never the dump's silenced 1e9). |
| 7.7 | Pipeline (Q1.5.5) | Explicit missing `--items` → FileNotFoundError, CLI exit 2, no work dir, no silent label launch (label stage only when `--items` not given). `--weights`/`--head-set` validated upfront against each other AND dump metas before any stage/fit. Tests pin both. |
| 7.8 | Atomic writes (Q1.5.4) | derivation/config/index/labels/stems/logs via tmp+fsync+replace (`write_json_atomic`/`write_text_atomic`); `extract_head_to` fsyncs before replace; torch checkpoint save fsynced before proof reload. |
| 7.9 | Diagnose denominators (Q1.3.1) | Pooled raw AND unique-by-filename counts in diagnose receipt (smoke: raw 316 fit+replay items → unique 188, 128 repeat-seed duplicates dropped). Repeat-seed non-independence noted in docs (fit2 pooled replay 83 judged = 55 unique s11r+fr items at first count; 58 with s29r-only-judged filenames unioned). |

### 7.9-fit2 recomputed under the Q2 gate (worker re-smoke, dgx)

Staged final script sha256 `3470929d…` (identical local/staged).
`diagnose2`: EOS_PATHOLOGY exit 3 (fit+replay only: s11r judged 55
never 9.1% premature 3.6%; s29r judged 56 never 14.3%; fr judged 54
never 1.9%). `validate3` (all three regimes, pathological per diagnose,
fit2 head, head proof PROVEN): **INCONCLUSIVE exit 4** — exactly Neon's
expected verdict. No hard gate fails: per-regime premature CP-lowers
0.18%/0.00%/0.20% ≤ 2%, paired premature non-regression passes
(net new 0/0/+1 within limit, McNemar harm p 1.0/1.0/0.5), never 0
everywhere, Δgood +0.655/+0.643/+0.231 with significant paired gains.
Coverage floors unmet: unique judged 29/28/26 < 30, labelled shares
0.468/0.452 < 0.50 (multi-lang regimes), pooled unique 58 < 80, pooled
premature 2/58 = 3.45% with CP-upper 10.5% > 8% recorded as
underpowered (not hard FAIL). No pooled bias shift qualified
(`chosen=None` over the extended grid), so the bias gate is
NOT_APPLICABLE. Coverage by language: only fr (26 unique, share 0.84)
and it (9) approach floors; hi/xh 0 judged (share 0.0), yo share 0.19 —
export would stamp them `LOW_LABEL_COVERAGE` unvalidated. fit2 remains
eligible for widened panels (≥30/regime, ≥80 pooled unique) or an
explicit coordinator override to free-running confirmation; it is not
auto-PASS and not FAIL.

### 7.10 Remaining NOT verified (after fix pass)

- Neon re-review of the fixed code (this pass implements #6a; a fresh
  review round is still required before results are authoritative).
- Worker execution of `export` on a real checkpoint and of the full
  `pipeline` (label stage + dump subprocess paths still unexecuted on a
  worker; builders/dry-run tested). dgx2 staging of the final script.
- `--neg-rejected` effectiveness (still 0 negative-only items with the
  current labeller vocabulary; unchanged from §6).
- CONDITION: pooled bias *selection* sees repeat-seed items repeatedly
  (upstream `choose_shift` semantics); the bias *comparison* is on the
  de-duplicated pooled set. Documented in §30.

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

## 9. Third fix pass (Neon #6c, 2026-12-17) — narrow surgical items

Authoritative: `reviews/20261217_neon6/NEON_RAW6C_20261217.txt` (verdict
BLOCKED, narrow pass). Tests: **77 passed**. Staged sha256 `1671dd29…`
(local = dgx staging, identical).

| #6c item | fix |
|---|---|
| B1 candidate export on proven harm | Proven harm (`CP-lower>0.02`, significant McNemar harm `p≤0.05`, screen parity failure) is now `proven_harm_reasons` and **FAILs at any n**, coverage floors notwithstanding. `run_export` candidate eligibility additionally requires **zero** `proven_harm_reasons` AND zero `recorded_hard_reasons_uncovered` in the validate receipt — any recorded hard reason blocks `--allow-inconclusive-candidate` (diagnostic `--override-validate-fail` remains the stamped escape). |
| B1 `any_path_improvement` leak | Improvement is only credited from **covered** regimes; a SKIPPED_ALLOW_UNJUDGED pathological regime can no longer grant PASS (regression test). |
| B6 `choose_shift` share bypass | Pooled screen now passes `max_unjudged_share=0.65` (aligned with the 0.35 raw floor) and dedups the pooled fit split **deterministically** (sorted by (language, filename, id) before dedup — regime order can no longer change the chosen shift). Regression: fit raw share 0.467 reaches bias comparison and verdicts USE_BIAS_ONLY. |
| B5 premature gain too weak | Premature-pathological improvement now requires McNemar gain `p<0.05` **or** an explicit minimum reduction (≥3 clusters AND ≥50% relative). A 3→2 flip (p=0.50) no longer satisfies it. |
| B2 `filename=None` key | Cluster key uses the item **id** (stable across lists), never list position — bias joins cannot pair unrelated items. |
| Q2 pooled CP cliff | Two-tier ceiling removed: **single monotone 0.08 ceiling** at every covered n (`pooled_cp_ceiling`). Test scans n=60..120 × k=0..8 asserting pass-monotonicity (the old n=79 PASS → n=80 FAIL flip is gone). |
| Q2 delta rounding | `delta_good` gate comparisons use **unrounded** cluster means (1e-9 tolerance); n=30 served 29/30 vs refit 28/30 now correctly meets the `−max(0.02,1/n)` floor. |
| B3 closed scope | `--closed-language-scope` must be a non-empty **subset of `covered_languages`** and disjoint from held-out failures, else refusal (tested). Standalone validate without `--fit-labelled-language` now stamps `coverage.held_out_guardrail=NOT_EVALUATED_...` explicitly (export still fail-closes via the contract). |
| B4 bindings | Non-null `vf_fit.cfg` required even with `--cfg`; diagnose receipt bound on cfg/threshold/countdown as well as checkpoint/weights. |
| B5/B7 diagnose kind | `pathology_kind="caps"` only when the regime actually fails the never gate (late-heavy healthy regimes stamp kind=None); validate derivation aligned. |
| Docs sync (Q3) | §30 + module docstring corrected: single precedence `FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS` everywhere; held-out `judged≥30`, `Δgood≥−max(0.02,1/n)`, fail-closed at ≥15; three `export_stage` values; fit2 pooled count stated with its dedup definition (58 clusters across s11r+s29r+fr11; 55 was s11r+fr only); docstring pooled ≥60 / cluster aggregation / deduped sorted bias selection. |

### Worker smoke3 (dgx staging, new dirs only)

- **pipeline** (`pipeline_smoke3`, staged sha `1671dd29…`): diagnose
  EOS_PATHOLOGY → fit COMPLETE → validate **INCONCLUSIVE exit 4**
  (no proven harm anywhere; s11r `both` kind records the uncovered
  premature-reduction failure `refit 1 vs served 1, net new 0, McNemar
  gain p=1.0`; pooled unique 58, single CP ceiling 0.08, bias shift
  None). Pipeline stops fail-closed before export, as designed.
- **export --allow-inconclusive-candidate** (`export_smoke3` attempt):
  **REFUSED exit 4** — `inconclusive_eligible=False` because of the
  recorded s11r premature-reduction reason; no output dir created.
  This is the #6c B1 block working as intended on a real artifact: the
  pass-2 candidate export (`export_smoke2`) would now be refused on the
  same receipts; the diagnostic `--override-validate-fail` path remains
  available and stamped `DIAGNOSTIC_OVERRIDE_DO_NOT_PROMOTE`.

### Remaining NOT verified

Neon re-review (#6c clearance) and dgx2 symmetric staging/fingerprint
(coordinator deploy step — untouched this pass); `label`/`dump`
subprocess worker paths; `--neg-rejected` effectiveness; free-running
confirmation of any candidate.
