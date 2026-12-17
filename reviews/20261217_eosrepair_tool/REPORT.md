# `eos_repair.py` — gated D1 EOS repair tool: build + smoke report

**Date:** 2026-12-17 · **Status:** Experimental (pure core tested, worker CPU
smokes run; **not** independently/Neon reviewed — promotion of any result
from this tool waits for that review per `docs/REVIEW_POLICY.md`).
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
