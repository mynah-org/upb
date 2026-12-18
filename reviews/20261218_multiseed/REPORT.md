# Multi-seed PV generation prep — gen-seed variance of PV caps on STEP3TRIM2 (CPU only, 0 GPU-h, NOT queued)

Task: prepare (do not queue) GEN+SCORE entries for generation seeds 11 and 47 on the
STEP3TRIM2 checkpoints, so the valid-language cap rate can be measured per generation
seed against the existing seed-29 preserve baseline. Context: prompt audit
(`reviews/20261218_promptaudit/REPORT.md` §C) found all valid PV caps at STEP3TRIM2 are
gen-seed-29 items (S11: 3, S23: 4) and gen-seed-11 has zero — the ≤3 gate is seed-sensitive.
All worker-side measurements were read-only via `$STAGE/cpu.sh` on dgx (spark-950f);
the only worker writes are under `~/upb-runtime/staging-multiseed/`. No queue entry was
added (`add_entries` never called), no GPU job run, no commit.

**Status: DRAFT / PROVISIONAL.** Entry draft + preflight are prepared; queueing is the
coordinator's step after independent review and a fresh preflight (see §7).

Deliverables in this dir: `MULTISEED_ENTRIES_DRAFT.json` (8 entries, sha256
`e0743881…`), `preflight_out.json` (verbatim preflight result), `panel_probe.py` +
`panel_probe_out.json` (panel/selection/caps probe), `snap3.log`/`snap4.log` (+ sources),
`make_entries.py` (draft generator), `build_panel.py`/`build_panel.log` (rejected-option
artifact, §5). Same draft/panel-probe files sit in dgx `~/upb-runtime/staging-multiseed/`.

## 1. Headline design decision

| Question | Answer | Evidence |
|---|---|---|
| What does preserve's `--seed 29` do? | It is **pure generation seed** #2. `run_generate.sh` hardcodes a base `--seed 11`; the evaluator's `--seed` is `action="append"`, so preserve generates seeds **[11, 29]** (188 records = 94 items × 2 seeds). Selection is **not** seed-controlled at all. | MEASURED (baseline `results.json` `effective_config.seeds=[11,29]`, 94 records/seed; pinned evaluator `0e369e6` source) |
| Does the generation seed affect item selection/prompts? | **No.** `choose_rows` sorts per-language by `sha256(filename)` and takes the first N — no RNG, no seed parameter. Prompt assignment is likewise hash-deterministic. Replicated selection+prompts reproduce both baseline `eval_manifest.jsonl` files **exactly** (ordered). | MEASURED (probe + `snap4.log` pool-202: 0 diffs) |
| Which route keeps **only** the generation seed varying? | Direct `standalone/run_generate.sh` on the **original** `panel_test8.jsonl`, replicating preserve's evaluator args verbatim except the seed list. Item set (94), prompts, panel, duration window, cfg, EMA, rev all identical to preserve. | MEASURED (design derivation below) |
| Can seed 47 be generated alone? | **No** via any existing launcher: base `--seed 11` always appends. Seed-47 entries therefore generate **[11, 47]**; the readout filters `seed==47` and the seed-11 portion doubles as a replicate check. Seed-11 entries carry **no** `--seed` token (single seed 11, exactly as the base provides). | MEASURED (code; preflight test `test_run_generate_internal_seed_duplication_fails` blesses this pattern) |

## 2. Mechanics (measured from pinned code + artifacts)

- `experiments/nc1/run.sh:70-72` (`preserve`): panel `$UPB_STAGE/regression/upb_native_r9/panels/panel_test8.jsonl`
  (sha256-checked against `c1d64f18…3711` in-script), then
  `run_generate.sh … --languages= --per-language 12 --seed 29 --min-seconds 1.5 --max-seconds 14`.
- `standalone/run_generate.sh:119-122`: evaluator base args include
  `--seed 11 --cfg $CFG --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --per-language 100000`
  followed by `"$@"`. Scalar args (`--per-language`, `--min/max-seconds`, `--languages`) are last-wins;
  append args (`--seed`, `--cfg`, `--lang-mode`) accumulate. Hence preserve ≡ seeds [11,29], cfg [2].
- Pinned evaluator (`0e369e6:scripts/eval_upb_native.py`): `--seed` append (l.71);
  `seeds = args.seed or [11,29]`; `choose_rows` (l.141-154) hash-orders per language;
  `assign_prompts` (l.108-139) hash-selects speaker mates **from the whole manifest pool**;
  `generate()` calls `torch.manual_seed(seed)` per (row, condition, seed) (ll.228-230).
  **Selection seed ≠ generation seed: there is no selection seed.** Any per-seed difference
  in caps is generation-trajectory variance only — provided prompts/item set stay fixed (next section).
- `run.sh gen` (ll.53-55) passes **no** evaluator seed/per-language/duration args: seeds=[11] only,
  per-language=100000, window [0,30], and languages from `UPB_GENERATE_LANGUAGES` (default `kab`).
  On `panel_test8` the default yields **0 rows** (kab ∉ panel; measured). So the `gen` route
  cannot express seed 47 at all, and expresses seed 11 only on the full 202-row panel.

## 3. Panel comparability (measured on dgx, `panel_probe_out.json`)

Panel `panel_test8.jsonl`: 202 rows, 8 languages, filenames unique, **every** duration ∈ [1.5,14]
(eligible n=202 under both the preserve [1.5,14] and gen [0,30] windows — the window difference is moot).

| route | manifest | per-lang | items/seed | valid items/seed* | invalid/seed | seeds |
|---|---|---|---|---|---|---|
| preserve (existing PV500 baseline) | panel_test8 (202) | 12 (rw: 10 avail.) | **94** | **60** (cs12 en12 it12 sw12 xh12) | 34 (hi12 rw10 yo12) | [11,29] → 188 rec |
| `run.sh gen` full panel | panel_test8 (202) | 100000 | 202 | 132 (cs23 en30 it28 sw21 xh30) | 70 (hi30 rw10 yo30) | [11] only |
| **chosen draft** | panel_test8 (202) | 12 | **94** | **60** | 34 | [11] or [11,47] |

\* Valid set confirmed from both arms' `recognition.json` `valid_languages`:
`{cs,en,it,sw,xh}=true`, `{hi,rw,yo}=false` (identical in S11 and S23 baselines). MEASURED.

The preserve 94 are exactly the first-12-per-language (hash order) prefix of the full-panel
ordering (extra 108, missing 0), so a full-panel readout *could* be subsetted — but the chosen
route needs no subsetting: its item set is preserve-identical by construction.

**Prompt-pool trap (why the manifest must stay the full 202):** `assign_prompts(chosen, pool=raw)`
draws speaker mates from the entire manifest. Simulating a pre-filtered 94-row manifest
(`panel_pv8_94.jsonl`, built then rejected; `snap4.log`) gives only **88 admissible rows**
(6 lose their only mates) and **5 prompt changes** (all `it`, a valid language) vs baseline.
The full-202 manifest reproduces baseline prompts with 0 diffs. A filtered panel would
therefore confound seed with prompt/item-set changes. MEASURED — filtered-panel route rejected.

Baseline caps re-measured from `recognition_input.json` (identical counts in gen `results.json`):
valid-only seed11 **0/60** in both arms; seed29 **3/60** (S11), **4/60** (S23).
All-language seed29: 12/94 (S11), 13/94 (S23), dominated by invalid `yo` (9 each).

## 4. Entry draft (8 entries, dgx)

On-disk checkpoints (task's "STEP3TRIM2-S11/S23"): `SEQSTEP3TRIM2-S11/train/checkpoint_000500.pt`
sha256 `e283b78f…fa5b`, `SEQSTEP3TRIM2-S23/train/checkpoint_000500.pt` sha256 `0f81d645…a632`
(verified by `sha256sum` on dgx; both equal the `contract.checkpoint.sha256` recorded in the
existing PV500 `gen_pv/results.json` files). EMA weights, rev `e58f996`, cfg positional `2`
(= preserve condition `upb_true_cfg2`). GPU basis: baseline 188-record generations took
`elapsed_s` 207.8 (S11) / 217.3 (S23) → `UPB_STAGE_ESTIMATE_H=0.15`, `gpu_h=0.15` per GEN
(0.6 GPU-h total worst-case charge for 4 GENs; SCORE entries `gpu_h=0.0`).

| entry id | arm → gen dir | seeds (records) | depends |
|---|---|---|---|
| `SA-E1-DGX-STEP3T2MS-11-G11-GEN` | `SEQSTEP3TRIM2-S11PV8G11-EMA/gen_pv8` | [11] (94) | — |
| `SA-E1-DGX-STEP3T2MS-11-G11-SCORE` | preserve_score on above | — | G11-GEN |
| `SA-E1-DGX-STEP3T2MS-11-G47-GEN` | `SEQSTEP3TRIM2-S11PV8G47-EMA/gen_pv8` | [11,47] (188) | — |
| `SA-E1-DGX-STEP3T2MS-11-G47-SCORE` | preserve_score on above | — | G47-GEN |
| `SA-E1-DGX-STEP3T2MS-23-G11-GEN` | `SEQSTEP3TRIM2-S23PV8G11-EMA/gen_pv8` | [11] (94) | — |
| `SA-E1-DGX-STEP3T2MS-23-G11-SCORE` | preserve_score on above | — | G23-GEN |
| `SA-E1-DGX-STEP3T2MS-23-G47-GEN` | `SEQSTEP3TRIM2-S23PV8G47-EMA/gen_pv8` | [11,47] (188) | — |
| `SA-E1-DGX-STEP3T2MS-23-G47-SCORE` | preserve_score on above | — | G47-GEN |

GEN command shape (E1-THR precedent, corrected): direct `run_generate.sh` with
`--weights ema --languages cs,en,hi,it,rw,sw,xh,yo --per-language 12 --min-seconds 1.5 --max-seconds 14`
(+ `--seed 47` on G47 entries only; **no** `--seed` on G11 entries), wrapped in the
`> {run_dir}/gen.log … {{…}}` doubly-braced result writer. SCORE entries use
`preserve_score.sh <ARM>@<gen_pv8>` with `depends` + `allow_dependency_status=["PASS"]`.

**Expect design (deliberate deviation, flagged):** the producer stage carries **no `records`
key**. `entry_preflight` derives expected records as panel-rows × distinct-seeds and ignores
`--per-language`, so on the 202-row manifest it would demand 202/404 against the true 94/188
and falsely fail (blind spot documented in `make_entries.py`). Cardinality is instead pinned
at queue-verify time by exact wav glob counts: total `wav/*.wav` (94/188) plus per-seed
`wav/*__s11.wav` (94) and `wav/*__s47.wav` (94, G47 only) — the verifier's `count` is exact-match.
This mirrors the PV500 preserve entries' correct-path expect style (producer+provenance)
while adding stricter audio cardinality than they carry. All 8 commands pass `bash -n`.

Rejected alternatives: `run.sh gen` full-panel (seed-47 impossible; default `kab`→0 rows;
202 vs 94 items); edited-copy `run.sh preserve` (deployed-tree edit / new unreviewed wrapper);
custom single-seed evaluator wrapper bypassing the base `--seed 11` (duplicates the
bundle-materialisation safety logic); post-filtering `results.json` to drop seed-11 records
before scoring (breaks artifact provenance — readout filtering is used instead).

## 5. Preflight vs fresh dgx snapshot (verbatim)

Snapshot: `cp` of live `~/upb-runtime/queues/standalone.json` to staging at 2026-12-18T22:47:20Z,
sha256 `dbe97eb0…bd08`, 910 entries. (The live queue changed again by 22:47:33Z — re-snapshot
at queue time, §7.) Deployed scripts on dgx (`~/upb/…run_generate.sh`, `run.sh`,
`preserve_score.sh`, `entry_preflight.py`) are byte-identical to this checkout's files
(sha256 verified pairwise; dgx `~/upb` HEAD `3068d54` vs local `8788bc4` differ elsewhere).
Exposure contract: **n/a** — all 8 entries are generation/scoring, no training entry; preflight
was run without an exposure context and produced no exposure warning.

```
$ entry_preflight.py MULTISEED_ENTRIES_DRAFT.json --queue queue_snapshot.json --home /home/gabriele   # PREFLIGHT_RC=0
{"ok": true, "errors": [], "warnings": [
  {"id": "SA-E1-DGX-STEP3T2MS-11-G47-GEN", "check": "seed_unique",
   "detail": "multiple distinct seeds ['11', '47']: records multiply accordingly"},
  {"id": "SA-E1-DGX-STEP3T2MS-23-G47-GEN", "check": "seed_unique",
   "detail": "multiple distinct seeds ['11', '47']: records multiply accordingly"}],
 "checked": 8}
```
The two warnings are the intended [11,47] append semantics of the G47 entries. Full verbatim
output: `preflight_out.json`. New arm output dirs verified absent on dgx; no id collisions
against the snapshot. Disk free 682 GB. Existing PV500 ids on dgx follow the
`SA-E1-DGX-SEQSTEP3TRIM2-{11,23}-PV500-{GEN,SCORE}` pattern (PASS).

## 6. Readout plan (predeclared; run after SCORE entries land)

For each arm × gen-seed cell, from `<ARM>_preserve/` artifacts only:

1. **Integrity first:** gen `results.json` contract (checkpoint sha = §4, weights `ema`,
   seeds as expected, panel sha `c1d64f18…`), `eval_manifest.jsonl` filename+prompt equality
   vs baseline PV500 manifest (ordered), wav counts per seed = expect. For G11 and for the
   seed-11 portion of G47, compare wav sha256s record-by-record against the baseline
   `gen_pv` seed-11 wavs — report bit-identical / differ count (a differ does not invalidate
   the seed comparison; it is reported, see NOT-verified).
2. **Caps (primary):** from `recognition_input.json` records filtered
   `condition=upb_true_cfg2 ∧ seed=<gseed>`, valid languages only
   (`valid_languages` in that arm's `recognition.json`; assert = {cs,en,it,sw,xh} as baseline,
   else mark affected cells INCONCLUSIVE). Report k/n per seed×arm (expect n=60), the per-seed
   pooled-across-arms rate (n=120) with **Wilson 95% CI**, and the seed29 baseline alongside
   (pooled 7/120 = 0.058, Wilson [0.028, 0.116]; seed11 baseline 0/120, Wilson [0, 0.031]).
   All-language caps reported secondarily, never pooled into the valid rate.
   Caveat to print with the table: pooled Wilson treats items as independent and does not
   model seed-level clustering — with 3 seeds the per-seed rates and their range are the
   primary seed-variance evidence; the pooled CI is a precision summary only.
3. **PER macro per seed:** from `recognition.json` `items` (fields `seed, language, edits, ref_len`
   — measured present), pool edits/ref_len per (seed, valid language), macro-average over the
   5 valid languages. Method validated exactly on baseline pooled seeds vs
   `by_condition_language` (`snap3.log`), e.g. baseline macro: S11 seed11 0.2348 / seed29 0.2331,
   S23 seed11 0.2241 / seed29 0.2518. Do **not** read the pooled `by_condition_language` table
   as a per-seed PER for G47 (it pools seeds 11+47), and do not use `preserve_score.sh`'s printed
   cap totals for G47 either (same pooling).
4. **Gate interpretation (coordinator's call, not pre-empted here):** the readout reports
   counts/CIs per seed×arm; whether ≤3 should become a per-seed, max-over-seeds, or
   pooled-rate criterion is a decision-rule change for the coordinator/owner. For scale only:
   at the baseline pooled seed29 rate (7/120), a binomial plug-in gives P(k≥4 | n=60) ≈ 0.47 —
   i.e. a ≤3 single-seed gate would be near coin-flip under that rate. This is an illustration
   from the baseline estimate, not a fitted model.

## 7. Release instructions for the coordinator

1. Independent review of this draft (it is a new entry shape: direct `run_generate.sh` +
   per-seed glob expects + no-`records` producer stage).
2. **Re-snapshot the live dgx queue and re-run preflight** (snapshot here is already stale);
   confirm ids still unused and expected output dirs still absent.
3. Release **one entry first** — recommended pair `…-11-G11-GEN` + its SCORE — and read its
   artifacts (§6 step 1 checks, esp. manifest/prompt equality and seed-11 wav comparison)
   before releasing the remaining three GEN+SCORE pairs (AGENTS.md one-entry-first rule).
4. Symmetric deployment: this draft is dgx-pinned (`SA-E1-DGX-…`). dgx2 was **not** inspected;
   if the coordinator wants entries there, stage `panel_test8` (already the shared campaign
   panel path) and verify deployed-script/panel hashes on dgx2 first — do not assume.

## NOT verified (explicit)

- No generation was run: seed-47 cap counts, seed-11 bit-identity vs baseline wavs, and the
  whole readout are future measurements. GPU run-to-run determinism at fixed seed is asserted
  by the evaluator design (per-row `manual_seed`) but **not** empirically verified here.
- `run.sh gen` route defects are code-derived (seed append semantics, `kab` default);
  the filtered-panel prompt effect and all baseline counts are measured on artifacts.
- dgx2 state (scripts, panel, queue) not inspected; no symmetric-deployment claim.
- The preflight `records` blind spot (§4) is code-read from `entry_preflight.py:466-487`;
  mitigation is by expect design + readout step 1, not by a preflight pass on cardinality.
- Live dgx queue changed during preparation (snapshot sha `dbe97eb0…` → `4b0cc828…`):
  queue contents at coordinator queue-time must be re-checked; nothing here modified the queue.
- Whether ≤3 remains the right gate form under multi-seed variance is **not** decided here.

## Appendix — reproducibility

```
# worker (dgx), CPU only via ~/fable-upb-staging/cpu.sh; writes only staging-multiseed/
scp panel_probe.py build_panel.py snap3.py snap4.py dgx:~/upb-runtime/staging-multiseed/
ssh dgx '~/fable-upb-staging/cpu.sh ~/upb-runtime/staging-multiseed/panel_probe.py ~/upb-runtime/staging-multiseed/panel_probe_out.json'
ssh dgx '~/fable-upb-staging/cpu.sh ~/upb-runtime/staging-multiseed/snap4.py'   # prompt-pool simulation
ssh dgx 'cp ~/upb-runtime/queues/standalone.json ~/upb-runtime/staging-multiseed/queue_snapshot.json'
ssh dgx '~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py \
  ~/upb-runtime/staging-multiseed/MULTISEED_ENTRIES_DRAFT.json \
  --queue ~/upb-runtime/staging-multiseed/queue_snapshot.json --home /home/gabriele'
# local: python3 reviews/20261218_multiseed/make_entries.py  -> MULTISEED_ENTRIES_DRAFT.json
```
Key hashes: panel_test8 `c1d64f18…3711`; rejected pool-94 panel `970afab1…470`;
ckpts S11 `e283b78f…fa5b` / S23 `0f81d645…a632`; draft `e0743881…0d9` (local == dgx);
queue snapshot `dbe97eb0…bd08` (2026-12-18T22:47:20Z, 910 entries).
