# EXP contrast panel manifest + draft generation entries (2026-12-18)

CPU-only preparation for `docs/SUPERVISED_TRACK.md` §49 (EXP panel, dgx,
gen-only). **No GPU job, no queue entry added, no commit.** Worker writes
only under `~/upb-runtime/staging-exp/` on dgx; every worker Python run went
through `$UPB_STAGE/cpu.sh` after `cd ~/upb && . standalone/env.sh`.
Deliverables in this directory: `build_exp.py` (builder),
`exp_de274.receipt.json` (+ `.b2`), `entries_draft.json` (4 drafted entries,
NOT queued), `preflight_local.txt` / `preflight_dgx.txt` (verbatim),
`budget_probe.json`. The manifest itself lives at
`dgx:~/upb-runtime/staging-exp/exp_de274.jsonl`
(SHA-256 `1880f62cc07ac55d317c72f19e9d8e542fc5746b0c901e7213515ac13b055bbd`,
160,349 bytes, 274 rows).

**Status: PROVISIONAL.** The builder is new code that selects an evaluation
population; per `docs/REVIEW_POLICY.md` it needs independent review before
its output is authoritative. Nothing here was queued or run on GPU.

## 1. EXP manifest — §5 selection reconstructed exactly (MEASURED)

Selection follows `reviews/20261218_cxreview/REPORT.md` §5 / `sens_cx.py
poolsubset` semantics precisely, with no new selection invented:

- source `~/frankenstein-lab/phon/v3_060/v3a/train_ipa.jsonl`, rows whose
  `path` contains `mls_dev/audio/`, de-duplicated by `de__<base>`
  (first occurrence in file order wins);
- reader = first `_` field of the base name ∈ `eval_readers` of
  `~/upb-runtime/exp/s1/de_dose/REPORT.json` (16 readers);
- filename ∉ eval100 (`eval_manifest.jsonl`, 100) ∪ dev21 (`dev.jsonl`, 21);
- `2.0 ≤ duration ≤ 14.0` s (eval protocol window, inclusive);
- output in source order, `ipa` = source `transcript` verbatim.

Stage counts (builder receipt `stage_counts`; cxreview §5 targets in
brackets — **every count reproduces exactly**):

| stage | files | ç tokens | x tokens |
|---|---|---|---|
| mls_dev DE rows in source | 4,856 (= REPORT `rows_found`) | — | — |
| eval-reader rows excl. eval100+dev21 (121 excluded) | 757 [757] | 2,098 [2,098] | 767 [767] |
| + duration 2–14 s → EXP | **274 [274]** | **615 [615]** | **210 [210]** |

Verified properties (MEASURED; builder asserts all, exit 7 on failure):

- **274 files, disjoint from eval100** by filename (and from dev21;
  121 excluded files = 100+21, zero overlap either way).
- **615 ç / 210 x** by independent IPA recount from the written file
  (STIT `expected_phones`, exact-segment NFC semantics as the exporter);
  **0 length-variant segments** (`çː`/`xː` etc.) in the panel.
- **16 speakers**, durations 10.0–14.0 s (the MLS-dev pool is long; the
  [2,14] window binds only at the top — histogram <11 s: 60, 11–12: 66,
  12–13: 82, 13–14: 66). Per-speaker x counts range 0 (`de-12461`, 4 rows)
  to 27 (`de-1091`); full table in the Appendix commands.
- Source SHA-256 `65cfaf4b…187b` equals `REPORT.json` `source_sha256`
  (builder fails closed on mismatch). Exclusions: eval_manifest
  `6b670a80…a54023` (100 rows), dev `69a45a13…9b31` (21 rows),
  REPORT `eaa1ddd2…55fca`. STIT pin `8b9631f` (the cxreview pin; also the
  current `docs/PINS.md` pin), `stit.ctc_tail` SHA `4d59cad2…f645`.
- **Two-build determinism**: built twice on dgx; both manifests
  SHA-256 `1880f62c…5bbd`, `cmp` byte-identical. Builder SHA-256
  `4017af4a…79ed2` (local ≡ dgx copy).
- All 274 target audios and 274 prompt audios exist on dgx (full
  `isfile` sweep, 0 missing).

Schema = de_dose eval manifest, same keys and key order:
`filename, audio, ipa, language, duration, speaker, split, prompt_audio,
prompt_policy` (`speaker` = `de-<reader>`, `language=de`, `split=eval` —
see decision D2). `audio` is the source `path` verbatim (same form eval100
uses).

**Prompts (MEASURED rule, mirrored).** eval100 prompts are same-reader
mates *inside* the panel. Testing candidate rules against eval100's 100
written prompts: "first same-speaker row in manifest order other than
self" matches **100/100** (next-cyclic 32/100, prev 18/100, last 4/100).
The builder applies exactly that rule with
`prompt_policy=explicit_independent` (the policy the evaluator recomputes
for an explicit prompt, `scripts/eval_upb_native.py:select_prompt`).
EXP result: 32 distinct prompts (2 per speaker), max reuse 27 (the
first `de-1474` row prompts its 27 speaker-mates — the same heavy-reuse
shape as eval100, max 7 there). The evaluator additionally refuses a
prompt that is the target recording or shares the target text; the
builder fails closed if any EXP prompt shares its target's IPA text
(none do). No STIT audio-quality screen was run on prompts/targets —
that screen is a coordinator build step (cxreview §8), NOT verified here.

## 2. Checkpoints (MEASURED on dgx)

| role | checkpoint | SHA-256 | evidence |
|---|---|---|---|
| parent DEACQ-S11 @500 | `~/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt` | `540bfcdb…50fb6` | equals the parent SHA recorded in SEQDEREPLAY-S11's `results.json` |
| arm λ1 s11 @500 | `~/upb-runtime/exp/nc1/SEQDEREPLAY-S11/train/checkpoint_000500.pt` | `21cdf992…b76beb` | `config.json`: `anchor_vel_weight=1.0`, seed 11, parent = DEACQ-S11 EMA @500 |

**Naming discrepancy (must read):** there is **no `SEQQDEREPLAY-S11`
directory on dgx or dgx2**. The λ_vel=1.0 s11 arm's actual directory is
`SEQDEREPLAY-S11` (verified by config above); `SEQQDEREPLAY2-S11` on dgx
is the λ=2.0 arm (`anchor_vel_weight=2.0`), and `SEQQDEREPLAY-S23` on dgx2
is λ1 s23. §49's "SEQQDEREPLAY-λ1 s11" prose maps to `SEQDEREPLAY-S11`.
The draft entries use the verified directory; the coordinator should
confirm this mapping before queueing.

## 3. Draft entries (NOT queued)

Mirror of the PASS template pair `SA-E1-DGX-SEQDEREPLAY11-DE500-GEN/SCORE`
on dgx (the corrected-expect generation; older clones pointing `expect`
at `gen_fr500e` failed technically — these drafts use the correct
`gen_expde274` paths throughout). Changes vs template: panel tag
`de500` → `expde274` (so `run.sh gen` writes `gen_expde274`), panel path
→ staging manifest, arms/checkpoints per §2, `expect` audio count
100 → **274**. Unchanged: `UPB_EVAL_UPBN_REV=e58f996` (env and trailing
REV arg), `UPB_GENERATE_LANGUAGES=de`, `UPB_GEN_WEIGHTS=ema`,
`UPB_STAGE_ESTIMATE_H=0.3`, `run.sh` hard-coded `CFG=2` (cfg2 condition
default; SCORE needs no `UPB_PRESERVE_CONDITION` override),
timeouts 7200/3600, SCORE `depends` on its GEN with
`allow_dependency_status: ["PASS"]`.

| id | arm (output dir `exp/nc1/<ARM>/gen_expde274`) | checkpoint |
|---|---|---|
| `SA-E1-DGX-EXPDACQ11-EXP274-GEN` | `EXPDACQ-S11-EMA` | DEACQ-S11 @500 EMA |
| `SA-E1-DGX-EXPDACQ11-EXP274-SCORE` | (scores the above) | — |
| `SA-E1-DGX-EXPSEQDEREPLAY11-EXP274-GEN` | `EXPSEQDEREPLAY-S11-EMA` | SEQDEREPLAY-S11 @500 EMA |
| `SA-E1-DGX-EXPSEQDEREPLAY11-EXP274-SCORE` | (scores the above) | — |

Evaluator cardinality: `run_generate.sh` passes seed 11 (single seed),
`--languages de`, `--min-seconds 0 --max-seconds 30`,
`--per-language 100000`; every EXP row is `de` and 2–14 s with a valid
explicit prompt, so records/wavs = 274 × 1 = **274** (MEASURED by code
reading; generation itself NOT run). Both output arm dirs are absent on
dgx today (checked). `gpu_h` 0.3 per GEN is the template estimate kept
unchanged (decision D4); DE500 GENs took ~3 min wall for 100 rows, EXP
has 274 similar-length rows (~9 min expected) — well inside it.

## 4. Preflight (verbatim)

Local (`docs`-relative `entry_preflight.py` vs a fresh read-only scp
snapshot of dgx `queues/standalone.json`, 834 entries, taken
2026-12-18 ~00:30 UTC; 0 PENDING/RUNNING, draft ids absent from it):

```
$ python3 experiments/nc1/entry_preflight.py reviews/20261218_expprep/entries_draft.json \
    --queue <snapshot> --home /home/gabriele
exit=0
{
 "ok": true,
 "errors": [],
 "warnings": [],
 "checked": 4
}
```

The same check on dgx (panel resolvable there, so filename-uniqueness
and output-uniqueness vs the live queue also execute) gives the identical
verdict (`preflight_dgx.txt`, exit 0). Caveat: the template `expect`
carries no `records` stage, so preflight's cardinality check does not
fire on either machine; the 274 count above is verified by code reading,
not by preflight. Preflight passing is **not** execution verification
(worker format pass, budget guard and evaluator contract all run only
at queue time).

Worker snapshot at preparation time: dgx disk 416 GB free (>100 GB rule);
budget guard probe (estimate 0.6 h = the two GENs): **160.622/380 GPU-h
used, fits with 218.778 h to spare** (`budget_probe.json`). Disclosure:
`standalone/budget.py` writes its standard merged queue copies under
`~/upb-runtime/guard/` as part of its normal operation; all other worker
writes by this task stayed in `staging-exp/`.

## 5. Readout plan (for after the generations exist; coordinator-run, CPU)

Per cxreview §6 + §49, locked **before** EXP scoring:

1. **Export**: `reviews/20261217_contrasts/contrast_export.py`
   (SHA `8c029a0b…35b1ff`, as audited) with `make_panels.py gen` joining
   each arm's `gen_expde274` wavs to `exp_de274.jsonl` (274/274), then
   `--pairs "ç:x" --condition generated --role generated`, pinned
   recogniser snapshot and STIT pin recorded per summary (cxreview §2
   commands). Run for arm and parent on the same texts.
2. **Score**: `experiments/r9/next/identity_calib.py` `apply`
   (SHA `4a9628a7…b2eb2`) under **both** calibrations, primary locked =
   **codec −3.716781217791177** (`calib_codec_de_cx.json`, §49 decision;
   generations are codec-domain), real −3.849728683351119 as sensitivity.
3. **Coverage contract (§6.4)**: report selected / read / unread /
   NO_EVIDENCE / cap-item tokens per segment; primary shares use
   *selected* denominators (read-denominator alongside); require
   read ≥99% of selected or gate on worst-case bounds
   (judged/selected … (judged+unread)/selected). This closes cxreview
   F3 prospectively.
4. **Verdicts**: absolute on EXP — recall ≥0.95 (≥585/615 ç) AND
   FA ≤0.05 (≤10/210 x) under the locked primary rule; paired vs parent
   on the same texts — ΔFA/Δrecall with McNemar exact p + file- and
   speaker-cluster bootstrap CIs (§6.2 bounds are the coordinator's to
   lock). Report the ±0.3 sweep and p(ç)-bin exhibit as sensitivity.
   If the absolute verdict flips inside the primary rule's
   speaker-bootstrap interval on EXP, the cell is INCONCLUSIVE (§6.3).

## 6. Decisions flagged for the coordinator

- **D1 (arm names)**: drafts use `EXPDACQ-S11-EMA` /
  `EXPSEQDEREPLAY-S11-EMA` (EXP-prefixed, `-EMA` suffix per `run.sh`).
  Rename freely in the draft JSON before queueing; nothing else changes.
- **D2 (`split` value)**: EXP rows carry `split="eval"` to mirror eval100
  token-for-token (the evaluator reads `split` only for self-prompt
  rows, which EXP rows are not). Use `"exp"` instead if provenance
  separation is preferred in the manifest itself.
- **D3 (row order)**: source-file order (prompts depend on it via the
  first-mate rule). A sorted order would change prompts, not counts.
- **D4 (estimates)**: template `gpu_h`/timeouts kept (GEN 0.3 h/7200 s,
  SCORE 0.0 h/3600 s). queued actuals run far below.

## 7. Evidence classes and NOT verified

- MEASURED: all §1 counts/hashes/disjointness/determinism (recomputed on
  dgx this session); §2 checkpoint identities; prompt-rule match on
  eval100 (100/100); preflight verdicts; budget/disk/queue snapshot.
- NOT VERIFIED (explicit): generations/exporter coverage on EXP (no GPU
  run, by design); audio/prompt quality beyond file existence (no STIT
  QC/prompt screen); entry execution under the live worker (format pass,
  guards at runtime); independent review of `build_exp.py`/drafts
  (required before authoritative use); whether heavy prompt reuse
  (max 27) is acceptable for the preregistered gate (coordinator call);
  dgx2 symmetry for EXP (drafts target dgx only, per §49; the manifest
  is worker-portable text + MLS paths but was built/verified on dgx only).
- No hypothesis is advanced or rejected by this preparation: it produces
  the panel and the (unrun) generation drafts §49 calls for. The §37
  verdicts elsewhere are untouched.

## Appendix — commands executed (principal ones)

```
# dgx (read-only probes): exp/nc1 listings; DEACQ/SEQDEREPLAY train configs;
# sha256sum of both checkpoint_000500.pt; queue filter for 'de500' templates
# builder (twice, byte-compare) on dgx via cpu.sh:
$C build_exp.py --source ~/frankenstein-lab/phon/v3_060/v3a/train_ipa.jsonl \
  --report ~/upb-runtime/exp/s1/de_dose/REPORT.json \
  --exclude ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  --exclude ~/upb-runtime/exp/s1/de_dose/dev.jsonl \
  --stit-src ~/upb-runtime/stit/8b9631f/src \
  --out ~/upb-runtime/staging-exp/exp_de274.jsonl --receipt .../exp_de274.receipt.json
# eval100 prompt-rule test (first-mate 100/100) and audio/prompt isfile sweep: cpu.sh python -c
# preflight (this machine): python3 experiments/nc1/entry_preflight.py entries_draft.json --queue <scp snapshot> --home /home/gabriele
# preflight (dgx): $C entry_preflight.py staging-exp/entries_draft.json --queue queues/standalone.json --home /home/gabriele
# budget probe (dgx): python3 standalone/budget.py 0.6 staging-exp/budget_probe.json
```

Staging inventory (`dgx:~/upb-runtime/staging-exp/`): `build_exp.py`,
`exp_de274.jsonl`, `exp_de274.b2.jsonl` (byte-identical second build),
both receipts, `entries_draft.json`, `preflight_dgx.json`,
`budget_probe.json`. Local scratch queue snapshot removed after use.
