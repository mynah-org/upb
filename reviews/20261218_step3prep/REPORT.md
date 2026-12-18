# Step-3 cumulative screen DE→ES→PT — CPU preparation (NOT queued)

Date: 2026-12-18 (~00:07–00:10 UTC, dgx2). Worker: `dgx2` (`edgexpert-944a`).
Status: **PREPARED, NOT QUEUED, NOT TRAINED.** No GPU job was started and no
`add_entries` was run (live queue SHA unchanged, §5). Worker writes were
confined to `~/upb-runtime/staging-step3/`. The coordinator queues after review
using §6. Evidence classes: **MEASURED** = directly read/hashed/counted on
dgx2 here; **EXPECTED** = derived from trainer code + matched precedents, not
measured for this arm; **NOT VERIFIED** = explicitly not checked.

## 1. Design inputs (verified on dgx2)

| Input | Value | Class |
|---|---|---|
| Parent | `~/upb-runtime/exp/nc1/SEQQDEREPLAY-S23/train/checkpoint_000500.pt`, 5,021,307,697 B, sha256 `3f60f3521a3d8ceedfaa1e6536d6373fe51160bb325a754990ee123d7e756d15` (equals sibling `checkpoint_000500.json` `full_sha256`) | MEASURED |
| PT donor | `~/upb-runtime/exp/s1/pt_dose/R1.jsonl` 196 rows sha `e86516cf55ba8075bd49f6e8557c56651ad32111893e358ae94e4f9825741036`; dev `pt_dose/dev.jsonl` 8 rows sha `ddd1a390…`; receipt `pt_dose/R1.receipt.json` sha `d4fbcc01…` (its `manifest_sha256`/`dev_manifest_sha256` match current files; licence recorded CC0-1.0 — adequacy not independently audited) | MEASURED (hashes) |
| **PT donor-share + max-donor-rows source** | **`~/upb-runtime/exp/nc1/PTACQ-S11/train/config.json` on dgx2, read directly:** `donor_share: 0.25`, `max_donor_rows: 100000` (also `max_replay_rows: 3000`; `manifests_sha256` pt-R1 value matches current file). Corroborated by repo draft `reviews/20261215_research/PTACQ_ENTRIES_20261217.json` | MEASURED |
| Replay env | `~/upb/standalone/run_train.sh` sha256 **`84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6`** (as the design note states); line 42 `REPLAY=${UPB_REPLAY_MANIFEST:-…}`, `test -s "$REPLAY"`, replay hashed into `source_hashes.sha256`, passed as `--replay-manifest`. **Asserted: the draft TRAIN entry's `UPB_REPLAY_MANIFEST` will be honoured.** | MEASURED |
| Gate | `VELDIST8` present in dgx2 ledger (6 hits); SEQQDEREPLAY-S23 passed under it on dgx2. Passage at step-3 train time NOT run | MEASURED / NOT VERIFIED |
| Eval panels | DE `de_dose/eval_manifest.jsonl` 100 rows `6b670a80…`; ES `es_dose/eval_manifest.jsonl` 100 rows `0ae8835c…`; PT `pt_dose/eval_manifest.jsonl` 100 rows `8d4c8585…` (from PTACQ-S11/S23 500-step entry, confirmed on disk) | MEASURED |
| PV panel | `run.sh preserve` internal pinned panel — same mechanism as SEQQ PV500 | MEASURED (code) |
| Tool symmetry | `entry_preflight.py` `4b131e1b…`, `add_entries.py` `0610deb7…` identical local vs dgx2 deployed | MEASURED |
| Disk at prep | 443 GB free, dgx2 `/` | MEASURED |

## 2. Replay manifest (MEASURED)

Built by `build_replay_dees.py` (sha `34fa98376841e4ab36c585cba047f7fd3160b73590be2de712a1abb4ea8f98cc`,
identical local/worker copies) run on dgx2 via `~/fable-upb-staging/cpu.sh` into
`~/upb-runtime/staging-step3/replay_dees.jsonl` + `replay_dees.receipt.json`
(copy in this dir; receipt sha `76aa399e…`).

- **Rule (deterministic):** all 2,824 lines of `seqrep_replay/replay_mixed.jsonl`
  (sha `ebbbd45f…`) verbatim in file order, then all ES rows of
  `es_dose/R1.jsonl` (sha `849d1c47…`, 241 rows) verbatim, excluding ES rows
  whose filename or audio is in `es_dose/eval_manifest.jsonl`. No
  re-serialisation, sampling, or build-time deduplication. Independent inline
  re-check confirmed: prefix rows == replay_mixed rows, suffix rows == ES R1 rows.
- **ES decision:** include **ALL** ES rows. ES R1 has only 241 rows / 24 speakers
  (min 9 rows/speaker), i.e. below the DE unique slice (484); a "comparable"
  subset cannot exceed the source, and any sub-selection would only cut ES
  replay dose. All-rows is the deterministic maximum. `replay-languages` is
  therefore `en,it,hi,xh,yo,sw,cs,de,es`.
- **Counts (output lines / unique filenames):** total **3,065 / 2,825** —
  cs 340/340, de 724/**484**, en 327/327, es 241/241, hi 284/284, it 374/374,
  sw 360/360, xh 70/70, yo 345/345. Manifest sha256
  **`b415a6e4ab47ed6c08ea15a6d2be11f79ff4054cdf183c602fe48fd47df52049`**, 2,455,708 B.
  **Two-build check:** a second build produced a byte-identical manifest (same
  sha); receipts equal except the output path (second-build files removed from
  staging after recording).
- **ES overlap check (explicit result): ES R1 vs ES eval — filename overlap 0,
  audio overlap 0, speaker overlap 0. Excluded: 0 rows; included: 241/241.**
  The builder fails closed if any eval filename/audio survived, and none did.
- **PT-in-replay check:** PT donor filename overlap 0, audio overlap 0 against
  the full output (output contains 0 `pt` rows; PT is donor-only). PT donor vs
  PT eval also 0/0 (precedent hygiene).
- **⚠ Duplicate finding (inherited, documented, not silently "fixed"):**
  `replay_mixed.jsonl` contains **240 DE filenames twice (480 rows, 240 extra
  rows); both copies are byte-identical JSON objects**, and the duplicated set
  is exactly the 240-row `de_dose/R1`. The trainer loader
  (`train_cpe_distill.read_manifest`, read on dgx2) deduplicates by filename,
  first occurrence wins — so the trainer-effective DE slice is the 484 unique
  rows, exactly what SEQQDEREPLAY-S23's config recorded (`replay_rows_by_language.de = 484`,
  `replay_rows = 2583`). The builder preserves all source lines verbatim per the
  fixed design ("all rows of replay_mixed") and the receipt records the
  duplicates; no effective-set change results.
- **Cap analysis:** with `--max-replay-rows 3000` (SEQQ/PTACQ form), trainer
  order is read→dedupe-by-filename→language filter→sort by `sha256(filename)`→
  truncate (`acquire3.py` read on dgx2). Unique output rows 2,825 < 3,000, so
  the cap is **non-binding** and no ES row can be truncated away. **EXPECTED**
  (code-derived, not measured for this arm): `replay_rows = 2824` (SEQQ 2583 +
  ES 241; the single SEQQ PV prompt-drop should recur, ES has no singleton
  speakers) and PT `donor_rows = 194` (196 − 2 singleton-speaker rows
  `pt-10670`, `pt-3427` — exactly PTACQ-S11's recorded 194 / `dropped_prompt [2,…]`).
  Verify both in `SEQSTEP3-S23/train/config.json` after TRAIN before trusting evals.
- **Audio existence (MEASURED):** all 241 ES and 196 PT referenced audio files
  exist on dgx2; 0 missing.

## 3. Entry drafts: `SEQSTEP3_ENTRIES_DRAFT.json` (9 entries, sha `2e6eab49…`)

Field-for-field clones of `reviews/20261215_research/SEQQDEREPLAY23_ENTRIES_20261217.json`
(verified identical to the live SEQQ entries in the dgx2 queue), with only the
design changes applied:

- **TRAIN** `SA-E1-DGX2-SEQSTEP3S23-TRAIN`, arm `SEQSTEP3-S23`, parent §1,
  `UPB_GATE_STAGE=VELDIST8`, `UPB_REPLAY_MANIFEST=…/staging-step3/replay_dees.jsonl`,
  PT donor env quintet from §1, `--replay-languages en,it,hi,xh,yo,sw,cs,de,es
  --max-donor-rows 100000 --max-replay-rows 3000 --donor-share 0.25
  --flow-batch-multiplier 4 --seed 23 --twin-weight 0 --parent-weights ema
  --steps 500 --save-every 500 --no-initial-save --anchor-vel-weight 1.0
  --anchor-vel-null-prob 0.0 --anchor-eos-weight 0.01 --anchor-z-weight 0`.
  (Explicit `--anchor-z-weight 0` equals the trainer default 0.0, `acquire3.py:122`.)
  Expect: `SEQSTEP3-S23/train/results.json` COMPLETE + exactly 1 checkpoint.
- **GEN+SCORE ×4** (all EMA, rev `e58f996`, checkpoint
  `SEQSTEP3-S23/train/checkpoint_000500.pt`):
  DE500 arm `SEQSTEP3-S23DE-EMA` panel `de500` → `gen_de500`, manifest de_dose;
  ES500 arm `SEQSTEP3-S23ES-EMA` panel `es500` → `gen_es500`, manifest es_dose;
  PT500 arm `SEQSTEP3-S23PT-EMA` panel `pt500` → **`gen_pt500`**, manifest pt_dose;
  PV500 arm `SEQSTEP3-S23PV500-EMA` (`preserve`) → `gen_pv`.
  Expect paths corrected throughout (`gen_de500/gen_es500/gen_pt500/gen_pv`);
  note the repo PTACQ drafts carry a `gen_fr500e` expect-path bug for PT panels —
  **not** inherited here. DE/ES/PT audio expect = 100 (verified 100-row panels).
- **Depends (template-consistent):** SCORE entries depend on their GEN with
  `allow_dependency_status: PASS`; GEN entries carry no `depends` (FIFO queue
  order after TRAIN + `expect.parent.status COMPLETE`) — identical to every
  live SEQ* chain in the dgx2 queue (verified). If the coordinator prefers
  explicit GEN→TRAIN depends, that is a deliberate deviation to record at
  queue time, not a silent edit.
- **Budgets (template-inherited quirk, flagged):** `gpu_h` fields sum to 1.65
  (TRAIN 0.6 + GEN 0.3/0.3/0.3/0.15 + SCORE 0), while command
  `UPB_STAGE_ESTIMATE_H` values sum to 2.35 (TRAIN 1.3 …). Both copied verbatim
  from the SEQQ template; the runtime budget guard uses the stage estimate.
  Timeouts 14400/7200/3600 as template. All `status: PENDING`.

## 4. Preflight (MEASURED)

Fresh snapshot: copy of live `~/upb-runtime/queues/standalone.json` taken
2026-12-18T00:09Z on dgx2 — 925 entries (PASS 652, FAILED 98, BLOCKED 131,
INCONCLUSIVE 41, SKIPPED 2, HELD 1; PENDING 0, RUNNING 0), sha256
`af0f643276240c8a0295e83ea2b3a086dfa0fd8396ada8e853c49999efe727b8` (identical for
`worker/standalone/queue.json`; no `SEQSTEP3` ids present). Command (on dgx2):

```
~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py \
  ~/upb-runtime/staging-step3/SEQSTEP3_ENTRIES_DRAFT.json \
  --queue ~/upb-runtime/staging-step3/queue_snapshot.json --home /home/gabriele
```

Verbatim stdout (also in `preflight_output.json`, sha `f9508695…`, exit 0):

```json
{
 "ok": true,
 "errors": [],
 "warnings": [],
 "checked": 9
}
```

Run on dgx2 with `--home /home/gabriele`, so panel manifests resolved (filename
uniqueness actually checked, unlike a local run). **Negative control:** a mutant
copy with PT SCORE path `gen_pt500→gen_pt999` correctly failed
(`ok:false`, `gen_score_correspondence`, exit 1); mutant deleted. After all
preflight work the live queue SHA was still `af0f6432…` — **nothing enqueued**.

## 5. NOT verified / residual risks

1. **No training or generation executed.** Trainer-effective counts
   (`replay_rows=2824`, `donor_rows=194` EXPECTED in §2), gate passage,
   budget-guard passage, and all scientific outcomes (PT acquisition; DE/ES/PV
   retention under the corrected λ=1.0 recipe) are **NOT VERIFIED** — that is
   what the queued screen measures.
2. PT donor values are measured from the **dgx2 PTACQ-S11 config.json** (§1);
   if the coordinator's review instead anchors on a different PTACQ revision,
   re-check before queueing (values would need re-verification, not assumption).
3. Budget/disk re-read at queue time is the coordinator's step (§6); prep-time
   disk was 443 GB free. Symmetric dgx (worker-1) deployment was **not**
   assessed — this prep is dgx2-only per the design (SEQQ precedent).
4. PV `gen_pv` expect carries no audio-count stage (template form); PV panel
   cardinality is internal to `run.sh preserve`.
5. The 240 duplicated DE rows are inherited verbatim (§2). Any future "cleanup"
   changes the manifest hash and invalidates this receipt — rebuild + re-preflight
   instead of editing in place.

## 6. Exact queueing sequence for the coordinator

```bash
# 0) Integrity + freshness re-check on dgx2 (read-only; expect the shas in §1/§2/§3)
ssh dgx2 'date -u; sha256sum ~/upb-runtime/exp/nc1/SEQQDEREPLAY-S23/train/checkpoint_000500.pt ~/upb-runtime/staging-step3/replay_dees.jsonl ~/upb-runtime/staging-step3/SEQSTEP3_ENTRIES_DRAFT.json; df -h ~ | tail -1'
#    expect: 3f60f352…  b415a6e4…  2e6eab49… ; confirm ≥100 GB free; re-read budget guard (docs/dgx.md)

# 1) Fresh snapshot + preflight (must print ok:true and exit 0; add_entries re-checks anyway)
ssh dgx2 'cp ~/upb-runtime/queues/standalone.json ~/upb-runtime/staging-step3/queue_snapshot.json && ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py ~/upb-runtime/staging-step3/SEQSTEP3_ENTRIES_DRAFT.json --queue ~/upb-runtime/staging-step3/queue_snapshot.json --home /home/gabriele'

# 2) Enqueue (backs up queue as .bak-<UTC>, fails closed on duplicate ids / preflight errors)
ssh dgx2 '~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/add_entries.py ~/upb-runtime/staging-step3/SEQSTEP3_ENTRIES_DRAFT.json ~/upb-runtime/queues/standalone.json'

# 3) Verify the 9 PENDING ids appended in order, then let the worker run TRAIN first
ssh dgx2 "grep -o 'SA-E1-DGX2-SEQSTEP3S23-[A-Z0-9-]*' ~/upb-runtime/queues/standalone.json | sort -u"
#    After TRAIN PASS, read ~/upb-runtime/exp/nc1/SEQSTEP3-S23/train/config.json:
#    replay_manifest must be the staging manifest; donor_rows/replay_rows vs §2 EXPECTED.
```

Staging contents on dgx2 (`~/upb-runtime/staging-step3/`): `build_replay_dees.py`,
`replay_dees.jsonl`, `replay_dees.receipt.json`, `SEQSTEP3_ENTRIES_DRAFT.json`,
`preflight_output.json`. This directory holds local copies of the builder, the
receipt, the entry draft, and the preflight output. Nothing was committed.
