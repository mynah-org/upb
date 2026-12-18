# TRIM × corrected-replay step-2 screen (SEQTRIM-S11) — preparation report

**Verdict: BLOCKED — two of the four design inputs do not exist on either worker.**
Nothing was queued, no GPU work was run, no worker files were created outside
`/tmp` scratch (removed afterwards), and no file outside this directory was
edited. The entry draft in this directory is ready to use **after** the two
trimmed manifests are built (§7); queueing it as-is would fail closed at the
donor guard.

- Worker checked: `dgx` (spark-950f, worker 1), 2026-12-18T03:36–03:39Z;
  `dgx2` read-only cross-check for trimmed-manifest absence / symmetry.
- Evidence classes: **MEASURED** = read/hashed/counted on the worker in this
  prep (jsonl counts and the existence test via `$STAGE/cpu.sh`; sha256 via
  `sha256sum`; `config.json` fields read over ssh). **INFERENCE** = code-read
  consequences. Everything else is listed under NOT verified (§8).

## 1. Design as fixed (coordinator) and where it sits

Step-2 screen (DE→ES): parent `DEACQ-S11` EMA @500 → ES acquisition with the
exact SEQQDEREPLAY recipe (λ_vel=1.0, anchor_eos 0.01, vel-null 0, z 0,
donor-share 0.25, seed 11, 500 steps, gate stage `VELDIST8`) plus the §46
correction `--replay-languages en,it,hi,xh,yo,sw,cs,de`, except that **both**
the ES donor and the seqrep replay are the §44-trimmed versions (target-end
trim at speech_bounds energy-end +0.15 s; rows with trail <0.1 s verbatim;
`docs/SUPERVISED_TRACK.md` §44). Context: §46/§47 corrected replay eliminated
the DE retention loss at step 2 but PV caps valid-only 5 (s11) failed §37
(§49); §51 tests λ=2 at step 3. This screen instead asks whether §44 target-end
trimming fixes the step-2 caps clause under the corrected replay.

## 2. Critical input checks (task §CRITICAL CHECKS) — MEASURED on dgx

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Trimmed replay = seqrep-derived, contains DE rows | **FAIL — BLOCKED** | No seqrep-trimmed manifest exists on dgx or dgx2 (`find` for `*seqrep*trim*`, `*trim*seqrep*`, `*es*trim*.jsonl` under `~/upb-runtime/exp`: no hits). The only trimmed replay is `exp/s1/pooltrim/replay_trim.jsonl` (sha `b63c221e…`, 3000 rows: cs 664, en 605, hi 506, it 667, sw 558 — **zero de, zero xh, zero yo**). TRIM-S11's own config confirms effective `replay_rows_by_language` {cs 664, en 605, hi 506, it 666, sw 558} = 2999, `replay_languages=en,it,hi,xh,yo,sw,cs`. |
| 2 | Trimmed donor = ES R1 trimmed (not FR) | **FAIL — BLOCKED** | No ES trimmed manifest exists on either worker (`exp/s1/` on both contains only `frtrim_dose/` and `pooltrim/` as trim outputs). The only trimmed donor is `frtrim_dose/train.jsonl` (sha `a4856fba…`, 722 rows, all fr; TRIM-S11 config `donor_language=fr`). The only ES donor is the **untrimmed** `es_dose/R1.jsonl` (sha `849d1c47…`, 241 rows, all es, all audio paths under `mls_esv/audio`). |
| 3 | `run_train.sh` honours `UPB_REPLAY_MANIFEST` (sha `84dcd9bf…`) | PASS | dgx `~/upb/standalone/run_train.sh` sha256 `84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6` — identical to the repo file and to dgx2. Line 42: `REPLAY=${UPB_REPLAY_MANIFEST:-$UPB_STAGE/data/r9pool7s/train.jsonl}`. `experiments/nc1/run.sh` (sha `6b1915d1…`, identical local/dgx) invokes it via `$S` = `../../standalone`. |
| 4 | Parent path in draft exists on dgx (exact string) | PASS | Extracted on dgx from the draft TRAIN command (`$STAGE/cpu.sh`): `/home/gabriele/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt` → `os.path.exists = True`; sha256 `540bfcdb…` (5,021,308,145 bytes), identical to `parent.sha256` in SEQDEREPLAY-S11's config. The same test returns `False` for the draft's three proposed trimmed paths and `True` for `es_dose/dev.jsonl`. |

Machine-readable version: `input_verification.json` in this directory.

## 3. Manifests measured on dgx (sha256 + rows + languages, via cpu.sh counts)

| Manifest | sha256 (prefix) | Rows | Languages | Audio dirs (trimmed copies vs verbatim) |
|---|---|---|---|---|
| `exp/s1/pooltrim/replay_trim.jsonl` | `b63c221e…` | 3000 | cs 664, en 605, hi 506, it 667, sw 558 | `pooltrim/audio` 1925, `r9pool7/wav/target` 848, `mls23clean/wav/target` 196, `mls_itv/audio` 31; missing audio 0 |
| `exp/s1/frtrim_dose/train.jsonl` | `a4856fba…` | 722 | fr 722 | `frtrim_dose/audio` 489, `mls_frv/audio` 233; missing 0 |
| `exp/s1/frtrim_dose/dev.jsonl` | `89beaaf0…` | 22 | fr 22 | all `mls_frv/audio` (dev **untrimmed** — frtrim precedent); missing 0 |
| `exp/s1/es_dose/R1.jsonl` (untrimmed ES donor) | `849d1c47…` | 241 | es 241 | all `mls_esv/audio`; missing 0 |
| `exp/s1/es_dose/dev.jsonl` | `6b0a999e…` | 18 | es 18 | missing 0 |
| `exp/s1/seqrep_replay/replay_mixed.jsonl` (untrimmed seqrep) | `ebbbd45f…` | 2824 | cs 340, **de 724**, en 327, hi 284, it 374, sw 360, xh 70, yo 345 | `r9pool7/wav/target` 1641, `mls_dev/audio` 724, `mls23clean/wav/target` 373, `mls_itv/audio` 86; missing 0 |
| `exp/s1/de_dose/eval_manifest.jsonl` | — | 100 | de 100 | (eval panel for gen_de500) |
| `exp/s1/es_dose/eval_manifest.jsonl` | — | 100 | es 100 | (eval panel for gen_es500) |

Precedent warning on trainer-effective counts: in SEQDEREPLAY-S11's config the
seqrep manifest's 2824 rows became `replay_rows=2583` (de 724→484, it 374→373),
and pooltrim's 3000 became 2999 in TRIM-S11. Manifest rows ≠ trainer rows; the
cause was **not** investigated here. Expected effective counts for a trimmed
seqrep build are therefore **not asserted** — they must be read from the
train config after the run (and `de > 0` in `replay_rows_by_language` is the
acceptance check that the §46 correction survived trimming).

## 4. What the §44 TRIM arm actually was (train configs, MEASURED)

- **TRIM-S11 (dgx):** donor `frtrim_dose/train.jsonl` (fr, trimmed, 722 rows),
  replay `pooltrim/replay_trim.jsonl` (trimmed r9pool stride subset, no de/xh/yo),
  parent W2-HYBRID@8000 EMA, seed 11, 500 steps, anchors off. So §44 trimmed
  an **FR** donor on a **PV-only** replay — neither half is the input this
  screen needs.
- **TRIM-S23 (dgx2):** donor trimmed FR as intended, but its config records
  `replay_manifest = …/data/r9pool7s/train.jsonl` (sha `44005561…`, untrimmed),
  not the `pooltrim/replay_trim.jsonl` its entry named — the pre-fix dgx2
  `run_train.sh` hard-coding (SEQ46-02, §47; now fixed, check 3 above). The
  s11/s23 TRIM replay halves therefore differed in fact, not only by seed.
  (Recorded here as measured config evidence; §47's retrospective scope lists
  SEQDIST-S23/SEQZ1 — whether TRIM-S23 belongs in that scope is the
  coordinator's ledger call, not made here.)

## 5. Rejected substitutions (why "just use what exists" breaks the design)

| Substitution | Why rejected |
|---|---|
| `pooltrim/replay_trim.jsonl` as replay | Contains zero de (and zero xh/yo) rows. With `--replay-languages …,de` the DE slice would still contribute nothing to replay or velocity anchoring — i.e. it silently reinstates the SEQ46-01 defect and un-tests the §46 correction. Measured counts in §2/§3. |
| `frtrim_dose/train.jsonl` as donor | French, not Spanish: this would be an FR acquisition on a DEACQ parent, not the DE→ES step-2 screen. Wrong language, wrong contrast. |
| Untrimmed `es_dose/R1.jsonl` + `seqrep_replay/replay_mixed.jsonl` | Bit-for-bit the already-measured SEQQDEREPLAY screen (same parent/seed/recipe). Running it again measures nothing about trimming. |
| Trim donor only / replay only | A different (also legitimate) single-variable screen, but not the fixed design; would need the coordinator to re-issue the design, not a prep-side substitution. |

## 6. Entry draft (prepared, NOT queued)

- File: `SEQTRIM_ENTRIES_DRAFT_BLOCKED.json` (sha256 `3c486fc9…`), builder
  `make_draft.py` in this directory. 7 entries: TRAIN, DE500 GEN+SCORE,
  E500 GEN+SCORE (template's id spelling, kept verbatim), PV500 GEN+SCORE.
- **Template identification:** no `*DEREPLAY_ENTRIES_20261218.json` exists in
  `reviews/20261215_research/`. The λ_vel=1.0 s11 template is
  `SEQDEREPLAY_ENTRIES_20261217.json` (arm dir on dgx: `SEQDEREPLAY-S11`;
  `SEQQDEREPLAY2_*` is λ=2 s11, `SEQQDEREPLAY23_*` is λ=1 s23). Naming drift
  SEQQ-vs-SEQ noted, not propagated.
- Changes vs template (diff-checked programmatically — draft == template
  modulo exactly these): `SEQDEREPLAY → SEQTRIM` everywhere (arm
  `SEQTRIM-S11`, ids `SA-E1-DGX-SEQTRIM11-*`, output dirs
  `exp/nc1/SEQTRIM-S11*/`), plus in TRAIN only the three env swaps to the
  **proposed** build outputs: `UPB_REPLAY_MANIFEST=…/exp/s1/seqrep_trim/replay_trim.jsonl`,
  `UPB_DONOR_MANIFEST=…/exp/s1/estrim_dose/R1.jsonl`,
  `UPB_DONOR_RECEIPT=…/exp/s1/estrim_dose/R1.receipt.json`.
  `UPB_DONOR_DEV_MANIFEST` keeps `es_dose/dev.jsonl` (frtrim precedent: dev
  rows untrimmed; the build receipt must then carry its sha `6b0a999e…` as
  `dev_manifest_sha256`, or the coordinator chooses a trimmed dev and the
  draft changes accordingly).
- Unchanged, verified against the fixed design: gate `UPB_GATE_STAGE=VELDIST8`,
  `--replay-languages en,it,hi,xh,yo,sw,cs,de`, `--donor-share 0.25`,
  `--seed 11`, `--steps 500 --save-every 500`, `--anchor-vel-weight 1.0
  --anchor-vel-null-prob 0.0 --anchor-eos-weight 0.01` (z stays at the
  template default 0, as in SEQDEREPLAY-S11's config `anchor_z_weight=0.0`),
  parent `DEACQ-S11/train/checkpoint_000500.pt --parent-weights ema`.
- Expects kept from template: TRAIN producer + 1 checkpoint; DE gen
  `gen_de500` (100 wav), ES gen `gen_es500` (100 wav), PV gen `gen_pv`
  (producer only, template form); SCORE entries depend on their GEN,
  `allow_dependency_status: PASS`. Budgets template-inherited: `gpu_h` sum
  1.35, `UPB_STAGE_ESTIMATE_H` sum 2.05, timeouts 14400/7200/3600.

## 7. Preflight (MEASURED) — and its limit

Fresh dgx queue snapshot taken 2026-12-18T03:37:57Z to `/tmp` scratch:
856 entries (PASS 560, FAILED 95, BLOCKED 136, INCONCLUSIVE 55, SKIPPED 10;
PENDING 0, RUNNING 0), sha256 `f6d28592…`, no `SEQTRIM` ids present.
`entry_preflight.py` (sha `4b131e1b…`, identical local/dgx/dgx2) run on dgx
via cpu.sh with `--queue <snapshot> --home /home/gabriele`. Verbatim stdout
(also `preflight_output.json`, sha `434756e2…`, exit 0):

```json
{
 "ok": true,
 "errors": [],
 "warnings": [],
 "checked": 7
}
```

**Limit (load-bearing):** `entry_preflight.py` does not check existence of
train donor/replay/parent inputs (code-read, `experiments/nc1/entry_preflight.py`).
`ok:true` here is structural only. The separate exact-string existence test
(§2, check 4) shows the three proposed trimmed paths missing; INFERENCE from
`standalone/guards.sh:71-99`: queued as-is, TRAIN would be refused at the
donor guard (missing receipt/manifest → exit 4) before any training. After
the build, existence must be re-tested and preflight re-run before queueing.
Live queue sha after all prep work: still `f6d28592…` — nothing enqueued;
dgx `/tmp/trimprep_20261218/` scratch removed and verified gone.

## 8. What build fixes the blocker (cost) + NOT verified

**Build (CPU-only, 0 GPU-h), following the §44/frtrim precedent exactly:**

1. Trimmed ES donor from `es_dose/R1.jsonl` (241 rows): per row, trim target
   audio at speech_bounds energy-end +0.15 s (rows trail <0.1 s keep their
   original audio path verbatim); trimmed rows get new FLACs in
   `estrim_dose/audio/` and updated `audio`/`duration`; all other fields
   preserved. Receipt `estrim_dose/R1.receipt.json` in frtrim form
   (`manifest_sha256`, `source`, `licence` CC BY 4.0, `licence_status:
   RECORDED`, `language: es`, `dev_manifest_sha256` covering whichever dev
   manifest the draft then names) — the donor guard refuses anything else.
2. Trimmed seqrep replay from `seqrep_replay/replay_mixed.jsonl` (2824 rows,
   all 8 languages incl. de 724 / xh 70 / yo 345): same rule, output
   `seqrep_trim/replay_trim.jsonl` + `seqrep_trim/audio/`. Row count and
   language counts must be **unchanged** vs source (trimming changes audio,
   not selection); that equality is the build's primary acceptance test,
   plus 100% audio existence and trail<0.1-verbatim checks.
3. Builder: **none found** in the repo or in dgx `~/upb/{experiments,scripts,reviews}`
   (grep for `pooltrim|frtrim_dose` empty; frtrim receipt says only
   "night-5 trim build (CPU deterministic)"). The fix therefore includes
   (re)writing the builder on STIT `speech_bounds`, deterministic, run via
   `$STAGE/cpu.sh` on dgx, with the tests above. Scale: 3065 source audio
   files; precedent output sizes pooltrim 187 MB/1925 FLACs, frtrim 109 MB/
   489 FLACs, so disk ≪1 GB (dgx free was 406 GB at prep). CPU wall-time is
   **NOT MEASURED** (no builder/timing survives) — do not budget it from this
   report beyond "same order as the night-5 build".
4. Then: re-run the §2 existence test (all True), re-run preflight vs a fresh
   snapshot, re-read budget guard + `VELDIST8` ledger gate passage
   (coordinator steps at queue time), enqueue via `add_entries.py`, and after
   TRAIN read `config.json` to confirm `replay_rows_by_language` contains
   `de` before interpreting any readout. Screen cost if queued: template
   gpu_h 1.35 (stage estimates 2.05).

**NOT verified:**

- No training, generation, scoring, smoke, budget-guard or ledger-gate run
  was executed; trainer-effective counts, gate passage and all scientific
  outcomes (TRIM effect on step-2 PV caps under corrected replay) are
  unmeasured — that is what the screen would measure.
- Why seqrep manifest rows (2824, de 724) became trainer rows (2583, de 484)
  in SEQDEREPLAY-S11 — not investigated; only the discrepancy is recorded.
- The proposed output paths (`seqrep_trim/`, `estrim_dose/`) are this prep's
  proposal, chosen to mirror `pooltrim/`/`frtrim_dose/` naming; they are not
  an existing or coordinator-approved convention.
- Whether the ES dev manifest in a trimmed build should be trimmed or reused
  untrimmed (frtrim precedent says untrimmed, but that precedent is one
  observation, and the receipt must match whichever is chosen).
- dgx2 beyond the symmetry/absence cross-checks in §2/§4 (no dgx2 counts run;
  the dgx2 `pooltrim`/`frtrim_dose` shas were verified identical to dgx).
- Budget headroom at queue time (guard not re-read in this prep; STATE.md
  night-6 close records ≈161/380 GPU-h used).

## Files in this directory

- `REPORT.md` — this report (input verification table in §2, builds in §8).
- `input_verification.json` — machine-readable checks, manifests, configs.
- `SEQTRIM_ENTRIES_DRAFT_BLOCKED.json` — cloned draft (DO NOT QUEUE until §8 build exists).
- `preflight_output.json` — verbatim preflight stdout (exit 0; caveat §7).
- `make_draft.py` — the exact token/env transformation, diff-checked.
