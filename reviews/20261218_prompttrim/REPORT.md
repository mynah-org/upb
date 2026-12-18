# Trimmed-eval-prompt PV panel + draft entries — Neon #11 Stage-1 falsifier (CPU prep, NOT queued)

Date: 2026-12-18 (dgx clock 22:25–22:39 UTC during the build). Worker: `dgx` only.
Status: **DRAFT — nothing queued, no GPU run, no `add_entries`.** All worker writes were
confined to `~/upb-runtime/staging-prompttrim/`.

## TL;DR for the coordinator — read the caveat before queueing

The panel and the four draft entries are built and preflight-clean. **But the panel as
specified has almost no discriminating power at the generation input**, for two measured
reasons (detail in §3):

1. In the preserve-94 subset, only **9/94 prompts trim at all** (trail > 0.15 s), and only
   **1/94 changes the waveform that the evaluator actually encodes** — by 0.01 s
   (`yo__17936430285640919322`, trail 0.16 → 0.15 s). The 8 trimmed Italian speaker-mate
   prompts are 10–12 s files; the evaluator encodes only the first 5.0 s
   (`voice_latents`), so their trails were never part of the generation input.
2. The full 202-row panel is the same: 22 rows trim, **1 row** has an encoded (≤5 s) saving.

So the drafted generations are expected to reproduce the original PV500 seed-11 records
for 93/94 rows (identical encoded prompt samples; latent-level identity not model-verified,
see §5). A caps drop under these entries therefore cannot, by itself, confirm H2a — at most
it is consistent with prompt-tail conditioning through that one row plus run-to-run numeric
noise. **Coordinator decision needed before queueing:** queue as a cheap confirmatory
reproduction (~0.3 GPU-h estimates), or redesign the falsifier panel (e.g. prompts whose
trail lies inside the first 5 s) — that redesign is outside this task's spec.

## 1. How PV500 prompts actually work (code evidence)

Chain: `experiments/nc1/run.sh preserve` → `standalone/run_generate.sh` → pinned evaluator
`eval_upb_native.py` (rev `0e369e6`, sha256 `e1108354…ed52f`, bundle
`eval_0e369e6…_upbn_e58f996…` on dgx; deployed `run.sh`/`run_generate.sh`/
`entry_preflight.py` hashes on dgx equal the local repo files — `6b1915d1…`, `b3ecc703…`,
`c69486cf…`).

- **preserve hardcodes the panel**: `run.sh:70-72` assigns
  `PAN="$UPB_STAGE/regression/upb_native_r9/panels/panel_test8.jsonl"` (local assignment —
  an env `PAN` would be overwritten), pins it by sha256 `c1d64f18…` (verified on dgx), and
  calls the generator with `--languages= --per-language 12 --seed 29 --min-seconds 1.5
  --max-seconds 14`. There is no panel-override parameter.
- **Seeds**: `run_generate.sh:121` always passes `--seed 11`; evaluator `--seed` is append,
  so preserve generates seeds **[11, 29]**. CFG is `run.sh`'s `CFG=2`.
- **Prompt selection** (pinned evaluator `select_prompt`/`assign_prompts`, identical in
  repo `scripts/eval_upb_native.py`): the voice prompt is `row["prompt_audio"]` **as-is**.
  There is **no evaluator-side slicing** by `split.prompt_s`/`words_prompt`/offsets — those
  fields are only checked for non-overlap on `self_prompt` rows. The prompt *files* in the
  panel are pre-cut slices (`…/wav/prompt/<filename>.wav` vs target `…/wav/target/…`).
- **Rows without `prompt_audio`** (28/202 in panel_test8) get a deterministic
  **speaker_mate** from the whole-manifest pool: same (language, speaker), different
  recording + IPA, sorted by filename, index `sha256(filename) % len(mates)` — and the
  mate's **`audio`** (a target slice) is the prompt. Trimming only `prompt_audio` files
  would leave these 12/94 preserve rows untrimmed; the builder therefore trims the
  *effective* prompt per row (§2).
- **Row selection** (`choose_rows`): preserve's parameters pick 12/language within
  1.5–14 s, ordered by `sha256(filename)` → **94 rows** (rw has only 10), policies
  `self_split` 82 + `speaker_mate` 12, 0 skipped (matches both original PV500
  `results.json` contracts on dgx).
- **Encoding window**: `PhonemeBatchTTS.voice_latents` (`hybrid/tts/phonemes/batch.py:211`,
  read on dgx) encodes `wav[..., :int(voice_sec*sr)]` with evaluator default
  `--voice-sec 5.0` (original PV500 `effective_config.voice_sec = 5.0`). Prompt content
  beyond 5 s never reaches the model.
- Panel_test8 on dgx: 202 rows (cs 23, en 30, hi 30, it 28, rw 10, sw 21, xh 30, yo 30);
  174 with `prompt_audio`+`self_prompt`+`split`, 28 without; sha256 `c1d64f18…f3711`.

## 2. Builder and outputs (dgx `~/upb-runtime/staging-prompttrim/`)

Builder: `build_prompttrim_panel.py` (copy in this directory, sha256 `7e61111e…1f95b0`;
deployed copy identical). It replicates the pinned evaluator's clean logic exactly
(unit-checked against repo `eval_upb_native.py` on synthetic rows), then:

- measures each **unique effective prompt source** (198) with `stit.audio.analyze`
  (`speech_end_est`, 20 ms frames, −35 dB floor — the estimator
  `experiments/r9/build_trim_manifests.py` uses; **not** `stit.speech_bounds`, despite the
  task shorthand — that builder's docstring documents the measured disagreement);
- applies `decide()` **imported from** `build_trim_manifests.py` (dgx copy used:
  `~/upb-runtime/staging-trim4/build_trim_manifests.py`, sha256 `6d9e459d…f7a`, identical to
  the repo file — the dgx checkout at `~/upb/experiments/r9/` does not carry this file);
- parameters: `pad_s=0.15`, **`min_saving_s=0.0`** (deviation from the training-trim
  precedent default 0.10, stated plainly: the Neon spec is "≤0.15 s trail", the cut point
  `speech_end_est + 0.15` is unchanged, and the receipt counts rows the precedent default
  would have left verbatim: **3 rows in 202, 1 in 94**). No-speech rows: **0**.
- writes staging prompt WAVs (`prompt_audio/{index:04d}__{stem}.wav`, PCM_16 slices for
  trimmed, byte copies for verbatim; naming by first appearance in panel order);
- rewrites only `prompt_audio` in output rows. For former speaker_mate rows the effective
  prompt becomes explicit, so the evaluator policy label changes
  `speaker_mate → explicit_independent` (same mate recording, trimmed); target `audio`,
  `duration`, IPA, language, speaker, `split` are asserted unchanged.

Run (dgx, via `$STAGE/cpu.sh`, CPU-only):

```
~/fable-upb-staging/cpu.sh ~/upb-runtime/staging-prompttrim/build_prompttrim_panel.py \
  --trim-builder ~/upb-runtime/staging-trim4/build_trim_manifests.py \
  --input-manifest ~/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl \
  --output-manifest ~/upb-runtime/staging-prompttrim/panel_test8_prompttrim.jsonl \
  --subset-manifest ~/upb-runtime/staging-prompttrim/panel_pvtrim94.jsonl \
  --prompt-dir ~/upb-runtime/staging-prompttrim/prompt_audio \
  --receipt ~/upb-runtime/staging-prompttrim/prompttrim.receipt.json
```

| Output (dgx `~/upb-runtime/staging-prompttrim/`) | sha256 | Contents |
|---|---|---|
| `panel_test8_prompttrim.jsonl` | `c0884a39…d6aeb` | all **202** rows, original order/IPA, prompt_audio → staging |
| `panel_pvtrim94.jsonl` | `6e16b0ef…2666` | preserve-chosen **94** rows (original order) — the entry panel (§4) |
| `prompt_audio/` (198 files) | per-file in receipt | 19 trimmed (22 rows) + 179 verbatim copies (180 rows) |
| `prompttrim.receipt.json` | `2b46e630…9f89f` | full per-row receipt (copy in this directory) |
| `build_repeat/` | see §3 | second deterministic build for verification |

## 3. Verification (measured)

Trail of the **effective prompt** (energy estimator above), per row:

| Panel | n | Before: median / P95 / % >0.25 s / max | After: median / P95 / % >0.25 s / % >0.15 s / max |
|---|---|---|---|
| all 202 | 202 | 0.008 / 0.380 / 9.4% (19) / 1.260 | 0.008 / 0.150 / **0%** / **0%** / 0.150 |
| preserve-94 | 94 | 0.008 / 0.354 / 8.5% (8) / 0.820 | 0.008 / 0.150 / **0%** / **0%** / 0.150 |

- **IDs/order/IPA unchanged**: builder asserts filename/IPA/language/speaker/audio/
  duration/self_prompt/split per row; row count 202 (subset 94). Prompt files exist for
  all 202 effective-prompt rows (0 rows without an effective prompt), hashes match receipt.
- **Evaluator simulation** (`verify_trimmed_panel.py`, pinned evaluator functions, output
  `verify_output.json`): preserve-params on original vs trimmed-202 choose identical
  filename sets (94); gen-params on trimmed-94 (`verify_trimmed_panel.py` output) choose
  exactly those 94, admissible 94, skipped {}, policies `self_split` 82 +
  `explicit_independent` 12, all prompt files exist and differ from targets.
- **Two-build determinism**: repeat build (`build_repeat/`) — all 198 prompt files
  byte-identical by sha256; manifests identical modulo the `prompt_audio` directory
  prefix (hence different whole-file hashes: repeat `a4eb628e…` / `b0c464e6…`).
- **Encoded (≤5 s) saving**: rows with `min(total,5) − min(target,5) > 0` = **1/202 and
  1/94**, the same row (`yo__17936430285640919322`, 2.92 s prompt, trail 0.16 s,
  saving 0.01 s). The other 8 trimmed preserve-94 rows are Italian speaker_mate prompts
  of 10.22–11.86 s (trails 0.27–0.82 s, cuts at 10.05–11.65 s) — encoded saving 0.0 s.
  16/94 preserve prompts exceed 5 s. Median prompt trail is already 0.008 s
  (self-split slices end at the word boundary), i.e. most eval prompts were never
  trail-heavy inside the encoded window.

## 4. Entry drafts (NOT queued — `PVTRIM2_ENTRIES_DRAFT_20261218.json`)

**Route:** `run.sh preserve` cannot take a panel override (§1), so the drafts use
**`run.sh gen`** mirroring the DE500 entries, with the pre-selected trimmed-94 panel.
Code evidence for exact matching: `run.sh gen` passes no evaluator filter args, so
`run_generate.sh` defaults apply (seed 11 only, cfg 2 from `run.sh`, lang-mode true,
unknown-language null, 0–30 s, per-language 100000, languages from
`UPB_GENERATE_LANGUAGES` — default `kab`, hence set explicitly to the 8 panel languages).
On the 94-row panel that selects exactly the preserve-94 set (§3 simulation). Using the
202-row panel with `gen` instead would generate all 202 admissible rows — a superset,
not matched to PV500; the 202-row trimmed panel is nevertheless built (§2) if the
coordinator prefers that route with a subset readout. Gen seed 11 is explicit in
`run_generate.sh:121`; adding `--seed 11` to an entry would duplicate it
(`entry_preflight` seed_unique) and is therefore omitted, as in DE500 entries.

| Entry id | Arm | Checkpoint (dgx, verified present) | Panel | Depends |
|---|---|---|---|---|
| `SA-E1-DGX-PVTRIM2-11-PV500TRIM-GEN` | `PVTRIM2-S11-EMA` → `gen_pvtrim` | `SEQSTEP3TRIM2-S11/train/checkpoint_000500.pt` (5,021,308,785 B; index sha `e283b78f…fa5b`) | `panel_pvtrim94.jsonl` | — |
| `SA-E1-DGX-PVTRIM2-11-PV500TRIM-SCORE` | (scorer) | — | `gen_pvtrim` via `preserve_score.sh …@…` | GEN-11 |
| `SA-E1-DGX-PVTRIM2-23-PV500TRIM-GEN` | `PVTRIM2-S23-EMA` → `gen_pvtrim` | `SEQSTEP3TRIM2-S23/train/checkpoint_000500.pt` (5,021,308,785 B; index sha `0f81d645…253`) | `panel_pvtrim94.jsonl` | — |
| `SA-E1-DGX-PVTRIM2-23-PV500TRIM-SCORE` | (scorer) | — | `gen_pvtrim` | GEN-23 |

Conventions mirrored from SEQSTEP3TRIM2 PV500/DE500 entries: `UPB_GEN_WEIGHTS=ema` with
`*-EMA` arms, `UPB_EVAL_UPBN_REV=e58f996` (+ trailing rev arg), score via
`preserve_score.sh ARM@GENPATH` (condition `upb_true_cfg2`), `expect`
producer+provenance+audio(count) / scored(nonempty×4), timeouts 7200/3600 s.
Estimates: GEN `gpu_h=0.15` each (original PV500: 188 records, evaluator 208/217 s,
queue window ≈3.7 min at the same 0.15 estimate; these are 94 records seed-11 only),
SCORE `gpu_h=0.0` (CPU) → **0.30 GPU-h total estimates**. Output dirs
`PVTRIM2-S{11,23}-EMA/` do not exist yet on dgx.

**Preflight** (dgx, deployed `entry_preflight.py`, fresh queue snapshot
`~/upb-runtime/queues/standalone.json` sha256 `60805747…ae5e9` at 2026-12-18T22:27:37Z,
910 entries): `{"ok": true, "errors": [], "warnings": [], "checked": 4}`, rc 0
(`preflight_dgx_raw.txt`). Exposure contract n/a (gen-only batch; no train entries).
Re-run preflight against the then-current queue at queue time.

## 5. NOT verified / open for the coordinator

- **No generation or scoring was run** (CPU-only prep by design). Caps/PER outcomes,
  evaluator acceptance of the trimmed WAVs (PCM_16, 16 kHz-class sources read via
  soundfile/`wave`), and score-stage behaviour are all unverified at runtime.
- **Latent-level identity not verified**: the "93/94 unchanged" expectation follows from
  identical first-5 s samples at code level; Mimi encoding was not executed here.
- **Caps definition**: on gen-seed-11 `hit_max_frames` records, the originals already show
  S11 0/94 and S23 1/94 (the S23 cap's prompt is verbatim, trail 0.02 s). If the Stage-1
  decision metric is the readout's Type-A "valid caps" over seeds 11+29, these
  seed-11-only entries do not measure it directly. Coordinator to confirm the metric
  before queueing (see TL;DR power caveat).
- **Estimator limits**: cuts use the energy `speech_end_est` (provisional at the
  0.10–0.30 s scale, per `build_trim_manifests.py`); `stit.speech_bounds` would cut
  differently. No listening check on trimmed prompts was performed.
- **Checkpoints not re-hashed** by this subagent: existence/size/index-sha verified;
  index hashes match the original PV500 provenance records on dgx.
- **dgx2 symmetry not done**: staging exists only on dgx (per tasking); entries are
  dgx-addressed (`SA-E1-DGX-…`, absolute dgx paths). Running on dgx2 would need the
  staging tree rebuilt/mirrored there and hashes rechecked.
- **Deployed-tree state**: hashes of the three launcher/preflight files match the repo,
  but the dgx checkout is dirty in other files (not touched here); re-verify at queue time.
- Builder's `--trim-builder` default points at the repo path; on dgx the staged
  `staging-trim4` copy (identical sha) must be passed explicitly, as in the command in §2.

## Deliverables in this directory

`REPORT.md` (this file) · `build_prompttrim_panel.py` · `prompttrim.receipt.json` ·
`PVTRIM2_ENTRIES_DRAFT_20261218.json` · `preflight_dgx_raw.txt` ·
`verify_trimmed_panel.py` + `verify_output.json` · `build1_stdout.json`, `build_repeat_stdout.json`.
Staged artifacts (manifests, 198 prompt WAVs, receipt, build_repeat) live on dgx at
`~/upb-runtime/staging-prompttrim/` (≈63 MB). Nothing was committed.
