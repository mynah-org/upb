# D1 three-regime codec calibration — sibilant pharyngealisation (`zˤ|z`, `sˤ|s`)

Date: 2026-12-16. Scope: preparation and CPU-only execution on the workers;
**no GPU job was enqueued, no worker queue was modified, and no source code
was changed.** Outputs of this note live in `reviews/20261216_codec_d1/`
(`REPORT.md`, `D1_CODEC_ROUNDTRIP_ENTRY_DRAFT.json`, `count_tokens.py`,
`real_real_reproduction_z_rest.json`).

## Verdict in one paragraph

The Real→Real leg exists and was **reproduced exactly** on dgx1 by CPU
(threshold/AUC/BA/pairs byte-identical to `reviews/20261212_nc1/calib2/z_rest.json`).
**No roundtripped Kabyle panel exists on either worker** — the only
`codec_ceiling.py` roundtrip found anywhere is a 4-row French smoke on dgx1 —
so Codec→Codec and Real→Codec are **NOT_MEASURED**, and the F5 tier today is
**INCONCLUSIVE** (a missing codec calibration fails closed in
`codec_ceiling.build_compare_report`, it is not QUOTABLE). The exact GPU
entry needed is drafted in `D1_CODEC_ROUNDTRIP_ENTRY_DRAFT.json`
(id `SA-D1-CODEC-KAB-ROUNDTRIP`, dgx2 standalone queue shape) and was
**not** enqueued.

## 1. What F5 requires (docs/SUPERVISED_TRACK.md §27.1, lines 1689–1695)

Three regimes on the same tokens: **Real→Real** (real-calibrated probe read
on real speech), **Real→Codec** (real-calibrated probe on roundtripped
speech), **Codec→Codec** (codec-calibrated, speaker-disjoint). The codec
path must be the exact inference Mimi path (continuous vs RVQ verified at
smoke). Gates: AUC ≥ 0.90, BA ≥ 0.85, target recall ≥ 0.80, twin FA ≤ 0.15
(ΔFA ≤ +0.05), ΔAUC ≥ −0.05, alignment coverage ≥ 95%. Tiers: `QUOTABLE`
(Real→Codec passes) / `CODEC_CALIBRATED` (only Codec→Codec) /
`CODEC_FRAGILE` (excluded from confirmatory gates).

These gates are implemented in `experiments/prosody/codec_ceiling.py`
(`build_compare_report`, lines 469–518):

- `codec_to_codec_gates_ok` = codec calibration `validated` **and**
  AUC ≥ 0.90 **and** BA ≥ 0.85 **and** no pair verdict `FAIL`
  (pair AUC drop ≤ `--auc-tolerance`, default 0.05).
- `QUOTABLE` additionally requires the cross (Real→Codec) operating point:
  recall ≥ 0.80, FA ≤ 0.15, ΔFA ≤ +0.05, coverage ≥ 0.95, AUC drop ≤ 0.05,
  BA delta ≥ −0.05.
- `CODEC_CALIBRATED_CROSS_UNMEASURED` if Codec→Codec passes but no
  `--apply-cross` output was supplied; `CODEC_FRAGILE` if Codec→Codec
  fails; `INCONCLUSIVE` if anything is missing/`not_tested`/unvalidated.

Trait's identity leg here is the validated one-vs-rest rule `z_vs_rest`
(`identity_calib.py`): positive symbol `z` vs best-of-rest, positive tokens
`z,zˤ`, negative tokens `s,sˤ`, pairs `z|s` and `zˤ|sˤ` read per pair
(`reviews/20261216_measurers/TRAIT_MEASURER_INVENTORY.md` §1, row 1). The
pharyngealisation *marking* probes (`zˤ|z`, `sˤ|s`, Kabyle L12) are a
separate leg and are **not** re-calibrated by this D1 pass; D1 covers the
identity/cross leg's codec condition, which is the leg whose own limits
string says "real recordings only (no codec condition)".

## 2. Tool inputs/outputs (verified against source and `--help`)

| stage | tool | inputs | outputs |
|---|---|---|---|
| roundtrip (GPU) | `experiments/prosody/codec_ceiling.py --manifest/--out-dir` | panel `.jsonl` rows with non-empty `audio`, `speaker`, and `ipa` or `language` (`row_skip_reason`); duplicates by `filename` dropped keeping first (`load_manifest_rows`) | `wav/<stem>.wav` per kept row, `roundtripped.jsonl` (all fields verbatim, `audio` rewritten, `codec_ceiling_source_audio` + `_sha256` added; double roundtrip refused), `receipt.json` (`upb-codec-ceiling-roundtrip/1`). Refuses to overwrite; no resume — rerun into a fresh `--out-dir`. |
| token export (CPU) | `runtime/probe/kab_probe_score.py RESULTS.json OUT.json --tokens-out` | `results.json` with `references` (`filename, language, ipa, audio`) and/or `records`; defaults `--probe-dir ~/fable-upb-staging/regression/kab_acq/probe_L12_neutral`, `--summary …/kab_acq/kab_calibration_summary.json`, `--plan ~/fable-upb-staging/run/kab1b/plan.json`, `--manifest kab_train+kab_eval` (all verified present on dgx2) | probe scores JSON + tokens export (`rec=file/spans/token`, `file` = wav basename, neutral alignment spans). |
| posterior extract (CPU) | `experiments/r9/next/identity_extract.py TOKENS.jsonl AUDIO_ROOT OUT.jsonl [--condition C] [--model NAME]` | tokens export + directory containing each `file` basename | per-token rows `{filename, file, condition, role, j, sym, max_post, max_post_floor, …}`; refuses overwrite; writes `.incomplete` and exits 4 if audio is missing. |
| calibrate (CPU, pure) | `experiments/r9/next/identity_calib.py calibrate OUT NAME POS_SYM NEG_SYM POS_TOK NEG_TOK PANEL REAL` (`--one-vs-rest` for this rule) | panel manifest(s) `filename→speaker`, extract rows filtered to `condition=="original"` or `role=="reference"`, deduped by `(filename, j)` | `upb-identity-calibration/2` JSON: `tokens{fit,report}`, `threshold`, `auc`, `balanced_accuracy`, `per_token_report_half`, `pairs`, `status` (`validated|rejected|not_tested`); gate ≥20 tokens/class/half, AUC ≥0.90, BA ≥0.85 (`MIN_PER_HALF, AUC_GATE, BA_GATE`, line 32). Refuses overwrite. |
| cross apply (CPU, pure) | `identity_calib.py apply OUT CAL.json SEG,… NAME=FILE [--one-vs-rest]` | a `validated` calibration with matching feature, extract file(s) | `upb-identity-apply/1` `{systems:{name:{segment:{tokens,read,judged_positive,share}}}}`; used by `--apply-cross` (exactly one system required). |
| compare (CPU, pure) | `codec_ceiling.py --compare REAL_CAL CODEC_CAL --out REPORT [--apply-cross APPLY.json] [--auc-tolerance 0.05]` | two calibration JSONs with identical contrast identity, real one `validated` | `upb-codec-ceiling-compare/1` report with headline/pair deltas, `verdict` (exit 0 PASS / 1 FAIL / 4 INCONCLUSIVE) and `tiers.tier`. |

Unit tests: `tests/test_codec_ceiling.py` covers the roundtrip orchestration
with injected fakes and all three tiers (`test_tiers_quotable_calibrated_fragile`);
the real codec path itself is worker-only (lazy torch import).

## 3. Panel manifest construction (exact)

The Real→Real receipt (`z_rest.json`) is reproduced **exactly** (see §5) by:

- speaker panels: `kab_zx2.jsonl` (146 rows) + `kab_sx2.jsonl` (58) +
  `kab_qx2.jsonl` (407) = 611 rows, **563 unique filenames, 264 speakers**
  (dgx2); the 48 duplicate filenames are identical in
  `audio`/`ipa`/`speaker`, and there are **0 missing audio files** on dgx2;
- extracts: `real.jsonl` (zx panel) + `sx_real.jsonl` + `qx_real.jsonl`
  from `~/fable-upb-staging/gap_cycle_20261211/runs/IDENTITY/` (**dgx1 only**;
  this directory does not exist on dgx2).

Panel paths differ per worker (same sha256, verified):

| panel | dgx2 (`ssh dgx2`) | dgx1 (`ssh dgx`) | sha256 |
|---|---|---|---|
| `kab_zx2.jsonl` | `~/upb-runtime/exp/nc1/panels/` | `~/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/` | `af8bad116b66e137b…36456` |
| `kab_sx2.jsonl` | `~/upb-runtime/exp/nc1/panels/` | `…/panels/acq_xz/` | `ef825d98b4f2d954…2741` |
| `kab_qx2.jsonl` | `~/upb-runtime/exp/nc1/panels/` | `~/upb-runtime/exp/nc1/panels/` | `3434da13f3d1803d…2c81` |

All 563 filenames are also rows of `kab_eval.jsonl` (1352 rows; sha256
`181f2da228537a89…ee9cd`, identical at
`~/fable-upb-staging/run/kab1/kab_eval.jsonl` and
`~/fable-upb-staging/regression/upb_native_r9/panels/acq/kab_eval.jsonl` on
dgx2), which is the manifest `kab_probe_score.py` uses by default for the
G2P flags — so flags are applied exactly as in the original calibration.

### Token counts per class and speaker half (identity_calib half = `sha256("identity-calib:"+speaker) % 2`)

**(a) Extract level — the counts the gate actually reads** (from the
reproduced calibration + a recount with `identity_calib.half/sym/load`):

| token | fit half (0) | report half (1) | ≥20? |
|---|---|---|---|
| `z` | 50 | 48 | ✓ |
| `zˤ` | 76 | 74 | ✓ |
| `s` | 234 | 232 | ✓ |
| `sˤ` | 34 | **23** | ✓ (binding margin) |

Aggregates: fit pos 126 / neg 268; report pos 122 / neg 255;
`tokens_without_speaker` = 0.

**(b) Manifest IPA level** (`count_tokens.py` in this directory, run on
dgx2 via `~/fable-upb-staging/cpu.sh`; segmentation by
`upbn.phonetics_v2.segment_utterance`, `ː` stripped as in
`identity_calib.sym`). `kab_eval.jsonl` (288 speakers, 157/131 per half):
`z` 135/112, `zˤ` 77/74, `s` 617/565, `sˤ` 35/25 — all ≥20 per half.
Design panels alone do **not** suffice: `kab_zx2` has `sˤ` 4/0 and `z`
11/13; `kab_sx2` has `zˤ` 3/0; `kab_qx2` has `sˤ` 11/8. The three-panel
union is required, matching the original calibration's construction.

**(c) Probe-token level** (`~/fable-upb-staging/regression/kab_acq/probe_L12_neutral/tokens_*.jsonl`,
the kab_probe calibration exports): `tokens_zˤ_z.jsonl` — `zˤ` 76/74,
`z` 126/104; `tokens_sˤ_s.jsonl` — `sˤ` 34/23, `s` 596/544 (half0/half1).
All ≥20 per half.

Note (a) ≠ (b): the extract universe is the probe-export tokens of the
three design panels, not every IPA occurrence in `kab_eval`; counts drop
(e.g. report-half `z` 48 vs manifest 112). D1 must therefore reuse
construction (a) — same panels, same extract chain — not `kab_eval` alone.

## 4. The three regimes' commands (all flag-verified)

Working paths below are for **dgx2** (draft entry worker), except Real→Real
which was reproduced on dgx1 where the IDENTITY extracts live (§5). All
CPU Python on a worker goes through `~/fable-upb-staging/cpu.sh`
(`CUDA_VISIBLE_DEVICES=""`, memory-capped, pinned venv python).

```bash
# --- Real->Real (already validated; reproduction command, dgx1) ---
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py --one-vs-rest \
  calibrate REAL_CAL.json z_vs_rest z s "z,zˤ" "s,sˤ" \
  "$P1/kab_zx2.jsonl,$P1/kab_sx2.jsonl,$P2/kab_qx2.jsonl" \
  "$I/real.jsonl+$I/sx_real.jsonl+$I/qx_real.jsonl"
# P1=~/fable-upb-staging/regression/upb_native_r9/panels/acq_xz (dgx1 zx/sx),
# P2=~/upb-runtime/exp/nc1/panels (qx), I=~/fable-upb-staging/gap_cycle_20261211/runs/IDENTITY
```

```bash
# --- GPU roundtrip (draft entry SA-D1-CODEC-KAB-ROUNDTRIP, NOT enqueued) ---
cat kab_zx2.jsonl kab_sx2.jsonl kab_qx2.jsonl > CODEC-D1-KAB/panel_union.jsonl   # 611 rows; codec_ceiling dedups to 563
/home/gabriele/upb-env/bin/python ~/upb/experiments/prosody/codec_ceiling.py \
  --manifest ~/upb-runtime/exp/nc1/CODEC-D1-KAB/panel_union.jsonl \
  --out-dir  ~/upb-runtime/exp/nc1/CODEC-D1-KAB/codec_roundtrip \
  --model-dir /home/gabriele/upb-runtime/foundation/english24l \
  --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote \
  --device cuda
```

```bash
# --- Codec extract (CPU, after the roundtrip) ---
# 1) results.json for kab_probe_score: {"references":[{filename,language,ipa,audio}]}
#    built from codec_roundtrip/roundtripped.jsonl (audio = roundtripped wav paths)
~/fable-upb-staging/cpu.sh ~/upb/runtime/probe/kab_probe_score.py \
  CODEC-D1-KAB/results_codec.json CODEC-D1-KAB/probe_codec.json \
  --tokens-out CODEC-D1-KAB/tokens_codec.jsonl
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_extract.py \
  CODEC-D1-KAB/tokens_codec.jsonl \
  ~/upb-runtime/exp/nc1/CODEC-D1-KAB/codec_roundtrip/wav \
  CODEC-D1-KAB/codec_extract.jsonl --condition original --model real_reference
```

(Caveat: `--condition original` is required — `calibrate` drops rows that
are neither `condition=="original"` nor `role=="reference"`; the export's
reference rows carry `role="reference"`, and the original IDENTITY extracts
were made exactly this way. The inherited limits string "real recordings
only" in the codec calibration output is then inaccurate provenance and
must be read against `receipt.json`, not quoted.)

```bash
# --- Codec->Codec (CPU, pure) ---
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py --one-vs-rest \
  calibrate CODEC-D1-KAB/codec_cal.json z_vs_rest z s "z,zˤ" "s,sˤ" \
  ~/upb-runtime/exp/nc1/CODEC-D1-KAB/codec_roundtrip/roundtripped.jsonl \
  CODEC-D1-KAB/codec_extract.jsonl

# --- Real->Codec cross (CPU, pure) ---
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py --one-vs-rest \
  apply CODEC-D1-KAB/apply_cross.json REAL_CAL.json "z,zˤ,s,sˤ" \
  codec_roundtrip=CODEC-D1-KAB/codec_extract.jsonl

# --- Compare + tier (CPU, pure) ---
~/fable-upb-staging/cpu.sh ~/upb/experiments/prosody/codec_ceiling.py \
  --compare REAL_CAL.json CODEC-D1-KAB/codec_cal.json \
  --out CODEC-D1-KAB/compare_report.json \
  --apply-cross CODEC-D1-KAB/apply_cross.json --auc-tolerance 0.05
```

## 5. What already exists vs what needs the GPU entry

**Exists / ran:**

- dgx1: `~/upb-runtime/readout-input-r0r5/codec-smoke/` — the only
  `roundtripped.jsonl` on either worker: **4 French rows**
  (`fr__12713_10527_*`, manifest `~/upb-runtime/exp/s1/fr_dose/R3.jsonl`,
  `--limit 4`, `device cuda`, model-dir
  `~/fable-upb-staging/regression/upb_native/english24l`). It proves the
  roundtrip path ran once, but contains **zero** `z/zˤ/s/sˤ` Kabyle tokens
  and cannot feed any D1 leg. Its receipt records no continuous-vs-RVQ
  field — the F5 "exact inference Mimi path" check is still open (and
  `codec_ceiling.py` documents its `n_bins=0` loader deviation, lines
  78–83, as UNVERIFIED against the evaluator's checkpoint-derived value).
- dgx2: **no** codec roundtrip under `~/upb-runtime/exp/nc1/` (searched
  `*codec*`, `*roundtrip*`, `roundtripped.jsonl`), and no
  `readout-input-r0r5/codec-smoke/` counterpart.
- Real→Real leg reproduced on dgx1 via `cpu.sh` (command in §4): output
  is **JSON-identical** to `reviews/20261212_nc1/calib2/z_rest.json`
  (saved here as `real_real_reproduction_z_rest.json`): threshold
  0.05025450298332207, AUC **0.9952**, BA **0.9699**, pairs `z|s`
  0.9978/0.9849 (n 48/232), `zˤ|sˤ` 0.9994/0.9730 (n 74/23),
  `positive_judged_positive` 0.9672, `negative_judged_negative` 0.9725,
  status `validated`. Deployed `codec_ceiling.py`/`identity_calib.py`/
  `identity_extract.py` sha256 on dgx2 equal this checkout's.
- dgx2 read-only state at drafting (2026-12-16T07:33Z): standalone queue
  has no PENDING/RUNNING D1 entry (one HELD `SA-R0R5-SCORE-SMOKE-FX3B`),
  budget guard `COMPLETE`, ceiling 380 GPU-h, used 127.704, remaining
  252.296; disk 759 GB free (>100 GB line).

**Needs a GPU roundtrip entry (drafted, not enqueued):**
`D1_CODEC_ROUNDTRIP_ENTRY_DRAFT.json` — one standalone entry
`SA-D1-CODEC-KAB-ROUNDTRIP` for dgx2: builds the 611-row union manifest
(dedup to 563 inside `codec_ceiling`), roundtrips with
`--device cuda` (estimate `gpu_h` 0.5, `timeout_s` 3600 — a draft
estimate, not a measurement; the 4-row smoke gives no timing basis),
`expect` on `roundtripped.jsonl` + `receipt.json`. Before any `qadd`,
the coordinator must still: `qdryrun`, record sha256 of the deployed
scripts, run the budget guard, and close the F5 continuous-vs-RVQ /
`n_bins` check. Foundation paths in the draft
(`~/upb-runtime/foundation/english24l`) are hash-identical to the smoke's
(`model.safetensors` `778b53db…`, `tokenizer.json` `f498428e…` on dgx2).

## 6. Gate outcomes today

| leg | status | AUC | BA | recall / FA | tier |
|---|---|---|---|---|---|
| Real→Real (`z_vs_rest`) | `validated` (reproduced) | 0.9952 | 0.9699 | report-half judged-positive 0.9672 / 0.0275 FA | — (tier needs codec legs) |
| Codec→Codec | NOT_MEASURED (no roundtripped Kabyle panel) | — | — | — | — |
| Real→Codec (cross) | NOT_MEASURED | — | — | — | — |
| **Overall F5 tier** | **INCONCLUSIVE** | | | | not QUOTABLE |

Per-pair Real→Real: `z|s` AUC 0.9978 BA 0.9849; `zˤ|sˤ` AUC 0.9994
BA 0.9730 — both pass the 0.90/0.85 pair gate, with `sˤ` report-half
n=23 the binding count. No leg is classified QUOTABLE / CODEC_CALIBRATED /
CODEC_FRAGILE today: those tiers are properties of the compare report,
which cannot be built without a codec calibration; classifying the
Real→Real leg alone as QUOTABLE would contradict F5 (QUOTABLE is defined
by the Real→Codec operating point).

## 7. Limits and confounders (carried into any future reading)

- Per-panel/per-language only: a PASS here says nothing about other
  panels, speakers or languages, and does **not** validate generated-speech
  probes (roundtripped real ≠ generated).
- `identity_calib`'s limits string ("real recordings only") is inherited
  verbatim into codec-side outputs; provenance must come from
  `receipt.json`/`roundtripped.jsonl`, and the extracted rows must keep
  `condition="original"`/`role="reference"` or `calibrate` drops them.
- One recogniser, one hash split, no confidence intervals; `sˤ`
  report-half margin is 23 vs the 20 floor — the codec extract could
  legitimately fall below it and fail closed to `not_tested`/INCONCLUSIVE.
- `--auc-tolerance 0.05` is stated, not calibrated against panel noise.
- The marking leg (`kab_probe_score` L12 probes for `zˤ|z`, `sˤ|s`) is
  scored on the same roundtripped audio during the extract step, but its
  codec condition is a separate reading; D1 as drafted here gates the
  identity/cross leg (the leg `codec_ceiling.py` implements).

## 8. Exact next steps (owner/coordinator)

1. Review + `qdryrun` + sha256/budget checks, then `qadd` the draft entry
   (edit `gpu_h`/`timeout_s` only if the coordinator's estimate differs).
2. On completion, run the §4 CPU chain via `cpu.sh` on the same worker,
   then `codec_ceiling --compare … --apply-cross …` and record
   AUC/BA/recall/FA/coverage against §1 gates per regime.
3. Close the F5 codec-path check (continuous vs RVQ; `n_bins=0` deviation)
   at that smoke — before the tier is quoted.

*Not verified:* any codec-conditioned number (none exists); dgx1 queue/
budget state (only dgx2 was read for §5's live figures, plus dgx1 artifact
paths); timing of a 563-row roundtrip (draft estimate only).
