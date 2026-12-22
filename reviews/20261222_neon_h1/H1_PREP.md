# H1 speech-bounds trimming — data-preparation audit (read-only, repo records only)

Scope: local records only (`STATE.md`, `FINDINGS.md`, `docs/SUPERVISED_TRACK.md`
§§44, 58–64c, `reviews/20261222_tfsmoke/`, `reviews/20261220_s61prep/`,
`reviews/20261219_neon13/`, `reviews/20261219_step4read/`, `experiments/r9/`).
Nothing here was run on a worker.dgx1 = `ssh dgx` (`STATE.md:12-16`); dgx2 is
reserved for Pocket Duplex and must not be used (`STATE.md:12-20`).

## 1. Where the D3a@3000 pools come from

D3a is an entry transform, not a new pool build: `reviews/20261220_s61prep/build_d3a.py:2-10`
clones the R1/B3b entries to 3000 steps, seed 23, save-every
`500,1000,1500,2000,2500,3000`, parent TRIM25P-S23, constant LR
(`lr_min_ratio=1.0`, `docs/SUPERVISED_TRACK.md:2685-2689`). Donor share 0.25
(2 donor + 6 replay rows/step at batch 8, `docs/SUPERVISED_TRACK.md:1461-1462`)
⇒ 6000 donor draws + 18000 replay draws over 3000 steps.

| Pool | Source (recorded) | Worker-relative path (recorded) | Builder |
|---|---|---|---|
| Arabic donor | CV17-ar natural donor, licence RECORDED (`FINDINGS.md:501`; §58 Stage-2 `docs/SUPERVISED_TRACK.md:2436`) | not named in local records — read `--donor-manifest` from the live TRAIN entry on dgx1 (checklist §5.1) | pre-existing; no local builder cited |
| Replay (D3a) | `replay_pvdeespt_trim.jsonl` = PV+DE+ES+PT trimmed step-4 pool (3021 rows: 2825 non-PT + 196 PT, asserted in `reviews/20261220_s61prep/build_d3b_manifest.py:143-147`) | `/home/gabriele/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl` (`build_d3b_manifest.py:24`) | step-4 trim build (via `staging-trim3/build_trim_manifests.py`, `build_d3b_manifest.py:23`); D3b variant `staging-step4/d3b_expand/replay_d3b.jsonl` (`build_d3b.py:16`) |
| PT replay slice (D3b only) | `recipe_eu/data/pt/train_ipa_stress.jsonl` (933 rows, CV17 lineage), 196 speaker-balanced, eval-disjoint (`build_d3b_manifest.py:2-12,22`) | source `/home/gabriele/frankenstein-lab/phon/recipe_eu/data/pt/train_ipa_stress.jsonl` (`build_d3b_manifest.py:22`) | `reviews/20261220_s61prep/build_d3b_manifest.py` (trim pad 0.15, min-saving 0.10, `build_d3b_manifest.py:111-121`) |
| FR | **not in D3a replay.** FR appears as the §44 donor (R3, 722 rows cited at `docs/SUPERVISED_TRACK.md:905` context) with PV replay only | — | §44 build reproduced by `experiments/r9/build_trim_manifests.py:4-6` |

Trim integration point (precedent, MEASURED in code): a manifest-copy builder
runs **before** training, reads each row's `audio`, writes new trimmed FLACs
(PCM_16, `{lang}__{stem}.flac`) plus a new manifest changing only
`audio`/`duration` on trimmed rows (`prompt_audio` never touched), and a JSON
receipt with per-row hashes (`experiments/r9/build_trim_manifests.py:41-47,113-123`).
Training then consumes the new manifests via the existing
`--donor-manifest`/`--replay-manifest` flags; the trainer's in-memory
`UPB_TRIM_SILENCE`/`trim_edges` path is a separate, unrecorded-variable route
refused as written for ST2 (`docs/SUPERVISED_TRACK.md:1010-1013,1046-1050`;
sel§19 status `docs/SUPERVISED_TRACK.md:1006-1008`). H1 must use the manifest
route so the trim is hash-receipted, per the §61.3 prep list
(`reviews/20261220_s61prep/EOS_TET_DESIGN.md:41-48`).

## 2. The H1 audit: numbers, instrument, accuracy evidence

Two MEASURED audits exist; they agree in direction, differ in sample/pool:

- **Neon13 parity audit** (`reviews/20261219_step4read/trim_parity_audit.py:2-7,32`;
  receipt `reviews/20261219_neon13/stageA/trim_parity.json`): stride samples,
  STIT pin config sha `4ae605d5…`, schema `stit.speech_bounds/0`.
  Donor AR n=300: trail median 0.13 s, p90 0.19 s, p99 0.916 s, max 1.972 s,
  >0.5 s 2.7%, >1 s 0.7%. Replay-trim n=299: median 0.18 s, p90 1.029 s,
  p99 3.14 s, max 6.1 s, >0.5 s 24.7%, >1 s 10.0%.
  Reading recorded: "donor trailing silence SHORTER than replay trim pool …
  donor was trimmed at speech_end+0.15s by construction"
  (`reviews/20261219_neon13/RECONCILIATION.md:36-40`).
- **H1 audit (2026-12-22 early window)**, recorded only in `STATE.md:44-46`
  and cited in `reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:50-53`
  (no standalone script/receipt under `reviews/20261222_tfsmoke/`):
  "Audit H1 (STIT, n=300+300): replay trail p90 1.0s (17% >0.6s; hi med
  0.74s) vs donor AR p90 0.15s (0% >0.6s), lead AR med 0.66s vs replay 0.08s"
  (`STATE.md:44-46`). Lead asymmetry is reversed vs trail: AR donor carries
  long *leading* silence, replay carries long *trailing* silence.

Instrument: `stit.speech_bounds.measure_file` (`trim_parity_audit.py:14,32`),
the level-invariant bounds estimator (pin `8b9631f` config mirrored at
`experiments/prosody/boundary_gaps.py:86-89`: rel_range 45 dB, noise margin
10 dB, min_run 2). This is **not** the §44 trim estimator: the precedent
builder uses `stit.audio.analyze` `speech_end_est` (20 ms frames, frame =
speech within 35 dB of loudest; `experiments/r9/build_trim_manifests.py:8-10`)
and explicitly records `stit_speech_bounds_measure_used: False`
(`build_trim_manifests.py:306`). The two disagree in records: speech_bounds
ends a median 0.02 s later and would classify 182 verbatim rows as trimmable
(`build_trim_manifests.py:33-35`). H1 as routed ("trim pool ai speech bounds
STIT", `STATE.md:58-59`) therefore changes the estimator vs §44/D3b — a
matched-screen caveat, not a detail (see §4).

Accuracy evidence/bias (MEASURED): no gold/manual validation of either
estimator exists in these records. Cross-checks only:
`build_trim_manifests.py:28-39` states STIT-audio under-estimates silence on
noisy recordings (noise extends the end) and can end early on breathy/quiet
endings (pad is the mitigation); timing at 0.10–0.30 s is provisional
(B0/B1), B2 ≥0.30 s usable. Neon12-era caution stands: recogniser is blind
to `ˤ`/ejectives (`reviews/20261219_neon12/PROMPT_NEON12_20261219.md:3`), so
ASR-based terminal checks cannot see Arabic emphatic codas.

## 3. D3a@3000 composition and post-trim arithmetic

MEASURED rows/seconds in records:

- Replay PT slice: 196 rows / 28 speakers / 2853.5 manifest-seconds
  (~14.6 s/row) (`reviews/20261220_neon15/Q5_AUDIT.md:36`;
  `build_d3b_manifest.py:27` target 2853.5 s). D3b expanded PT: same 196 rows,
  52 two-token speakers, seconds ratio 1.024 ⇒ ~2922 s
  (`docs/SUPERVISED_TRACK.md:2687-2689`; `STATE.md:173-176`).
- Replay total: 3021 rows (2825 + 196) per `build_d3b_manifest.py:146`.
  Per-language seconds for PV/DE/ES and total Arabic donor seconds/rows are
  **not in the records read** ⇒ TO-MEASURE on dgx1 (§5.2). Do not quote hours
  until the manifests are summed.
- Frame clock: FPS = 12.5 latent frames/s (`docs/SUPERVISED_TRACK.md:2943-2944`,
  `eos_replay.FPS`). 1.0 s trail ≈ 12.5 frames; 0.15 s ≈ 1.9 frames;
  0.24 s pad = 3 frames (Neon proposal adopted for the screen in
  `reviews/20261222_neon_h1/RECONCILIATION.md:34-38` — proposal, not measured).

Post-trim estimate (formula first, numbers after measurement):
precedent rule trims iff `trail − pad > min_saving` (strict), cutting at
`end + pad` (`build_trim_manifests.py:73-99`; defaults pad 0.15,
min-saving 0.10 ⇒ effective trail threshold >0.25 s). Per-row saving =
`trail − pad` when trimmed, else 0; frames saved = saving × 12.5.
Consequences from the measured distributions: median donor trail (0.13 s)
and median replay trail (0.18 s) sit **below** the 0.25 s threshold, so the
median row is verbatim under the precedent rule; the recorded effect lives
in the tail (replay p90 1.0 s; 17% >0.6 s in H1 audit / 24.7% >0.5 s in
parity audit). Mean trail is not recorded ⇒ total seconds/frames saved
cannot be totaled from percentiles alone. TO-MEASURE first: per-language
mean trail + fraction >0.25 s on the actual D3a manifests (§5.2), then
apply the formula. With Neon's H1 pad 0.24 s the threshold rises to
trail >0.34 s (pad + 0.10 saving) if min-saving is kept — state the pad in
the receipt, do not silently inherit 0.15.

## 4. Terminal phonetic content risk

MEASURED: with playbook margins (lead 0.10 / trail 0.15 s), the cut precedes
STIT's own speech-end estimate by >0.05 s in 97/540 sampled targets (18%),
and 10% of removed tails hold frames clearly above the noise floor (vs 3%
of removed leads) ⇒ "the margins are therefore NOT cleared for use"
(`PLAN.md:295-298`). §19.1 repeats it: which final phones are lost is NOT
MEASURED; owed = forced-alignment check of the last phone on 50 donor + 50
replay clips, voiceless stops/fricatives first, margins chosen so <2% of
clips cut before the aligned end (`docs/SUPERVISED_TRACK.md:1051-1055`).
ST2 was refused partly because "the guards were blind to a cut final
voiceless stop" (`PLAN.md:257`). No record quantifies reverb tails or
coarticulatory energy in the trailing region beyond the 10%-above-floor
figure above; that decomposition is TO-MEASURE (§5.4).

Grid claims: records show 20 ms frames for `stit.audio.analyze`
(`build_trim_manifests.py:8,307`) and a 20 ms mirror constant in
`boundary_gaps.py:84` (wav2vec2 CTC frame); no 10 ms grid claim for
`speech_bounds` was found in the records read. The latent grid (80 ms at
12.5 fps) is coarser than either audio estimator, so bounds finer than
~80 ms cannot change frame counts except at rounding edges — another
reason the 0.10–0.30 s provisional band (`build_trim_manifests.py:36-38`)
matters more than grid resolution. TO-MEASURE: pinned `speech_bounds`
frame/hop from the dgx1 STIT source (§5.3).

## 5. Pre-training audit checklist for dgx1 (CPU only, 0 GPU-h)

Run via the staging CPU wrapper (`$STAGE/cpu.sh`, per AGENTS.md worker rule;
builder usage precedent `build_trim_manifests.py:49-57`). Record every
output under a new dated dir; fail-closed = do not queue training.

1. **Resolve live manifest paths.** From the D3a TRAIN queue entry command,
   record `--donor-manifest`, `--replay-manifest`, parent checkpoint +
   sha256, STIT pin (`/home/gabriele/upb-runtime/stit/current/src` default,
   `build_trim_manifests.py:373`). Expected: replay path ends
   `replay_pvdeespt_trim.jsonl`; donor is the CV17-ar manifest. Fail if
   either is missing/unhashable.
2. **Pool census (reuse `trim_parity_audit.py` pattern).** Full-pool (not
   sampled) per-language sums: rows, Σduration, speakers; trail/lead
   quantiles (median/p75/p90/p99/max) + mean trail + frac trail >0.25 s and
   >0.34 s, separately for AR donor and each replay language (PV, de, es,
   pt; confirm fr absent). Outputs: JSON receipt with manifest sha256s.
   Fail thresholds (proposed): any language with >2% `speech_found=False`
   or missing audio ⇒ stop, fix pool first.
3. **Estimator cross-check.** On a stratified n=300+300 stride sample,
   compute both `speech_bounds.measure_file` and `stit.audio.analyze`
   ends; record median Δ, frac classification flips at the chosen pad, and
   the pinned `speech_bounds` frame/hop + config sha. Fail (proposed):
   median |Δ| >0.10 s or flip rate >10% ⇒ preregistration must name which
   estimator defines H1 (do not mix silently).
4. **Removed-tail energy guard.** For every row the chosen rule would trim,
   measure RMS of `[cut, EOF]` vs active-speech RMS (STIT `audio`/
   `acoustic`). Record frac trimmed tails with energy clearly above noise
   floor (precedent alarm level: 10%, `PLAN.md:297`). Proposed fail:
   >5% of trimmed tails above floor ⇒ widen pad / leave those rows
   verbatim, recount, re-audit. Rows kept verbatim must be logged, never
   silently dropped (1:1 utterance identity with D3a).
5. **Terminal-phone check (owed since §19.1).** Forced-alignment last-phone
   check on ≥50 AR + ≥50 replay clips, voiceless stops/fricatives and PT
   nasal codas first; plus ASR/IPA original-vs-trimmed on the same clips
   (noting recogniser blindness to `ˤ`/ejectives, §2). Proposed fail
   (adopted gate, `reviews/20261222_neon_h1/RECONCILIATION.md:34-38`):
   final-phone deletion delta >1.5% overall, or any systematic AR /q/ or
   PT-nasal drop ⇒ widen pad 0.24→0.32 s and re-audit before training.
6. **Trim-build dry run.** Run the chosen builder (new H1 variant if
   speech_bounds-based; precedent `build_trim_manifests.py` if keeping
   §44 estimator) writing only new files: trimmed FLACs, new manifests,
   receipt with per-row source/target sha256, trail stats, seconds/frames
   before-after per language (formula §3). Assert: trimmed ≤ original
   duration; row counts per language unchanged; `prompt_audio` untouched;
   two-build byte-identical manifests. Fail on any assert.
7. **Dose accounting.** Record donor/replay seconds + frames (×12.5)
   before/after per language and EOS-positive density `1/mean_len_frames`.
   Proposed flag: replay total-frame shift >15% ⇒ preregistration must
   address effective-dose confound explicitly (matched control or
   reweighting) before queueing.

## NOT verified

- Live dgx1 manifest paths, Arabic donor row/second totals, and PV/DE/ES
  replay seconds (not in local records; checklist §5.1–5.2).
- H1 audit's standalone script/receipt and its exact sample pools (only
  `STATE.md:44-46` + citation in `TF_V3_ANALYSIS.md:50-53`; parity-audit
  receipt is the nearest artifact, §2).
- `speech_bounds` internal frame/hop and any 10 ms grid claim (§4).
- Bounds accuracy vs manual/forced-alignment gold on AR/PT codas (§§2, 4).
- Whether H1 trimming changes EOS endpoints — intervention not yet run
  (`TF_V3_ANALYSIS.md:72-74`; `STATE.md:63-66` preregistration owed).
- Neon's pad 0.24 s / fade / decision thresholds are design proposals
  (`reviews/20261222_neon_h1/ANSWER_raw.txt` Q1), adopted only as screen
  defaults in `RECONCILIATION.md:34-42`; they are not measured optima.
