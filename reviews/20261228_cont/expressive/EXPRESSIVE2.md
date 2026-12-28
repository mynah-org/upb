# Expressive/temporal fidelity — IT rows, prompt-conditioning check, fixed-Tv permutation design

Date: 2026-12-28. Mac-only CPU, zero SSH/GPU. Ownership: `reviews/20261228_cont/expressive/`.
Inputs: `~/Downloads/UPB_diagnostics_internal_20261227/manifest.json` + `audio/` (12 rows: 10 ar, 2 it;
checkpoint `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` D3b@3000, SHA `ee831b2b…e069ed1`,
cfg 2.0, temp 0.3, seed 11, voice_sec 5.0 — manifest identity block).
Companion doc read: `reviews/20261227_prep/expressive/EXPRESSIVE_PATH.md`; `PLAN.md` §13.39;
`STATE.md` Dec-27 prep section. Mechanism verified in source by this agent:
`upbn/train.py:211` (per-frame `F.linear(voice, speaker_proj_weight)`, layout docstring `:204-205`,
placement `:217-222`, voice dropout `:240`); serving twin
`hybrid/tts/phonemes/batch.py` `voice_latents()` :211 (checkout copy is the review export under
`reviews/20261221_trackc_review/export/…/code-g2p-01bed57/…`, per EXPRESSIVE_PATH §0 the deployed
worker file is that path), head-truncation `convert_audio(...)[..., :int(voice_sec*sr)]` :229,
Mimi encode :231-232, prefix projection in `stream()` :258-259; harness twin
`scripts/eval_upb_native.py:326` (`generate(..., voice_latents, ...)`) with projection :345.
`experiments/prosody/listening_gallery.py:9,111-114`: gallery loudness normalisation is
playback-only and generation happens outside the gallery tool — raw pack audio is the model’s
input/output, and this analysis measures raw paths only.

**Hard limits.** No listening was done: every perceptual claim here is UNVERIFIED.
No emotion/tension/anger label is derived from any statistic below; median F0 in
particular proves register, not affect. Every acoustic quantity is a labelled proxy
with an uncalibrated estimator (definitions in `expressive_rows.json` / script docstring):
pyin F0 (voiced frames only), energy-span/pauses at a fixed relative threshold,
word-count-over-span rate (not syllables, no alignment exists locally).
Missing/insufficient data is explicit `null` + status, never 0.
Manifest-stored values (`measures.diagnostics_internal`, internal fallback estimators)
are quoted alongside ours as a cross-check, never silently substituted.

## (a) IT rows — REF vs GEN (`expressive_rows.json`, 2 rows, 8/8 role measurements ok)

Both IT rows share one target text (18 words), one reference recording and seed 11;
they differ only in prompt variant (pvLo/pvHi). Stored diagnostics agree with our
recomputation on spans/rates/F0 medians (≤0.2 s / ≤0.11 w/s / ≤2.5 Hz); pause *counts*
differ by estimator (ours is stricter — see note), pause *totals* move the same way.

| role | dur s | span s | F0 med Hz | range p10–p90 st | IQR st | rate proxy w/s | RMS dyn p90–p10 dB | pauses n/max/total s | trail s |
|---|---|---|---|---|---|---|---|---|---|
| REF (both rows) | 10.00 | 9.08 | 156.0 | 9.90 | 4.83 | 1.98 | 35.2 | 8 / 0.56 / 2.13 | 0.56 |
| GEN pvLo | 6.64 | 5.33 | 142.2 | 7.17 | 3.80 | 3.38 | 34.8 | 4 / 0.43 / 0.87 | 0.92 |
| GEN pvHi | 6.32 | 5.54 | 176.6 | 5.70 | 2.70 | 3.25 | 33.5 | 4 / 0.51 / 0.96 | 0.37 |
| prompt [0,5s) pvLo | 5.00 meas | 4.73 | 178.2 | 10.32 | 6.90 | null* | 41.0 | 4 / 0.62 / 1.23 | 0.01 |
| prompt [0,5s) pvHi | 5.00 meas | 4.62 | 202.3 | 5.40 | 1.30 | null* | 28.5 | 2 / 0.48 / 0.60 | 0.01 |

\* prompt-window articulation rate is `null` by design: word timings inside [0,5 s) are
unknown locally, so no rate is estimated for the effective window (full-file prompt rates
are in the JSON: pvLo 2.44, pvHi 2.30 w/s — the model never hears beyond 5 s).
Stored-estimator pauses for comparison: REF 4/0.53/1.22 s; GEN pvLo 1/0.40/0.40 s;
GEN pvHi 2/0.48/0.60 s; prompt5s pvLo 2/0.60/0.94 s, pvHi 1/0.40/0.40 s.
Longest-pause centre (fraction of span, ours): REF 0.53; GEN pvLo 0.67, pvHi 0.69;
prompt5s pvLo 0.76, pvHi 0.24 — placement proxies, estimator-sensitive, descriptive only.

What diverges REF→GEN (same direction under both estimators, both prompt variants):

- **Duration/rate: strong compression.** Span ratio GEN/REF = 0.59 (pvLo) / 0.61 (pvHi);
  rate proxy 1.98 → 3.38 / 3.25 w/s (+70% / +64%). The generation speaks the target
  substantially faster than the human reference, whichever prompt variant is used.
- **Pitch range: compression, no expansion.** p10–p90 range 9.90 st (REF) → 7.17 st
  (pvLo, −2.73 st) / 5.70 st (pvHi, −4.20 st); IQR likewise narrows (4.83 → 3.80 / 2.70 st).
  Median F0 itself moves either way by variant (−1.6 st pvLo, +2.15 st pvHi vs REF) —
  see (b); the *range* compresses in both.
- **Pauses: fewer and less total silence, longest pause roughly preserved.**
  Total pause time 2.13 s (ours) → 0.87 / 0.96 s (stored: 1.22 → 0.40 / 0.60 s);
  count halves, max pause 0.56 → 0.43 / 0.51 s. Rate gain is bought partly by
  deleting pause time, not only by faster articulation within speech.
- **Energy dynamics: near-preserved.** RMS p90–p10 within span 35.2 dB (REF) →
  34.8 / 33.5 dB (−0.4 / −1.7 dB). Whatever a listener might call “tension” is
  **not** explained by energy dynamics in these proxies; rate+pause deletion is
  the dominant measurable divergence. (Perceptual verdict UNVERIFIED — no listening.)
- **Trailing silence: no consistent IT excess.** REF 0.56 s; GEN pvLo 0.92 s,
  pvHi 0.37 s. Lead ≈ REF in both (0.37 → 0.40 / 0.42 s). The pack-wide excess
  terminal silence reported for other rows does not appear on these two rows.

## (b) Prompt conditioning — do pvHi vs pvLo generations track their prompts?

Per-variant numbers (ours; prompt = effective [0,5 s) window the model hears):

| quantity | prompt pvLo | prompt pvHi | GEN pvLo | GEN pvHi | tracking? |
|---|---|---|---|---|---|
| F0 median Hz | 178.2 | 202.3 (+2.20 st) | 142.2 | 176.6 (+3.75 st) | **direction yes** (n=1 pair) |
| F0 range st | 10.32 | 5.40 | 7.17 | 5.70 | ordering yes, both compressed |
| rate proxy w/s | null (full-file 2.44) | null (full-file 2.30) | 3.38 | 3.25 | **no meaningful tracking** |
| pause total s (window) | 1.23 | 0.60 | 0.87 | 0.96 | **no** (reverses) |
| RMS dynamics dB (window) | 41.0 | 28.5 | 34.8 | 33.5 | no (converges) |

Reading: the one prompt difference that clearly shows in the generations is **F0
register** — the higher-register prompt’s generation is higher (+3.75 st GEN vs
+2.20 st prompt, single seed, single pair: suggestive, not a measured transfer
coefficient). **Rate and pauses do not track**: both generations land at
≈3.3 w/s with ≈0.9 s total pauses although their effective prompt windows differ
by 2× in pause total and (full-file) rate differs in the opposite direction to
the stored prompt5s rate. Both generations instead converge toward a common
backbone default — roughly 1.7× the reference rate. Prompt speaker identity is
`null` in the manifest for both rows, so “same speaker, different register” vs
“different speakers” is UNVERIFIED; the pair is a register contrast, not a
verified same-speaker contrast. Prompt texts are the identical string in both
rows; prompt files are 10.53 s vs 11.32 s, of which only [0,5 s) reaches the model.

**Scope recheck of r = 0.82 (F0 register) / r = −0.19 (rate)** — recomputed here,
not merely cited (`reviews/20261228_temporal/SUPERVISION_AND_RHYTHM_AUDIT.md` §3,
n=12 diag rows). From this manifest’s stored `diagnostics_internal` we reproduce
exactly: prompt5s→GEN F0 median **r = 0.8225**, rate **r = −0.19** (n=12 pairs each;
ref→GEN F0 r = 0.23, rate r = 0.20 — full table in JSON). Scope caveats that the
headline numbers hide:

1. n=12 rows are **not 12 independent items**: 7 unique target texts / references
   and 7 speaker-field values; altA/altB/pvHi/pvLo rows share one reference+text
   each, so reference points are duplicated and the correlation is largely a
   between-speaker register contrast (ar speakers span ~110–213 Hz stored).
2. For ar files shorter than 5 s, “prompt_5s” is the whole file; windows differ
   across rows. Stored prompt5s *rate* estimator is undocumented in the manifest.
3. Independent-estimator check (this window): **librosa YIN medians on the prompt
   windows agree with the stored estimator on all 12 prompts within ~4 Hz**
   (e.g. pvHi 202.5 vs 202.5 Hz stored; ar altA 123.5 vs 123.1 Hz), so the stored
   F0 inputs behind r = 0.82 are corroborated. Our pyin recomputation initially
   gave r = 0.12 — traced to **pyin octave errors on Arabic prompts**
   (altA 315.7 Hz vs YIN/stored ≈123 Hz; ar…19532641 376.5 vs ≈163 Hz; one ar
   prompt below pyin voicing minimum → explicit null). The pyin scope value is
   therefore an estimator artefact and does **not** refute r = 0.82; it is
   recorded in the JSON with this warning. Pyin-on-IT agrees with stored/YIN
   (≤2.5 Hz), so §(a)’s IT table stands under both estimators.
4. Our recomputed rate correlation (prompt *full-file* rate → GEN rate,
   a different quantity from stored prompt5s rate) is r = −0.29 (n=12) —
   same qualitative verdict: **no rate transfer**, now under two estimators
   and two prompt-window definitions.

Net: register transfer (descriptive, confounded as above) and rate non-transfer
survive recheck; neither is a calibrated causal estimate. The causal test is §(d).

## (c) Connection to the Arabic question — shared temporal deficit vs per-language frontend errors

Observations in hand: Arabic rows compress too (stored file-duration ratio
GEN/REF median 0.695, n=10 rows, range 0.55–1.11) — directionally the same
signature as IT (§a: span ratio ≈0.6, rate up, pause total down, range compressed),
and ar prompts waste much of their <5 s window on lead silence (stored lead
≈0.9 s on several ar prompts vs 0.27–0.38 s on the IT prompts) yet IT compresses
without that waste. Two hypotheses:

- **H-shared (temporal-encoding/generation-prior deficit):** the pooled-by-training
  voice prefix (EXPRESSIVE_PATH §2) plus an AR/EOS prior that owns rate/pauses
  imposes the same compression in every language; Arabic’s content problems are
  a separate, additional issue. Predicts: same REF→GEN signature (span↓, rate↑,
  pause-total↓, range↓) in ar/it/en/pt after controlling text length and reference
  rate; signature persists under oracle IPA; prompt-order permutation is inert
  in every language (§d); errors are omission/truncation-heavy.
- **H-frontend (per-language IPA/G2P errors, ar-specific):** undiacritised ar text
  → wrong used IPA → wrong segments and wrong timing scaffolding. Predicts:
  ar excess over other languages at matched length/rate; recognised-vs-used IPA
  errors are substitution-heavy and track specific IPA mismatches; fixing the IPA
  (oracle diacritisation) repairs content *and* timing together; timing
  signature vanishes under correct IPA.

Evidence that distinguishes them (none of which is a median-F0 or duration-ratio
alone — both are confounded by reference reading rate and speaker register):

1. **Matched cross-language signature panel.** Span/rate/pause-total/range REF→GEN
   ratios for ar, it, and an en/pt canary, matched on target length and reference
   rate. H-shared: all compress similarly. H-frontend: ar is an outlier.
2. **Arabic IPA-swap cell.** Same ar text/prompt/seed/checkpoint, used IPA from
   (i) current frontend vs (ii) oracle diacritised IPA. H-frontend: PER/content
   and timing both improve under (ii). H-shared: segmental PER improves, timing
   compression persists unchanged.
3. **Fixed-Tv permutation in both languages** (§d). H-shared: order-invariance in
   ar and it. Any language showing order-sensitivity rejects the universal form.
4. **Error decomposition.** Recognised-IPA vs used-IPA edit typology + ASR
   transcript per language: omission/truncation share (temporal/EOS) vs
   substitution share (frontend/encoder). H-shared predicts omission-heavy
   everywhere; H-frontend predicts ar substitution-heavy with timing secondary.
5. **Prompt-window waste control.** Recompute signatures on prompts with small
   lead silence (IT already qualifies) — compression without waste (IT, §a)
   already weakens a purely Stage-A explanation and points at the generation
   prior shared across languages, pending cells 1–4.

Until cells 1–4 run, the Arabic timing pattern is MEASURED (compression exists)
but its cause is INCONCLUSIVE between H-shared and H-frontend; the two are not
mutually exclusive (frontend errors can coexist with a shared rate prior).

## (d) Fixed-Tv post-Mimi prefix permutation — LAN-ready experiment design

Status: DESIGN ONLY (no generation run this window). Supersedes resample-based
prompt manipulations as the primary order-sensitivity test (EXPRESSIVE_PATH
coordinator amendment 2026-12-27; PLAN §13.39). Zero DSP confounders: no
resampling, no formant shift, no Tv/window change.

### Exact manipulation

```
lat = tts.voice_latents(raw_prompt_path)          # [Tv, C], Mimi encode of [0,5s) only
perm = rng(cell_seed).permutation(Tv)             # SHUF cells; REV: perm = reversed arange
lat_perm = lat[perm].clone()                       # copy — never mutate the cached tensor
tts.generate([(used_ipa, lat_perm)], seed=s)       # per-frame speaker_proj inside stream()
```

Permute **only the temporal order of the post-Mimi voice-latent frames** (dim 0 of
`[Tv, C]`), after Mimi encode and before the per-frame `speaker_proj`. Because the
projection is row-wise linear (`upbn/train.py:211`; `batch.py:258`), permuting
before vs after projection is mathematically identical — order destruction is
exact either way. Pre-generation assertions per cell (fail closed → cell
INCONCLUSIVE): `lat_perm.shape == lat.shape` (Tv unchanged); frame multiset
identical (sort dim 0 → byte-hash equality); permutation vector + Tv + cell_seed
recorded in the cell manifest. Since `voice_latents` caches by file
(`batch.py:218-235`), the permuted tensor must be passed explicitly per cell
(copy via indexing/`clone()`), never written back to the cache.

### Matched cells (everything else frozen)

Checkpoint pinned by SHA-256 (record at instantiation; gallery identity above is
the reference configuration); used IPA copied verbatim from the row (never
re-G2P’d); raw prompt file (never a loudness-normalised playback copy);
cfg 2.0, temperature 0.3, n_steps 1, max_frames 375, eos_threshold −1.0,
eos_countdown 1, voice_sec 5.0; paired generation seeds across cells
(seed 11 + ≥4 more, ≥5 total per EXPRESSIVE_PATH amendment — the identity-cell
seed spread *is* the noise floor). Cells per (text × prompt): **ID** (identity
permutation — the code path itself is the control), **SHUF-a**, **SHUF-b**
(two permutation seeds), **REV** (time reversal). Panel: ≥6 texts (start with
the IT pv target + matched ar targets for §c cell 3; expand to 6–8 verified
items). Permutation cells need **no prompt-speaker verification** (same file
within every cell) — this unblocks them despite `prompt_speaker = null` on IT
rows, unlike the same-content cells in the Dec-27 battery spec.

### Predicted outcomes

| readout (paired by seed) | (i) order-sensitive encoding | (ii) bag-of-frames conditioning | (iii) prompt-content leakage |
|---|---|---|---|
| span / rate / pause-total vs ID | move beyond seed-noise envelope, consistently across seeds/texts | within envelope (≈ ID rerun spread) | may move, but incoherently |
| F0 median vs ID | shifts (register read from sequence) | unchanged (multiset ⇒ pooled stats identical) | unchanged or drifts with content errors |
| F0 range / contour proxies | change | unchanged | unchanged expected |
| recognised IPA PER / ASR vs target | unchanged (words intact) | unchanged | **degrades / drifts toward prompt words** |
| REV vs SHUF | REV ≠ SHUF ≠ ID (local order partially readable) | REV ≈ SHUF ≈ ID | both degrade content |

### Readouts and guards

Primary (this script’s `analyze_audio`, reused verbatim): duration, speech span,
F0 median/range/IQR (pyin **and** a YIN/stored-style cross-check — flag
octave-suspect cells like §b ar prompts, never silently pick one estimator),
rate proxy, RMS-dynamics proxy, pause count/total/max + longest-pause placement,
trailing silence. Guards, all fail-closed: **EOS guard** — generated frames +
`hit_max_frames` recorded; a cell hitting max_frames or truncating is marked,
not averaged away. **Content/retention guard** — recognised-IPA PER vs used IPA
and ASR transcript vs target per cell (calibrated instrument only; uncalibrated
→ DESCRIPTIVE, verdict INCONCLUSIVE for leakage); a fixed canary text under ID
must reproduce its baseline PER/span within noise (harness determinism). Any
guard failure → affected comparison INCONCLUSIVE (permutation effect confounded
with content/EOS change), never PASS.

### Decision / falsification rules (pre-register before the LAN run)

Define the noise envelope per text from the ≥5 ID seeds (paired |Δ| distribution
across seed pairs). **(ii) bag-of-frames is supported** only if SHUF/REV paired
|Δ| medians sit inside that envelope for span, rate, pause-total and F0 range
across seeds×texts. **(i) order-sensitivity** is claimed only if ≥2 of
{span, rate, pause-total} exceed the envelope in a consistent direction across
≥5 paired seeds and ≥6 texts with content/EOS guards clean. **(iii) leakage**
is claimed if PER/ASR content Δ exceeds its envelope under SHUF/REV with ID
clean. Mixed outcomes are reported as mixed (e.g. register order-sensitive,
rhythm bag-like) — no single headline verdict. A null result at this panel size
bounds, but does not prove universal order-invariance (report achieved envelope
widths).

### Hook point and cost

**Generation-only; no model or serving code change.** LAN driver pattern already
in-repo: load `PhonemeBatchTTS`, call `voice_latents` once per prompt, then
`generate([(ipa, lat_perm)], seed=s)` (`experiments/r9/listening/gen_baseline.py:22-24`
import/load/generate pattern; `hybrid/tts/phonemes/batch.py:211` voice_latents,
`:229` truncation, `:258` projection, `:359` generate). Equivalent harness hook:
`scripts/eval_upb_native.py:326,345` (`voice_latents` argument → `F.linear`
projection). Monkeypatch precedent for wrapping `voice_latents`:
`experiments/prosody/cfg_tomography.py:585-591`. Training twin `upbn/train.py:211`
(`assemble`) is **not** hooked — this experiment is inference-only by design;
changing training is a separate, gated decision if H-pool is confirmed.
GPU-h estimate: 6 texts × 4 cells × 5 seeds = 120 generations of ≤375 frames
(observed IT target ≈95 frames / 6.6 s), latents encoded once per prompt and
reused — ≈0.2–0.5 GPU-h including scoring reruns (estimate from frame counts and
the Dec-28 temporal audit C-1 figure of ~0.2 GPU-h for a smaller battery;
not measured on a worker this window).

## Counts and reproducibility

- Script: `reviews/20261228_cont/expressive/analyze_expressive.py` (run command in
  its docstring; also `test_expressive.py`, 6 synthetic tests).
- Run: `python3 reviews/20261228_cont/expressive/analyze_expressive.py --manifest
  ~/Downloads/UPB_diagnostics_internal_20261227/manifest.json --out
  reviews/20261228_cont/expressive/expressive_rows.json --all-langs-scope`
  → 2 IT primary rows; 8/8 IT role measurements `ok` (REF/GEN/prompt-full/prompt-5s
  ×2); scope recomputation over all 12 manifest rows (1 pyin prompt null →
  explicit missing, §b); wall time 34.9 s Mac CPU.
- Tests: `python3 -m pytest -q reviews/20261228_cont/expressive/test_expressive.py`
  → **6 passed**.

## NOT verified

- No listening; all perceptual characterisations (including the owner’s
  “tenser/more aggressive” note) are UNVERIFIED by this analysis.
- Prompt speaker identity for pvLo/pvHi (manifest `null`) — register contrast is
  measured, its speaker interpretation is not.
- Pyin octave reliability on Arabic speech (demonstrated failures §b); pause/rate
  proxies are uncalibrated energy/word-count proxies, not syllable rates or
  calibrated STIT verdicts; no phone/word timings exist locally.
- `batch.py` line numbers are from the checkout’s review-export copy; the LAN
  driver must re-verify them (and checkpoint/prompt SHA-256s) against the
  deployed worker tree before queueing (symmetric-deployment rule).
- §d is a design: no permutation generation has been run; GPU-h is an estimate.
- Stored `diagnostics_internal` estimator code was not in the inputs read here;
  its prompt5s rate definition remains undocumented in the manifest.

## Coordinator errata post-Neon round-3 (2026-12-28) — supersedes §(d) decision rules where they conflict

Neon Q3 (REVISE) adopted; the §(a)–(b) IT numbers were outside the Neon
bundle and stay UNVERIFIED-by-Neon (coordinator-recomputed, see §Counts):

1. **Statistics fixed.** The unsigned single-seed `|SHUF−ID|` vs
   between-seed-envelope rule in §(d) is invalid (a consistent directional
   shift inside the envelope would be misread as bag-of-frames). Replacement:
   signed per-text paired differences averaged over ≥5 seeds
   (Δ_text = mean_s M(cell,s) − mean_s M(ID,s)), tested by paired
   permutation/bootstrap CI across texts for BOTH mean directional shift
   and variance/decorrelation vs between-seed variance.
2. **Panel:** ≥12–16 texts (6 IT + 6 AR + 4 EN), not 2 IT rows.
3. **Silence-relocation control:** include silence-trimmed prompts (or fixed
   boundary silence) and a speaker-timbre similarity readout per cell, so
   ID≠REV≠SHUF from lead/trail silence moving next to text is not misread
   as temporal-order encoding.
4. **Seam control:** add a 2-half swap (or 0.5 s chunk-shuffle) cell —
   frame-level SHUF's Tv−1 OOD jumps confound REV comparisons; SHUF≈ID
   null claims only downstream-transformer order invariance (Mimi frames
   already carry local dynamics).
5. **Interpretation bound:** fixed-Tv tests sequence-order sensitivity of
   the voice prefix, not prompt-rate transfer; T-1 same-speaker
   fast-vs-slow swaps remain the rate-transfer test. IT compression alone
   (2 rows) does not separate H-shared from corpus rate/trim prior,
   universal punctuation stripping, or prompt rate — §(c)'s panel/oracle/IPA
   cells are required and stay in the design.
