# Arabic pronunciation / Italian expressive timing vs preprocessing — hypothesis audit (2026-12-29, Mac-local)

Role: arabic-italian analyst. Scope: whether UPB audio preprocessing or temporal
supervision could plausibly contribute to (a) Arabic pronunciation infidelity and
(b) Italian expressive (tense/angry) impressions. Zero SSH, zero GPU, read-only
except this file. The frozen packs were not modified; the listening zip was
listed only (`unzip -l`, 566 files, 136,436,763 B — corroborates
`ARABIC_AUDIT.md` §1.3).

Evidence classes used below: **MEASURED** (recomputed locally in this audit),
**CODE** (read in source, cited by file:line), **RECEIPT** (worker-side fact
taken from a dated receipt), **SPECULATION** (plausible mechanism, no local
evidence discriminates it yet), **UNVERIFIED** (decidable only on a worker).
Owner listening notes are qualitative screens, explicitly "not MOS and not
emotion labels" (pack identity) — they motivate hypotheses, they are not
annotations and are never used below as measurements.

Local assets read: `reviews/20261229_c3/ARABIC_AUDIT.md`,
`reviews/20261229_c3/C2_FORENSIC.md`,
`reviews/20261229_night/arabic/{AR_RECEIPT,ARABIC_EVAL_RECEIPT,SEC_D_RECEIPT}.md`
and both `ar_*_floor.json`,
`reviews/20261229_night/stage0/build_c2_pool.py` + `C2POOL_RECEIPT.md`,
`reviews/20261227_gallery_lan/evidence/{diag_base78.jsonl,expressive_meta.json}`,
`~/Downloads/UPB_diagnostics_internal_20261227/{manifest.json,QC_REPORT.json,audio/}`
(64 files), source in `upbn/` (`train.py`, `train_repa.py`, `objective3.py`,
`progress_labels.py`), the local runtime trainer copy
`runtime/cpe/bin/train_cpe_distill.py`, and the canonical gallery generator
`experiments/prosody/listening_gallery.py`.

## 0. Three hypotheses, kept separate — different signatures, different tests

| Hypothesis | Observable signature if true | Deciding instrument | Status of current evidence |
|---|---|---|---|
| **H-PRON** Arabic segmental infidelity (emphatic/pharyngeal/uvular identity, length/gemination) | Human forced-choice emphatic identification below reference level, twin false-alarm controlled; spread present/absent judged separately | Blinded Arabic-competent listening (owner ARZH pack). **No recogniser is ground truth for ˤ classes** (`ARABIC_AUDIT.md` §2.5; `ARABIC_EVAL_RECEIPT.md`) | INCONCLUSIVE by instrument: emphatics unevaluable on GEN and REF alike (16 instances, `ar_*_floor.json`); representable classes at reference level except a 2-instance uvular anecdote (see §2). Frontend attribution 0/10 complete (§2, competitor hypothesis H-FRONT, not preprocessing) |
| **H-EXPR** Italian expressive timing/voice impression (rushed, tense, aggressive) | Faster rate + shorter/fewer pauses + narrower F0 range on matched prompt-rate conditions, plus blind tense ratings moving with them | Verified slow/fast prompt A/B (prompt word-rate from transcript+alignment) + acoustic endpoints + blind ratings | DESCRIPTIVE ONLY: generations are faster with less pause than references (MEASURED, §3), but the fast/slow manipulation is not encoded in the manifest (`ARABIC_AUDIT.md` §4.2), references are ≈10 s-capped, and prompts are fast in absolute terms. Cause untested (owner note's own wording) |
| **H-EOS** completion/EOS defects (early stop, long trail, cap) | `hit_max_frames`, trail>2 s, capped rate, terminal omission | Battery endpoints (trail/cap/head-at-stop) | SEPARATE domain. Arabic powered panel: cap 0/32, terminal-silence p50 0.16 s, no >0.5 s trails — "no EOS pathology on this panel" (RECEIPT `AR_RECEIPT.md`). Nothing in H-PRON or H-EXPR may borrow evidence from H-EOS, and vice versa: mid-utterance pause shortening (H-EXPR) is not premature stop, and short Arabic generations (9/10 < reference duration) are not pronunciation evidence |

Competitor hypotheses that are **not** preprocessing and must be controlled
before any preprocessing claim: H-FRONT (unattributable `used_ipa`, 0/10 rows
with complete frontend metadata; 3/6 texts undiacritised so every short vowel /
geminate / emphatic reading was guessed — `ARABIC_AUDIT.md` §§2.1–2.3), prompt
mismatch (≥4/10 Arabic prompt triples internally inconsistent, §2.4 — but
`SEC_D_RECEIPT.md` §d.2 shows serving uses `voice_latents(prompt_audio)` only,
`prompt_ipa` is never an acoustic input, so that defect has no acoustic pathway
in the pinned bundle), and general generation-side rate compression (Arabic and
Italian generations both run faster than references, §2/§3 — a model timing
property, not a preprocessing artefact).

## 1. What preprocessing actually exists (code facts)

Three distinct paths must not be conflated. Only path 1 touches what the
flow-matching model learns to say; path 2 is display-only; path 3 supervises
auxiliary progress/ending heads only.

### Path 1 — trainer audio cache: TARGET rows

`runtime/cpe/bin/train_cpe_distill.py:170` (local runtime copy; deployed
identity vs the pack checkpoint is UNVERIFIED on this Mac — see T0 in §4):

```python
wav = trim_edges(convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1), 24000)
```

i.e. mono mean-downmix → resample to 24 kHz → clamp to ±1 → optional edge trim
→ Mimi encode. Wired identically in `upbn/train.py:483-486` and mirrored in
`reviews/20261229_night/stage0/build_c2_pool.py:76` ("trainer-identical path").
Facts, all CODE:

- **No loudness/RMS normalisation anywhere in training.** No gain stage exists
  in `cache_audio_rows` (`runtime/...:162-179`) or the C2 builder. The only
  level operation is the hard clamp.
- **`trim_edges` touches edges only** (`runtime/...:141-159`): energy in 20 ms
  frames, threshold `max(5% of peak frame RMS, 1e-4)`; keeps `lead` seconds
  before the first active frame and `trail` seconds after the last. It is a
  **no-op unless `UPB_TRIM_SILENCE="lead,trail"` is set** in the environment.
  There is no internal-pause removal code path. `upbn/train.py:363-365` refuses
  the env var for the receipt-backed prosody recipe. Whether it was set for the
  pack checkpoint `SEQSTEP5D3BAR-S23R1/checkpoint_003000.pt` is recorded in
  that checkpoint's config (`trim_silence_env`, checked at `upbn/train.py:443`)
  — UNVERIFIED locally, decidable in minutes on a worker (T0).
- **Prompt rows: head truncation, never tail-kept.** `pwav = pwav[..., :int(prompt_s*24000)]`
  (`runtime/...:172-173`), `prompt_s` default 5.0 s (`upbn/train.py:94`). The
  voice prompt heard in training/serving is the **first** 5 s; a longer prompt
  recording is cut wherever it happens to be at 5.0 s, potentially mid-word.
  Targets are never prompt-trimmed (`docs/SUPERVISED_TRACK.md` §19 states the
  same contract).
- **Duration selection:** rows with `info.duration > max_s` (default 20 s,
  `upbn/train.py:93`) are dropped whole (`runtime/...:166-168`). This is a
  row filter, not a cut.
- **`convert_audio` implementation is not in this checkout** (it lives in the
  pocket-TTS tree on the workers). Its resampling filter/anti-aliasing is
  therefore UNVERIFIED locally — see A1/T3.

### Path 2 — gallery display copies: loudness normalisation (playback only)

`experiments/prosody/listening_gallery.py:699-711`: where QC says
`norm_applied`, the player file is a **whole-file scalar gain** copy —
`gain = target_RMS(−20 dBFS) − file_RMS`, capped so peak ≤ −1 dBFS
(`:380-383`), applied as `clip(x*gain_lin, −1, 1)` and written PCM16 **at the
source sample rate** (`:705`). Raw copies are always retained; `crop` is a
separate documented-alignment mechanism and is null in 36/36 diagnostic roles
(MEASURED). Frozen-pack facts (MEASURED, WAV headers + manifest):

- Generated wavs are uniformly 24 kHz (model output). Arabic prompt/reference
  originals are 32 kHz (16 files: 7 prompts + 9 references) or 48 kHz
  (4 files: 3 prompts + 1 reference); Italian prompt/reference
  originals are 16 kHz FLAC (displayed as 16 kHz norm wavs). Header rates are
  source rates, not damage: the trainer converts to 24 kHz on encode (Path 1).
- Display gains actually applied: Arabic generated −2.25…+12.03 dB, Arabic
  reference −0.58…+7.74 dB, Italian generated +5.77/+7.62 dB vs Italian
  reference +6.54 dB (both rows). A scalar gain preserves every internal
  duration ratio, F0 contour and pause in the file; it changes only absolute
  playback level. By construction (peak ceiling −1 dBFS) it cannot clip.

### Path 3 — C2 label pool: CTC filtering + D1 tail trim (progress heads only)

`build_c2_pool.py`: convert to 24 kHz (`:76`); if trailing silence >0.25 s,
rewrite trimmed to `speech_end+0.1 s` (`:82-87`, 1281 rows — RECEIPT
`C2POOL_RECEIPT.md`); Mimi-encode that exact wav (`:88`); resample
`24 k→16 kHz` via `scipy.signal.resample_poly` **for the CTC labeller only**
(`:91`); `map_phones` unmapped ⇒ row rejected fail-closed (`:97-99`), as are
infeasible/incomplete alignments. Labels feed the C2 progress/ending losses
only (`upbn/objective3.py:152-154,234-246`); the flow-matching loss on the same
rows needs no labels and Path 1 applies no CTC filter. Pool arithmetic
(RECEIPT + `ARABIC_AUDIT.md` §3.1): donor kept 2541/4000 (63.5%), replay
2782/3021 (92.1%); unmapped rejects 1666 total, donor-unmapped bounded to
[1427,1459] = 35.7–36.5% of donor attempts. **Which phones were rejected is
not enumerated in any local receipt** — naming emphatics as the dropped set
from local evidence would be invention (`C2_FORENSIC.md` Q8 says the same).

## 2. Arabic: mechanisms, evidence for/against, deciding test

Reference points (MEASURED in this audit, corroborating `ARABIC_AUDIT.md`):
diagnostic Arabic = 10 rows / 6 unique texts; emphatics in `used_ipa` are only
`sˤ` (3 unique-text tokens) and `tˤ` (1); `dˤ`, `ðˤ`, `ɣ` occur 0 times;
`ː` 41 unique-text tokens conflating length and gemination; no stress marks.
Powered panel (RECEIPT `AR_RECEIPT.md`, 32 held-out rows): pharyngeal recall
GEN 4/6 = REF 4/6; uvular GEN 4/6 vs REF 6/6 (n=6, anecdotal); emphatic and
long-vowel classes UNEVALUABLE on both sides (24/32 rows unevaluable; XLSR
floor has no `sˤ`/`mː`/`sː` joint units; pack zipa-small emits zero ˤ/ħ/ʕ/q).
Generation timing (MEASURED, `diag_base78` recomputed): Arabic generated span
median 2.47 s vs reference 3.91 s; pause total median 0.00 s vs 0.60 s; rate
2.50 vs 1.68 words/s. That is H-EXPR/H-EOS territory, not segmental evidence.

### A1. Resample mismatch: 32/48 kHz sources → 24 kHz training, →16 kHz CTC labels

- **FOR (plausible, SPECULATION until T3):** Arabic Common Voice originals in
  the pack are 32/48 kHz; the trainer resamples everything to 24 kHz
  (Nyquist 12 kHz) before Mimi, discarding >12 kHz energy the recordings
  contained. Sibilant frication (`s`, `ʃ`, and emphatic `sˤ`) extends above
  12 kHz, so sibilant *quality* could be blunted in both training targets and
  the voice prompt. The CTC labeller further resamples 24→16 kHz
  (`resample_poly`, `build_c2_pool.py:91`), losing >8 kHz for labels.
- **AGAINST:** (i) The emphatic contrast itself is carried primarily by
  formant structure (lowered F2 locus, backed adjacent vowels, spectral tilt)
  well below 8 kHz — domain reasoning, stated as such; it predicts a 16 kHz
  ceiling hurts sibilant place/manner more than emphasis identity.
  (ii) The resample is **uniform across all languages**, so it cannot explain
  an Arabic-specific deficit without an Arabic-specific interaction.
  (iii) On the classes the 16 kHz XLSR floor *can* emit, GEN matches REF
  exactly for pharyngeals (4/6 = 4/6) through the identical resample chain —
  the chain demonstrably preserves ħ/ʕ identity at reference level.
  (iv) `convert_audio`'s actual filter is UNVERIFIED locally; with a proper
  anti-aliased resampler (torchaudio convention) the only loss is bandwidth,
  no aliasing. A naive-decimation implementation would be a defect — but
  there is no local evidence it is naive.
- **Deciding test (T3, §4):** read `pocket_tts/data/audio_utils.py:convert_audio`
  on a worker; probe it against a `resample_poly` reference on real CV-ar
  `s/sˤ/ʃ` excerpts; then human ABX (reference vs 24 kHz-converted reference)
  for emphatic identification. If ABX is at ceiling, A1 is dead for identity
  (bandwidth loss may still matter for naturalness — a different claim).

### A2. Edge trimming cutting final/initial context (incl. emphasis-spread context)

- **FOR:** *If* `UPB_TRIM_SILENCE` was set for the relevant training, 
  `trim_edges` keeps only the stated margin (playbook values 0.10/0.15 s) after
  the last frame exceeding 5% of peak frame RMS. A quiet final segment —
  final-consonant release, a soft emphatic coda, a trailing geminate closure —
  can fall below that relative threshold and be cut. This risk is not
  hypothetical in general: `docs/SUPERVISED_TRACK.md` §19.1 records a MEASURED
  check on 540 sampled targets where the trim cut preceded STIT's speech end
  by >0.05 s in 18% of clips; its own limits note says "quiet final consonants
  may be cut by 0.15 s of margin". The D1 tail trim in the C2 pool
  (`speech_end+0.1 s`, 1281 rows) has the same shape if `speech_bounds`
  underestimates the end on quiet finals. Emphasis *spread* is coarticulatory
  colouring of neighbouring segments; cutting speech at an edge removes
  exactly the neighbouring context a spread cue needs — but only if the cut
  enters speech, which is the conditional above.
- **AGAINST:** (i) Trimming is edges-only; internal emphasis-spread contexts
  (the overwhelming majority of tokens) are untouched by construction.
  (ii) If the env var was unset — as the C2POOL receipt states for the pilot
  entries ("no UPB_TRIM_SILENCE as in pilot entries") — `trim_edges` is a
  no-op and A2 contributes exactly zero. (iii) The 18% figure's phone-class
  split was invalid (manner names did not match the table, §19.1), so
  emphatic-specific loss is UNMEASURED; STIT speech-end disagreement is not
  the same as a lost phoneme. (iv) No local evidence ties any pack Arabic
  error to a word-final token (no valid emphatic instrument exists, §0).
- **Deciding test (T0+T2, §4):** T0 reads `trim_silence_env` from the pack
  checkpoint config — if unset, A2 is closed for that checkpoint without
  further work. If set, T2 (already owed in `STATE.md`/ST2): dry-run
  `trim_edges` on 50 donor + 50 replay clips with a forced-alignment
  last-phone check, oversampling vowel-final vs obstruent-final and
  emphatic-final items; A2 lives only if cuts remove aligned phones.

### A3. (Lack of) normalisation discarding vowel-length/gemination cues

- **FOR:** almost nothing in the trainer path. There is no amplitude
  normalisation in training (Path 1, CODE), and durations are never altered
  by Path 1 or Path 2; a whole-file scalar gain (Path 2) cannot change
  *relative* duration cues within a file.
- **AGAINST (strong):** length/gemination are duration cues; every
  preprocessing stage on the FM path preserves timing exactly (resample and
  clamp are time-invariant; edge trim removes silence, not vowel quantity,
  except under A2's conditional). The live duration risk is **generation-side
  compression** (MEASURED: Arabic generations run at median 2.50 vs 1.68
  words/s with near-zero pauses) — that is a model/timing-supervision
  property, i.e. H-EXPR-style evidence, and it must be reported as a timing
  result, not smuggled into H-PRON. A second, textual length risk is H-FRONT:
  `ː` conflates long vowel and geminate and is unverifiable on the 3/6
  undiacritised texts.
- **Deciding test:** none needed for the preprocessing form (code-closed).
  The generation-compression form is decided by the A/B/C design in
  `ARABIC_AUDIT.md` §5 with duration-ratio endpoints per token class
  (long vs short vowel, geminate vs singleton probes), judged by humans.

### A4. CTC inventory filtering biasing supervision away from emphatics

- **FOR (confirmed for C2-label supervision):** the filter is real, large and
  phonetically targeted. Donor keep rate 63.5% with ≥97.8% of rejects being
  `unmapped` (bounded arithmetic, `ARABIC_AUDIT.md` §3.1); smoke alignment
  coverage ar 19/32 (59%) vs 100% for nine languages (`C2_FORENSIC.md` Q7);
  the floor's vocab demonstrably lacks ˤ-bearing joint units (`sˤ`, `mː`,
  `sː` — `AR_RECEIPT.md`, floors JSON). `map_phones` rejects a row for *any*
  unmapped phone, so rows containing unmapped emphatic/length units are
  preferentially removed from progress supervision. Compounding biases:
  shootout draws were 25% donor / 75% replay against a 48/52 pool
  (`ARABIC_AUDIT.md` §3.2), and the battery contained **zero Arabic items**
  (§3.3), so no C2 result could even see the donor language.
- **AGAINST (as a cause of the pack's Arabic pronunciation):** (i) The C2
  labels supervise auxiliary progress/ending heads only
  (`objective3.py:152-154`); the FM audio loss that teaches pronunciation
  runs on Path-1 rows with no CTC filter (CODE). A pathway from A4 to
  D3BAR-EMA pack audio exists only if that run's FM rows were themselves the
  CTC-filtered labelled pools — UNVERIFIED locally (checkpoint recipe/
  manifest fields decide it, T0). (ii) The exact rejected-phone inventory is
  unknown locally; some phones collapse via equiv/split rules instead of
  rejecting (`C2_FORENSIC.md` Q7), so "emphatics were filtered out" is
  SPECULATION in its specific form. (iii) Training-pool IPA itself
  *represents* emphatics fully (`sˤ tˤ dˤ ðˤ`, geminate emphatics —
  RECEIPT `SEC_D_RECEIPT.md` §d.1, 10,074 rows), and on checkable texts the
  pack `used_ipa` is byte-identical to pool IPA (`AR_RECEIPT.md`) — the
  input teaches emphatics even where the C2 labeller cannot name them.
- **Deciding test (T1, §4):** worker-side reject-by-unit tally (recompute
  `map_phones` over the donor attempt manifest, CPU only) + T0's recipe read.
  If rejects are not emphatic/length-dominated, A4's specific form dies; if
  they are, A4 still only bites pronunciation if T0 shows FM consumed the
  filtered pools. Any successor C2 mechanism needs the tally published and
  Arabic in its battery regardless (`ARABIC_AUDIT.md` §3.3).

### A5. Clamp/mono-downmix side effects (boundary item, low prior)

Mono mean-downmix (`x.T.mean(0)`) of a stereo recording with decorrelated
channels could comb-filter; `clamp(-1,1)` hard-clips any hot recording before
Mimi, adding harshness that a model could learn as voice quality. FOR: both
operations are real (CODE). AGAINST: CV/MLS material is overwhelmingly mono
or dual-mono in practice (UNVERIFIED for the specific donor pool locally);
pack QC clip verdicts PASS 12/12 on displayed files (RECEIPT `QC_REPORT.json`
summary), though training-side clip rates are unmeasured. Deciding test:
donor-pool channel/clip census on a worker (CPU, minutes). Prior: low;
listed for completeness, not promoted.

### A6. Competing non-preprocessing explanation that must be beaten first

Rate compression (MEASURED above) shortens vowels/geminates and starves
emphasis-spread context in the *output* without any preprocessing damage.
Under A6, humans would hear "accent" differences concentrated in timing and
neighbouring-vowel colouring while citation-form emphatic identity (forced
choice on the consonant itself) stays intact. The human gate in
`ARABIC_AUDIT.md` §5.3 separates exactly this: consonant forced-choice +
separate spread judgment + twin false-alarm. Until that gate runs, H-PRON is
INCONCLUSIVE and every A1–A5 mechanism is a hypothesis about an unmeasured
deficit. Note also `AR_RECEIPT.md`'s separation verdict (RECEIPT): on
measurable classes the model realises pool-IPA targets at reference level
(pharyngeal) to slightly below (uvular, n=6 anecdote) — "remaining owner-heard
accent differences are realization/prosody (timing/stress), not frontend
transcription" for those texts. That verdict is itself limited to
representable classes and must not be extended to emphatics.

## 3. Italian expressive: mechanisms, evidence for/against, deciding test

Phenomenon to explain (owner note, identity block, verbatim substance):
"some Italian generations sounded tenser/more aggressive than the human
reference at similar timbre, and a light acoustic screen measured a faster
rate with shorter pauses on `it__13092_11418_000025` (generated speech
6.16 s vs reference 9.06 s). Cause untested." The 6.16/9.06 pair matches
neither total durations (6.32–6.64 s generated / 10.0 s reference in the
diagnostic rows) nor spans (5.50–5.56 / 9.085 s) exactly
(`ARABIC_AUDIT.md` §4.2) — hypothesis-generating screen, not measurement.

MEASURED timing (this audit recomputed `diag_base78`, n=10 Italian rows;
=`ARABIC_AUDIT.md` §4.1): generated vs reference medians — duration
8.76 vs 10.05 s, span 8.31 vs 9.40 s, pause total 0.74 vs 1.09 s, pauses
≥120 ms count 2 vs 4, pause max 0.39 vs 0.47 s, rate 2.83 vs 2.44 words/s,
F0 range 4.67 vs 8.81 st (p10–p90); RMS-in-span medians identical (−34.2
dBFS both). Expressive target row specifically: span ratio 0.706, pause
total 0.92 s in 5 pauses (max 0.37) vs reference 1.22 s in 4 (max 0.53),
rate 2.81 vs 1.98 words/s, F0 median 160.0 vs 158.4 Hz, F0 range 6.71 vs
9.59 st. So the measurable core is: **faster, pauses shorter (not absent —
5 pauses on the target), F0 range narrower**. Two confounders are already
documented: all 10 references sit at 10.00–10.10 s (duration-capped/selected
reference side biases ratios down; `ARABIC_AUDIT.md` §4.1), and the
diagnostic `pvLo`/`pvHi` pair carries identical `prompt_text`,
`prompt_ipa="None"` (literal) and identical generation records — the
slow/fast manipulation is not auditable from the manifest (§4.2).

### I1. Pause trimming in training → rushed delivery

- **FOR:** generations really do compress pauses (MEASURED above), and a
  training corpus whose internal pauses were shortened would teach exactly
  that. The C2 D1 trim exists in the label path (1281 rows) and an
  edge trim exists in the trainer path — trimming as a concept is present.
- **AGAINST (code-closed for the direct form):** `trim_edges` removes only
  leading/trailing silence (`runtime/...:141-159`); no code path removes or
  shortens *internal* pauses in targets, prompts, or C2 rows (the D1 trim is
  trailing-only, `build_c2_pool.py:82-87`). Internal pauses in training
  targets survive intact into Mimi latents. The observed pause compression
  therefore needs a non-trimming cause: prompt rate (I3), general cross-
  language compression (Arabic shows the same pattern, §2; C2 battery
  median duration ratio 0.86 — RECEIPT via `C2_FORENSIC.md` Q1), or the
  capped-reference artefact.
- **Deciding test:** none for the direct form (no such code). The indirect
  form (edge-trimmed targets teach globally tighter timing) is decided only
  by a trimmed-vs-untrimmed matched training comparison — expensive, and
  pointless until T0 shows trimming was even active for the checkpoint in
  question. Do not queue it on this hypothesis alone.

### I2. Loudness normalisation → tense/aggressive impression

- **FOR (display path only, SPECULATION):** the owner heard the pack players,
  which are norm copies where applied. Arabic display gains are large and
  asymmetric (generated up to +12.03 dB). Louder playback at fixed device
  volume can read as more aggressive, independent of the signal.
- **AGAINST:** (i) Training has **no** loudness stage (Path 1, CODE), so
  normalisation cannot have taught a tense voice. (ii) For the specific
  Italian pair behind the note, gains are near-matched: generated
  +7.62/+5.77 dB vs reference +6.54 dB (Δ ≈ +1.1/−0.8 dB) — a ~1 dB level
  difference is a weak lever for a tense/aggressive impression, and timbre
  was explicitly "similar". (iii) The gain is scalar with a −1 dBFS peak
  ceiling: no spectral change, no clipping, F0/pause structure untouched
  (contrast: a *dynamics* compressor would be a different mechanism — none
  exists here). (iv) RMS-in-span medians of raw generated vs reference are
  identical (−34.2 dBFS, MEASURED), so the raw signals do not differ in
  mean level either.
- **Deciding test (T4, §4):** zero-generation blind raw-vs-norm listening on
  the existing pack files (same items, randomised, level-safe presentation).
  If tense ratings follow the norm copy rather than the take, I2-display
  lives; if ratings track the take in both presentations, it dies. Cheap
  enough to run before any GPU work.

### I3. Prompt effects: head-truncated 5 s prompt + prompt-rate adoption

- **FOR (strongest Italian candidate, still SPECULATION):** the prompt the
  model hears is the **first 5 s only** (CODE, Path 1), cut at an arbitrary
  point if the recording is longer. Prompt_5s measurements (MEASURED):
  Italian prompt spans carry median rate **5.11 words/s** (range
  3.80–7.09) vs reference 2.44 words/s — the conditioning prompts are fast
  excerpts in absolute terms, and the two diagnostic expressive prompt
  rates (3.81/3.875 words/s in the manifest) match **neither** the
  `expressive_meta.json` slow/fast characterisation (2.0 / 3.2 words/s)
  nor each other as a rate contrast. The expressive target's reference
  rate is 1.98 words/s — slower than any prompt in the set. A model that
  partially adopts prompt rate (the stated purpose of the expressive
  panel) would produce exactly the observed signature: faster rate,
  shorter pauses, same timbre. A mid-word cut at 5.0 s could additionally
  present a rushed prompt tail as voice/prosody context — SPECULATION, no
  local evidence on where the 5 s cut lands in these prompts.
- **AGAINST:** prompt-rate adoption is the *intended* behaviour of the
  expressive design, not a defect per se; without verified prompt word-rates
  (transcript+alignment, not manifest prose) even the direction of the
  manipulation in the diagnostic rows is unknown (§4.2). Rate compression
  also appears in Arabic, whose prompts are likewise faster than their
  references (prompt_5s median 3.03 vs 1.68 words/s, MEASURED), so the
  confound is not Italian-specific and I3 must be tested with
  rate-verified, rate-matched prompts rather than assumed from one pair.
- **Deciding test (T5, §4):** the preregistered sub-panel in
  `ARABIC_AUDIT.md` §5.2: same target/checkpoint/seed, verified slow
  (2.0 w/s) vs fast (3.2 w/s) prompts with alignment-checked rates,
  endpoints span ratio / pause total+max / rate / F0 range + blind tense
  ratings. Paired CIs; a prompt-rate effect on timing without a tense-rating
  effect is a timing result, not an expressiveness result (§5.3 gate 4).

### I4. Temporal supervision (C2 progress labels) → pause behaviour

- **FOR:** C2 labels hold `remaining` constant over blank/CTC frames
  ("silence consumes nothing", `upbn/progress_labels.py:8-9`), explicitly
  teaching hold-during-pause (`C2_FORENSIC.md` Q3). If that supervision had
  leaked into serving, pause behaviour would change.
- **AGAINST:** the taught direction is pause *preservation*, opposite to the
  observation. The pack generations use native EOS (threshold −1.0,
  countdown 1, identity config) and heads had no stop/serving authority in
  the tested forms (`C2_FORENSIC.md` Q3/Q10, `SHOOTOUT_PREREG.md` as cited
  there); whether D3BAR serving read any progress head is UNVERIFIED
  locally (T0 recipe/config read). Either way I4 predicts the wrong sign
  for rushed delivery and is retained only to close it explicitly.
- **EOS boundary:** pause *max* shortening mid-utterance (target row:
  content resumes after pauses) cannot be a premature-stop effect; H-EOS
  evidence (trails/caps) is inadmissible for H-EXPR, per §0.

### I5. Clamp-induced harshness learned as voice quality (SPECULATION, low prior)

Hot training recordings clipped at ±1 before Mimi could teach a harsher
voice. FOR: clamp is real (CODE). AGAINST: no local evidence of training
clip rates; pack display files PASS clip QC; F0 medians on the expressive
target match reference almost exactly (160.0 vs 158.4 Hz) and F0 *range*
narrows rather than widens — the opposite of a strained/shouted production
pattern, which is one more reason "tense/aggressive" must stay a perceptual
hypothesis until blind ratings exist. Deciding test: training-pool clip
census (shared with A5, CPU) + T4/T5 blind ratings. Do not promote without
both.

## 4. Deciding-test sequence (cheap CPU first; nothing here queued by this audit)

Ordered so each step can kill hypotheses before any GPU hour is spent.
All worker steps are CPU/read-only unless stated; generation steps are
LAN/queue-gated per `AGENTS.md` and need their own preregistration.

- **T0 — checkpoint config read (CPU, minutes; decides A2-active?, A4 pathway,
  I4 serving).** Load `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` config
  on a worker: `trim_silence_env`, recipe/manifest fields, `sources` hashes
  vs `runtime/cpe/bin/train_cpe_distill.py` and the deployed pocket tree.
  Outcomes: trim unset ⇒ A2 closed for this checkpoint; FM manifest = raw
  `ar_donor/R1.jsonl` (not C2-labelled pools) ⇒ A4 has no FM pathway;
  progress heads absent/unused at serving ⇒ I4 closed. Also hash-verify
  which `train_cpe_distill.py` revision actually cached the training audio.
- **T1 — reject-by-unit tally (CPU).** Recompute `map_phones` over the donor
  attempt manifest (4000 seeded rows) and tabulate unmapped phones/units,
  emphatic/length classes separated. Decides A4's specific form. Publish
  with any successor pool receipt (`C2_FORENSIC.md` Q8 LAN fix).
- **T2 — trim dry-run with aligned last-phone check (CPU; already owed,
  `STATE.md` ST2 forensics).** Only if T0 shows trimming was active:
  50 donor + 50 replay clips, `trim_edges` at the run's actual spec,
  forced-alignment end vs cut point, oversample emphatic-final and
  voiceless-obstruent-final items. Gate: <2% of clips cut before aligned
  end (ST2's own criterion) or A2 stays live.
- **T3 — resampler identity + ABX (CPU + listening).** Read
  `pocket_tts/data/audio_utils.py:convert_audio` (deployed revision from
  T0); compare against `resample_poly` reference on CV-ar sibilant/emphatic
  excerpts (bandwidth loss vs aliasing). Human ABX on converted references
  for emphatic identification. Ceiling ABX ⇒ A1 dead for identity.
- **T4 — blind raw-vs-norm display test (zero generation).** Existing pack
  files only: Italian expressive pair + Arabic subset, raw vs norm players
  randomised, tense/aggressiveness + emphatic-spread judgments separated.
  Decides I2-display. Level-safe presentation levels preregistered.
- **T5 — verified prompt-rate A/B (GPU generation, LAN).** Italian sub-panel
  per `ARABIC_AUDIT.md` §5.2 (verified 2.0 vs 3.2 w/s prompts, alignment-
  checked, same checkpoint/seed/target) with §5.3 gate-4 endpoints plus
  blind tense ratings. Decides I3. Arabic analogue: prompt-rate-matched
  prompts in the §5.1 A/B/C design so compression (A6) is not confounded.
- **T6 — human emphatic gate (GPU generation + listening, LAN).** The
  `ARABIC_AUDIT.md` §5 design unchanged (verified-IPA arm B vs archived
  arm A, coverage panel incl. `dˤ/ðˤ/ɣ` and twin frames, recall +
  false-alarm, spread judged separately). Preprocessing arms enter only if
  T0–T3 leave a live mechanism; otherwise T6's B−A contrast is the
  frontend question (H-FRONT), not a preprocessing test, and must be
  reported as such. Boundary item, not conflated with preprocessing: codec
  round-trip ABX on real `q/sˤ` references (Mimi 24 kHz encode→decode,
  already owed in `STATE.md` forensics) — a codec bottleneck would be a
  model-codec finding, not a resampling finding.

## 5. Verdict summary (hypotheses, not findings)

| Mechanism | Verdict from local evidence |
|---|---|
| A1 resample 32/48→24k (FM) / →16k (CTC labels) | SPECULATION, weak for emphatic *identity* (uniform across languages; GEN=REF on pharyngeals through the same chain; implementation UNVERIFIED). T3 decides |
| A2 edge trim cutting final/spread context | CONDITIONAL: code-real risk with a measured general precedent (18% pre-end cuts, §19.1) but phone-specific loss UNMEASURED and activity for the pack checkpoint UNKNOWN. T0 may close it outright; else T2 |
| A3 normalisation discarding length cues | CODE-CLOSED against (no trainer normalisation; timing preserved). Live risk is generation compression (A6), a timing result |
| A4 CTC filter away from emphatics | CONFIRMED as C2-label supervision bias (63.5% donor keep, unmapped-dominated); SPECULATION in its emphatic-specific form (tally missing); NO established pathway to pack FM pronunciation (T0+T1 decide) |
| A5 clamp/mono | SPECULATION, low prior. Pool census decides cheaply |
| I1 pause trimming → rushed | CODE-CLOSED against the direct form (edges only; internal pauses untouched). Indirect form needs T0 + a matched training study nobody should queue yet |
| I2 loudness norm → tense | Training form CODE-CLOSED (no such stage). Display form SPECULATION with near-matched Italian gains against it; T4 decides at zero GPU cost |
| I3 prompt head-truncation / prompt-rate adoption | STRONGEST live Italian candidate, still SPECULATION: prompts are first-5s and fast in absolute terms while the slow/fast manipulation is unauditable in the manifest. T5 decides |
| I4 C2 temporal supervision → pauses | Wrong sign (teaches hold); serving pathway UNVERIFIED. T0 closes |
| I5 clamp harshness | SPECULATION, low prior; F0 pattern argues against a strained-voice reading |

Net: of the brief's named Arabic mechanisms, one (A3) is code-closed, one
(A4) is confirmed only inside the auxiliary-label path with no established
route to the heard deficit, and two (A1, A2) reduce to worker-CPU facts
(T0/T3/T1) that should be gathered before any retraining hypothesis is
entertained. For Italian, the preprocessing forms are code-closed or
near-matched; the live candidate is prompt-side (I3), which is a
conditioning/supervision question, not an audio-damage question. None of
these verdicts touches H-EOS, and H-PRON itself remains INCONCLUSIVE until
a human emphatic gate runs — there is currently no valid instrument reading
on emphatics in either direction.

## NOT verified (no local evidence; do not cite this audit for these)

- `trim_silence_env` / recipe / manifest identity inside
  `checkpoint_003000.pt`, and hash-identity of the local
  `runtime/cpe/bin/train_cpe_distill.py` copy vs the deployed trainer
  revision (T0).
- `pocket_tts.data.audio_utils.convert_audio` resampling implementation
  (anti-aliasing, channel handling) — not present in this checkout (T3).
- Rejected-phone inventory behind the 1666 C2 `reject_unmapped` (T1);
  replay-pool per-language composition (filename only, `ARABIC_AUDIT.md` §3.2).
- Whether D3BAR training consumed CTC-labelled pools for FM, or histories
  read progress heads at serving (T0).
- Where the 5.0 s prompt cut lands in the Italian expressive prompts, and
  the true prompt word-rates of the diagnostic `pvLo`/`pvHi` audios (§4.2).
- Emphatic realisation in either direction, emphasis spread, and every
  perceptual judgment (tense/aggressive, accent) — human gates only (§0).
- Training-pool clip/channel census behind A5/I5.
- Zip-internal manifest fields (listing-only constraint honoured; counts
  here are from `unzip -l` and `ARABIC_AUDIT.md` §1.3).

Method note: counts in §§1–3 marked MEASURED were recomputed in this audit
by read-only local Python over the diagnostic manifest, WAV headers and
`diag_base78.jsonl` (values corroborate `ARABIC_AUDIT.md` where they
overlap); receipts were used only for worker-side facts and cited as such;
code citations are to this checkout plus the local runtime trainer copy,
whose deployed-hash identity is the UNVERIFIED item T0.

