# Expressive fidelity — voice-prompt path trace (§3)

Date: 2026-12-27. Scope: Mac-only code reading, zero SSH/GPU/downloads.
Question: why can timbre match while expressive style (rate, pauses, tension)
does not (owner listening, IT prosody rows), and which stage is responsible?
Method: every stage below cites the code that implements it. `UNKNOWN` marks
where the code in this checkout does not decide the behaviour.

## 0. Inputs examined

- Owner note: `reviews/20261227_evening/owner_listening/OWNER_LISTENING_20261227.md`
  (gallery checkpoint `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` D3b@3000,
  seed 11, cfg 2.0, temp 0.3, voice_sec 5.0; IT prosody rows
  `it__it__13092_11418_000025`, `it__it__5014_4125_000190` heard tenser/more
  aggressive than reference with similar timbre).
- Gallery manifest (only local copies found; `~/Downloads/UPB_listening_latest/`
  does not exist on this Mac — read
  `~/Downloads/UPB_listening_latest_BUILD/pack_final3/manifest.json`, 78 rows,
  schema `upb-listening-gallery/1`, identity block matches the owner note).
- Serving path: `hybrid/tts/phonemes/batch.py` (`PhonemeBatchTTS`), as exported
  under `reviews/20261221_trackc_review/export/.../hybrid/tts/phonemes/batch.py`
  and imported by `experiments/r9/listening/gen_baseline.py:14` and
  `scripts/eval_upb_native.py` (see `experiments/prosody/codec_ceiling.py:52-58`).
- Training path: `runtime/cpe/bin/train_cpe_distill.py:162-179`
  (`cache_audio_rows`), `upbn/train.py:204-228` (`assemble`),
  `upbn/train.py:231-261` (`native_loss`), `upbn/objective3.py:309-322`.
- Gallery builder: `experiments/prosody/listening_gallery.py`.

## 1. Stage map

```
prompt file ──► mono mixdown ──► resample 24 kHz ──► FIRST 5.0 s only ──► Mimi encode
   (no loudness norm, no silence trim on the model path)
        ──► voice latents [Tv≈62, C] at 12.5 fps
        ──► speaker_proj (per-frame linear) ──► prefix tokens
            [bos_before_voice, voice×Tv, text×L] ──► causal transformer (KV cache)
        ──► z_t per frame ──► flow_net (pointwise, LSD 1-step) ──► next latent
        ──► Mimi decode (12.5 fps → 24 kHz) ; EOS head stops the row
```

### Stage A — Prompt file handling (what the model actually hears)

| Operation | Training | Serving/gallery generation | Evidence |
|---|---|---|---|
| Mono mixdown | channel mean | channel mean | `train_cpe_distill.py:171-172`; `batch.py` `voice_latents` (mean over dim 0) |
| Resample | `convert_audio(..., 24000, 1)` | `convert_audio(wav, sr, self.sr, 1)`, `sr=24000` | `train_cpe_distill.py:172`; `batch.py:229` |
| Loudness norm | **none** | **none on model path** | see below |
| Silence trim | **none for prompt** (`trim_edges` applied to target only) | **none** | `train_cpe_distill.py:170` vs `:172-173` |
| Window | first `prompt_s` s, default 5.0 | first `voice_sec` s, default 5.0 | `train_cpe_distill.py:173`; `batch.py:229`; defaults `upbn/train.py:94`, `batch.py:31-32` |

- **Loudness norm is gallery playback only.** `listening_gallery.py:9` states
  players are loudness-normalised copies with originals retained;
  `:361-362` records `norm_gain_db`/`norm_applied`; `:678-688` writes the
  normalised copy. The IT prompt gains (+10.01 dB, +13.01 dB in the manifest)
  therefore describe what the owner *heard in the player*, not what the model
  encoded. The model encoded the raw file. Any argument of the form "the
  prompt was boosted, so it sounded tenser" is structurally impossible for
  generation — but level *does* reach the model unnormalised (Stage C).
- **Crop is a hard head-truncation, not a selection.** Both paths take samples
  `[0, 5.0 s)` verbatim (`pwav[..., : int(prompt_s*24000)]`,
  `train_cpe_distill.py:173`; `batch.py:229`). There is no speech-bounds
  window, no "skip the lead silence", no best-window search in either path.
  Consequence for the gallery IT rows: prompt files are 11.61 s and 10.32 s
  (manifest `prompt.qc.duration_s`), so the model heard only their first
  5.0 s — including whatever lead silence and opening words those files
  contain — while the gallery player presents the full file. The owner note
  already flags "verify the actual voice-prompt segment used vs the one
  reproduced in the gallery" (`OWNER_LISTENING_20261227.md:37-38`); the code
  confirms the mismatch is guaranteed whenever the file exceeds 5 s or opens
  with silence. The AR example row shows the same shape: prompt file 3.888 s
  with `lead_s_est 0.92` (manifest), i.e. ~18% of a 5 s window can be silence.
- **Prompt ≠ target utterance by construction (training).**
  `assign_independent_prompts` (`train_cpe_distill.py:120-139`) deliberately
  assigns each training row a *different* utterance of the same
  (language, speaker), or the row's own recording only when no speaker
  identity exists (`self_prompt`). `upbn/train.py` further refuses
  prompt==target (`train.py:401-402` region: "prompt equals target recording"
  check). Serving has no such constraint, but the model was only ever trained
  under decorrelation. This is the single most important fact for §2.
- **Manifest identity gaps (gallery).** Both IT prosody rows have
  `prompt_speaker = null`, `prompt_text = null`, `prompt_ipa = null`
  (verified in `pack_final3/manifest.json`); every IT row has
  `prompt_text = null`. The `speaker` field (`it-13092`, `it-5014`) is the
  *target-row* speaker, not a verified prompt speaker. Playback identity is
  carried only by `prompt.audio.raw.path` + `prompt.qc.source_name`
  (`13092_11418_000027.flac` for target `..._000025` — same session prefix,
  different utterance). Whether the two files truly share a speaker is
  **UNKNOWN** from the manifest alone.

Preserved / attenuated / lost at Stage A:
- Identity/timbre: preserved (raw level and spectrum intact) *within the
  first 5 s*.
- Rhythm/F0/pause/articulation of the prompt *beyond* 5 s: **structurally
  lost** (never read).
- Lead/trail silence inside the first 5 s: **preserved as tokens** (wasted
  prefix budget; see Stage D) — the prompt's own pause *sequence* enters,
  but see §2 for why the trained network largely ignores its order.
- Absolute loudness/energy: preserved into the codec (no normalisation);
  relative dynamics within the window preserved.

### Stage B — Mimi encode (12.5 fps latents)

- Encode: `mimi.encode_to_latent(wav[None])` (`train_cpe_distill.py:175-176`;
  `batch.py` `voice_latents`). Target and prompt use the identical encoder.
- Frame rate: **12.5 fps** — `samples_per_frame = round(sr / mimi.frame_rate)`
  = 24000/12.5 = 1920 samples (80 ms) per latent frame (`batch.py:172`);
  `frame_limit(..., frame_rate=12.5)` (`batch.py:431`); durations computed as
  `frames/12.5` (`experiments/prosody/eos_repair.py:2310`);
  `upbn/train_repa.py:4` "the flow loss supervises 12.5 Hz codec latents".
  The encoder runs at a higher internal rate and is decimated:
  `ratio = round(encoder_frame_rate / frame_rate)` (`batch.py:173`).
- Latent width `C`/`ldim`: **UNKNOWN** from this checkout (weights/config live
  on workers); code shape is `[Tv, C]` and `Tv ≈ 62-63` for 5.0 s.

What 80 ms frames imply (information-theoretic, independent of weights):
- **Timbre/spectral envelope:** well preserved — this is what a 12.5 fps
  semantic-acoustic codec is optimised for; consistent with owner "timbre
  relatively similar".
- **F0 level:** partially preserved (pitch is encoded in latents, since
  decode must reconstruct voicing), but the *contour* is sampled at 12.5 Hz
  with 80 ms averaging: micro-prosody, jitter/shimmer, and fast pitch
  movements inside a frame are **attenuated/lost**. Median F0 can transfer
  while contour shape cannot be verified from medians (owner note makes the
  same point for row `..._000190`, lines 64-67).
- **Pauses:** preserved only down to ~80 ms granularity; sub-80 ms gaps merge
  into neighbouring frames. Pause *placement* in the prompt is representable;
  whether it is *used* is a Stage-D/E question.
- **Articulation rate / rhythm:** representable as frame-energy patterning,
  again subject to §2.
- **Energy/tension cues:** encoded, but the codec was not trained to preserve
  expressive stress as a first-class channel; **UNKNOWN** how much
  "tension" survives encode→prefix. The codec-ceiling tool
  (`experiments/prosody/codec_ceiling.py`) exists precisely because codec
  attenuation of probe verdicts is an open measured question — it has not,
  in the material read here, been run on expressive attributes.

### Stage C — Voice conditioning (prefix construction)

Sequence, identical in training and serving:

```
voice_emb = Linear(voice_latents, speaker_proj_weight)   # per-frame, no pooling
x = [bos_before_voice, voice_emb (Tv tokens), text_emb (L tokens), bos, audio…]
```

- Training: `upbn/train.py:211` (`F.linear(voice, fl.speaker_proj_weight)`),
  `:217-222` (placement after `bos_before_voice`), docstring `:205`.
- Serving: `batch.py` `stream()`: `v_emb = Fn.linear(voice[None], speaker_proj_weight)[0]`,
  `row = cat([bos_before_voice[0], v_emb, t_emb])`. The prosody tools repeat
  the identical construction (`activation_patching.py:2432-2434`,
  `cfg_tomography.py:328-331`, `activation_capture.py:1289-1291`,
  `prefix_rollout.py:1764-1766`).
- **No pooling, no mean, no statistics vector anywhere in this path.**
  `speaker_proj_weight` is a single linear map applied frame-wise; the full
  `[Tv, C]` sequence becomes `Tv` prefix tokens. The conditioner embedding
  (`flow_lm.conditioner.embed`) is the *text* lookup: it is frozen/bypassed
  in UPB training (`train.py:497` "bypassed by the encoder", `acquire3.py:192`)
  and is not on the voice path at all.
- CFG unconditional row is `[bos_before_voice]` alone — one token, no voice,
  no text (`batch.py` stream; `cross_trajectory_audit.py:69-70`). Voice
  dropout in training zeroes the voice span the same way
  (`train.py:213,239-240`).

### Stage D — Transformer prefix

- One causal transformer consumes prefix + audio tokens; training gathers
  `z` at audio positions after the prefix (`train.py:243-247`); serving runs
  the same transformer with a KV/state cache, prefix first, then one audio
  token per step (`batch.py` stream loop: `inp = input_linear(x_lat)`,
  first step concatenated with prefix, then `fl.transformer(inp, state)`).
- Architecturally, every generated frame can attend to **every** prompt frame
  (subject to the model's attention window — window size **UNKNOWN** in this
  checkout; `batch.py` `rebase_amount` shows a finite `context` is supported
  but its value is config-resident). Sequential prompt prosody is therefore
  *representable*: nothing in the wiring pools it away.

### Stage E — Flow net + autoregressive decode

- Per frame, the transformer output `z` conditions a pointwise flow head:
  `flow_net(z, t, t, x_t)` (`objective3.py:309,322`; serving `_decode` =
  `lsd_decode` with `n_steps=1`, `batch.py:34-36`). The head sees no
  neighbours — all temporal context must already be in `z`.
- The sampled latent (noise scale `temp=0.3`) is fed back as the next audio
  token (`input_linear`), decoded by Mimi in streaming chunks
  (`x * emb_std + emb_mean` → `decode_from_latent`, `batch.py` flush).
- Stopping is a learned per-frame EOS head (`out_eos(z) > -1.0` with
  countdown 1 in the gallery config) plus `max_frames` (375 gallery / 240 in
  `gen_baseline.py:23`). **Duration is not modelled explicitly**: total
  length, pause placement, and articulation rate all emerge from the AR/EOS
  dynamics conditioned on (text prefix, voice prefix, history). This is why
  rate compression (owner screen: IT row 1 generated 6.16 s vs reference
  9.06 s, ratio 0.68) is a generation-prior symptom to test, not a
  preprocessing artefact by itself.

## 2. Identity vs expressivity channels — as implemented

**Disproved hypothesis: "conditioning is a pooled embedding, so prompt
prosody cannot transfer."** The code applies no pooling (Stage C). The voice
enters as ~62 sequential tokens trained end-to-end (the `speaker_proj_weight`
is a trained parameter, grouped with the backbone in `objective3.py:523`).

**The actual mechanism is subtler: sequential in architecture, pooled by
training.** Because `assign_independent_prompts` decorrelates prompt content
and prosody from the target on every training row, any loss reduction that
depends on the prompt's *sequence* (its pauses, its pitch contour, its
words' rhythm) is noise during training; only order-invariant statistics
(speaker timbre, average pitch level, average energy, channel) reliably
predict the target. Gradient descent therefore has every incentive to learn
attention that reads the voice prefix as a *bag of frames* — effectively
pooling inside the transformer — even though the wiring permits sequence
reading. Three supporting observations:

1. Voice dropout forces a usable unconditional path (`train.py:239-240`),
   so the voice prefix is an enhancement, not a hard condition.
2. Prompt content is never supervised: no loss term ever rewards copying
   prompt rhythm/pitch shape to the output. The flow loss supervises only
   the *target* utterance's latents (`train.py:257-258`).
3. The text side, by contrast, *does* carry explicit timing structure:
   word-boundary/stress bits (`PROSODY_BITS`, `upbn/encoder.py:28`) and
   typed boundary events (`attach_boundary_events`, `train.py` cache path)
   shape where pauses/stress can fall — but they encode *where*, not *how
   long* or *how tense*.

Predicted signature (testable in §3): prompt swaps that change only order
(time-stretch, pause removal, F0 contour reshaping at constant mean) should
leave generations nearly unchanged, while swaps that change pooled stats
(different speaker, mean-F0 shift) move the output. If confirmed, the locus
is **training-induced pooling in Stage D**, not Stage A/B/C wiring. Note the
training-time prompt is also head-truncated at 5 s without trim
(`train_cpe_distill.py:173`), so the model additionally learned to expect
possible lead silence inside the voice prefix — another reason lead silence
in gallery prompts (§1A) is unlikely to be the main expressive culprit,
though it wastes ~18% of the voice budget in the worst observed case.

Channel summary (as implemented):

| Attribute | Carried by | Status |
|---|---|---|
| Speaker identity / timbre | voice-prefix frames (sequence) | Preserved; owner-consistent |
| Mean F0 level | pooled frames (learned) | Partially transferable; medians in owner screen roughly match |
| F0 contour shape | sequence (representable, untrained) | Attenuated by 12.5 fps + decorrelated training |
| Pause placement/duration | sequence (representable, untrained) | Same; generation prior decides instead |
| Speaking/articulation rate | sequence (representable, untrained) | Same; AR/EOS prior decides (row-1 compression symptom) |
| Energy / perceived tension | frame energy (present in latents) | Largely prior-driven; no supervision ties it to prompt |
| Prompt words/content | voice frames | Correctly ignored (decorrelated by design) |

## 3. Causal localisation — interventions and predictions

All are inference-only prompt manipulations; text/IPA/seed/cfg/temp frozen.
Hypotheses: **H-pre** (Stage A/B loses it: crop/codec), **H-pool** (Stage D
learned pooling ignores prompt sequence), **H-prior** (Stage E generation
prior imposes its own rate/pause/tension regardless of prompt).

| Intervention | Isolates | H-pre predicts | H-pool predicts | H-prior predicts |
|---|---|---|---|---|
| Prompt swap: same speaker, different utterance (neutral) | sequence use | Output prosody follows new prompt's tail (sensitive to 5 s window content) | ≈ unchanged (same pooled stats) | ≈ unchanged |
| Time-stretch prompt ×0.8 / ×1.25 (resample-speed, pitch-coupled) | rhythm channel | Rate/pauses follow stretch | ≈ unchanged | ≈ unchanged; rate stays at prior |
| Pause-strip prompt (silences removed) vs pause-stretch (×2) | pause channel | Pause pattern follows | ≈ unchanged | ≈ unchanged |
| F0-shift prompt by resample (×0.85 / ×1.18, duration-coupled — state coupling!) | pitch level vs contour | F0 level follows shift | Level follows (pooled stat), contour shape unchanged | Level pulled to speaker prior |
| Same words, different speaker (crossed cell) | content vs style | — | Timbre follows speaker, rhythm unchanged | Timbre follows, rhythm = prior |
| Silence-only / zero-length voice (if code allows: `voice_latents` of silence file; zero frames may break `speaker_proj`/prefix shapes — **verify on worker**) | voice contribution ceiling | — | Falls back to unconditional-like neutral voice | Same prediction; distinguishes "voice matters at all" |

Decision rules:
- Sequence interventions (stretch, pause-strip) move output prosody →
  H-pre/H-pool rejected; sequence *is* read; look downstream (flow/EOS).
- Only pooled-stat interventions (speaker swap, F0-level shift) move output →
  **H-pool confirmed**: training decorrelation is the cause; no inference
  prompt engineering will transfer expressive sequence. Fix would be a
  training change (out of scope here).
- Nothing moves output prosody except seed → **H-prior**: the AR/EOS prior
  dominates; prompt battery then becomes a *negative* control proving the
  prompt path is not the lever.
- Crop-specific signature: prompt variants differing only after 5.0 s produce
  **bit-identical** voice latents (checkable directly: hash `voice_latents`
  output) — a pure Stage-A proof, independent of listening.

## 4. Inference-only battery (LAN-ready; spec in companion JSON)

Fixed across all cells: target texts = the two IT prosody rows (plus their
human references as descriptive comparators, never as generation targets);
sent IPA = manifest `used_ipa` per row; seed 11 (gallery seed) + one held-out
seed (e.g. 12) as robustness; cfg 2.0, temp 0.3, n_steps 1, max_frames 375,
voice_sec 5.0 (gallery identity block). Checkpoint D3b@3000 pinned by SHA.

Crossed design separates CONTENT from STYLE: prompt-content factor
(same words as reference / different words) × prompt-speaker factor
(same speaker / different speaker), plus manipulation cells P4/P5 on the
original prompt, plus P6 ceiling. Same-speaker different-utterance prompts
must come with verified speaker identity (manifest `prompt_speaker` is null
for IT — resolve from source pool metadata on the worker, or the cell is
INCONCLUSIVE by construction).

Measures (existing tools only):
- Duration, speech bounds, pause inventory: `stit.speech_bounds.measure_file`
  + `stit.audio.level_stats` (gallery QC instruments,
  `listening_gallery.py:295-349`; level-invariant bounds are the right choice
  since raw files are unnormalised).
- Prompt-window QC: `stit.prompt_quality.measure` (peak/RMS/clip/activity,
  `listening_gallery.py:349`) — verifies manipulations didn't clip/shift
  level unintentionally. `stit.acoustic` is EXPERIMENTAL energy triage
  (STIT capabilities registry) — usable descriptively, not as a gate.
- Rate/pauses: articulation rate (syllables-or-frames per speech second) and
  pause count/max/median from `stit.speech_bounds` frame levels; F0 median
  and contour correlation prompt↔gen: **gap** — no calibrated F0-contour tool
  was found in-repo (owner screen used uncalibrated numpy autocorrelation).
  Battery specifies median-F0 + contour correlation via a thin LAN script
  reusing the screen's estimator, labelled UNCALIBRATED, or drops contour
  corr until STIT provides one. No emotion attribution from F0/energy ever.
- Speaker similarity: `experiments/prosody/speaker_leakage.py`
  (`sim(gen,prompt) − max donor gap`, embedder-agnostic; default RawNet3 via
  STIT runner). Without a calibration cell (AUC ≥ 0.90, ≥30 pairs/kind) all
  verdicts are `DESCRIPTIVE_UNCALIBRATED` by that tool's own contract — the
  battery therefore includes a same/different-speaker calibration cell from
  real pool pairs before any identity claim.
- Frame counts / EOS behaviour: generation frames + `hit_max_frames`
  (manifest `measures` shape) — detects prior-driven truncation masquerading
  as rate change.

Gates: fail-closed. A cell with unverified prompt speaker, missing sent IPA,
or uncalibrated similarity is INCONCLUSIVE, never PASS. Interpretive pattern
→ verdict mapping is §3's table; the JSON encodes it as `decision_rules`.

## 5. Connection to timing/progress work (no new architecture)

Timing in this model is text-side and qualitative: word-initial/final and
stress bits (`upbn/encoder.py:28`, `PROSODY_BITS`) plus typed boundary events
tell the transformer *where* boundaries are; nothing supervises *how long*
each span lasts — duration emerges from AR/EOS (Stage E). The REPA variant
(`upbn/train_repa.py:140-181`) adds sub-frame teacher grounding on the
*target* side only; it does not touch the voice prefix. The "residual
content" programme (content that remains after timed structure is accounted
for) meets this battery at one point: if H-pool is confirmed, prompt prosody
belongs to the residual the current recipe cannot express, and any future
timing supervision should be evaluated first by whether P4/P5-style prompt
manipulations start to move generations — a cheap inference-only probe
before any training change is proposed.

## 6. NOT verified

- `~/Downloads/UPB_listening_latest/manifest.json` does not exist on this Mac;
  read `UPB_listening_latest_BUILD/pack_final3/manifest.json` instead (same
  checkpoint/78 rows; treated as the gallery manifest, flagged here).
- Mimi latent width, transformer depth/context window, and exact
  `speaker_proj_weight` shape: config/weights live on workers (UNKNOWN).
- Whether `build_prompt_variants.py` trim/swap panels (which exist:
  `experiments/prosody/build_prompt_variants.py`) were ever run on IT rows.
- STIT F0 instrumentation and any calibrated pause/rate verdict thresholds.
- Prompt speaker identity for the two IT rows (null in manifest).
- Zero/silence prompt acceptance by serving code (prefix-shape risk noted).
- No generation was run; every causal claim above is a prediction from code.

## Coordinator amendment 2026-12-27 (Neon Q2 adopted; governs §3-§4 cell design)

1. **Decisive cell added — fixed-Tv post-Mimi latent permutation:**
   permute/time-reverse the ~62 voice-latent frames after Mimi encode,
   before speaker_proj. Tv, frame multiset, marginal spectrum, mean F0,
   energy and silence fraction are preserved exactly; all temporal
   order (rhythm, pauses, F0 contour) is destroyed. Output prosody
   within the multi-seed noise floor ⇒ H-pool at Stage D. Zero DSP
   confounders. This replaces resample-based manipulations as the
   primary H-pool discriminator.
2. **Resample speed/F0 cells downgraded:** sample-rate resampling shifts
   formants (apparent vocal-tract length) together with rate/pitch and
   changes Tv / 5.0 s window content — confounded. If audio-domain
   rate/pitch cells are kept at all, they require formant-preserving
   WSOLA/PSOLA with fixed post-crop speech duration, labelled secondary.
   All manipulations must be defined/post-checked on the exact
   [0, 5.0 s) window the model hears (train/serving truncation), with
   Tv recorded per cell.
3. **Multi-seed noise floor mandatory:** >=5 generation seeds on the
   unperturbed prompt per text before any prompt-effect claim; expand
   beyond the 2 IT gallery texts (>=6-8 verified-speaker texts) —
   seed-11-only cells cannot support mechanism claims.
4. **Stage-A cells added:** [0,5 s) raw vs gain-matched (+10/+13 dB
   pre-Mimi) vs [5,10 s) slice of the same long prompt files; Mimi
   encode->decode codec-ceiling pass on IT references (tests Mimi
   itself as tension source). P6 zero-frame prompt replaced by the
   code's unconditional [bos_before_voice] prefix comparison.
5. **Same-words cells conditional:** same-content/different-speaker and
   same-content/same-speaker cells only if parallel IT recordings are
   verified on the worker AND prompt_speaker identity is resolved
   (currently null on all IT gallery rows — BLOCKED-absent).
   Measures stay duration/pauses/rate/F0-contour/energy only; no
   emotion attribution; speaker-similarity measures must be
   re-calibrated on Mimi-decoded speech before use on generations.
