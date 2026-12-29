# H3 preprocessing audit — UPB vs Kyutai Pocket TTS target construction

**Date:** 2026-12-29. Mac-only (zero SSH/GPU). **Question:** why did control arm
A0 (plain flow+EOS continuation, no progress loss) improve terminal silence on
the C2 shootout battery (p90 trail 6.26→3.10 s, caps 10→4, per `PLAN.md:2427`
citing S74-29) — and which preprocessing divergences could explain the chronic
5–20 s terminal-silence failure at all?

**Revisions pinned (re-verified this pass unless marked)**

- UPB HEAD `6cc95f15f7c5c7e327163a4575b3049196990566`.
  SHA-256 prefixes: `upbn/train.py 99233a49…`, `upbn/objective3.py ff22e296…`,
  `upbn/acquire3.py 2a2bdb64…`, `upbn/progress_labels.py 36d0c812…`,
  `runtime/cpe/bin/train_cpe_distill.py 0766ec88…`,
  `build_c2_pool.py 65e9ea9a…`.
- Kyutai `kyutai-labs/pocket-tts` `main` @ `cf3c1807c2d78b9776cb99c77f4186665a07041f`
  (clone `/tmp/upb_upstream_main/repo`). Line numbers below were read off this
  clone this pass. v4.0.2 trainer identity is carried from
  `reviews/20261229_night/upstream2/UPSTREAM2_AUDIT.md` §header, not re-derived.
- Fork `dpm63/pocket-tts-timestamped` @ `dd0beb98…`: **not re-read this pass**;
  cited only via the two prior audits.

**Relation to prior audits:** extends `../20261229_night/upstream/UPSTREAM_AUDIT.md`
(D1–D10), `../20261229_night/upstream2/UPSTREAM2_AUDIT.md` (D11, guided-EOS
update) and `../20261229_c3/UPSTREAM_SYNTHESIS.md` without repeating them. New
or sharpened here (P-ids): P2 (D1-clean ≠ Kyutai trim), P3 (pool reselection
confound), P4 (codec rounding), P5 (encode context), P6 (duration drop vs
crop), P8 (prompt construction detail), P9 (EMA ramp arithmetic, sharpens D10),
P10 (continuation semantics). P1=P1 of prior D1 restated with UPB-side primary
lines. Cross-references to D2/D3/D8/D11 (serving stop rule, guided EOS,
teacher-forcing) are pointers only — serving is out of this audit's scope.

**Evidence classes:** MEASURED = in-repo receipt/number, cited not re-run;
code-verified = read in source this pass at the pins above; computed = arithmetic
on code-verified constants (script run this pass, Mac); hypothesis = inference,
named falsifier owed.

## 1. The two pipelines, side by side (code-verified)

| Stage | UPB | Kyutai (`cf3c180`) |
|---|---|---|
| Target audio extent | Whole file as encoded; optional env trim only (P1) | Last aligned word + 0.2 s (`loader.py:109,190-198,211-214,239-246`) |
| Over-long rows | **Dropped** if file > `max_s` (20 s) (`train_cpe_distill.py:165-168`) | **Cropped** to `max_duration_sec` (30 s, `args.py:19`) via `_load_window` min-duration (`loader.py:202,213`) |
| Codec encode | Per row, alone (`train_cpe_distill.py:175`) | Per padded batch (`encode.py:36-41`) |
| Frame count / mask | `n = latents.shape[0]` from encoder output; mask = first `n` (P4) | `frames = int(len·12.5/24000)` floor (`loader.py:408`); mask `< frames` clamped to encoded `T` (`encode.py:39-40`) |
| Batch padding | Zeros to `max(n)+1` — unconditional +1 terminal slot (`train.py:183,187-197`) | Zeros to batch-max samples/frames, **no +1** (`loader.py:403-408`, `encode.py:29`) |
| EOS positive | First invalid slot `n` — every row incl. longest (`train.py:268-272`; `objective3.py:96-102`) | First invalid slot — longest row in batch has **none** (`model.py:124-131`) |
| EOS loss | softplus BCE, mean over shifted mask, weight 0.1 (`train.py:84,272`; `objective3.py:101-102`) | Identical formula/weight (`model.py:130-131,151`; `args.py:177`) |
| Voice prompt (train) | Other utterance, same speaker+lang, first 5.0 s raw, untrimmed (P8) | Same-utterance prefix to a word-boundary cut, cap 5 s + uniform tail trim ≤0.5 s (`loader.py:145-180,207-208,111-119`) |
| Batch duration mix | Random shuffle, no bucketing (`train.py:628-630`; `acquire3.py:793-802`) | Length-sorted pools, `num_bucket_batches=5` (`loader.py:372-382`; `args.py:41`) |
| Fork/continue | Parent **EMA** weights, fresh AdamW, warmup 100 + constant LR (`acquire3.py:80,529,146-147`) | `init_from_use_ema=True` default (`args.py:235`; `builders.py:131-142`) |

The single largest structural fact: **UPB's standard path never looks at where
speech ends inside the file.** Everything else in this audit is second-order
next to that — except for explaining A0 specifically, where three confounds
ride along with the one deliberate change (D1-clean pools).

## 2. Divergence register

### P1 — Terminal silence in targets: whole file (UPB standard) vs last-word+0.2 s (Kyutai) [= prior D1, UPB lines new]

- **UPB:** `cache_audio_rows` (`runtime/cpe/bin/train_cpe_distill.py:162-179`)
  encodes the entire recording. The only end-trim is `trim_edges` (:141-159),
  gated on env `UPB_TRIM_SILENCE="lead,trail"` (20 ms frames, 5%-of-peak RMS);
  unset ⇒ identity. `upbn/train.py:363-365` forbids the env only for
  receipt-backed prosody runs; ordinary `acquire3` runs rely on entry scripts
  leaving it unset (C2POOL_RECEIPT: "UPB_TRIM_SILENCE unset, as in the pilot
  entries"). No word-alignment end exists anywhere in the UPB training path.
- **Kyutai:** `TRAIL_SEC = 0.2` (`training/dataloader/loader.py:109`), applied
  in `_sample` (:190-198, rationale comment :191-194: "12% of utterances carry
  >1s of trailing silence, and training on it teaches the model to emit silence
  instead of EOS"), the no-cut fallback (:211-214) and the latent path
  (`_latent_target_frames`, :239-246). Fallbacks fail long: unaligned last
  spoken word ⇒ keep file end (:130-143, #394); punctuation-only trailing
  words skipped (:140, #397).
- **Intentional or accidental:** Kyutai side deliberately designed (comment is
  a stated causal claim). UPB side: **accidental-by-omission, later made
  explicit** — the env-gated `trim_edges` shows the mechanism was known, but
  default-off and outside the checkpoint contract (recorded as
  `trim_silence_env` in `train.py:443,558` only when resuming `train.py`).
  No UPB code comment states a reason to train on whole files.
- **EOS/duration consequence:** every trailing silent frame is a flow target
  the model must *generate* before EOS can fire; the first-invalid-slot
  positive sits after all of them. The duration prior learned is
  "speech + file's trailing silence," whose variance across files is seconds.
- **Measured evidence:** prior audit (MEASURED): SEQTRIM prevention SUPPORTED
  (caps 5→0 ×3 seeds), cure INCONCLUSIVE; upstream #353 data swap fixed
  end-repeats where stop-loss/threshold/EMA/LR-cooldown did not (#347).
  C2POOL_RECEIPT (MEASURED): 1281/5323 pool rows had >0.25 s trail.
- **Smallest causal test:** matched 500-step continuations from one parent on
  identical row sets, wav files differing only by end-trim (see P2 test);
  read raw trail/caps on the permanent battery, controller OFF.

### P2 — D1-clean trim ≠ Kyutai trim (the A0 treatment, precisely)

- **UPB (A0's actual data):** `build_c2_pool.py:77-87` — STIT `speech_bounds`
  energy estimate; if `dur − speech_end > 0.25 s`, rewrite wav cut at
  `speech_end + 0.1 s`; else keep original file untouched. Labels and the
  trainer then encode *that* wav (:88). Lead silence is never removed.
- **Kyutai:** cut at last-aligned-word end + 0.2 s regardless of trail length
  (no 0.25 s dead-band); end from forced alignment, not energy bounds.
- **Intentional or accidental:** deliberate UPB design (SHOOTOUT_PREREG:
  "the hygiene variable is held constant"), but it is a *different operator*
  than upstream's: (a) dead-band keeps up to 0.25 s of trail on ~76% of rows;
  (b) cut point is energy-based speech_end (+0.1 s), which can clip low-energy
  final consonants the alignment-based cut keeps, or stop earlier/later by
  the bounds estimator's calibration; (c) no unaligned-word fail-long rule —
  rows without detected speech are rejected outright (:78-79).
- **Consequence:** A0 learned "EOS after ≤0.25 s trail, usually ~0.1 s after
  energy-end." That is close enough to Kyutai's 0.2 s to plausibly capture the
  P1 effect; residual dead-band predicts a small remaining trail floor
  (~0.1–0.25 s), not seconds. Cannot explain residual p90 3.10 s alone.
- **Measured evidence:** C2POOL_RECEIPT (MEASURED): 1281 rows trimmed;
  acoustic_done positives median 2.0/row — after trimming, the "content done,
  still sounding" tail is ~2 frames, i.e. the operator does what it claims on
  its own terms.
- **Smallest causal test:** three-way matched continuation on the *same kept
  row set*: (i) original wavs, (ii) D1-clean wavs, (iii) word-aligned
  last+0.2 s wavs. (i)-vs-(ii) isolates the trim; (ii)-vs-(iii) isolates the
  operator. 500 steps each is the established local scale.

### P3 — Pool reselection: A0 trained on a filtered population (new)

- `build_c2_pool.py:98-111` hard-drops rows: unmapped phones, no-speech,
  Viterbi-none, label-length mismatch >1. The labeled pools *are* the training
  manifests for A0/A1 (C2POOL_RECEIPT: "A0/A1 use identical labeled pools").
- **MEASURED (receipt):** kept donor 2541/4000 (63.5%), replay 2782/3021
  (92.1%); rejects dominated by `reject_unmapped` 1666 (Arabic inventory).
  S74-31 (PLAN §13.46) already flags "pool hard-dropped unaligned rows; r12
  adopts mask-not-drop" — for the *progress loss*; the flow/EOS loss also saw
  only kept rows in A0.
- **Intentional or accidental:** accidental side-effect of fail-closed label
  building applied to the manifest itself, not a designed duration filter.
- **Consequence:** A0's duration/content prior is the *kept* subpopulation's:
  rows CTC-alignable with the XLSR inventory, speech-detectable, ≤20 s after
  trim. If rejected rows carry longer tails (plausible: unmapped-phone rows
  are Arabic donor rows, a language with known tail problems), part of A0's
  gain is population shift, not trimming. Duration distribution of kept vs
  rejected was not reported in the receipt.
- **Smallest causal test:** P2's (i)-vs-(ii) on the kept set already separates
  trim from reselection; add (iv) original full pools, same steps/seed. If
  (iv) ≈ parent and (i) ≈ (ii) > (iv), reselection is the active ingredient.
  CPU-only pre-test (no training): compare trail-duration distributions of
  kept vs rejected rows from pool-build logs — if identical, P3's prior
  effect is near zero and the test can be skipped.

### P4 — Codec frame rounding: encoder-padded partial frame (UPB) vs floored frame count (Kyutai)

- **Shared base:** Mimi 12.5 fps (`frame_rate: 12.5`, e.g.
  `pocket_tts/config/english_2026-09_24l.yaml:34`); `frame_size = 24000/12.5 =
  1920` samples (`models/mimi.py:67-69`). `encode_to_latent` pads input to a
  full final window via `pad_for_conv1d(x, frame_size, frame_size)`
  (`mimi.py:115-121`; `modules/conv.py:21-35` — zero-pad at end so the last
  window is full). Frame *t* therefore covers samples `[1920t, 1920t+1920)`,
  frame-start aligned, with the final frame zero-extended.
- **UPB:** encodes the exact wav alone → `n_lat` includes the partial final
  frame (ceil). EOS positive sits at slot `n_lat`, i.e. after a frame that may
  be mostly encoder zero-padding. Prompt likewise: 5.0 s → ceil(120000/1920) =
  63 frames.
- **Kyutai audio path:** batch wav zero-padded to max sample length, encoded
  jointly; mask length `frames = int(len(w)·frame_rate/sample_rate)`
  (`loader.py:408`) **floors** — a 100 ms partial tail frame is encoded but
  masked out of flow and EOS. Prompt frames also floored:
  `max(1, int(n·12.5/24000))` (`loader.py:413-416`) → 62 for 5.0 s. Latent
  path truncates identically: `int(min(…)·frame_rate)` (`loader.py:245`).
- **Intentional or accidental:** both deliberate on their own terms (Kyutai
  floor is an explicit length computation; UPB inherits encoder output shape).
  The *divergence* is unremarked in UPB code — no comment acknowledges the
  extra partial frame.
- **Consequence:** UPB's EOS positive is on average ~0.5 frame (40 ms), at
  most 1 frame (80 ms) later than Kyutai's convention for the same wav, and
  the last flow target can be a frame whose content is ≥50% zero-padding.
  **Magnitude falsifies P4 as a primary cause** of 5–20 s trails: it predicts
  O(0.1 s) shifts. It matters only for sub-100 ms trail accounting and for
  C2 label alignment (below).
- **Label-side rounding (C2 only):** `progress_labels.py:34` groups CTC frames
  (50 fps assumed, ratio 4) with `ceil(len/4)` latent frames; `fit_len`
  (`build_c2_pool.py:64-68`) truncates or last-value-pads labels to `n_lat`;
  collate tolerates ±1 and slices (`train.py:209-213`). `remaining_fraction`
  is frame-start (:51-58: phones consumed in frames < t), matching causal
  `z[t]`; `acoustic_done[t] = 1 iff t ≥ ceil(end_s/0.08)` (:112-113) is also
  frame-start. Both conventions are internally correct; the ±1 slack absorbs
  the P4 rounding difference between builder-side and trainer-side encodes
  (they are the same wav, so in practice exact).
- **Smallest causal test:** none needed for the failure question (magnitude).
  For completeness: recount EOS-positive slot minus `speech_end/0.08` over a
  pool under both conventions on CPU; expected difference ≤1 frame.

### P5 — Encode context: per-row (UPB) vs zero-padded batch (Kyutai)

- UPB encodes each wav alone (`train_cpe_distill.py:175-176`), then zero-pads
  latents in collate. Kyutai encodes the zero-padded batch jointly
  (`encode.py:37,41`); the Mimi encoder transformer (`mimi.py:123`) attends
  over pad frames too, so valid-frame latents of short rows are computed in
  the presence of trailing zero frames.
- **Intentional/accidental:** Kyutai structural (batch encode); UPB structural
  (cache per row). Neither documents it.
- **Consequence:** hypothesis-level only: encoder-context leakage could shift
  short-row latents near their ends. UPB's per-row latents are the cleaner
  object (and match single-utterance serving encodes). Direction, if any,
  favours UPB; cannot explain UPB trails.
- **Smallest causal test:** CPU encode of one short wav alone vs in a padded
  batch with a long row; max latent difference on valid frames. Minutes of
  CPU on a worker; no training.

### P6 — Duration handling: drop >20 s (UPB) vs crop at 30 s (Kyutai)

- UPB: `sf.info.duration > max_s` (default 20.0, `train.py:93`,
  `acquire3.py:170`) ⇒ row dropped, counted (`dropped_long` in config,
  `train.py:554-555`). D1-clean trimmed files are re-measured at their new
  duration, so trimming can *rescue* rows into the pool.
- Kyutai: `_load_window(..., min(end−cut, max_duration_sec))` crops the
  target at 30 s (`loader.py:202,213`; `args.py:19`) — the row survives with
  its EOS positive at the crop boundary (mid-speech EOS supervision on such
  rows, a known upstream wart, bounded by the 30 s cap).
- **Consequence:** UPB's drop biases the trained duration distribution short
  and removes exactly the longest-tail rows from supervision — wrong direction
  to explain long trails; if anything it should shorten outputs. Its H3
  relevance is interactional: in A0, pool = P3-filtered *and* ≤20 s-after-trim.
- **Smallest causal test:** CPU recount of pool durations before/after trim
  and drops (receipt data + manifests on worker); training test not warranted.

### P7 — Terminal slot and EOS loss weighting (prior D7, quantified)

- UPB collate unconditionally allocates `t_max = max(n)+1` (`train.py:183`);
  the extra slot carries `mask=False`, zero latent, and `shifted` mask makes
  it the EOS positive for **every** row. Kyutai pads to batch-max `T` with no
  +1 (`encode.py:27-29`): the longest row of every batch has no positive and
  its last valid frame is trained as EOS-negative only (`model.py:124-131`).
- Loss formula and weight are byte-identical in effect: softplus BCE over the
  shifted mask, `eos_weight=0.1` both sides (`objective3.py:96-102` =
  `train.py:268-272` = upstream `model.py:130-131`). Flow loss touches valid
  frames only on both sides (`objective3.py:202-206`; `model.py:133-149`).
- **Consequence:** UPB's convention is strictly more favourable (every row
  teaches one positive). One positive per row diluted over `Σnᵢ + B` shifted
  slots means longer batches-rows have smaller per-row EOS gradient share —
  identical upstream. P7 cannot explain UPB tails nor the A0 gain (constant
  across C0/A0). Listed for completeness; prior audit concurred ("Low").
- **Falsifier:** none owed — direction is wrong for the failure. If a future
  change removed the +1, expect one fewer positive per batch (the max row).

### P8 — Voice prompt construction

- **UPB training:** `assign_independent_prompts` (`train_cpe_distill.py:120-138`)
  picks another recording of the same (language, speaker), deterministic by
  `seed:filename`; rows with no mate are **dropped**. `cache_audio_rows`
  encodes `pwav[..., :5.0 s]` (:171-173) — first 5 s of that file, **no
  `trim_edges` on the prompt** (trim applies to target only, :170, when env
  set), hard cut wherever 5 s lands (mid-word possible), leading silence of
  the prompt file included. Frames: 63 at 5.0 s (P4). `self_prompt` rows keep
  their manifest prompt (:126-128; the prompt≠target guard at
  `train.py:418-420` / `acquire3.py:567-569` still applies).
- **Kyutai training:** prompt is the same utterance's prefix up to a random
  word-boundary cut ≥1 s from both ends (`_choose_cut`, `loader.py:145-180`),
  capped at `max_voice_prompt_sec=5` (`args.py:25`) plus
  `prompt_trim_max_sec` uniform 0..0.5 s tail trim (`loader.py:111-119`;
  default 0.5 at `args.py:31` — code-verified value, plumbing from args into
  the loader not traced this pass). No-alignment fallback: random window of
  the same file (:216-223). Latent path mirrors this in frames (:248-266).
- **Intentional or accidental:** UPB's independent-prompt rule is deliberate
  (anti-copy; `train.py:418-420` hard-fails prompt==target). The untrimmed
  first-5s prompt is unremarked. Kyutai documents the copy-risk rationale
  (`loader.py:150-155`).
- **Consequence for EOS/duration priors:** indirect. A prompt containing
  leading silence or a mid-word cut changes the voice-prefix distribution the
  backbone conditions on; any duration effect would act through general
  conditioning shift, not target structure. Prior audit measured prompt-tail
  effects as small speaker-confounded shifts (STATE receipts) and rated the
  matched 5 s train/serve regime nil (D6). No mechanism here produces
  multi-second *terminal* trails specifically.
- **Smallest causal test:** reuse P5-style probe — battery items re-generated
  with edge-trimmed prompts (serving-side, generation only). Prior audit's
  E-B A/B remains the owed form; not repeated here.

### P9 — EMA semantics: ramped decay (UPB) vs constant 0.999 (Kyutai) [sharpens prior D10]

- **UPB:** `ema_decay_at(step, decay) = min(decay, (1+step)/(10+step))`
  (`train.py:176-177`), used by `EMA.update` (:325-328). At step 1 the decay
  is 0.18 — the shadow jumps 82% toward live weights in one step.
- **Kyutai:** constant `self.decay` every update (`training/checkpointing.py`,
  class `EMA.update`; `args.py:207` default 0.999).
- **Computed this pass (Mac, from the code-verified formula):** parent-weight
  retention in the shadow after N fork steps = Π d(s). UPB ramp: N=100 →
  2.2e-12; N=250 → 7.7e-16; **N=500 → 1.7e-18**; N=1000 → 3.4e-21. Kyutai
  constant: 0.999^500 = **0.606**. Effective averaging window of UPB shadow at
  step 500: `1/(1−d(500)) ≈ 57` steps.
- **Intentional or accidental:** the ramp is a deliberate from-scratch warmup
  (shadow starts at init weights). Its interaction with **short forks** —
  where the delivered "EMA" checkpoint contains essentially none of the
  parent — is undocumented in UPB code. On a fresh `acquire3` fork the shadow
  is cloned from live params loaded from parent EMA (`acquire3.py:529,704`);
  the resume-only restore (:725-726) does not apply. (`train.py` forks do
  restore the parent shadow, :540-541 — the two trainers differ here.)
- **Consequence:** the shootout battery evaluated **A0-EMA** (C2_ARMS_RECEIPT:
  `SA-N28-C2BATT{A0,A1}-EMA`). Under P9, "A0-EMA" ≈ average of roughly the
  last ~57 raw steps of A0 — i.e. close to A0-raw — while the parent reference
  D3A3000-EMA is a long-run average. The C0→A0 comparison therefore conflates
  "500 steps on D1-clean pools" with "delivery switched from long-average to
  recent-average." If the raw trajectory's tail behaviour improved during
  those 500 steps for *any* reason (including P10 continuation), the ramped
  EMA delivers it unattenuated, whereas a constant-0.999 EMA would have kept
  ~61% parent and shown a much smaller gain.
- **Smallest causal test (generation-only, no training):** evaluate A0-**raw**
  on the identical battery. Raw ≈ EMA ⇒ delivery mechanism inert, P9 ruled
  out for H3. Raw ≪ EMA ⇒ P9 is load-bearing and the "EMA" labels in past
  short-fork readouts need reinterpretation. Second probe: replay the ramp
  arithmetic on logged checkpoints is impossible post-hoc (needs per-step
  raw weights) — the raw/EMA battery pair is the cheap discriminator.

### P10 — Continuation semantics: fresh optimizer + warm restart (both arms)

- A0 is a fork (`acquire3`): parent EMA weights loaded (:529), **fresh AdamW**
  (no moment carry-over; resume would restore, :719), LR warmup 100 steps then
  constant (`lr_min_ratio` default 1.0, `acquire3.py:146`; `lr_factor`
  `train.py:165-173`), seed 23 start (:487-489), 500 steps × batch 8.
- Kyutai fine-tuning shares the shape (`init_from_use_ema`, `builders.py:131-142`)
  but nothing forces a 500-step constant-LR restart to be tail-neutral:
  continued training on *any* fixed pool sharpens that pool's duration prior.
- **Consequence:** "plain continuation" is itself an active treatment. C0
  (parent, no extra steps on these pools) vs A0 confounds continuation with
  data. This is the null hypothesis P2/P3 must beat.
- **Smallest causal test:** the P3 test's arm (iv)/(i) — 500 steps on original
  wavs of the same kept rows. If that alone recovers most of the gain, P1/P2
  are not the explanation for H3 (they may still explain the chronic failure).

## 3. What the priors predict, in one paragraph each

**Terminal-silence duration prior.** The flow head learns to emit silence
frames because targets contain them (P1); EOS can only fire after them (P7
slot placement). Trail length in generations should then track the *target
trail distribution* of the training pool: heavy right tail (files with
multi-second trails) ⇒ occasional 5–20 s generated trails and caps when the
sampled trail exceeds `max_frames`. This predicts exactly the observed
signature (p90 seconds-scale, caps, per-language worsening where files trail
more) and predicts P4/P7/P8-scale effects (≤0.1 s, prompt conditioning) are
invisible at this scale. Code-verified structure; the trail-distribution
tracking itself is MEASURED only via SEQTRIM/#353-style interventions cited
in P1, not via a UPB trail-distribution↔generation-trail join (owed, CPU).

**Why A0 improved.** A0 changed three things at once vs C0's history:
trimmed targets (P2, deliberate), filtered population (P3, accidental),
and delivery via ramped-EMA-after-500-fresh-steps (P9+P10, structural).
All three point the same direction (shorter trails). The shootout as run
cannot attribute the gain among them; §4's tests can, cheaply.

## 4. Ranked divergences for the 5–20 s terminal-silence failure

Ranked by plausibility as causes of the *chronic* failure (not the A0 delta),
each with its falsifier. Prior D3 (guided-EOS mismatch) and D8/D11
(teacher-forcing amplification) remain cross-referenced candidates from the
prior audits; they are serving/objective-side, outside this preprocessing
audit's evidence, and are not re-ranked here.

1. **P1 — whole-file targets (no end trim in standard UPB path).**
   Predicts seconds-scale trails tracking pool trail distribution.
   *Falsifier:* matched continuation (P2 test arm i) on original wavs shows
   the same gain as D1-clean (ii) ⇒ P1/P2 not active; or CPU join shows pool
   trail distribution has no >1 s mass while generations trail 5–20 s.
2. **P2-residual — D1-clean dead-band/operator (for the post-A0 residue,
   p90 3.10 s).** Keeps ≤0.25 s trail and cuts on energy-end+0.1 s.
   *Falsifier:* arm (iii) word-aligned +0.2 s shows no further gain over
   (ii) ⇒ operator choice inert, residue lives elsewhere (D3-class).
3. **P9+P10 — EMA-ramp delivery after short fresh-optimizer continuation.**
   Explains delivery/attenuation of gains, not their origin; ranked here
   because it governs every short-fork readout's meaning.
   *Falsifier:* A0-raw battery ≈ A0-EMA battery (generation-only test).
4. **P3 — pool reselection (36.5% of donor dropped, Arabic-heavy).**
   Plausible contributor to yo/Arabic tails specifically.
   *Falsifier:* CPU kept-vs-rejected trail distributions identical, or
   arm (iv) full-pool continuation matches arm (i).
5. **P8 — untrimmed first-5 s independent prompts (leading silence, mid-word
   cut).** Conditioning-side only; no terminal-specific mechanism.
   *Falsifier:* prompt-trimmed regeneration A/B (prior E-B) leaves trails
   unchanged.
6. **P6 — drop->20 s instead of crop.** Biases duration prior *short*;
   wrong direction for tails, listed to close the register.
   *Falsifier:* CPU duration recount shows negligible dropped mass.
7. **P4 — codec partial-frame rounding (≤80 ms).** Ruled out as primary by
   magnitude; relevant only to label/EOS slot accounting at frame precision.
   *Falsifier:* recount shows >1 frame systematic offset (would indict the
   label builder instead).
8. **P5 — batch-encode context leakage (Kyutai-side wart, absent UPB).**
   Wrong direction; UPB is the clean side.
   *Falsifier:* CPU encode probe shows zero valid-frame difference.
9. **P7 — missing +1 slot / longest-row-no-positive (Kyutai-side).**
   UPB already favourable; constant across arms.
   *Falsifier:* none owed (direction wrong); removing UPB's +1 is predicted
   to slightly worsen EOS supervision, testable if ever proposed.

**A0-gain sub-ranking (why the control improved):** P2 (deliberate trim) >
P10 (plain continuation) ≈ P9 (delivery) > P3 (reselection). The P2/P3 test
arms (i)/(ii)/(iv) plus the A0-raw generation test jointly discriminate all
four at a cost of two 500-step continuations and one battery generation —
within established local scales, GPU work for the coordinator to queue.

## 5. NOT verified

1. **Worker-side facts:** vendored pocket-tts tree identity/hash on DGX,
   foundation Mimi config actually loaded there (`frame_rate=12.5` verified
   only in upstream yamls + the ratio-4 assumption in `progress_labels.py:6-8`;
   CTC 50 fps from the wav2vec2 stride was not re-measured), pool manifests'
   trail distributions, A0/A1 checkpoint payloads. All Mac-only scope.
2. **A0 battery numbers** (p90 6.26→3.10 s, caps 10→4): taken from
   `PLAN.md:2427` / STATE S74-29 summary; battery JSONs not re-analyzed here.
3. **SEQTRIM primary receipt** not re-read this pass; cited as MEASURED via
   UPSTREAM2_AUDIT §3.3. No UPB trail-distribution ↔ generation-trail join
   exists in evidence read here.
4. **Kyutai plumbing:** `prompt_trim_max_sec` args→loader wiring (value read
   at `args.py:31`, call chain not traced); `training/train.py` EMA update
   cadence beyond grep hits (:315-316); RL/distill rows carried from prior
   audits, not re-read (out of preprocessing scope).
5. **STIT `speech_bounds` calibration** on these pools (energy-end bias vs
   word alignment) — the P2 operator question is empirical and unmeasured.
6. **Serving-side prompt prep** (Kyutai `end_on_pause` vs UPB raw prompt at
   serve time): only spot-checked via `factorial_branch_gen.py` prompt
   capture (:298-309); full serving parity is prior-audit D5 territory.
7. **Fork mechanism** (`dd0beb98`): not re-cloned or re-read this pass.

*Ownership: this file only. No other files written; no SSH/GPU; no commit.*

---

## Coordinator errata (2026-12-29, Helium XHigh challenge — appended, original text intact)

1. **P9 falsifier corrected.** The claim that `A0-raw ≈ A0-EMA` would rule
   out P9 for H3 is logically invalid and is withdrawn. Between C0 and A0
   (both fresh `acquire3` forks, pending LAN preflight P1), ramped EMA is
   not a mean-shift confound; it is a *variance amplifier* (~57-step
   effective window at step 500, repeats concentrated inside it). Parent
   retention (ramped ≈1.7e-18 vs constant-0.999 ≈0.606) remains **UNTESTED**
   by any raw-vs-EMA comparison; only a constant-decay fork tests it.
2. **P10 parent mislabel corrected.** C0 is not the parent of A0. The
   parent is `D3A3000-EMA` (p90 6.08 s, capped 11/188); C0 ran 500 steps on
   the pilot pool (6.26 s, 10/188). Continuation is therefore held fixed
   between C0 and A0, and the confound set is pool/delivery, not dose.
3. Length bucketing (Kyutai `num_bucket_batches=5` vs UPB shuffle) and
   prompt-mate reassignment under filtering are added to the H3 confound
   list (LAN_PLAN Stage 0/2). See `HELIUM_RECONCILIATION.md`.
