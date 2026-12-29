# Upstream synthesis for C3 — fork timestamps, EOS interventions, Kyutai RL training, NeuTTS Mini grammar

**Date / accessed:** 2026-12-29 (Mac-only: GitHub primary sources + this checkout; no SSH, no GPU, no model run).
**Relation to prior audits:** extends `reviews/20261229_night/upstream/UPSTREAM_AUDIT.md` and
`reviews/20261229_night/upstream2/UPSTREAM2_AUDIT.md` + `fork_mechanism.md` — read first, **not repeated**.
This file adds only what C3 needs beyond them: (1) causal-availability timing of the fork signal
relative to a *stopping decision*, under UPB CFG/KV/SDPA conditions; (2) maintainer-vs-community
separation for every EOS-adjacent issue/PR; (3) newest Kyutai trainer semantics (target-end, EOS
labels, CFG in training, rollout rewards) with one correction to the prior audit's RL description;
(4) NeuTTS Mini grammar at token level from the native runtime source; (5) hybrid-architecture
assessment against the C3 design (`reviews/20261229_c3/controller.py`, PLAN §13.45–13.46).

**Revisions pinned (re-verified 2026-12-29, unchanged since prior audit except UPB HEAD)**

- Fork: `dpm63/pocket-tts-timestamped` @ `dd0beb98de56fc56f516113a23279a6be937a85c` (HEAD, v1.5.0).
  https://github.com/dpm63/pocket-tts-timestamped
- Upstream: `kyutai-labs/pocket-tts` `main` @ `cf3c1807c2d78b9776cb99c77f4186665a07041f` (HEAD; v4.0.2 lineage).
  https://github.com/kyutai-labs/pocket-tts
- NeuTTS: `neuphonic/neutts` @ `dfd1c3c88297c190f69ca6b7f7b3431373a211fa` (HEAD, package v2.1.0).
  https://github.com/neuphonic/neutts
- UPB checkout HEAD `8add09fc1e5bcfc65e9a86c6e8c60436c5aab974` (moved since prior audit's `4d04dd17`;
  no upstream-facing code fact below depends on the difference).

**Evidence classes used throughout:** `MEASURED` = read in primary source this pass (file:line or
PR/issue body via `gh`); `REPORTED` = author-stated numbers not reproduced here; `INFERRED` =
conclusion drawn from source structure, not directly stated. Prior-audit `MEASURED` facts are
cited as such, not re-derived.

**UPB baseline (from receipts, not re-measured):** Track A RMS controller frontier — v1 hangover
12f gives 0.0% served trail>2s at 1.79% adjudicated content cuts (torture, 616 gens), NOT adopted
(`TRACKA_RECEIPT.md`). C2 shootout NEGATIVE as tested (TF progress/ending heads, 500 steps;
trail>2s diff −1.06pp CI [−4.26,+1.60] includes 0) but free-running progress MAE 0.039 vs clock
0.144 — representation present-but-unused (`C2_READOUT_RECEIPT.md`, PLAN §13.46). C3 = deterministic
controller over {native EOS on guided z, C2 progress on z_cond, ending head on z_cond, decoded-RMS
activity} with fail-closed reasons (`controller.py` docstring, MEASURED).

## 1. pocket-tts-timestamped — causal availability during streaming

Fork mechanism detail is in `fork_mechanism.md` (prior audit); only the C3-relevant timing
questions are sharpened here.

### 1.1 Mechanism (one paragraph, `MEASURED` fork `dd0beb9`)

Read-only seated-head attention readout: after SDPA, `SelectedAttentionCapture.capture_attention`
(`timestamps/alignment.py:65-90`) recomputes per-head `Q·K/√d` over the text-key slice only,
softmax over text keys, reduces via `token_to_unit` overlap matrix, sums/averages over 2–5
searched heads per checkpoint; `WordAlignment.process_frame` (`alignment.py:148-202`) is a
one-pass monotonic FSM (≤1 word advance/frame, never revised) gated by decoded-frame voicing
(RMS > 1e-3, `alignment.py:14-20`). No forced alignment, no ASR, no DTW refinement — streaming
and non-streaming use the identical causal algorithm (PR #280 body, `MEASURED` via `gh`).
Capture cannot influence latent/EOS/audio (fork tests assert audio equality; not run here).

### 1.2 When is a timestamp actually available to a stopping decision? (`MEASURED` + `INFERRED`)

The fork signal is causal on the **audio timeline** but **lagged on the decision timeline** —
the distinction C3 must price in:

1. Frame *t*'s unit scores exist as soon as the backbone step for *t* completes (query *t* vs
   keys ≤ *t*). `MEASURED`.
2. The FSM decision for frame *t* additionally requires the **decoded** frame *t* (voicing gate),
   which is produced by a separate decoder thread: generation thread → `latents_queue` →
   decoder worker splits each decoded batch back into per-frame audio and queues word events
   **before** that frame's `AudioChunk` (`tts_model.py:676-734`, fork; prior audit §6 `MEASURED`).
   Event latency is therefore decoder-batch lag, not lookahead. `MEASURED` (structure);
   wall-clock magnitude `REPORTED` (+0.2 ms/frame on i5-12400F, PR #280; fork end-to-end
   runtime NOT reproduced).
3. Consequence for a controller (`INFERRED`): the fork cursor can gate frame *t+k* decisions
   (k ≥ 1 frame + decode queue), never frame *t*'s own EOS/latent. It is a *trailing* progress
   signal, like Track A's decoded-RMS (which needed a 2-frame streaming-decode path in
   `controller_gen.py`). A UPB serving loop that decodes only at the end (factorial loop)
   cannot consume fork events causally at all without adding that decode-feedback path.
4. One boundary is **not** causal even on the audio timeline (`MEASURED` `alignment.py:167-202`):
   a punctuated final word stays open through trailing silence and is force-closed by
   `finish(audio_end)` at stream end. Its `end_time` is therefore only known retroactively.
   Mid-utterance boundaries are causal; the final-word close — exactly the boundary a tail
   detector cares about — may just echo the EOS decision (prior audit §2.3, concurred).

### 1.3 Adaptation to UPB IPA-prefix cursor under CFG/KV-cache (`MEASURED` UPB-side)

- **Capture site exists UPB-side already.** `factorial_branch_gen.py:111-132` wraps
  `F.scaled_dot_product_attention` and recomputes explicit softmax on captured q/k per step.
  S0 gate (PLAN §13.45, `TRACKA_RECEIPT.md`): stop frames identical 3/3 vs SDPA, stop-EOS agrees
  to 0.002, but strict full-trajectory 1e-3 criterion FAILS (autoregressive amplification from
  bf16 quantum). Recorded strict-fail/mechanism-pass; probe validated for **per-step** readout.
  The fork uses the same recompute trick (post-SDPA QK re-read), so no eager-SDPA switch is
  needed — per-step fidelity is sufficient for a read-only signal, and a controller that stops
  on it intentionally diverges trajectories anyway. `INFERRED` from S0 + fork structure.
- **NaN-pad hazard is UPB-specific and fork-invisible.** UPB KV caches are NaN-pre-filled
  (S0: EAGER2 NaNs from step 1 via `0 * NaN` poisoning). The fork slices a clean single-row
  text span; UPB serves a 2-row CFG batch, right-aligned (`factorial_branch_gen.py:176-194`:
  cond row = `[bos, voice, t_emb]`, null row = bos only, left pads per row). A port must
  slice **row 0 (cond) only**, at `text_start = pad_cond + n_b + n_v`, excluding pad slots —
  otherwise explicit QK matmul over NaN keys poisons the softmax the fork assumes clean.
  Fork's `finish_frame` returns row 0 (`alignment.py:114`) which happens to be cond UPB-side,
  but its row-independent slice is wrong under right alignment. `MEASURED` (both codebases).
- **Unit mapping:** fork maps SentencePiece tokens→words via tokenizer offsets
  (`text.py:185-301`). UPB conditions on encoder IPA-segment embeddings (`cpe.encode_texts`);
  the cursor unit would be the IPA segment group, mapped from encoder segment ids — new code,
  no tokenizer-offset shortcut. `MEASURED` structure; effort `HYPOTHESIS`.
- **CFG caveat (shared with C2):** the cursor measures the **cond branch's** attention plan,
  while the sampled latent/EOS use guided `z = z_null + cfg·(z_cond − z_null)`. Under CFG=2
  the realized acoustics can diverge from the cond plan (the D3 failure mode). The C2 head
  (on z_cond) carries the same caveat and still measured MAE 0.039 free-running under serving
  CFG — empirical evidence the caveat is not fatal on that battery, not a proof for tails.
  `MEASURED` (C2 receipt) + `INFERRED` (shared-caveat reading).
- **Head existence is the open empirical question.** Fork heads are per-checkpoint constants
  searched against CrisperWhisper references (`scripts/timestamp_eval/`). UPB's recorded
  traces average over heads (`region_masses`, `factorial_branch_gen.py:100-109`), discarding
  head identity — CPU replay cannot recover fork scores. Cheapest test = one instrumented
  generation pass with per-head capture on existing capped items (worker, generation-only).
  Whether aligning heads exist for an IPA-trained multilingual backbone (yo included) is
  `UNVERIFIED`.

### 1.4 License

Fork code: **MIT**, `LICENSE` byte-identical to upstream (`MEASURED`, prior audit + re-read
2026-12-29). Weights/voices are separate upstream/HF artifacts, not covered by the fork code
license (see §5 table).

## 2. Issue #66 and EOS/silence discussions — what was actually adopted

All items below fetched via `gh` 2026-12-29 from `kyutai-labs/pocket-tts`. Maintainer =
collaborator-association accounts (manu-lm, gabrieldemarmiesse); everything else is community.

### 2.1 Issue #66 record (`MEASURED`)

- Opened 2026-01-19 by vvolhejn (CONTRIBUTOR); closed 2026-09-03 by gabrieldemarmiesse
  (COLLABORATOR): fork linked, "We can consider this issue done then." No upstream merge;
  upstream `main` @ `cf3c180` has no timestamp code (prior audit, concurred).
- PR #280 (dpm63, 2026-09-01, closed unmerged 2026-09-02): gabrieldemarmiesse declined merge
  explicitly on maintenance burden ("reluctant to bring it in because we don't want to have to
  maintain it") and proposed the standalone-repo + README-listing route, which is what happened.
- Community demand (NONE association): alexboone29 (rejects post-processing overhead on-device),
  gabrielcsapo (Whisper post-hoc sync works), leonaaardob (voice cloning needs timestamps).
  vvolhejn (2026-06-22): won't be prioritized; "definitely a research project."
- **Reading for UPB:** upstream's institutional answer to timestamps is "external fork, MIT,
  not maintained upstream." There is no upstream timestamp API to wait for or to inherit
  correctness from; fork accuracy numbers (MAE 38–72 ms vs CrisperWhisper) are fork-reported
  (`REPORTED`, PR #280 table) and were measured against a post-hoc aligner — see §5 flags.

### 2.2 Maintainer-adopted interventions (`MEASURED` from merged PR bodies, all manu-lm unless noted)

| PR | Intervention | Where it acts | Measured effect (author-reported) |
|---|---|---|---|
| #319 (merged 2026-09-23) | Ignore EOS on first 6 generated frames (0.48 s); `_MIN_FRAMES_BEFORE_EOS = 6` in public serving (`tts_model.py:89`) | Serving stop rule (anti-premature only) | Single-word exact match 90.8%→92.3% (40 words × 2 seeds × 8 voices); 10 frames hurts (85.5%). Sentences unchanged. |
| #334 (merged 2026-09-27) | `end_on_pause`: cut prompt trailing silence, fade 20 ms, append 80 ms silence before encoding voice prompt | Serving prompt prep | Bursts 17/400→0/400 on english_2026-04; WER 2.05%→1.66%; lead silence 0.41→0.32 s (320 gens). |
| #369 (merged 2026-10-14) | `default_eos_threshold` config field (default −4.0, unchanged value) | Serving configurability | None claimed; explicit arg still wins. |
| #353 (merged 2026-10-11) | Replace default English model with Dora-data student (re-aligned, CTC) | Training data | #347 end-repeats worst-checkpoint 22/26/74 → 2/7/1 (of 540/450/120); WER/UTMOS tied-or-better. |
| #394 (merged 2026-10-21) | Loader fallback: unaligned last word ⇒ keep file end (was: trim to previous word) | Training data | 1.15% of Dora rows affected (94% numbers); fixes learned early-stop before final numbers (#393). |
| #397 (merged 2026-10-21) | Loader: skip punctuation-only trailing words in trim decision | Training data | 1.5% FR manifest, 8% YODAS rows. |
| #311 (merged 2026-09-17) | `freeze_head` option; `final_punct_dropout`; `prompt_trim_max_sec` | Fine-tuning options | `freeze_head` freezes **flow_net (sampler head) only** (`training/train.py:127-130` — `MEASURED` this pass); EOS head is NOT covered by this flag. |
| #309 / #244 | Length-bucketed batches (default 20); training code lands | Throughput / repo | Padding ~40%→~1%; no EOS claim. |

**EOS-head freezing, precisely:** there is no general "freeze EOS during fine-tune" option.
EOS freezing exists only inside the distillation setup — `attach_distillation`
(`training/modules/builders.py:118-119`) disables grad on both `flow_net` **and** `out_eos`
because the student regresses the teacher's guidance-combined backbone z (`MEASURED`).
`freeze_head` (#311) is sampler-head-only. Upstream's stance, stated in code structure:
fine-tunes freeze the sampler to preserve latent geometry; distillation/RL freeze both heads
and move backbone state. Nobody upstream trains the EOS head on guided/free-running states
as a supported recipe — UPB's guided-EOS BCE (`objective3.py`, default off, prior audit §3.2)
has no upstream counterpart.

**Sampler / min-length:** no sampler change for EOS was adopted in any item fetched.
Min-length exists only as the anti-premature-start 6-frame guard (#319, public serving only;
trainer `generate()` has no min-frames — `MEASURED` `training/modules/model.py` generate loop).
No minimum-length-for-tails, no EOS-logit bias adoption upstream.

### 2.3 The #347 negative result — upstream's own falsification (`MEASURED`, maintainer statement)

Issue #347 (end-of-sentence repeats, open): manu-lm (COLLABORATOR, 2026-10-11) states the
cause was HiFi-TTS-2 training data ("only weakly learns when to stop at the end of the text")
and lists what did **not** fix it: `eos_threshold`, EMA weights, learning-rate cooldown, and
**an extra stop loss**. A data swap (Dora + CTC re-alignment) fixed it at every checkpoint.
Community data points in the same thread: Shackless (CONTRIBUTOR) — threshold −10 still
repeats 4/30 and cuts 32/180 normal sentences; reporter saeedesmaili — `eos_threshold=-3.0`,
`temp=0.1` did not help. **This is the strongest upstream evidence that stop-rule/stop-loss
tuning does not cure data-driven stopping defects** — directly relevant to C3's scope
(controller = fail-safe bound, not cure) and to UPB's D1-first ordering.

### 2.4 Community anecdotes — NOT adopted, no maintainer endorsement

- #113 (open): max-length-without-EOS. Maintainer gabrieldemarmiesse only requested a
  real-world repro ("quite outside of distribution"). Contributor markd89 traced his case to
  a stale 1.x voice safetensors on 2.0 (recreated export fixes it) — weights/state, not stop rule.
- #6 (open) / PR #242 (open draft, Mayank06711): in-text pause tags. Community hacks
  (ellipsis strings, `[Xs]` zero-concatenation by TerryS94) are external-client splicing —
  silence never touches the model. PR #242 implements `[pause]`/SSML `<break>` the same way
  (draft, syntax undecided with maintainers, unmerged). No EOS interaction claimed by anyone.
- #66 Whisper-sync comment (gabrielcsapo): post-hoc ASR timestamps on-device with memory
  juggling — reported working, explicitly the overhead path alexboone29 rejects.
- #37 (open, visemes): maintainer "I'm not familiar with viseme" — untouched.

**Separation summary:** everything upstream *adopted* for termination is prompt-side (#334),
start-side (#319), configurability (#369), or data-side (#353/#394/#397). No adopted item
adds a progress/cursor signal, an EOS-logit intervention at serving beyond threshold
config, or a free-running stopping loss. The community fork (#280→standalone) is the only
cursor mechanism in the ecosystem, and maintainers deliberately kept it external.

## 3. Current Kyutai training — target-end, EOS labels, CFG, rollout rewards

All `MEASURED` on upstream `cf3c180` source fetched 2026-12-29 unless marked otherwise.
This section *updates* prior-audit §3 with primary lines and one correction (§3.4).

### 3.1 Target-end construction (`MEASURED` `training/dataloader/loader.py`)

- `TRAIL_SEC = 0.2` (`loader.py:109`): "silence kept after the last word, so EOS has a
  consistent target." Applied identically on audio path (`_sample`, `:190-198` region) and
  latent path (`_latent_target_frames`, `:242-246`): target ends at last-aligned-word + 0.2 s.
- `_last_word_end` (`loader.py:130-143`): skips punctuation-only trailing words (#397);
  returns `None` — keeping the **file end** — when the last spoken word is unaligned (#394)
  or no alignment exists. Both fallbacks fail *long* (keep audio), never short.
- Loader comment states the rationale verbatim: "12% of utterances carry >1s of trailing
  silence, and training on it teaches the model to emit silence instead of EOS, so
  generations never terminate." (`MEASURED`)
- Prompt side: `prompt_trim_max_sec` uniform 0..N tail trim (default 0.5 in `DataArgs`,
  `args.py:31`); random word-boundary cut for same-utterance prompt/target split (`_choose_cut`).

### 3.2 EOS labels (`MEASURED` `training/modules/model.py:124-151` region)

- `is_eos = ~mask` with first position forced False; loss = softplus BCE
  (`is_eos·softplus(-logit) + ~is_eos·softplus(logit)`) over the **shifted mask**
  (`[mask[:,:1], mask[:,:-1]]`): valid frames plus the first invalid frame. The longest row
  in a batch has no positive EOS frame (no +1 terminal slot upstream — padding is to
  batch-max T). Weight `eos_loss_weight` default 0.1 (`args.py:177`).
- EOS logits are computed on teacher-forced backbone z (conditioned or CFG-dropped per
  `cfg_dropout=self.training`). No guided-z EOS supervision exists in the plain objective;
  guidance enters only via distillation (§3.3). `MEASURED`.

### 3.3 CFG handling in training (`MEASURED` `model.py`, `builders.py`, `args.py`)

- Plain training: `backbone_z(..., cfg_dropout=self.training)` — text/voice segments dropped
  wholly with `text_dropout`/`voice_dropout` probabilities so one network serves both branches.
- Latent CFG distillation (`distill_cfg_coef > 0`): student (single conditioned pass) regresses
  teacher's **guidance-combined** z: `z_t = z_null + coef·(z_cond − z_null)` (`teacher_z`,
  `model.py:166-175` region), MSE on shifted mask; `flow_net` + `out_eos` frozen
  (`builders.py:118-119`); teacher-cache variant drops the live teacher after seeding (#402).
  Released distilled students then serve at CFG 1 (single pass) — guidance is *baked into
  backbone state*, and the frozen EOS head reads exactly the distribution it was calibrated on.
- Trainer `generate()` mirrors serving CFG-combination (`z_null + cfg_coef·(z_cond−z_null)`,
  `eos_threshold=-1.0`, `eos_countdown=1`, firing frame excluded) — UPB serving matches this,
  public serving differs (−4.0, kept tail frames, min-6). (Prior audit D2/D4, concurred.)

### 3.4 Rollout-based objectives — and a correction to the prior audit

**Gaussian-Z GRPO** (`training/rl/gaussian_z_rl.py`, `MEASURED`): per step, `group` (default 64,
`args.py:125`) free-running rollouts of one text/voice feed `z + σ·ε` (fresh ε per frame,
default σ=0.5546) to the **frozen** sampler head; decoded audio scored by `WhisperWER`
(`training/reward/whisper_wer.py`: reward = −WER capped at 1.0, empty hypothesis = full error,
English-only normalizer with `language="en"` hardcoded). Advantages group-standardized
(length-weighted); loss = score-function surrogate `−A·(ε·z)/σ` on one teacher-forced pass +
anchor MSE to frozen teacher's guidance-combined z. Requires distillation setup
(`args.py:303-304`: live teacher, `distill_cfg_coef>0`, `text_file` set) — hence both heads frozen.
Released recipe (`training/configs/gaussian_z_rl.yaml`, `MEASURED`): weight-noise exploration
(ε = (z′−z)/σ from per-rollout perturbed backbone, `rl.weight_noise=0.21663`, σ=0.0879 as scale
only), Muon, ~1150 steps ≈ 4 h/H100.

**Correction to prior audit §3.2/D11:** prior audit said no-EOS rollouts are "rewardless /
dropped" in Gaussian-Z. Source shows otherwise: `keep = lens ≥ MIN_FRAMES` — a 20 s no-EOS
rollout is **kept**, decoded, Whisper-scored, and receives advantages like any kept row
(`rl_no_eos` is a logged statistic, not an exclusion). Only sub-`MIN_FRAMES` rows drop out.
The *exclusion* behavior belongs to ReFL (below). `MEASURED` (`gaussian_z_rl.py` loss body).

**ReFL/DRaFT** (`training/rl/refl.py`, `MEASURED`): no-grad rollout → teacher-forced backbone
pass on rollout context (`cfg_dropout=False`) → sampler re-applied on rollout's own noise →
frozen Mimi → differentiable UTMOS + wav2vec2-CTC rewards. Rows with no EOS in time
(`lens ≥ max_frames`, max_sec default 20) are **excluded** from reward loss (`ok` mask,
`refl.py:58,66-70`); `refl_len_ratio` logged. No EOS term anywhere in the loss; `out_eos`
receives no gradient from ReFL (`INFERRED` for flow_net: whether sampler params train depends
on the run's distillation setup, which `refl_loss` itself does not enforce — source shows
gradients reaching backbone z through the decode path; head-freeze state is `UNVERIFIED`
for a standalone ReFL run).

**What neither reward contains (`MEASURED`):** no EOS-timing, length, or trailing-silence term.
Termination quality enters only indirectly (WER degradation on overruns; ReFL exclusion).
Upstream treats EOS failure as backbone-state/data calibration — consistent with #347's
"extra stop loss did not fix it" and with heads frozen in every rollout recipe. Whether RL
*caused* any termination improvement in released models is `UNVERIFIED` here (no ablation read).

## 4. NeuTTS Mini event grammar — exact mechanics (`MEASURED` native runtime)

Source: `neuphonic/neutts` @ `dfd1c3c`, runtime `runtime/src/runtime/models/minitts/minitts.h`
+ `minitts.cpp` (2896 lines), Python shell `neutts/neutts_mini.py`. **No Mini training code is
in the repo** — `TRAINING.md` covers NeuTTS Air/Nano (Llasa-style) finetuning only; Mini ships
as gated GGUF weights (`neuphonic/neutts-mini-1`, token-gated download, `neutts_mini.py`
docstring `MEASURED`). Grammar semantics below are therefore *inference-runtime* facts;
how event tokens were supervised in training is `UNVERIFIED` from public source.

### 4.1 Token alphabet and timing grid (`MEASURED` `minitts.h:21-22`)

`FRAME=0, EOS=1, START0=2, END0=6, DUR0=10, DUR_MAX=100, NE=111`; `F=0.08` s/frame (12.5 fps),
`RES=0.02` s (20 ms slot), `STEPS=4` (sub-frame slots). Events:

| Token(s) | Meaning |
|---|---|
| `START0+o`, o∈[0,4) | Unit start at `frames·F + o·RES` |
| `DUR0+g`, g∈[1,100] | Duration **or** gap of `g·20 ms` (20 ms–2 s), role by phase |
| `END0+o`, o∈[0,4) | Unit end at `frames·F + o·RES` |
| `FRAME` (stream `-1`) | One acoustic frame from the flow head |
| `EOS` | Terminate (grammar-gated, §4.2) |

Event and frame tokens interleave in **one stream** fed back through event embeddings
(`ev0 + c`); the same backbone generates both (`minitts.cpp` generate loop, `:2802-2896`).

### 4.2 Grammar FSM (`MEASURED` `Grammar` struct, `minitts.cpp:1304-1382`)

Phases `FREE → STRESS → OPEN → GAP → (PAUSE → STRESS … | TRAIL → EOS)`:

1. **START** (FREE): allowed only at slots ≥ last unit end; sets planned `start`, enters STRESS.
2. **DUR** (STRESS): model immediately states the unit's duration (`end = start + g·RES`),
   *before any frame of the unit is generated*. Optional `dur_floor` masks short DURs for unit 0.
3. **FRAME…END** (OPEN): frames sampled normally; END allowed at slots ≥ start+RES, and
   grammar-forced when the DUR-stated end slot arrives (`slot(end)` fit ⇒ forced `END0+o`).
4. **GAP**: next token must be a DUR-token stating the pause (`until = last_end + g·RES`);
   if last unit, enters TRAIL instead.
5. **PAUSE/TRAIL**: only FRAME returned until the `until` slot, then START (PAUSE) or EOS
   (TRAIL) is forced. EOS additionally requires slot alignment `(e+g) % STEPS == 0`.
6. **Termination invariant:** EOS is unrepresentable before `done == n_units`
   (FREE allows EOS only at `k ≥ n_units`; GAP-last allows it only in TRAIL slot).
   Overrun bounds: `max_frames` cap (settings default 375) and stream length > 4·mf abort;
   Python layer surfaces a 30 s `cut_short` warning (`neutts_mini.py`, `MEASURED`).
7. **Post-hoc consistency audit** (`parse_stream`, `:1409-1450`): violations logged if stated
   DUR ≠ END−START, next START ≠ previous end + stated gap, trailing silence ≠ stated pause,
   or unit count ≠ `n_units`. These are diagnostics, not runtime enforcement beyond the FSM.

Guidance: runtime keeps cond/voice/text branches and combines logits for event sampling with
`event_temp` scaling (`Settings`, generate loop `MEASURED`); exact branch-combination weights
per token class are `INFERRED` from branch structure, not separately documented.

### 4.3 What the grammar is — and is not (`INFERRED` from §4.2 structure)

Timings are **causal intentions emitted before the acoustics exist**: START+DUR pre-commit the
unit's extent; END fires at the stated slot whether or not the sampled frames actually
realized that unit cleanly. The FSM never inspects decoded audio (no voicing/ASR check —
frames are accepted as generated). Skip/repeat/early-EOS are *representationally* impossible
in the normal path, but acoustic skip/repeat is not prevented — it is merely *timed as if*
the plan were realized. Unit count `n_units` counts non-speech-filtered text units
(`make_prompt`, `:474` `MEASURED`); the plan itself (unit list) comes from the caller text,
not from the model.

## 5. Hybrid assessment for UPB (C3 design vs upstream mechanisms)

C3 reference design (PLAN §13.45–13.46 + `controller.py`): **IPA plan** (input segment
sequence, already known — no plan generation needed) → **C2-style learned realized-progress
tracker** (remaining-fraction head on z_cond; free-running MAE 0.039 measured) → **acoustic
evidence gate** (ending head on z_cond + decoded-RMS activity) → **deterministic bounded
controller** (fail-closed reasons, hard `max_frames`, progress veto on silence stops,
recovery windows, repetition guard). Each upstream mechanism judged against that stack:

| Mechanism | Adds beyond C3? | Adaptation cost | License | Causal? |
|---|---|---|---|---|
| Fork attention cursor (§1) | Independent per-segment position signal; cross-check for C2 head; tail-onset localization | High: head search per checkpoint (existence unverified), cond-row/right-align slicing + NaN-pad exclusion, streaming-decode feedback path in serving loop | MIT code (clean); weights separate | Causal (mid-utterance) with decode lag; final-word close retroactive |
| NeuTTS FSM termination invariant (§4) | Already encoded in C3 as progress-veto + FAILED reasons; hard-unrepresentable EOS is stronger | Very high as mechanism (backbone retrain with event tokens); principle is free | NeuTTS Open License 1.1 — blocks code/weights adoption (below) | Causal but pre-acoustic (intent, not measurement) |
| NeuTTS stated-DUR consistency audit | Plan-vs-realized mismatch diagnostic (log stated vs realized END) | Low as diagnostic concept; needs a plan-duration source UPB lacks (reference durations exist per battery item — clock baseline) | Principle only | Diagnostic (post-hoc by design, offline) |
| Upstream min-6-frames (#319) | Nothing for tails; guards premature start-stop only | Trivial (3 lines) | MIT | Causal |
| Upstream `end_on_pause` prompts (#334) | Prompt-side burst prevention; orthogonal to tails | Low (serving prompt prep) | MIT | Causal (pre-generation) |
| Loader trim fallbacks (#394/#397) | Edge-case correctness for D1-clean targets (unaligned last word; punct-only trailing) | Low (data construction) | MIT | N/A (training data) |
| Latent-Z CFG distillation (§3.3) | Eliminates guided-EOS mismatch by serving CFG=1 with frozen heads — a *generation-level* fix, not a controller input | High: distillation run + full retention/composition revalidation at CFG=1 | MIT code; teacher weights upstream terms | N/A (training) |
| Gaussian-Z GRPO / ReFL (§3.4) | Free-running optimization signal (attacks TF→FR shift = M1 v2 motive); **no direct EOS reward** — UPB would need to design one beyond upstream | Very high: group rollouts/step, per-language ASR reward (upstream is English-only Whisper), anchor machinery | MIT code; reward-model weights separate, not audited | Training-time only |
| #347 lesson (data > stop loss) | Ordering evidence: fix target ends first; controller is fail-safe, not cure | None (already D1-first in plan) | N/A | N/A |

**Post-hoc flags (explicit):**

- **Fork head search** is calibrated against CrisperWhisper post-hoc alignments — offline
  calibration only; runtime readout itself is causal. Any UPB head search must label its
  reference aligner as offline instrumentation, never as runtime evidence. (`MEASURED` structure)
- **Fork final-word close** via `finish(audio_end)` is retroactive (§1.2.4) — do not use
  last-word `end_time` as an online tail detector without validation.
- **NeuTTS word timings** are pre-acoustic intentions (§4.3): their apparent precision
  (20 ms grid) must not be read as measured realization. Adopting the *grammar* would import
  symbolic-completion behavior (plan declared complete ⇒ done, acoustics unchecked) — the
  flaw C3's learned tracker + acoustic gate exist to avoid.
- **Whisper/CTC rewards and CTC re-alignment (#353)** are post-hoc per-rollout/per-utterance
  by design — legitimate for training, unusable as serving signals. UPB's acoustic gate must
  stay causal (RMS/ending head), as designed.

**License table (all fetched 2026-12-29):**

| Artifact | License | Consequence for UPB |
|---|---|---|
| kyutai-labs/pocket-tts code + training (`LICENSE` @ `cf3c180`) | MIT (`MEASURED`, first lines + prior-audit byte-identity) | Code/mechanisms adoptable with notice preservation. |
| dpm63/pocket-tts-timestamped code (`LICENSE` @ `dd0beb9`) | MIT, byte-identical to upstream (`MEASURED`) | Attention-capture/FSM code adoptable; cleanest upstream asset for C3 diagnostics. |
| Kyutai HF weights + `kyutai/tts-voices` presets | Separate HF-repo terms, gated repos (`REPORTED` structure; terms not audited line-by-line here) | Not adopted by UPB foundation line in any case; do not redistribute. |
| neuphonic/neutts code + runtime (`LICENSE`, `runtime/LICENSE`, pyproject `license`) | **NeuTTS Open License v1.1** (updated 2026-12-22, `MEASURED`): free research use; commercial use licensed only below $1M/yr entity revenue; condition extends to **Outputs and Derivative Works** (§5a); attribution/redistribution duties (§4); auto-termination on breach (§11) | **Blocks adoption** of code/weights into UPB (public repo, commercial-intent model family): outputs/derivatives would inherit the threshold condition. Ideas/principles re-implemented in UPB's own code remain the only clean path (concurs prior repo verdict). |
| NeuTTS Mini GGUF weights (`neuphonic/neutts-mini-1`) | Same v1.1 + HF-gated acceptance (`MEASURED` docstrings) | Do not download/use for UPB experiments expecting publishable results. |
| Whisper / CrisperWhisper / wav2vec2-CTC rewards | **NOT VERIFIED** (not fetched; upstream pins specific checkpoints in code/configs) | Any UPB rollout-reward design needs its own component license audit before use. |

## 6. Adopt / adapt / avoid

**Adopt (cheap, license-clean, evidence-backed):**

1. Loader edge-case logic from #394/#397 in D1-clean target construction: unaligned last
   spoken word ⇒ keep file end; punctuation-only trailing words never decide the trim.
   Fail long, never short. (MIT; `MEASURED` upstream.)
2. `end_on_pause`-style prompt preparation in serving evals (cut trailing prompt silence,
   short fade + fixed pause) — measured burst elimination upstream; orthogonal to C3 but
   removes a confound from tail/cut measurements. (MIT.)
3. Fork attention capture as a **diagnostic-only** instrument first: per-head capture on
   capped generations (S0-style gate: per-step fidelity vs SDPA, cond-row slicing with
   NaN-pad exclusion), head-existence search per UPB checkpoint. No stop authority until
   agreement with C2 progress + ending head is measured free-running. (MIT code.)

**Adapt (principle, not mechanism):**

4. NeuTTS termination invariant as C3 already encodes it — no success-stop before measured
   progress completes — plus its GAP/TRAIL state separation (internal pause vs trailing
   silence get different budgets); its stated-vs-realized consistency audit as an offline
   diagnostic over battery items (stated = reference-duration clock). No event tokens, no
   backbone retrain, no NeuTTS code/weights.
5. Gaussian-Z/ReFL *concept* as M1 v2 only: free-running, externally-labelled trajectories
   with a termination-aware reward UPB must design itself (upstream rewards contain no EOS
   term). English-only WhisperWER does not transfer to UPB's language set; budget accordingly.
   Latent-Z distillation (CFG-baked, heads frozen) only as a deliberate generation-level
   decision with full revalidation — it changes the serving contract, not just stopping.

**Avoid:**

6. Any NeuTTS code, runtime, or weight adoption (License v1.1 output/derivative encumbrance
   + gated weights + no training code to reproduce from).
7. Threshold/stop-loss tuning as a tail cure — upstream's own #347 negative (threshold, EMA,
   LR cooldown, extra stop loss all failed; data swap fixed it) plus UPB S5 evidence.
   Min-6-frames (#319) likewise: anti-premature only, wrong direction for tails.
8. Fork timestamps as stop authority in v1 of C3: decode-lagged, cond-plan (not guided
   realization), final-word close retroactive, heads unverified on UPB checkpoints.
   Diagnostic first; authority only after a measured free-running agreement study.

## 7. NOT VERIFIED in this pass

1. Fork runtime end-to-end (no weights run; accuracy/overhead remain fork/PR-reported);
   whether aligning heads exist for UPB checkpoints/languages.
2. NeuTTS Mini training supervision for event tokens (no public training code); exact
   branch-guidance combination for event logits.
3. Whether upstream RL/distillation *caused* termination improvements in released models
   (no ablation read); ReFL sampler-head freeze state in a standalone run.
4. HF weight/voice terms line-by-line; Whisper-family reward licenses (flagged above).
5. UPB-side: guided-EOS effect at scale; C3 controller live-smoke results (controller
   exists in `reviews/20261229_c3/`; its validation is outside this synthesis pass).

## Appendix — fetch provenance (2026-12-29)

`gh` 2.96.0: issues #66 (body+6 comments+close), #6, #37, #113, #347, #393; PRs #280, #242,
#244, #309, #311, #319, #334, #353, #369, #394, #397 (bodies via `--json`). Raw source at
pinned revisions: upstream `training/{dataloader/loader.py, modules/model.py,
modules/builders.py, rl/gaussian_z_rl.py, rl/refl.py, reward/whisper_wer.py, args.py,
train.py, configs/gaussian_z_rl.yaml, README.md}`, `pocket_tts/models/tts_model.py`,
`LICENSE`; fork `timestamps/alignment.py`, `models/tts_model.py` (streaming API region),
`LICENSE`, `README.md`; NeuTTS `runtime/src/runtime/models/minitts/minitts.h`,
`minitts.cpp` (Grammar `:1304-1382`, generate `:2802-2896`, `parse_stream` `:1409-1450`),
`neutts/neutts_mini.py`, `LICENSE`, `runtime/LICENSE`, `TRAINING.md`, `pyproject.toml`.
UPB read-only: `PLAN.md` §13.45–13.46, `stage0/TRACKA_RECEIPT.md`, `stage0/C2_READOUT_RECEIPT.md`,
`stage0/factorial_branch_gen.py`, `reviews/20261229_c3/controller.py` (header). Remote HEADs
re-verified by `git ls-remote` (fork `dd0beb9`, upstream `cf3c180`, NeuTTS `dfd1c3c` — all
unchanged from prior audit). Only this file written; nothing committed.

