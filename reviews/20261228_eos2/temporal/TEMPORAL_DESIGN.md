# Temporal design — one shared temporal state for completion, pauses and rate

Date: 2026-12-28. Mac-only, zero SSH/GPU. Design audit deepening
`reviews/20261228_temporal/SUPERVISION_AND_RHYTHM_AUDIT.md` (read first;
its inventory and correlations are **not** repeated here except where this
audit re-derives or extends them) under `PLAN.md` §13.41 (P0 attention-cursor
diagnostic + on-manifold training, P1 factorised heads, P2 joint-progress
Stop-Gradient Twin gated on `words[]` QA). Companion evidence:
`reviews/20261228_eos/EOS_EVIDENCE_MAP.md` (§-refs below without prefix are
to that map) and `EOS_CANDIDATE_MECHANISMS.md` (candidates D/A/C/B/E).
Code claims were re-read in this checkout this window; file:line given for
every load-bearing one. Status: **design only** — nothing here is measured
on a model. GPU-h figures are anchored estimates (±50%), not quotes.

Synthetic prototype: `temporal_labels.py` + `test_temporal_labels.py`
(7/7 pass both as script and under pytest, Mac, this window; one
test-arithmetic bug was caught by the first run and fixed in the test —
the module was correct). It validates label-mapping and manipulation
*harness logic on synthetic inputs only*. It is not evidence about any
checkpoint.

## 0. Premises inherited (do not re-litigate)

1. Frozen-state serving monitors are closed (map rows 1–6, 9): no
   per-frame readout on a frozen backbone lifts over the existing EOS tap
   in free-run states (G1 margin 0.0), and TF-trained signal does not
   transfer (G2b 0.639). Any temporal head proposed below must therefore
   *change the backbone during training* (Level II) and prove itself
   free-running, or be dropped at export. TF-only evidence is inadmissible.
2. There is no premature-truncation headroom (row 16: suppression oracles
   0/18 PT + 0/30 AR recover zero content). Temporal supervision aimed at
   "stop later" is aimed at a nonexistent defect. Live endpoints: late
   stop / silent tail, caps, babble/extra content, stop-time compression
   (`stop ≈ 0.2·Tend + 0.5·Lsym`), internal omission (unmeasured), and —
   new in this audit's scope — pause placement and speaking-rate fidelity.
3. The TF EOS computation is content-plan × acoustic-end × total-length
   (rows 18–19, §71b corrigendum: pure timer **and** pure
   progress×silence both rejected). A single scalar progress variable is
   not obviously sufficient where TF shows an interaction; the design in
   §1 keeps the factorisation visible.
4. Free-run failure is closed-loop (TF/free calibration r = 0.16). Training
   must include noisy history (`history_noise` exists,
   `upbn/objective3.py:149-150`) and evaluation must be free-running.
5. Standing traps (map §7): delays-but-babble, caps-down-by-omissions-up,
   clock masquerade (must beat elapsed-matched **and** prompt-aware-clock
   baselines), single-seed rescue. Both-seeds + battery-v2 content leg is
   the arbiter for every experiment below. Global EOS bias/threshold
   shifts are falsified as cures (row 14) and threshold *replay* cannot
   select a serving rule (map §5.2) — serving probes must generate.
6. Objective constraint: no additional inference-time modules. Trained-in
   heads/state inside the model are compatible; an external FSM/aligner
   at serving is a separate guarded-serving claim and is labelled as such
   wherever it appears below.

**One new descriptive result (this window, local file only):** recomputation
of `reviews/20261227_night2/staging-gallery27/diag_internal/diagnostics.jsonl`
(12 rows: 10 AR + 2 IT pitch-variant rows of one base text; effectively
~7 independent texts — weaker than "n=12" suggests). Beyond the prior
audit's correlations, the *spreads* discriminate the mechanism:

| Quantity (prompt → generated) | OLS slope | SD ratio gen/prompt | Reading |
|---|---|---|---|
| F0 median | **0.81** | **0.98** (35.6 → 34.9 Hz) | Level transfers at full spread |
| Speaking rate (words/s) | **−0.06** | **0.33** (1.41 → 0.47 w/s) | Spread collapses 3× to backbone mean ≈2.7 w/s |
| F0 contour (per-row corr) | mean ≈ **0.15** | — | Contour does **not** transfer (level only) |

Generated internal pauses (≥120 ms energy measure) are exactly zero in
**9/12** rows vs 2/12 prompts. Paired alt-cells of one base text behave the
same way: prompt F0 119/154/189 Hz → generated 127/148/229 Hz (follows),
prompt rate 5.58/1.95/5.42 w/s → generated 2.15/2.54/2.15 w/s (converges,
fastest prompt → slowest-equal output). Descriptive only (small n,
uncalibrated estimators), but the slope/SD/contour/pause pattern is
consistent and is what §2 must explain. Estimator caveat: prompt rate =
ASR word count (2–18 words) over a 1.4–4.7 s speech span, so individual
prompt rates are quantised noisily (the 5.4–5.6 w/s prompts are 8 words
in ~1.44 s); the generated side uses the same estimator, so estimator
noise alone cannot manufacture a 3× spread collapse.

## 1. Q1 — One shared temporal state: concrete design

**Answer: yes, with one timescale split.** Progress, next-boundary
distance and pause-now are three readouts of *the same* latent fact — where
the acoustic realisation currently sits inside the IPA plan — which is
exactly the joint variable TF probes show the EOS head already mixing
(map §6). Training unrelated heads would let each relearn its own cursor
and, worse, contradict each other (a pause frame must have flat progress
*and* high pause probability; independent heads have no shared constraint
enforcing that). One shared trunk with joint losses makes the coherence
structural. Rate is different in kind: it is an utterance-level scalar,
not a per-frame position. Forcing the per-frame trunk to emit it invites
clock leakage (rate ≡ Lsym/T is computable from elapsed frames alone).
Rate therefore gets a **slow pathway**: a prefill-time scalar predicted
once, broadcast to all frames. Fast state + slow scalar share inputs and
the backbone they shape, but not the per-frame trunk.

### 1.1 Inputs (all causal, all available at serving unless marked)

| Input | Source | Serving? |
|---|---|---|
| `z_t` backbone tap at frame t | `_backbone_z` (`upbn/objective3.py:88-93`): `out_norm(transformer(...))` gathered at audio positions, optional `z_proj` | Yes — the EOS tap itself |
| Emitted-latent history `a_{t-1}` + trailing-window acoustics (mean/std of causal window ≤9 frames over generated latents) | Serving loop already feeds back `input_linear(x_lat)` per frame (`inference/upb_tts.py` synthesize loop); window stats recomputed in-loop | Yes |
| Plan constants from the IPA prefix pack: total segments `Lsym`, positions of word-final segments, typed-boundary lane (`minor/major/question/exclamation` + known flag, `upbn/schema_v3.py:83-86`; word-initial/final + stress bits `upbn/encoder.py:33`) | Encoder pack built once at prefill | Yes |
| Elapsed frames `t` (explicit clock feature) | Frame counter | Yes — given explicitly so the trunk need not relearn it; clock-masquerade gates residualise it (§1.4) |
| Oracle alignment / `words[]` spans | Training pools only | **Training-only targets; never a serving input** |

What is deliberately **not** an input: attention mass over the IPA prefix.
Whether a readable attention cursor exists is PLAN P0's unanswered
diagnostic (Neon #6, 0.1–0.2 GPU-h on existing captures). The design below
must not presuppose it; if P0 returns positive, attention-derived plan
position can be added as a trunk input in a later revision and the
comparison re-run. Until then the trunk's only plan evidence is `z_t`
plus the prefill constants — which is precisely the Level-II question:
can backbone adaptation under temporal supervision *create* the cursor
that frozen probes could only read at chance (M1 I-a, row 5)?

### 1.2 Trunk and outputs

Fast trunk: `s_t = MLP([z_t; trailing-acoustic stats; plan features_t])`,
2 hidden layers, width ≤256 (design estimate; <0.5M params with heads —
candidates-doc scale). A recurrent variant (GRU-128 over the same inputs)
is option T-B in §6, not the default: G1 shows the per-frame EOS tap
already integrates enough history for completion, and recurrence buys
serving surgery (per-CFG-branch state) before it buys evidence.

| Output | Definition | Supervision (training) | Serving use |
|---|---|---|---|
| `p̂_t` progress fraction | Fraction of target words fully realised before frame t; flat inside words and gaps (never phone-interpolated) | Huber (±1 frame tolerance) on `words[]`-derived labels (§4) | **Arm 1: dropped.** Arm 2 only: zero-init residual into EOS logit |
| `d̂_t` next-boundary distance | Frames to the end of the current word (0 on its last frame); −1/undefined in gaps | Regression/class loss on same labels | **Training-only + logged diagnostic.** No serving action in any first screen |
| `q̂_t` pause-now | P(frame t is inside an inter-word gap) | BCE on gap frames (§4) | **Training-only shaping.** Coupling `q̂` into flow conditioning is a separate guarded claim (see §1.3) |
| `ρ̂` rate scalar (slow) | log articulation-rate ratio of the utterance, predicted **once at prefill** from pooled voice-prefix statistics + `Lsym` (inputs exclude elapsed `t`) | Regression to measured target-utterance rate (§5) | **Training-only in screen 1** (auxiliary regression). Serving conditioning only under §5's validated design |
| (existing) EOS logit | Unchanged parent head | Ordinary EOS BCE (`upbn/objective3.py:96-102`, weight 0.1) | Unchanged |

CFG semantics (must be preregistered, currently undefined for any new
head): serving evaluates EOS on the **guided** combination
`z = z_uncond + cfg·(z_cond − z_uncond)` (`inference/upb_tts.py`
synthesize loop), while training supervises per-row conditional passes
with dropout (`native_loss3`, `upbn/objective3.py:105-167`). The existing
EOS head lives with this asymmetry; a trained-in temporal trunk inherits
it. Screen 1 (heads dropped / training-only) is immune by construction —
another reason it goes first. Any Arm-2 serving residual must state which
branch combination drives the stop and be smoke-verified bit-exact at
init (zero-init gate).

### 1.3 Gradient path and controls

Flow loss (all rows) + EOS BCE (unchanged) + aux losses into trunk/heads
and a **scoped upper-backbone window** (candidates-doc L3-style layers
13–23 first; widen only on evidence), aux gradient norm capped at 5–10%
of flow gradient norm, `history_noise` on (matched on control).
**Stop-Gradient Twin control is mandatory** (PLAN P2 form): identical
trunk/heads/steps/data, but aux gradients detached before the backbone.
The twin separates "auxiliary loss reshaped the representation" (Level-II
claim) from "extra head memorised TF features" (G2b failure mode). If the
twin matches the arm behaviourally, the Level-II claim is dead for this
design regardless of headline numbers — that is the experiment's point.
Pause coupling warning: `q̂` must never be wired into the flow path in a
first screen. A pause head that can *cause* pauses before it can
*report* them turns label noise into acoustic behaviour (and pauses are
where alignment errors concentrate). Reporting-first, acting-second.

Checkpoint compatibility: Arm 1 exports a **standard-format checkpoint**
(heads discarded) — continuable/exportable exactly like today, the best
compatibility of any candidate (candidates doc §3). Training still needs
once-off partial-load manifest + loader change for the new trunk keys
(strict key-set loading discipline), reviewed before use. Arm 2 keeps
trunk keys at serving (partial-load in the other direction).

### 1.4 Falsification gates for the shared state (mechanism leg first)

No behaviour claim without the mechanism leg, in this order:

1. **Representation leg (Arm 1):** elapsed-matched linear probe of
   remaining-content on the *new* model's free-run dumps must lift over
   (a) clock, (b) prompt-aware clock, (c) the new model's own EOS tap —
   E6/G1 form with GEN labels. Probe at chance over baselines ⇒ backbone
   did not reorganise ⇒ design dead at this scope (family falsifier,
   candidates doc §3).
2. **Twin leg:** arm must beat its stop-gradient twin on the same probe
   and on EOS behaviour; tie ⇒ ordinary-training effect, claimed as such.
3. **Pause leg:** `q̂` boundary-AUC on held-out speakers (free-run),
   plus generated-pause placement scored against punctuation/boundary
   type (§4) — recall **and** false-alarm rate per boundary type, never
   pooled success alone. A pause head that fires on every silence
   (including trailing tail) fails specificity by construction.
4. **Tempo guard (co-primary, not advisory):** distribution of generated
   articulation rates must not flatten vs parent (variance + paired
   per-text rate deltas). Progress supervision is known to risk exactly
   this (candidates doc §3); a completion win bought by metronome speech
   is a failed screen.
5. **Behaviour leg (conjunctive):** paired Δ(late silent-tail + pooled
   caps8) with CI excluding 0, **without** Δcontent-truncation worsening,
   babble/extra rising, retention dual FAIL, or PER guard breach; both
   seeds. Premature-truncation rescue is **not** an acceptance criterion
   (zero headroom, premise 2).

### 1.5 Why not four unrelated heads — and the honest counter-case

For: one cursor, coherently constrained (flat-progress ⇔ pause-at-boundary
⇔ distance-to-boundary counting down to the same event); one gradient
pressure reorganising one representation (the Level-II hypothesis in its
strongest testable form); one partial-load/serving surface to review.
Against: multi-task interference is real — pause frames are a minority
class whose gradient can fight progress regression at boundaries; the
trunk may satisfy the easiest loss (clock-like progress) and ignore the
hardest (pause placement). Mitigation is in the gates, not in hope:
per-output mechanism legs (above) are conjunctive, so a trunk that only
learns a clock fails leg 1 residualised and leg 3 outright. If interference
is measured (leg 3 fails while leg 1 passes), the fallback is candidate
D's factorised heads (separate L/A parameters, shared only through `z`) —
ranked T-2b in §6 — not a retreat to four free-standing heads.

## 2. Q2 — Why prompt rate does not transfer but F0 register does

### 2.1 Voice-prefix path, verified in source this window

| Stage | Fact | Evidence |
|---|---|---|
| Prompt window | First `[0, prompt_s)` seconds verbatim, default **5.0 s**; hard head-truncation, no best-window search | `runtime/cpe/bin/train_cpe_distill.py:173`; `inference/upb_tts.py:85`; defaults `upbn/train.py:94`, `inference/upb_tts.py:29` |
| Trim asymmetry | Target audio gets optional `trim_edges`; prompt audio gets **no trim and no loudness norm** on the model path in either path | `train_cpe_distill.py:170` (target) vs `:172-173` (prompt) |
| Encode | Mimi `encode_to_latent` → `[Tv, C]` at **12.5 fps** (80 ms/frame), Tv ≈ 62 for 5 s | `train_cpe_distill.py:175-176`; `upb_tts.py:92-93` |
| Projection | **Per-frame linear map, no pooling anywhere:** `voice_emb = F.linear(voice, speaker_proj_weight)` | `upbn/train.py:211`; serving `inference/upb_tts.py:140` |
| Placement | Sequential tokens `[bos_before_voice, voice×Tv, text×L, bos, audio…]` consumed by one causal transformer | `upbn/train.py:217-227` (`assemble`); `upb_tts.py:141` |
| Dropout | Per-row voice dropout zeroes the voice span; CFG unconditional row is `[bos_before_voice]` alone (no voice, no text) | `upbn/train.py:240`; `upb_tts.py:143` |
| Prompt assignment | **Independent same-(language,speaker) utterance** per training row; own recording only for `self_prompt` rows without speaker identity | `train_cpe_distill.py:120-138` (esp. `:126-137`); used at `upbn/train.py:396-398`, `upbn/acquire3.py:529-532` |
| Supervision | Flow loss supervises **target** latents only; no loss term ever rewards copying prompt rhythm, contour or pauses | `upbn/objective3.py:157-162` (`native_loss3`); legacy twin `upbn/train.py:254-259` |

The prior audit's wiring claims are all confirmed. The wiring is
sequential — nothing pools the prompt away architecturally. The pooling
is **learned**, and §2.2 ranks why.

### 2.2 Mechanism ranking (what destroys rate, preserves register)

**M1 — Training decorrelation ⇒ learned pooling (primary).** Independent
prompt assignment makes every *order-dependent* prompt property
(pause positions, pitch contour, syllable timing, articulation rate of
that particular utterance) statistically uninformative about the target:
gradient descent is punished for using them. *Order-invariant* statistics
survive because they remain predictive: mean F0 of a speaker is stable
across that speaker's utterances, so "copy the prompt's average pitch
level" reliably reduces target loss — hence slope 0.81, SD ratio 0.98,
contour corr ≈0.15 (level yes, shape no: exactly the pooled-statistic
signature). Rate fails twice over: (a) a given speaker's rate varies by
utterance/text far more than their F0 register does, so even the pooled
rate statistic is a weak predictor of target rate; (b) the target's rate
is already strongly predicted by its own text (`Lsym`, boundary/stress
bits), leaving little residual for the prompt to explain. The model
learns to read ~62 voice tokens as a bag of frames — timbre/register
conditioning with rhythm averaged out. Note the `self_prompt` exception
(`train_cpe_distill.py:126-128`): rows without speaker identity use their
own recording as prompt, so sequence *is* predictive there. Their share
of training rows is **NOT verified** in this window (needs pool census);
if large, M1 is diluted but the same-speaker majority still dominates the
gradient — and `self_prompt` rows additionally teach "prompt content =
target content", which serving must never rely on.

**M2 — Generation-prior compression (contributing, measured).** Even
where prompt information survives, duration is decided by AR/EOS
dynamics conditioned mainly on text: stop ≈ 0.2·Tend + 0.5·Lsym (E6).
Generated prompt→gen rate slope −0.06 with SD ratio 0.33 is this prior
seen from the prompt side: outputs regress to ≈2.7 w/s regardless of
prompt. M1 explains why the *conditioning* carries no rate signal; M2
explains why the *output* actively converges instead of merely ignoring.

**M3 — Codec/frame quantisation (minor, bounded).** 80 ms frames average
micro-prosody and merge sub-80 ms gaps, attenuating contour and fine
timing (consistent with contour ≈0). But word/syllable timing
(150–300 ms events) is representable at 12.5 fps, and median F0 survives
averaging by being a median. Quantisation cannot explain a 3× rate-spread
collapse while F0 spread passes through intact. Ranked third; the
codec-ceiling check in §3 bounds it properly.

**M4 — Measurement artefacts (contributing to the *number*, not the
phenomenon).** n=12 rows over ~7 texts, 2 languages, uncalibrated
estimators; prompt rates from tiny word counts; prompt window includes
lead silence (~0.9 s in the AR rows) that wastes ~15–20% of the voice
budget (the model still receives those silence frames as tokens — the
*measurement* excludes them via span, the *model* does not). M4 widens
every interval but cannot manufacture slope 0.81-vs−0.06 from one file
with one estimator. It does forbid quoting r=−0.19 as a precise null:
the honest statement is "no detectable transfer at this n, with 3×
spread compression observed".

**Ruled out by inspection:** architectural pooling (no pooling exists,
§2.1); waveform resampling confounds in the *observed* data (gallery
gains are playback-only — irrelevant to generation); the 5 s crop as
primary cause (it truncates *content beyond* 5 s symmetrically for F0
and rate; F0 transfers through the same crop).

## 3. CPU-testable diagnostic for M1–M4 (LAN battery C-1, upgraded)

The prior audit's C-1 (fixed-Tv post-Mimi permutation) is the right core.
This section upgrades it into a decisive battery and states predictions
per hypothesis **before** any run. Real generations require a worker
(Mac has no checkpoint/codec in this checkout — weights live on DGX);
what *is* CPU-tested on this Mac today is the harness logic (§3.3).
Nothing in §3.1–3.2 has been run.

### 3.1 Cells (text/IPA/seed/cfg/temp frozen; ≥5 seeds per prompt cell; ≥6 texts with verified prompt-speaker identity)

Prompts are manipulated **after Mimi encode, before `speaker_proj`** (the
fixed-Tv cells), on the exact `[0,5 s)` window the model hears. Tv
recorded per cell. Checkpoint pinned by SHA; symmetric deployment
verified by hash on the executing worker (AGENTS.md rules 10–11).

| Cell | Manipulation | Tv | Isolates |
|---|---|---|---|
| C0 original | None | Tv₀ | Baseline + multi-seed noise floor |
| C1 permute | Seeded frame permutation of voice latents | = Tv₀ | Order use; pooled stats preserved **exactly** |
| C2 reverse | Time-reversed voice latents | = Tv₀ | Order use with local transitions intact (reversed) |
| C3 latent-stretch ×0.8 / ×1.25 | Linear-interp resample of latents along time (prototype logic) | changes — recorded, flagged confound | Rate-statistic use; secondary (Tv confound) |
| C4 pause-inject | Insert k (≈12) silence-template frames mid-prefix (prototype `inject_pause`) | grows — recorded | Pause-channel use; secondary |
| C5 no-voice ceiling | Voice span dropped, text kept, cfg=1 single row (prefix construction `inference/upb_tts.py:141-143` minus `v_emb`) | — | Voice-contribution ceiling (register must collapse here) |
| C6 window | `[5,10 s)` slice of same long prompt file vs `[0,5 s)` (audio-domain, Stage-A) | ≈Tv₀ | Crop/content-window effect (M4) |
| C7 codec-ceiling | Prompt Mimi encode→decode, then measure F0/rate/pauses on decoded audio | — | M3 bound: what the codec itself destroys |

Measures per generation (existing instruments only): duration/speech
span, pause inventory, articulation rate, F0 median + contour correlation
(uncalibrated estimator labelled as such — no calibrated STIT F0-contour
tool was found in-repo; see EXPRESSIVE_PATH §4), speaker similarity only
if calibration cells pass (else `DESCRIPTIVE_UNCALIBRATED`), frames +
`hit_max_frames`. Primary contrasts are **paired within text×seed**:
Δ(C1−C0), Δ(C2−C0), Δ(C3−C0) on rate slope, pause totals, contour corr.

### 3.2 Predicted outcomes per hypothesis (registered before running)

| Observation | M1 learned pooling | M2 prior compression | M3 codec loss | M4 measurement |
|---|---|---|---|---|
| C1/C2 vs C0: F0 median | Unchanged (pooled stat survives) | Unchanged | Unchanged | Unchanged |
| C1/C2 vs C0: rate, pauses, contour | **Unchanged** (already ignored) | Unchanged (prior decides) | Unchanged | Unchanged |
| C3 stretch: generated rate | **Unchanged** (rate order/density ignored) | Unchanged | Follows stretch partially | Noisy follow |
| C4 pause-inject: generated pauses | Unchanged | Unchanged | Unchanged | — |
| C5 vs C0: F0/timbre | Collapses toward mean (voice matters for register) | Same | Same | Same |
| C7 codec-ceiling: prompt rhythm in decoded audio | Preserved (loss is downstream) | Preserved | **Destroyed/attenuated** | Preserved |
| C6 window swap | Small (pooled stats similar same-speaker) | Small | Small | **Large** (different window content) |

Decision rules:

- **C5 collapses F0 spread while C1–C4 move nothing beyond the seed noise
  floor ⇒ M1 confirmed** (voice path carries register, no usable rhythm
  channel). Consequence: no inference-time prompt engineering transfers
  expressive sequence; §5 rate control must be trained-in or it is
  nothing. This is the predicted outcome on current evidence.
- **C3/C4 move generated rate/pauses dose-responsively ⇒ M1 rejected:**
  sequence *is* read; locus shifts downstream (flow/EOS prior, M2) and
  serving-time prompt manipulation (§5 R-serve-2) becomes viable.
- **C7 destroys rhythm while C1–C4 are null ⇒ M3 primary:** codec is the
  bottleneck; fix is codec-side, not training-side. (Predicted: partial
  attenuation at most.)
- **C6 large / seed floor ≈ cell effects ⇒ M4:** battery underpowered;
  fix instruments/census first, claim nothing.
- Failure to resolve prompt-speaker identity ⇒ affected cells
  **INCONCLUSIVE by construction** (fail-closed, EXPRESSIVE_PATH §4).

Cost (anchor ±50%): ~8 cells × ≥6 texts × ≥5 seeds inference-only
generations + scoring ≈ **0.5–1.0 GPU-h** (prior audit's 0.2 GPU-h assumed
fewer cells/seeds; the ≥5-seed floor from EXPRESSIVE_PATH amendment 3 is
not optional). CPU manipulation/measurement harness: prototype-tested
logic (§3.3), scoring scripts reused (STIT speech_bounds/prompt_quality).

### 3.3 What the Mac prototype does and does not prove

`temporal_labels.py` on synthetic latents verifies: permutation/reverse
preserve pooled statistics exactly while destroying lag-1 order structure;
stretch/pause-inject change Tv/silence fraction as specified; label
mapping quantises as documented. That is **harness correctness** — the LAN
battery's manipulations will do what their labels claim. It says nothing
about whether the transformer reads order (that is C1's job). Any
write-up citing the prototype as model evidence is a defect; the
prototype's contract is its module docstring + §3.3 here.

## 4. Q3 — Punctuation/pause supervision without phone timings

### 4.1 What exists locally (summary of prior audits; DGX retrieval not redone)

- **Word-level timings (`words[]`): worker-only, anchor pools only.**
  Local subset screen was structurally clean (9,925 rows, AF/HI pilot,
  PLAN §13.27) but that is not an anchor-pool QA pass. Known defects:
  EN anomaly (−2.67 s) closed as a QA-script clipping bug, offset v3
  217/327 valid (§13.30) — i.e. 110/327 EN rows remained invalid;
  joint-supervision census recorded gaps PT 3/196, Kabyle 0/412,
  EN 110/327 invalid unexplained (§13.35, Neon Q4 DROP Stage-1 as then
  framed). Anchor-word join reached 100% for its subset (§13.29).
  **No pool is ≥80% verified today**; the per-pool coverage/QA audit is
  Stage-0 owed (candidates doc §7.4). Any timing supervision MUST gate
  on it (≥80% verified or the arm does not queue).
- **Phone-level timings: absent everywhere**, and the wrong granularity
  regardless at 12.5 fps (prior audit §1; retained).
- **Utterance-level only (local):** 96-row listening manifest (durations,
  hit-max flags, no timings); diag12 (span/pauses/rate/F0 per utterance,
  §0); `words_v1.jsonl` tags without timings. STIT `speech_bounds`
  gives calibrated utterance bounds + frame levels, not word timings.
- **Text-side boundary signal already exists:** punctuation tokens are
  kept by default (`keep_punctuation=True`, `upbn/encoder.py:101`;
  `is_punctuation` feature, `upbn/phonetics_v2.py:344-345`), word-initial/
  final + stress bits (`upbn/encoder.py:33,61-82`), and the typed lane
  (`minor/major/question/exclamation` + known flag,
  `upbn/schema_v3.py:83-86`) — *where* a boundary is, never *how long*
  the pause lasts. Serving is fail-closed here: typed releases require
  `boundary_events` + `boundary_known` or inference raises
  (`inference/upb_tts.py:110-118`). **NOT verified:** whether each
  deployment frontend route (historical eSpeak cs/en/hi/it compatibility
  controls vs candidate MIT frontend, AGENTS.md IPA provenance) actually
  *delivers* punctuation into the sent IPA. If a route strips it, the
  pause input is absent at serving for that route — audit per route at
  LAN before any punctuation-pause claim.

Current generation behaviour to beat: internal pauses ≥120 ms are
**absent in 9/12** diag generations (§0) — the model essentially never
pauses internally. That is the defect surface; whether it is a deficit
or a style prior is a listening question (owner ratings pending), but
*controllable* pause placement cannot be claimed while the measurement
sits at zero.

### 4.2 Minimal label set (no phone timings needed)

A pause is a **between-word event**. Word spans alone (no phone
alignment) determine everything required:

| Label | Derivation from `words[]` | Use |
|---|---|---|
| L1 gap size per boundary | `start(word_{k+1}) − end(word_k)` in frames (`floor/ceil` at 12.5 fps), binned `{0, 1–2, 3–5, 6+}` frames | Pause-duration supervision target; bins make the quantisation floor explicit (prototype `gap_classes`) |
| L2 boundary type + known flag | Text punctuation → typed lane (`minor/major/question/exclamation`); `known=false` when type cannot be determined | Placement conditioning; unknown ≠ no-pause (reproducibility contract: unknown prosody explicit, never a negative) |
| L3 pause-now per frame | Frame inside an inter-word gap ≥1 frame (prototype `pause_now`) | `q̂` BCE target (§1); lead/trail silence explicitly excluded |
| L4 progress / boundary distance | Word-ended counts (prototype) | `p̂`/`d̂` targets (§1) |

Never label: within-word phone timing, sub-frame gap precision, pause
*type* from acoustics alone. Sub-80 ms gaps straddling a frame boundary
yield 1 labelled frame; inside one frame, 0 — label noise the LAN screen
must report per bin, not hide (prototype test
`test_subframe_gap_quantisation_floor`).

Fallback routes when `words[]` QA blocks a pool, ranked: (a) energy-VAD
silence spans attributed to nearest word boundary — the existing
`boundary_gaps.py` measurer already marks this `boundary_attributed:
false` (docs/RESEARCH_TOOLS.md §29b); usable for *evaluation*, weak for
*training* labels; (b) punctuation-type-only weak supervision (teaches
placement prior, no duration) — strictly weaker than L1+L2, admitted
only as an ablation. Neither fallback licenses a duration claim.

## 5. Q4 — Rate conditioning: serving-time scalar, honestly bounded

**Measurability first.** A serving-time rate scalar `c = log(rate_prompt /
rate_reference)` is only as good as `rate_prompt` measured on the exact
`[0,5 s)` window the model hears, speech-frames only (lead/trail silence
excluded — the model receives silence tokens, the *rate* must not count
them as articulation time). Two serving problems have no calibrated local
instrument today: (a) the prompt transcript is usually **absent** at
serving, so words/s needs ASR/alignment of the prompt (feasible offline,
adds a serving dependency — costed honestly below); (b) no in-repo
calibrated articulation-rate estimator was verified in this window (STIT
`prompt_quality` measures activity/level, not articulation rate;
`speech_bounds` gives spans/pauses from which a words-or-syllables rate
still needs a counter). A speech-density proxy (speech frames / span
frames) measures pause fraction, **not** articulation rate, and must not
be relabelled as rate. Any LAN rate arm must first lock its estimator
(counting unit, window, silence rule) and its calibration cells, or its
dose-response curves are uninterpretable (M4 again).

### 5.1 Options, ranked

| # | Option | Training? | Serving change | Verdict shape |
|---|---|---|---|---|
| R-serve-1 | EOS-threshold / frame-budget dose sweep keyed to measured prompt-rate ratio (budget ∝ Lsym/rate_cmd) | None | Threshold/budget rule | **Probe only, inside §3 battery.** Threshold-as-cure is falsified (row 14); as a *rate lever* it is untested but predicts babble/caps at slow doses and truncation risk at fast doses. Must generate per dose (replay cannot select, map §5.2). Promote never as a backbone claim |
| R-serve-2 | Latent-prefix time-stretch to exaggerate the rate cue (cell C3) | None | Prefix transform | **Viable only if §3 rejects M1.** Under predicted M1 outcome it is a proven no-op — which is itself valuable confirmation, cheaply |
| R-train-1 | Broadcast scalar conditioning: `c` embedded at prefill alongside voice prefix; trained with **latent time-stretch augmentation** — target latents resampled to the commanded rate (EOS position adjusted), prompt-rate label computed on `[0,5s)`; shuffled-command twin control | Yes (continuation) | Scalar input + embedding (in-model; no external module beyond the rate measurer) | **The real candidate.** Breaks decorrelation *by design for this arm only*: in augmented rows prompt rate and target rate agree by construction, teaching "copy the commanded rate"; twin (command shuffled) teaches the prior. Risks: latent-interp smear artefacts (bound by codec-ceiling cell C7 first); Δrate range limited to stretch factors that survive PER guards |
| R-train-2 | Per-word duration prediction (NeuTTS-style DUR aux) | Yes | FSM or duration-conditioned progression | Deferred with candidate E (candidates doc §6): symbolic-validity ≠ acoustic-realisation trap, objective tension. Not a serving scalar at all |

### 5.2 Falsifiers for R-train-1 (all conjunctive, both seeds)

1. **Dose-response:** generated articulation rate vs commanded `c` slope
   in [0.7, 1.3] on held-out speakers/texts (slope ≈0 ⇒ conditioning
   ignored, arm dead; slope ≫1 or PER breach ⇒ stretch artefacts).
2. **Specificity:** shuffled-command twin must show slope ≈0 on the same
   prompts; equal slopes ⇒ ordinary training effect, claimed as such.
3. **No tempo flattening:** across-text rate variance preserved vs parent
   (commanded variation must *add* controllable spread, not replace
   natural spread with a metronome).
4. **Content guards:** PER, coverage/truncation, babble rate, caps8,
   retention duals — stretch augmentation must not buy rate with
   intelligibility.
5. **Unseen-prompt leg:** prompts from speakers absent from training
   pools (rate conditioning must transport; same-speaker-only success
   is memorised speaker→rate mapping, reported as such).

Cost (anchor ±50%): R-train-1 matched pair, 600–1000 steps × 2 seeds +
dose-response generations ≈ **3–4 GPU-h**, gated on §3 outcome and on a
locked rate estimator. R-serve probes ride inside §3 at marginal cost.

## 6. Ranked temporal options (integrated LAN sequence)

PLAN §13.41 order (P0 cursor diag → P1 factorised heads → P2 twin aux)
stands; temporal options hang off it rather than competing with it.
Budget context is the worker guard's, re-read at LAN (last recorded
230.23/380 GPU-h, 2026-12-27 — not re-read here, Mac-only window).

| Rank | Option | Gate / prerequisite | Cost (±50%) | Decisive falsifier |
|---|---|---|---|---|
| **T-1** | §3 battery (C0–C7) — does any prompt rhythm channel exist? | Prompt-speaker identity resolved; ≥5-seed floor | 0.5–1.0 GPU-h | C1–C4 null + C5 collapse ⇒ M1: all prompt-side rate work stops |
| **T-2** | Shared-trunk temporal aux, **training-only** (Arm 1: `p̂/d̂/q̂` shape backbone, heads dropped), built on P1's factorised-heads chassis (T-2b = D's separate L/A heads if trunk interference measured, §1.5) | `words[]` pool ≥80% verified (L1–L4 labels, §4); partial-load manifest reviewed | ~2–3 GPU-h (600-step pair ×2 seeds + eval) | §1.4 legs 1–2: no elapsed-matched lift over EOS tap, or twin tie ⇒ dead at scope |
| **T-3** | P2/A Stop-Gradient Twin as preregistered in PLAN (progress+on-track), extended with pause leg L3 | Same `words[]` gate; matched-augmentation redesign (Neon Q4 conditions) | ~2 GPU-h (+ CPU QA gate) | Twin tie, or tempo-guard breach (§1.4 leg 4) |
| **T-4** | R-train-1 scalar rate conditioning (§5.1) | T-1 outcome (any channel **or** explicit trained-channel justification); locked rate estimator; C7 codec bound | ~3–4 GPU-h | §5.2 dose-response slope ≈0, twin-equal, or PER breach |
| T-5 (deferred) | Recurrent state (candidate B) / native event tokens (candidate E) with temporal outputs | P0 cursor result; D/A mechanism legs | 3–5 GPU-h each | Unchanged from candidates doc §§5–6; temporal scope adds no new premise |

Sequence: **T-1 first** (cheapest decisive fact in the whole programme:
whether the prompt rhythm channel exists determines whether §5 is
engineering or research). T-2/T-3 share the `words[]` QA gate and the
loader surgery — queue the QA audit (0 GPU-h) alongside T-1, not after
it. T-4 queues only on T-1's answer. Staged envelope to first decisive
temporal reads: **≈2.5–4 GPU-h** (T-1 + T-2 pair), excluding QA CPU time
and review overhead. Every arm: preregistration before results, matched
control, both seeds, frozen decision rules written before the run
(AGENTS.md rules 4–5) — this document is the design input to those
preregistrations, not a substitute for them. Independent review
(`docs/REVIEW_POLICY.md`) required before any result is authoritative;
this design has not been reviewed.

Serving summary (the Q1 contract in one breath): screen 1 changes
**nothing at serving** (Arm-1 heads dropped; parent EOS/flow untouched);
the only serving-facing quantities are the pre-existing EOS logit and,
if Arm 2 ever passes its gates, a zero-init residual from the same trunk
whose branch semantics are preregistered (§1.2). Pause
and rate *measurement* at serving (rate scalar input) is an explicit
serving dependency wherever R-train-1 is used, labelled as such, never
smuggled in as "backbone capability".

## 7. NOT verified (explicit)

- **No model was run.** No generation, training, probe or codec pass in
  this window (Mac-only, zero SSH/GPU). Every behavioural claim above is
  a prediction from code + prior receipts.
- Diag12 recomputation (§0) used the local JSONL with its own uncalibrated
  energy/F0/word-count estimators; n≈7 effective texts. Slopes/SD ratios
  are descriptive. Worker copies of the same artefacts were not compared.
- `self_prompt` row share in training pools (M1 dilution bound) — needs
  pool census on a worker.
- `words[]` per-pool QA state beyond recorded §§13.27–13.35 numbers;
  worker artefacts (`anchor_words_recovered*.jsonl`, omni_align pools)
  not inspected this window, per tasking.
- Frontend punctuation survival into sent IPA per deployment route (§4.1);
  candidate MIT frontend vs historical eSpeak compatibility controls.
- Calibrated articulation-rate / F0-contour instruments in pinned STIT
  (worker copies); §5 measurability claims are from local docs/code only.
- Mimi latent width, transformer context window, `speaker_proj_weight`
  shape (config/weights on workers — UNKNOWN, cf. EXPRESSIVE_PATH §6).
- P0 attention-cursor diagnostic result (unread inputs in §1.1 depend on it).
- All costs/param counts are anchored estimates (±50%), not measured;
  trainer/loader/serving-surgery implementation + review time excluded.
- Checkpoint SHAs, bundle revisions, symmetric worker deployment —
  re-verify by hash at LAN before any run.
- Owner listening verdicts on pause/rate defects (ratings pending) —
  §4.1's "defect surface" is acoustic-measurement language, not a
  perceptual claim.

## Prototype run record (observed, this Mac, 2026-12-28)

```
$ python3 reviews/20261228_eos2/temporal/test_temporal_labels.py
PASS test_clean_words_progress_and_boundary
PASS test_fail_closed
PASS test_lead_silence_is_not_pause
PASS test_pause_freezes_progress
PASS test_permutation_preserves_pooled_destroys_order
PASS test_reverse_and_stretch_and_inject
PASS test_subframe_gap_quantisation_floor
7/7 synthetic tests pass (FPS=12.5)

$ python3 -m pytest -q reviews/20261228_eos2/temporal/test_temporal_labels.py
7 passed
```

First run failed one test on wrong expected frame indices in the *test*
(gap frames 15–18, asserted 19–23); module output verified by direct
print, test corrected, both runners then green. Synthetic only (§3.3).
