# Reclassification of R9 conclusions after the verified training review (2026-12-10)

Earlier records are kept as written; this file states how each conclusion is to be read from now on. Classes:

- **DEFECT** — verified implementation defect (code and, where relevant, checkpoints checked).
- **MEASURED** — an outcome measured free-running (recognition, probes, acoustics, frame caps), valid as an outcome
  of the recipe that produced it whatever the state of the logged losses.
- **CAUSAL** — an intervention with a matched control changed the outcome.
- **MECHANISM** — plausible explanation, not isolated by an experiment.
- **OPEN** — unresolved hypothesis; what would decide it is named.

Rule applied throughout: a logged training or dev flow loss of the revision-2 trainers is not evidence (it carries
a drifting learned weight); a free-running result is not invalidated by that.

## 1. Verified implementation defects (DEFECT)

| Defect | Affected | Not affected |
|---|---|---|
| Learned loss weight trained in the backbone group (one scalar, 0 → 0.075 over 8K joint steps) | every logged flow loss of joint-scope runs; clipping on about 30 % of joint steps | free-running results; inference; selective-scope runs (weight frozen there) |
| True and twin text encoded with independent dropout draws | every twin-margin arm (A2K, A2K2, A2L, A2X, A4K, A4KC, A5, A6): noisier margin, strongest in hybrid (per-segment interaction dropout) | arms without the margin |
| Contrast pass always keeps the voice | A5: voice dropout acted on the main batch only | — |
| Margin computed on the full objective (self-distillation term on a quarter of steps) | all twin-margin arms; size of the harm not measured | — |
| Host rows drawn for a disabled invariance term | replay order and `replay_passes` of unstratified twin-margin arms | stratified arms' main replay stream |
| Invariance term: un-detached encoder path, teacher-forced donor audio after a host prompt | A3, A4 | — |
| Pool targets keep the full trailing silence; prompts cut from the same recording | W2 parents (EOS), every arm forked from them | W2T-FLAT (trimmed) |
| Gradient anatomy ranks transformer layers only | the A6 layer choice (flow head and input projection never candidates) | the measured norms themselves |
| Reuse table deletion column read a missing key | printed `del 0.000`; corrected values 0.035-0.051 (Kabyle text), 0.011-0.013 (host text) | PER and probe columns |
| Zero-weight REPA wrapper initialises the encoder from a shifted random stream | ZEROCHECK = DIFFERENT (measured 09:49), so the wrapped zero-weight arm is being trained as the baseline | REPA / SHUF arms relative to each other |

## 2. Measured outcomes that stand (MEASURED)

- **Acquisition of q and the emphatics by A4K (flat, joint scope, 1K steps)**: q recall .60-.66 with twin false alarm
  .00-.06, zˤ .82 / .00, ħ 1.00 / .00, with the donor's voices; preservation mean +.02-.03, largest on sw / xh. Single
  training seed. Stands as an outcome of that recipe. Not established: which part of the recipe produced it.
- **Hybrid A6**: zˤ .90 / .02, ðˤ .93 / .09 and .88 / .04, q .25 / .00 (layers 0, 1, 8, 15, 16-23). Contrast-specific
  outcome; no layer localisation.
- **Voice dependence of q on Kabyle text (A4K)**: .66 / .06 with Kabyle voices, .21 / .00 with host voices, paired
  CI of the difference [−.62, −.28]; language id irrelevant. New floor, same panel: the EMA parent gives .18 with
  Kabyle voices and **.08 with host voices**. So A4K's q under host voices is 8/38 against 3/38 tokens for its
  parent: a small gain whose paired test is still to be computed, not "no transfer" and not "transfer".
- **Host text**: edited-phone rate for q .19-.25 (host voice) and .30-.33 (Kabyle voice), controls .00-.03; paired CI
  of the voice difference includes 0. Parent's host-text cells: still running.
- **Acoustic cross-check of q** (independent of the probe): F2 after q lower than after k by 300-370 Hz with host
  voices against 650-730 Hz with Kabyle voices; direction confirmed, size not calibrated.
- **Replay-only continuation drifts** (hybrid A0M): preserve .253 against .234 for its raw parent, sw +.054,
  xh +.035, no donor involved.
- **EOS**: caps on difficult prompts 24/40 → 6/40 with prompt level normalisation, 2/40 with trim + normalisation;
  W2T removes most caps with unchanged OmniASR content.
- **Encoders tie on seen-language PER** (.250-.254 for flat, hybrid, atomic, shuffled).
- **REPA**: no gain over the dropout baseline at 2K EMA on the registered and on the independent recogniser
  (+.008 [−.005, +.020]).
- **Encoder analogy, pharyngealisation offset (new, CPU, 2026-12-10)**: with true features (flat and hybrid) the
  encoder places every emphatic at plain + shared offset (top-1 1.00, offset cosine .75-.95, null p95 ≈ .46-.50),
  already in the parents that never saw an emphatic, and for the held-out ðˤ of A2X (flat .74, hybrid .93, top-1
  1.00). Controls: shuffled features ABSENT (top-1 .10, cosine .15), atomic ABSENT (top-1 .00).

## 3. Causal findings (CAUSAL)

- Prompt level causes most runaway generation on difficult prompts (paired, 18 fixed / 0 broken).
- Target trailing silence causes the frame-cap problem of the W2 parents (W2T intervention).
- Batch multiplier 4 against 1 worsens the wave-1 recipe at 4K EMA (.270 against .236, W1-DROPFBM against W1-DROP).
- Voice prompt, not language id, controls the q probe result on Kabyle text for A4K (same sentences, same noise).

## 4. No longer a clean falsification

| Earlier statement | Why it is not clean | Status now |
|---|---|---|
| "Simultaneous cross-voice invariance (A3 / A4) does not work" | the term back-propagated into the encoder and teacher-forced donor audio after a host prompt; one seed | OPEN for the principle; NEGATIVE for that implementation only |
| "Symmetric voice dropout (A5) does not help" | voice dropout never reached the contrast pass; one seed | OPEN |
| "Held-out ðˤ is not composed (A2X)" | under-dosed (seen zˤ / sˤ low at 1K selective), twin margin with unsynchronised dropout, tiny token counts, one seed | OPEN; new evidence: the encoder does place ðˤ correctly, so a failure would sit in the backbone |
| "Features give no advantage" | measured only on seen languages, where any injective code suffices | OPEN until a powered holdout against atomic and shuffled |
| "Retention damage comes from Xhosa / Swahili under-sampling" | Swahili was the largest replay language and lost most | WITHDRAWN as explanation; stratified arms still measure the intervention |
| "A6 shows the upper layers carry emphatics and not q" | scope chosen by a ranking that excluded the flow head; one seed; raw / EMA fork confound in flat | MECHANISM only |
| "A4K transfers q to host voices (+.19)" / "q does not transfer" | parent floor on the same cells was missing | OPEN until the paired comparison with the parent's host cells |
| Any statement resting on dev / replay flow loss of a joint-scope run | drifting loss weight | replaced by the retrospective fixed-weight evaluation (queued) |

## 5. Plausible mechanisms, not isolated (MECHANISM)

- The flow head is where q is acquired (largest donor gradient; A4K is the only clean arm that trained it).
- Replay drift comes from batch multiplier, frame-pooled loss favouring long utterances, optimiser restart, missing
  function-space anchor. The raw-against-EMA difference of the parent on the 24-item panel (sw .237 / .261) is of
  the same size as part of the "drift": measurement variance is a competing explanation.
- q is partly a singleton-uvular against geminate-velar contrast in the donor (corpus fact); effect on the probe
  not measured.
- Host-text context lowers q and zˤ independently of the voice (different instruments on the two sides).
- Teacher-forced history and the unconditional share of the flow loss starve short events of gradient.

## 6. Unresolved hypotheses and what decides them (OPEN)

| Hypothesis | Decided by |
|---|---|
| The corrections alone change acquisition or retention | revision-3 replication of A4K and of its matched replay-only control |
| A function-space anchor removes replay drift without blocking acquisition | replay-only and A4K with the anchor, against the two above |
| Flow head against backbone layers for q | module-scope arms with everything else equal |
| Symmetric and frame-local margins protect plain twins and sharpen the contrast | two arms against the one-way all-frame margin |
| Noisy history reduces exposure bias (cfg-1 gap, Xhosa deletions, caps) | bounded pilot on a continuation |
| Sequential acquisition then consolidation gives voice-independent access | two-stage arm read on the 12-cell reuse panel with the parent floor |
| The backbone composes an unseen feature combination | dosed holdout on flat / hybrid / shuffled / atomic, several evaluation seeds |
| Weight interpolation finds a better acquisition / retention trade-off | alpha .25 / .5 / .75 (running), selection and report on disjoint halves |

## Amendments 2026-12-10 10:20 UTC (analogy audit and twin separation; `ACQ_READOUT.md` same time)

- Section 2, encoder analogy: the flat result is **vacuous** (the emphatic is the nearest phone to its plain twin
  without any offset; random offsets retrieve it). The hybrid result is real, context-independent and specific, and
  already present in a freshly initialised encoder: **built into the architecture, not learned, not acoustic**.
- Section 4, A3 / A4: the cause is now MEASURED on the encoder side: the invariance term collapsed the twin
  separation (cosine .98-1.00 in flat). Still a negative for that implementation only.
- Section 4, A2X: flat A2X is **not a test of composition** (seen emphatics not separated in the encoder, .96).
  Hybrid A2X remains OPEN with the question on the backbone.
- New MEASURED: in the flat encoder the twin margin, not the flow loss, separates marked from plain phones.
- New precondition for any compositional holdout: seen twins separated in the encoder (cosine ≤ .75) before the
  held-out phone is read; the held-out twin's cosine is reported next to its recall and false alarm.
