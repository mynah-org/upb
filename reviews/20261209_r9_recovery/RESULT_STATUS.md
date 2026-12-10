# R9 result status — 2026-12-10 07:00 UTC

Four classes, kept apart. Sources: `EOS_INVESTIGATION.md`, `ACQ_READOUT.md`, `WAVE2_READOUT.md`.

## Confirmed (intervention or several streams / seeds)
- A single noise draw at the frame before the stop is necessary and sufficient for stopping once content is
  complete; eligibility depends on content (EOS §7; identity check 14/14).
- The seed-locked stop behaviour is introduced by our training; the original English parent does not have it.
- Frame caps follow the voice prompt, not the text, in factorial stage 1 (two streams) — stage 2 running.
- Trimmed training targets (W2T-FLAT) remove the caps on eight streams (yo 58/240 → 7/240) and the seed-locked
  stop frames, at unchanged PER and unchanged per-language deletion rates (two-stream audit; eight-stream audit
  running on CPU). Listening not done: candidate, not selected.
- Five-fold Xhosa exposure does not improve Xhosa (one seed, two cfg, 404 items per condition).

## Single-seed screening (direction only)
- Kabyle dose: q|k .17 → .29 → .62 (hybrid), .07 → .38 → .54 (flat) at 1K / 2K / 4K; ðˤ at real level by 2K.
- Flat and hybrid acquire seen contrasts equally at matched dose.
- 2K is the best acquisition–retention point; the 4K retention cost (sw, xh) also appears with replay only.
- Twin margin: gain on flat (A2K, pre-fix RNG), not reproduced on hybrid; corrected repeats running.

## Negative (for the recipe tested, not for UPB as an approach)
- Composition arm A2X: ðˤ is not built from ð + emphatic modifier at a useful level on either encoder. This
  rejects the demonstrated effectiveness of the current compositional acquisition recipe only.
- Cross-voice invariance term (A3 flat, A4 flat, A3 hybrid): costs acquisition, zero host reuse.
- Host-voice / host-language reuse of q: zero in every arm.
- No encoder winner on aggregate PER (flat .253, hybrid .254, atomic .251); none selected from it.
- Interaction-residual explanation of caps: refuted. Xhosa dilution: not supported.

## Incomplete
- REPA arms (REPA training on the first worker, shuffled-target control on the second; zero control queued).
- Voice-prompt intervention (queued behind the three-way comparison), temperature diagnostic (running).
- Factorial stage 2 (running), stage 3 (held to reduce contention).
- Wave-2 raw finals of the shuffled and atomic arms (time limits; retried at 28800 s), shuffled EMA (running).
- Corrected twin-margin repeats A2K2 / A4K / A6E, voice-dropout arm A5 on flat (running); hybrid A5 held until the
  prompt intervention is analysed.
- Historical readouts: B reduced-LR fork at 6K (resume entry queued behind REPA, journal 1429 generations),
  ORIG-1K (B) and ORIG-6K / LISTEN-RECOVERY / CFGSWEEP held behind REPA.

## Listening packs (on each worker, `listening_packs/`)
- `latest` — campaign models incl. W2T-FLAT; `latest_w2t` (first worker) — flat parent vs W2T, cfg 1 and 2;
  `latest_kabyle` — parent, 1K, 2K, 4K, twin-margin and composition arms on 14 fixed Kabyle sentences.

## Corrections 06:55 UTC (independent review verified, `../20261210_neon_r9_night_review/VERIFICATION.md`)
- Composition arm A2X moves from Negative to Incomplete / inconclusive (under-dosed, under-powered).
- "Five-fold Xhosa exposure does not improve Xhosa" stays, with its scope: the same 348 rows repeated; it does not
  test more distinct Xhosa data.
- "Twin margin not reproduced on hybrid" and "the 4K retention cost also appears with replay only" are withdrawn
  (code-version confound; unmatched replay exposure). Matched replay control A0M queued on both parents.
- Host reuse "zero in every arm" is narrowed to host text + host language id.
- W2T Yoruba completeness is not verified by the deletion audit; an independent content check is running.

## Update 08:53 UTC (machine clock) — owner directions after the prompt intervention and the first decomposition

Moved to Confirmed:
- Prompt level is causal for missing stops (same recording, level changed; paired, two streams, four prompts;
  EOS §21). Leading silence alone is not. Level is not the whole susceptibility.
- W2T-FLAT content: no loss from trimmed targets on the independent ASR (EOS §22) and on the eight-stream
  deletion audit. **W2T-FLAT is kept as a candidate stable parent, pending the owner's listening and a full
  retention verification** (all languages, both cfg, more than one seed); it is not selected.

Two SEPARATE candidate mitigations, not one: (a) prompt normalisation (level, optionally leading-silence trim)
at serving time, no training; (b) trimmed training targets (W2T). Their interaction is not tested. Registered
future test, not launched: 2 x 2 (parent W2-FLAT / W2T-FLAT) x (prompt original / normalised) on the same
texts, prompts and streams, read on caps, premature stops (duration ratio, deletions), phonetic quality on
calibrated languages and speaker preservation (no validated tool today: listening plus the best available
similarity measure, declared as such).

Registered future regression, inference only, not launched: prompt normalisation across the historical
checkpoints — Mixed21, Mixed23, released UPB23 and the native UPB parents — same panel and streams with
original and normalised prompts, to learn whether the level sensitivity predates the native recipe.

Reuse decomposition (interim, one model, one seed) — conclusion kept CONTRAST-SPECIFIC: the acquired uvular
stop q is strongly voice-dependent (recall .66 -> .21, twin false alarm .06 -> .00); zˤ and ħ are much less
affected (zˤ .82 -> .73, false alarm .00; ħ 1.00, false alarm not readable on five plain tokens and rising to
.20-.60 under host conditioning, so its transfer is NOT established by recall alone). Nothing here generalises
to "phonetic capabilities" as a class. Recall is always reported with the twin false alarm and both
denominators. The q probe is being cross-checked under the speaker change with an acoustic measurement
calibrated on real speech with split speakers (`experiments/r9/acq/reuse/q_acoustic.py`), matched plain-twin
controls and a listening pack.

New hypothesis registered, NOT launched (owner: record only) — **H-SEQ, sequential acquisition then
consolidation**: (1) acquire the capability effectively first (full-scope recipe of the A4K kind, Kabyle voices,
no invariance pressure, which in every arm so far cost acquisition); (2) starting FROM the acquired checkpoint,
improve its voice-independent accessibility in a second stage (for example voice-prompt replacement or dropout
on donor rows with the twin margin kept, at low learning rate) while holding the acquired contrast. Prediction:
host-voice recall of q on Kabyle text rises towards the Kabyle-voice level with twin false alarms unchanged and
in-donor recall not lower by more than .10; retention cost not above that of stage 1. Falsified if host-voice
recall does not move with the in-donor contrast intact, or moves only together with false alarms. Preconditions
before any launch: decomposition complete on A4K, its parent and A2K2; q probe validated under speaker change;
owner GO.

Not started, by instruction: hybrid v4, any further invariance training, asymmetric dropout. Training arms
already queued before this instruction (corrected-recipe screen and its matched replay-only controls) stay;
nothing new is added until REPA, shuffled REPA, the decomposition and the controls are read.

## Update 09:15 UTC (machine clock) — owner directions on retention, REPA and A6

- **Retention:** the matched replay-only control (hybrid) shows that part of the retention damage comes from
  the continuation / replay recipe, not from phonetic acquisition. The cause inside the recipe is NOT
  identified: the low Xhosa share of the replay draw is one candidate, to be judged only when the stratified
  intervention (queued, with its own matched control) is read. Flat matched control: readout running.
- **A6** is kept as a CONTRAST-SPECIFIC acquisition result (single seed): emphatics at real-speech level on the
  hybrid parent, no gain on q. Different contrasts may need different adaptation; this is not a causal
  localisation of anything to a group of layers.
- **REPA:** no benefit established. The only separating cell is a raw-iterate difference of the baseline at one
  step and guidance scale (WAVE1_READOUT 09:15). Pending: 4K shuffled EMA, zero-weight control, independent
  secondary outcomes. No new REPA variants.
- **Historical readouts** no longer start by themselves: the release one-shots and the first worker's
  auto-retry helper were stopped by exact process id, the pending historical entries are HELD on both workers,
  and the one that had started beside the priority readout (original-recipe 6K on the first worker, 13 min in,
  journalled and resumable) was stopped by exact process id. They are released by hand when a GPU is otherwise
  free. Note: the reboot recovery script would start the auto-retry helper again.

Longer-term direction recorded (owner; nothing launched): **sequential capability acquisition** (acquire a
contrast effectively first), **retention-aware replay** (a continuation recipe whose replay-only control shows
no drift before any donor is added: the control is part of the recipe, not an afterthought) and
**voice-independent consolidation** (a second stage from the acquired checkpoint, H-SEQ above), each judged
per contrast with recall and twin false alarms, and each with its matched control.
