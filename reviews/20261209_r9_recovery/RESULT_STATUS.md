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
