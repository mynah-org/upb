# M3 — REAL→GEN gap test and soft-DP prototype (2026-12-26, CPU screen)

Scope: phone-granularity emission heads trained on REAL_RT codec latents
(pt196, speaker-disjoint) — premise POSITIVE (m3_phone_v1.json:
VOWNAS-vs-VOW 0.877, STOP-vs-FRIC 0.942, VOW-vs-STOP 0.890,
NAS-vs-VOW 0.932; deterministic rerun reproduced digits exactly and
exported a label sidecar `m3_phone_v1_labels.npz` with item boundaries
and target token sequences).

## REAL→GEN gap (m3_gap_v1.json, FREECAP/pt, 100 items, 13,944 frames)

GEN frame labels come from forced alignment of the *generated* wav
(oracle_v1.json spans, recognizer frames /4 → codec frames, same
tiling/vocab filtering as the oracle analysis). Same ridge heads,
same speaker split on the RT side.

| contrast | RT test AUC | GEN AUC |
|---|---|---|
| VOWNAS vs VOW | 0.877 | 0.675 |
| STOP vs FRIC | 0.942 | 0.429 |
| VOW vs STOP | 0.890 | 0.357 |
| NAS vs VOW | 0.932 | 0.392 |

Three contrasts fall *below* chance. That pattern is not label noise
(which regresses toward 0.50); it indicates a systematic feature-space
shift between latents obtained by encoding real audio (RT) and latents
emitted autoregressively by the model (GEN), or a systematic alignment
bias on generated audio. Either way:

**A verifier trained on real-speech latents does not transfer to
generated latents without domain adaptation.** Training on GEN latents
(with alignment labels from generated audio) or on an RT/GEN mixture is
required; the RT premise alone does not authorize a serving verifier.

Caveat recorded: GEN labels inherit recognizer alignment quality on
generated (sometimes babble) audio; the below-chance values could
partly reflect recognizer alignment failure modes on GEN audio rather
than pure latent shift. A cleaner GEN label source (teacher-forced
true-state spans on generated trajectories) is future work.

## Soft-DP prototype on RT posteriors (m3_softdp_v1.json, n=103 test items)

Viterbi DP (stay/advance) aligning the target broad-class sequence to
RT frames under ridge-head log-posteriors. Paired AUC true-vs-manipulated:

| manipulation | AUC | median score gap (nat/frame) |
|---|---|---|
| TRUNC25 (drop last 25% of target) | 0.522 | 0.002 |
| SUFFIX_SWAP | 0.672 | 0.089 |
| WRONG_TARGET | 0.787 | 0.145 |
| REVERSED | 0.798 | 0.153 |

The DP discriminates gross target mismatches moderately, but is at
chance for terminal truncation — precisely the failure an EOS/completeness
verifier must detect. Mechanism: with stay transitions, a truncated
target explains the tail frames by remaining in its final class; broad
classes make "any vowel tail" cheap, and ~43% of frames are OTHER
(silence/edges) explained equally by all hypotheses. Mean-per-frame
best-path score is therefore the wrong functional for completeness:
a verifier needs an explicit end-of-content term (e.g. comparison of
full-target vs truncated-target paths with a penalty for acoustic
content assigned to the terminal state, or per-token normalized
scores), not just alignment likelihood.

## Consequences for the roadmap

- M3 premise (phonetic information in RT latents at phone granularity)
  stands; both deployment-relevant legs (GEN transfer, truncation
  detection) fail in their naive forms. Recorded as NEGATIVE for the
  tested forms, not for the hypothesis family.
- Next M3 steps (in order): (1) train emission heads on GEN latents
  (FREECAP Z + oracle spans) — same protocol, speaker-disjoint via
  prompt speaker; (2) DP with terminal-completeness term: score =
  best full path − best path forced to end at ≤75% target consumption,
  or likelihood ratio per target token; retest TRUNC25.
- No serving-controller claim is authorized by these screens.
