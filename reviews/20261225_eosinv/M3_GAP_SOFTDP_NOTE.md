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

## Addendum (same night): GEN-trained heads and DP functionals v2

**Emission heads trained on generated latents** (`m3_gen_train_v1.json`,
FREECAP Z + oracle-span labels, speaker/voice-disjoint split — the ev
manifest carries a speaker field): VOWNAS-vs-VOW 0.896, STOP-vs-FRIC
0.907, VOW-vs-STOP 0.835, NAS-vs-VOW 0.890. Phonetic emission is
decodable from generated latents at near-RT levels when trained
in-domain. The REAL→GEN gap is therefore pure domain shift, not
information absence: a GEN-domain verifier is trainable in principle,
but it must be trained/calibrated on generated-domain data (with
alignment labels), and its labels inherit recognizer alignment quality
on generated audio.

**DP functionals v2** (`m3_softdp2_v1.json`, RT posteriors, n=103):
per-frame (v1 replica) AUC 0.522; per-target-token 0.433 (below chance:
dropped tail tokens are on average the worse-explained ones, so the
truncated target's per-token mean is *higher*); tail-25%-frames emission
under each path 0.616 (median gap +0.066 nat/frame). No tested
functional approaches a usable completeness discriminator (~0.8+).
A working completeness signal, if any, needs a discriminatively trained
head on path/tail features (induced representation, Level-II family),
not an alignment-likelihood functional.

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

## Addendum 2 (same night): discriminative completeness head

`m3_complete_head_v1.json`: binary ridge classifier on ten length-free
Viterbi-path features (per-token emission quantiles, tail means,
argmax agreement), GEN-trained emission heads, speaker-disjoint
(45 test items): paired AUC full-vs-TRUNC25 = 0.720 (frac full>trunc
0.933). Better than every alignment-likelihood functional (.52-.62)
but below any usable verifier bar (~.80+). Learned path features carry
real completeness signal on generated latents; broad-class posteriors
at 12.5 fps do not carry enough. Negative for the tested form; a
future attempt needs phone-level heads and richer temporal features
under its own preregistration — not tonight's scope.
