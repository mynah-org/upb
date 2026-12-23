# Neon High consultation #2 — architecture implications of UPB sec.66–69 evidence

You are the independent ML/scientific co-reviewer for UPB (Universal Phonetic
Backbone): one compact shared backbone that acquires phonetic capabilities
from real speech of few languages, retains them under replay, composes
phonetic identities and modifiers (including untrained combinations), and
serves many languages/speakers with no per-language modules at inference.
Current foundation: a Pocket-TTS-style flow-matching model with a factorised
phonetic encoder; EOS (end-of-speech) is decided by a small head over the
decoder state. This consultation is read-only: diagnose and propose, do not
edit code, do not grant GO. Classify every claim you make as MEASURED (in the
inlined receipts), INFERENCE (your reasoning from them), or HYPOTHESIS.

Files inlined after this prompt, in order: Q2_FINAL_RECEIPT (sec.66 EOS
mechanism), A2_READOUT_RECEIPT (sec.68 Track C A2 steering), excerpt_69_71
(sec.69 acoustic leg + fallback, sec.70 conditional design, sec.71 EOS
follow-up preregistration), H1_EOS_READOUT_RECEIPT (sec.67 speech-bounds
trim screen). The sec.69b acoustic probe result is PENDING at bundle time;
sec.71 cells are queued/running; treat both as open.

Answer these questions, each with: your diagnosis, the strongest alternative
explanation, and the single most informative next experiment (measurer,
controls, decision rule) —

Q1 (EOS mechanism -> representation). Sec.66 found a MIXED timer+progress
mechanism: content insertions shift EOS firing by exactly the inserted
length, yet freeze-trunc (same total length, less content) still fires near
the original clock with depressed EOS logits. TF-vs-free calibration: under
teacher forcing the EOS head fires at true completion (median offset 0),
while free-running stops early (median -13.9 frames) — premature stopping
looks like a trajectory phenomenon upstream of the EOS head. Does this
evidence justify giving a future backbone EXPLICIT temporal state (e.g. a
remaining-content/plan representation, explicit duration modelling) over
relying on implicit KV/decoder state? What observation would prove implicit
state insufficient? Address identifiability: freezing a frame repeats
content AND time; deletion removes both. Is there an intervention that
separates "elapsed time" from "progress through content" more cleanly than
freeze/delete/truncate, given only latent-stream manipulation is available?

Q2 (Track C bottleneck). A1 steering at an early span attenuated to 0.38 of
its own-unit effect at the probe position; A2 steering at the probed segment
position reached 0.64 and satisfied the preregistered directional criterion
(median effect ~0.99 of the clean gap, specificity and dose gates passed),
while A3 (A1 at larger dose) stayed INCONCLUSIVE. Representation-level
causal control is therefore supported for A2-position interventions.
Diagnose where the remaining bottleneck most likely sits —
intervention geometry, downstream propagation through the decoder, or the
measurement chain — and what evidence would distinguish these. The waveform
leg (sec.69) is currently blocked by measurer calibration, not by the model:
a CTC contrastive measurer failed its clean-anchor gate (0/8 positive on
Portuguese nasal vowels), and the fallback is a linear probe on frozen
self-supervised features trained on real speech. Is training a probe on
real speech and applying it to synthetic speech sound for a REALISATION
claim? What calibration/negative-control design would make such a claim
trustworthy (speaker disjointness, anchor separation, context-preservation)?

Q3 (compositionality claims ladder). Distinguish rigorously: (a) information
present in a representation, (b) decodable information, (c) causal control
of the representation, (d) acoustic realisation, (e) zero-shot compositional
generalisation to untrained modifier x host combinations. Sec.70 (conditional
on the acoustic leg) proposes applying a donor-language modifier delta in a
host language whose training pool never contained that contrast. What is the
minimal evidence ladder you would require before the words "zero-shot
composition" are used, and which confounders (alignment, prosody, speaker,
measurer language bias) would you gate on first?

Q4 (architecture proposal). If you were designing the next backbone revision
from this evidence alone: which ONE explicit-representation change (phonetic
and/or temporal) gives the highest information gain per experiment, how would
you implement it reversibly alongside the current model, and what is its
falsifier? Consider also: shared articulatory features across languages
vs learned per-language embeddings; content/realisation/temporal separation;
compact capability replay for continual acquisition. Prefer the smallest
change that the current evidence actually motivates; say explicitly what the
evidence does NOT motivate.

End with: (1) a ranked list of the three most informative next experiments
across EOS and Track C, (2) anything in the receipts you judge OVERCLAIMED or
UNDERCLAIMED relative to the locked decision rules, (3) your overall verdict
on whether the sec.66+sec.68 evidence changes the architecture roadmap or
only the measurement roadmap.
