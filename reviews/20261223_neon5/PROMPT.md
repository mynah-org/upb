# Neon High consultation #5 — Acoustic-Verified Progress FSM design review

Independent co-investigator review. Read-only: attack the design, rank
alternatives, name falsifiers; do not grant GO for training or serving
integration. Classify claims MEASURED / INFERENCE / HYPOTHESIS.

UPB context (measured, sec.71b): EOS behaves as content-plan completion
x acoustic end under teacher forcing (insertions/warp tracked exactly;
missing terminal content suppresses firing ~-10 logits). Free-running
stops are premature (pt, median -13.9 frames vs GT clock) or late (pv).
Architecture: single causal prefix stream (prompt + phonetic tokens +
Mimi latents 32-dim @12.5fps, KV cache), z_pre_eos per step, EOS logit
head; NO cross-attention module. Acoustic measurers based on lv60 CTC
span extraction were invalidated by a consumer bug (fixed); latent-space
phone classification is untested.

Files inlined: AVP_FSM_DESIGN (states, granularity table, mechanism
comparison, retrofit paths), avp_tracker.py (synthetic prototype,
9 scenarios), NEUTTS_DEEPENING (Mini 1 measured mechanics: per-step
forced/sampled event-or-frame; DUR sampled immediately after START
before any word frame and committed irreversibly; grammar masks;
sentence-mode same-seed redraws; caps as runtime backstops).

Q1 (design attack). The AVP-FSM distinguishes declared vs verified
progress, with a target-blind causal acoustic scorer + monotonic DP
cursor + typed stall/repeat/anomaly states. Attack it: where can it
deadlock or false-complete in REAL posteriors (vs the synthetic ones
it passes)? Is evidence-gated advance with separate stall/repeat
budgets the right uncertainty semantics, or should uncertainty be a
posterior over cursor position (soft DP) with completion as a
thresholded Bayes decision? Cost both at 12.5 fps.

Q2 (granularity). Phone vs syllable-nucleus vs word vs hierarchical
cursor: Mini 1 uses word units with sub-frame offsets; UPB knows IPA
phones. At 80 ms/frame, ~1 frame/phone at fast speech, is phone-level
verification identifiable AT ALL, or does the design silently degrade
to word-level anyway? What minimum temporal resolution does the
scorer front-end need (latent 12.5fps vs upsampled posteriors vs
encoder features), quantified?

Q3 (NeuTTS transfer boundary). Mini 1 commits DUR before seeing any
audio of the word and forces END at the slot: symbolic omissions are
invisible to it. UPB's AVP verifies acoustically. Is there a hybrid
worth more than either: model-DECLARED events (duration-as-token head)
plus acoustic verification/correction of the declared plan online
(revise DUR when evidence stalls)? Or does committing durations early
poison free-running quality (exposure to own timing errors) making
pure verification (no declared durations) strictly better for UPB?

Q4 (retrofit vs native, identifiability). The retrofit verifier gates
EOS on frozen checkpoints; native training supervision changes the
backbone. Free-run failure decomposition is currently measurer-blocked
(Part A invalid). State the identifiability conditions under which
each route's effect is attributable: what must the oracle EOS-
suppression test and the calibrated autopsy show before retrofit is
even worth prototyping on real latents, and before any training arm?
What is the strongest reason to NOT build AVP at all (e.g. if autopsy
shows H-rate/garble dominates)?

Q5 (simpler alternatives). Name the simplest mechanism that could
capture most of the value (e.g. bounded EOS suppression while a cheap
cursor disagrees; duration-ratio guard; repetition detector on
latents). Complexity budget: Mini 1 spends a full event-token stream
(~111 classes interleaved) + FSM + caps machinery. What is the UPB
minimal version, and what experiment kills it?

Q6 (timings honesty). If AVP emits word/phone timings as by-product,
what accuracy claims are legitimate (declared vs verified vs
post-hoc aligned), and how should they be validated (boundary error
vs human/Omni references, per-language)?

End with: ranked recommendation (build / measure-first / abandon each
route), the single most informative next experiment, and any
OVERCLAIMED item in the inlined design.
