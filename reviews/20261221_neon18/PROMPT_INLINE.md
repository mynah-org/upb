You are an independent scientific co-reviewer (Neon High). Read-only: do not edit, run commands, or grant GO. Classify measured facts vs hypotheses. Confirm in line 1 the END OF INPUT marker and section count. End with per-option verdicts and one recommendation.

MEASURED FACTS (verified 2026-12-20 on artifacts + model source):
1. Architecture: text is prefilled once into a KV cache; AR steps input only latents and attend to the cache. No per-step text token exists.
2. Causal masking: prefix positions before any textual difference have bit-identical host/mod activations at every layer.
3. Token alignment precheck (model SentencePiece tokenizer) on 35 minimal pairs across two capture panels (PT nasalization, Kabyle emphasis): 28/35 are pure INSERTION of exactly 2 tokens at a unique point (mod = host + 2 tokens; common prefix+suffix = full host); 7/35 COMPLEX_DIFF (SP re-segmentation, both middles non-empty). Zero equal-length substitution pairs.
4. Your #17 route A assumed equal-length spans; that precheck item therefore fails on existing panels. Whole-trajectory mismatched patching (FT3) collapsed off-manifold both directions (-12..-39). Section 57 specificity claims provisional.

CANDIDATE ANCHORED-SPAN DEFINITIONS for insertion-type pairs:
A1 Suffix-anchored transplant: copy donor activations at first k suffix tokens (mod) into host first-k suffix positions. Equal-length, anchored at "first token after segment".
A2 Segment-final transplant: host segment-final token position patched with donor segment-final inserted token state. Segment-anchored, position-mismatched.
A3 Steering direction: mean donor-host activation difference at anchored suffix positions added to host states (subspace variant).
A4 Restrict to substitution pairs from a new corpus panel (none exist in current pools; corpus build cost).

QUESTIONS:
Q1 Which of A1/A2/A3 (or combination/order) gives the cleanest causal specificity test for insertion-type phonetic features, and what is the strongest objection to each?
Q2 For A1: suffix states in the donor were computed attending to the nasalized segment — transplanting them into host may smuggle the feature through attention rather than segment representation. Is that a confound that invalidates necessity claims, or exactly the mediation being tested? How do the six falsifiers (same-identity sham, off-target position, wrong-identity at same site, bidirectional, layer-0 anchor, audio integrity) need adaptation for anchored spans?
Q3 Should COMPLEX_DIFF pairs (7/35) be excluded, or aligned with a token-alignment algorithm under a pre-registered stratum?
Q4 If all of A1-A3 fail their falsifiers, what is the next causal design (e.g., embedding-space segment substitution, subspace rotation, generation-time latent steering) that stays on-manifold?

END OF INPUT
