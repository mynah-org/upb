# Pocket-TTS / UPB architecture verification (2026-12-23, Mac-only)

Sources: public kyutai-labs/pocket-tts (README + architecture docs via
search), UPB instrumentation code in this repo (authoritative for the
UPB fork). The full pocket-root tree is not on this Mac; itemsCup
relying on it are marked NOT-VERIFIED-ON-MAC.

## Verified architecture (public Pocket TTS)

- Continuous Audio Language Model: causal transformer LM over Mimi
  codec latents (32-dim, 12.5 Hz, 24 kHz audio).
- Conditioning is a SINGLE causal prefix stream: voice prompt +
  text/phonetic tokens + generated latents so far, with KV cache.
  There is no separate cross-attention module in the public design:
  the transformer reads prompt, text and history in one sequence
  (HF transformers doc phrase: "A causal transformer reads the voice
  prompt and the text, then emits one continuous latent per step").
- Per step: transformer emits context vector z_t (our `z_pre_eos`);
  a one-step flow-matching/consistency MLP head (SimpleMLPAdaLN,
  LSD/drifting variants) maps noise + z_t to the next latent.
- EOS: a logit head on z_t (`out_eos` in UPB hooks); generation stops
  when the EOS logit crosses threshold (subject to countdown/min/max
  guards in the evaluator, which are runtime guards, not learned
  behaviour — UPB's TF work silences the head at 1e8 to expose raw
  logits).

## UPB fork deltas (verified from repo code)

- Phonetic encoder replaces text embedding: per-symbol (IPA token)
  embeddings feed the LM prefix; `encoder_output` is a capture site
  (build_gate0b.py layers list). Symbol-coordinate steering (Track C)
  patches transformer block outputs at token positions.
- Transformer blocks named `transformer.layers.<N>` (24-layer variant
  exists: L23 site used in Gate-0). KV-cached stateful execution
  (activation_patching.py documents cached-state caveats).
- Instrumentation available: forward hooks on any block output,
  `flow.input_linear` (TF feeding), `out_eos` (exact logits),
  `z_pre_eos`, `flow_net`. Attention WEIGHTS are not currently
  captured by any UPB tool (NOT-VERIFIED whether the block
  implementation exposes them without slowing the cached path).

## Consequences for explicit-progress designs

1. **No cross-attention to exploit directly.** Neon consultation #2's
   progress readout p_t = sum_i alpha_{t,i} (i/L) assumed cross-
   attention over the phonetic sequence. In this architecture the
   analogue is self-attention from the current audio position to
   PREFIX positions (voice prompt + phonetic tokens) inside the
   unified KV cache. The summary is still definable: restrict
   attention mass to phonetic-token positions, compute expected
   fractional position p_t, terminal-token mass, entropy. Feasibility
   hinges on extracting attention weights from the cached blocks —
   a P1 instrumentation experiment (capture weights for a few items;
   measure overhead; check p_t tracks Tend_GT progress and responds
   to RATE_SLOW/TRUNC manipulations as the plan variable should).
2. **Hidden-state trajectories are already capturable** (z_pre_eos per
   step, block outputs): progress probes (family A) need no new
   instrumentation. E6 (sec.2026-12-22 night) already showed no linear
   remaining-content signal in z beyond elapsed+length on their
   readout — but that was a linear probe on frozen dumps with a
   specific target; a causal GRU head (family B) or attention-mass
   features are different feature sets, not repeats.
3. **Track C machinery transfers**: anchored steering at symbol
   positions localises interventions in the prefix; the same sites
   can test whether prefix-token representations carry manipulable
   plan state (steer terminal-token representation → EOS logit
   response?) — a causal test of where plan information lives,
   distinct from decodability.
4. **Mimi latents are the verifier's natural input** (family D):
   12.5 fps, 32-dim, already computed every step; a tiny causal head
   over (latent, target-IPA embedding) is cheap at inference. The
   conditioning-on-target leak risk (verifier advances because target
   says so, not because audio did) must be designed against:
   monotonic DP with acoustic evidence term dominating, and
   counterfactual controls (wrong-target IPA must stall/penalise).

## NOT-VERIFIED-ON-MAC

- Exact prefix layout in the UPB fork (token counts, separators,
  where encoder_output lands in the sequence) — read from pocket-root
  on DGX tonight.
- Attention-weight accessibility + overhead in cached blocks.
- Whether block implementations return weights when requested
  (need_weights path) without breaking KV cache semantics.
