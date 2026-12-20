# Track C A1 implementation status (2026-12-21T00:20Z)

Done (pure, local, tested):
- `experiments/prosody/anchored_span.py`: pair classification +
  A1/A2 span mappings + distant-suffix control + wrong-modifier
  splice. `tests/test_anchored_span.py`: 9 passed.
- `activation_patching.py`: opt-in `anchored` spec key
  ({mode A1|A2, k 1|2}, frame_range-null enforcement) +
  `resolve_anchored_span` (fail-closed on non-INSERTION_2TOK).
  Legacy specs byte-identical (donor_pairing precedent).
  `tests/test_activation_patching.py`: 124 passed (119 legacy + 5 new).

Gap found (design-level, MEASURED from runner docstring/code):
existing captures store per-AR-step newest-row activations only
(`out[0,-1]` per step). A1 needs PREFILL-position activations
(full prompt+text sequence outputs per layer), which current
captures do not contain. Stage-1 implementation therefore needs:
1. capture-format extension: store full prefill block outputs
   (per layer, per position) in the donor npz (new capture runs);
2. runner prefill-hook mode: during the single prefill forward,
   blend donor rows at anchored positions (residual stream);
3. deployment of anchored_span.py alongside activation_patching.py
   on workers (sibling-load; refuses if absent);
4. independent review (OpenCode wrapper) + worker smoke (6-step)
   before any GPU batch, per section 61.1 pattern.

Not implemented yet: items 1-2 (torch-side). No GPU entry queued
for Track C. §57 claims remain PROVISIONAL.
