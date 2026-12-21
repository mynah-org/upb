# Track C A1 implementation design (2026-12-21, pre-review)

Scope: capture-format extension + runner prefill-hook mode.
Independent review (OpenCode wrapper) + one-entry worker smoke gate
any GPU batch (§61.1 pattern). Diagnostic-only.

## Capture extension (activation_capture.py)

Current: hooks store `out[0,-1]` per forward (newest row); phase
"pre" (prefill) rows collapse to the last text position.
Extension (opt-in flag `--prefill-capture`, additive keys only):
- In `_hook`, when `phase == "pre"` and output is 3-D with
  `seq_len > 1`: also store full `out[0]` (seq_len x dim) under key
  `<layer>@prefill__<condition>`.
- Store per-condition `tokens__<condition>` (int token ids of the
  text prefill) and `prefill_offset__<condition>` (absolute seq
  position of text token 0 = n_bos + n_voice frames; the docstring
  position rule at activation_capture.py:77).
- Fail-closed: prefill forward count != 1 per item/condition →
  refusal recorded; seq_len != offset + len(tokens) → refusal.
- Legacy captures byte-identical when flag off (default off).

## Runner prefill mode (activation_patching.py)

Spec: existing `anchored` key (mode A1/A2, k) + sites frame_range
null (already validated). New behaviour when anchored present:
- Forward hook on resolved blocks returns MODIFIED output: during
  prefill forwards (input seq len > 1) blend donor rows at
  donor_positions into target_positions (absolute = offset +
  relative, offset from donor/target pair records); alpha blend as
  existing semantics.
- During AR steps (seq len == 1) the hook is inert for anchored
  sites (recorded in patch_run.json: prefill_applied positions).
- Donor source: NEW capture npz with prefill keys (donor-npz-first
  preserved); per-item span via resolve_anchored_span on stored
  token lists; COMPLEX_DIFF pairs refused per item (recorded).
- Falsifiers (Neon #18 adapted): self-patch identity (alpha=0 or
  same-side donor must reproduce clean bit-exact — prefill hook
  returns output unchanged object-equal rows), distant-suffix
  control (distant_suffix_span), synthetic mod_wrong donor capture
  (new capture of spliced text — capture run, not patch-time
  synthesis), Layer-0 negative falsifier (A1 at layer 0 must yield
  ~zero shift), local integrity gates (base-segment + suffix
  intelligibility via readout legs EOS/duration from evaluator).
- Direction: creation = target host, donor mod (sufficiency);
  abolition = diagnostic readout only (KV bypass documented).

## Verification ladder

1. Pure tests: prefill key parsing, offset arithmetic, span
   resolution on stored tokens, hook blend math on synthetic
   tensors (numpy fake modules, no torch at import).
2. Independent review (OpenCode wrapper, read-only, exported copy).
3. Worker smoke: ONE entry, 2 pairs, A1 k=1 layer 12, alpha 1 +
   alpha 0 identity cell; read output files (hash parity for α=0).
4. Batch only after smoke + review reconciliation.

Open risks: prefill forward may be chunked (teacher_force_previous_chunk
path splits text at 50 tokens — panel items ~200 tokens SP: chunked
prefill would break single-forward assumption; capture must record
chunk boundaries or the evaluator config must disable chunking for
capture runs — verify from instrument.json of smoke).
