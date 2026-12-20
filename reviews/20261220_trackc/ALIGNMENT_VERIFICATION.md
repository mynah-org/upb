# Track C v2 — alignment availability verification (2026-12-20T23:50Z)

Question (TRACKC_V2_DESIGN.md, "NOT verified" item): do existing captures
store a token→AR-step map usable for span-only patching?

Inspected on dgx2 (CPU, read-only):
- `exp/nc1/D3-CAPTURE-K0L-ALL/evaluator/results.json` (40 records)
- `exp/nc1/D3-CAPTURE-K0L-ALL/common_voice_kab_17456799__capture.npz`
- `exp/nc1/D3-PATCH-MPR-*/patch_run.json` (30 files, key structure)

## Findings (MEASURED from artifacts)

1. Capture npz: 529 keys. Per-layer module activations at a single time
   slice (`@t0.00`, 480 keys = 24 layers × 10 sites × host/mod), shape
   `(42, ·)` for this item; `@attn` shape `(42, 6)`; plus `tokens_hash`.
   The 42 rows are sequence positions of one forward pass (prompt + text
   conditioning), **not** generation (AR codec) steps: the same record
   has `frames = 68` generated codec frames.
2. Evaluator record `segments` is an **int count** (54 for record 0),
   not boundaries. No per-step token ids, no segment start/end frames,
   no token→frame map anywhere in the record.
3. `patch_run.json` records provenance (checkpoint, donor, sites,
   items) — no alignment fields.

## Consequence

The v2 design's assumed map ("captures store per-AR-step rows; the
token→step map comes from token lengths in the featurized pack") is
**not available in existing captures**. Two honest routes:

A. **Token-position span (exact, no inference).** Intervene on the
   text-token positions of the differing segment in the conditioning
   prefix — positions are exact by construction (minimal pair differs in
   marked token positions; `tokens_hash` exists per capture). This
   changes the intervention site from generation steps to prefix
   positions: a different mechanism question (does prefix-position
   transplant move realization?) — must be stated as such, not as
   span-of-generation patching.

B. **Derived alignment (inference).** Forced-align generated audio to
   IPA (e.g. STIT/UPB aligner) to get frame windows per segment. Adds
   aligner error as a confound; windows are estimates, halo sensitivity
   becomes mandatory. Regenerated captures with per-step consumed-token
   logging would need capture-code changes + GPU re-runs.

Route A is cheaper and exact; route B answers the original question
with derived windows. Decision needs Neon consult (§61 workflow:
design → Neon → review → smoke) before any implementation. The §57
whole-trajectory results stay PROVISIONAL either way; FT3 falsifier
showed mismatched whole-trajectory patching collapses off-manifold in
both directions, which route A/B both avoid by construction (same-pair
donor, restricted span) — but that is a hypothesis, not a result.

Status: MEASURED (absence of alignment in artifacts). No captures
regenerated, nothing enqueued for Track C in this window.
