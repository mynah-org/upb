# Neon High follow-up — revised context geometry probe

The source reviewed is `context_geometry_probe.py`; the design prompt is
`NIGHT_NEON_CONTEXT_FOLLOWUP_PROMPT.md`.

## Verdict

**PASS for the intended sequential CPU run.** No remaining blocking
scientific defects were found for acquired `hybrid_v3` EMA checkpoints with a
Kabyle manifest and default flags.

Neon verified: exact singleton selection; pure `mod_pharyngealized` feature
difference; strict EMA key coverage; scale-1 forward parity; target-only
pharyngealized scaling; default language fail-closed behavior; streamed
checkpoint hashing; and non-overwriting output.

## Non-blocking limits recorded by the reviewer

- `--allow-null-language` is intentionally narrow; unregistered non-null
  language labels are still excluded. It was tightened after review.
- The probe is encoder-only. It cannot establish backbone/flow/audio behavior,
  phonetic recall, twin false alarms, host retention or promotion.
- `scale=1.25` scales only the explicit modifier lane, matching the existing
  intervention contract; it does not scale interaction-path pharyngealization.
- The selected panel is the first 12 eligible rows, not a stratified sample;
  exact singleton zˤ only, EMA only.
- Post-encoder deltas are normalized to the checkpoint output sphere; compare
  across checkpoints with angles or normalized deltas, not raw norms alone.
- No matched checkpoint or backbone projection control is built into this
  probe.

## Reconciliation

The prior implementation review was reproduced against the revised source.
The only residual concerns were non-blocking scope/defensive issues; the
default worker invocation remained fail-closed. The result below is therefore
usable as **PROVISIONAL encoder geometry**, not as a scientific capability
verdict.

NEON_CONTEXT_FOLLOWUP_END
