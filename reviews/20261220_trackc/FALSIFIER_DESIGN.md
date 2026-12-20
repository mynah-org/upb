# Track C mismatched-donor falsifier — design (2026-12-20, diagnostic-only)

Question (Neon #15 Q1 step 0): is the §57 patching effect specific to
the paired donor, or does any donor activation at that site produce it?
Until the mismatched cells run, specificity is UNVERIFIED and §57
causal claims stay downgraded.

## Cells (24, dgx2, PTACQ panel)

Only two pairs have captures on dgx2 (`PTPATCH-CAPTURE-PTACQ`):
A=`pt__4367_3648_000117`, B=`pt__5888_5270_000002`. Topologies
B←A and A←B × directions CREATION (mod→host, `__base` row) and
ABOLITION (host→mod, `__replace_nasal` row) × layers 6/12/18 ×
alpha 1.0/0.5. `frame_range: null` (open-ended, mirrors §57 sweep).
Builder: `build_falsifier.py`; entries `SA-E1-DGX2-PTPATCH-FALS1-*`
with expect specs on `patch_run.json` + `results.patched.json`.

Preconditions met before queueing: pairing implementation reviewed
(APPROVE-WITH-FIXES, B1 fixed, 119 pure tests), symmetric deploy to
dgx2 (sha `7b04fc19…`; dgx pending idle), live smoke (mismatched
application + provenance) and live bad-hash refusal both evidenced
(`reviews/20261220_trackc/REVIEW_RECONCILIATION.md`).

## Controls and readout

Matched-donor cells for the same pairs/directions/layers/alphas
already exist in `PTPATCH-SWEEP-PTACQ` (§57 funnel, same checkpoint
PTACQ-S11@500). Readout: the §57 probe classification of patched
generations, per cell vs its matched control and vs the alpha=0 /
unpatched baseline of the same row.

## Decision rule (fixed before results)

- **Specificity holds**: mismatched cells show no directional nasal
  change (creation: Ã-detection not increased; abolition: not
  decreased) beyond probe noise, while matched cells do → §57
  causal reading survives on this 2-pair pool; scale falsifier to
  the TRIM25P captured pool on dgx before publishing claims.
- **Specificity falsified**: mismatched ≈ matched directional
  effects → site/alpha/direction machinery produces the effect
  regardless of donor identity → §57 claims downgraded to
  site-sensitivity only; Track C v2 (shared-prefix + span-only)
  must carry its own falsifiers from the start.
- Per-item donor-exhaustion refusals (donor frames < live steps)
  are recorded outcomes, counted and reported, never dropped.

Scope limit: n=2 pairs. This is a falsifier, not an effect estimate.
