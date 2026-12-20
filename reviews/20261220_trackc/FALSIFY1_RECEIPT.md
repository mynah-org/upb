# Falsifier-1 readout — mismatched donor on PTACQ pool (2026-12-20)

Cells: 24 queued (§61.1); readout `falsify1_readout.json` via the
falsifier variant of `sweep_readout.py` (tags grouped by patch_run
target); comparison `falsify1_compare.json` (`compare_falsifier.py`):
probe_frozen Δ vs own clean condition, mismatched vs §57 matched
controls (`sweep_readout_dgx2.json`).

## Verdict: INCONCLUSIVE (instrument) — neither pre-registered branch

Integrity first (frames from patch_run; §57 precedent excludes
240-cap cells): matched controls are all f=132 for pair …000002 and
all f=240 (cap) for pair …000117; mismatched cells are the mirror
image (f=240 for …000002, f=132 for …000117, two cells f=7 aborted).
**No pair has both a valid matched and a valid mismatched cell** —
the falsifier is undecidable on this pool. The PTACQ pool was
already instrumentally inconclusive in §57 (dgx2 read); this run
reproduces that weakness rather than falsifying anything.

Where cells did apply cleanly (pair …000117 mismatched, f=132),
Δprobe_frozen is strongly negative in BOTH directions
(creation −31…−39, abolition −24…−30) vs matched Δ −4…+7:
wrong-utterance donor activations collapse the probe score
off-manifold instead of producing a directional nasal effect or a
null. That third pattern says the mismatched-donor manipulation
confounds donor identity with utterance content/length mismatch —
exactly what Neon #15 rank-1 (shared-prefix onset + span-only
patching, same utterance, nasal span transplanted) is designed to
eliminate. Two cells aborted at 7 frames (immediate EOS under
mismatched patch); recorded, not dropped silently.

## Disposition

- §57 causal claims remain PROVISIONAL/downgraded; this run neither
  confirms specificity nor falsifies it.
- Scaled falsifier on the TRIM25P pool (dgx; interpretable matched
  read in §57) still owed — requires symmetric deploy to dgx when
  idle, then queue. Same OOD caveat applies there; the
  shared-prefix/span-only v2 (Neon #15) is the principled successor
  and should carry falsifiers (mismatched span, off-window,
  α=0 identity) from the start.
- Queue INCONCLUSIVE labels on all 24 cells are the known
  `result.json` naming defect (builders fixed since); artifacts
  verified directly (expect READY, patch_run COMPLETE/applied or
  recorded refusals).

NOT verified: any specificity conclusion; TRIM25P-pool falsifier;
span-only machinery (design only).
