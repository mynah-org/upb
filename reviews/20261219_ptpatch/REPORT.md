# PT nasal causal patching (§57) — capture + smoke read — 2026-12-19

Preregistration: `docs/SUPERVISED_TRACK.md` §57 (design from
`reviews/20261218_ptreview` §4). Checkpoint SEQSTEP3TRIM25P-S11 (dgx),
15 minimal pairs from pt_dose eval (single ɐ̃ segment → ɐ twin,
`__base`/`__replace_nasal`), panel sha `ee64e1b6…`, pairs verified by
`activation_capture.select_pairs` (15/15, prompts matched).

## Capture smoke (dgx, PASS entry, 3 min)

Entry `SA-E1-DGX-PTPATCH-CAPTURE-S11` PASS. Donor captures written for
**3/15 pairs only**: `pt__2959_2564_000020`, `pt__2959_2564_000005`,
`pt__9217_6390_000031`. The other 12 refused fail-closed
(`refused_no_aligned_layers` in `capture_failures.jsonl`): free-running
host/mod generations land at different AR step counts (e.g. 119 vs 123,
one capped at 240), so per-layer activations cannot stack. This is the
tool's documented length discipline, not a model failure. Consequence:
the §57 sweep runs on the 3 aligned pairs (n=3 pairs, 1 target token
each — small-n causal read, stated limits below). A larger aligned set
would need equal-length generation control (e.g. fixed-step teacher
forcing), which is a different instrument and out of this design.

## Patching smokes (dgx, both PASS, ~20-25 s each)

- **α=0 null (L12, creation mod→host, pair …000020): PASS bit-exact.**
  Patched wav sha256 `d958af3e…` identical to the clean capture host wav
  (filenames differ only by cfg-encoding prefix). `patch_run.json`
  status COMPLETE, `patch_status: null_alpha0`, 125/125 donor steps.
- **α=0.5 (same cell): PASS, applied 125/125 steps, frames 124 = clean.**
  Wav hash differs from both clean host (`d958af3e…`) and clean mod
  (`30bbb9ac…`): acoustics changed, length preserved.
- **Frozen-leg smoke read** (`pt_hidden_export`, target segment j=39):
  posterior max_post(ɐ̃) host 0.122 → patched 0.175 → mod 0.218
  (top symbol flips ɔ → ɐ̃ under patch); hidden win/L10 distance
  patched→host 38.2 > mod→host 29.7 (patched token leaves the
  host–mod axis at α=0.5, n=1). Posterior moves toward nasal;
  geometry inconclusive at n=1. Machinery validated end-to-end.

## Sweep (queued 2026-12-19T22:37Z, readout pending)

36 entries: 3 pairs × layers {6,12,18} × α {0.5,1.0} × directions
{creation, abolition}, one entry per cell (donor-exhaustion refusals
isolated), preflight PASS, charge declared 1.8 GPU-h (~0.3 expected).
Readout plan: `pt_hidden_export` per patched set + frozen win/L10
probe refit from copied R1 pools; endpoints/flips + integrity per §57.
Replication capture on PTACQ-S11 queued on dgx2 in parallel.

## NOT verified

- Sweep outcomes (flips per layer/α/direction) — pending terminal.
- Fitted-probe (win/L10 LDA) scores on patched audio — smoke read used
  posterior + descriptive distances only.
- ΔPER integrity guard numbers for patched audio (frames/coverage from
  patch_run + exporter status until a PER path for quarantined patched
  dirs is confirmed).
- Generalisation beyond 3 aligned pairs / 1 token each.

## Sweep readout (supersedes "pending" above)

See `SWEEP_READOUT.md`. dgx: bidirectional dose-responsive continuous
effects at L6/L12/L18, no sharp localisation; binary flips undefined
(clean-host nasal calls). dgx2 PTACQ: instrumentally inconclusive
(posterior sentinel, capped pair, reversed creation at L6/L12).

## Funnel (all88 capture, 2026-12-19 night): clean separation absent in nasal contexts

Capture-all88 PASS (176 gens). Funnel (`funnel.json`, `funnel_classify.py`):
aligned 13/88; clean-separated (frozen probe, every marked token
mod≥thr & host<thr) **0/88 pairs, 8/292 tokens**; posterior-separated 3/88.
Stratification by exporter context: oral-context tokens (n=3) separate
(host median −15.2 vs mod +12.6); nasal-context tokens (n=285) do not
(host median +12.1 vs mod +17.2). PT ɐ̃ lives almost always in nasal
context, where the generator nasalises the oral twin as well — the
frozen probe reads contextual nasalisation, the generator realises it
phonetically either way. Consequence: Neon Rank-1 target-span patching
prerequisite (n≥10 clean-separated pairs) **fails on this pool/
checkpoint**; binary-flip programme falsified by corpus phonetics.
Continuous-score patching (§57 sweep) remains the valid instrument.
Posterior-separated bases (descriptive only): pt__2961_10229_000120,
pt__5677_4272_000136, pt__4367_3648_000162.

## Extension sweep (13 aligned pairs, 2026-12-20 night)

120 matched cells (10 new pairs x 12) + 6 mismatched-donor falsifiers
on dgx. Matched: 109 PASS / 11 donor-exhaustion FAILED (creation α1.0
on pairs …12865…, …9485_000019 — fail-closed, recorded). Readout
(`sweep_readout_all13.json`, sentinel-excluded posterior):
abolition Δprobe −2.2…−2.4 (α0.5) → −7.4…−7.7 (α1.0), flat across
L6/L12/L18; posterior abolition −0.9…−1.1 → −1.5…−2.1. Creation
Δprobe +1.3…+2.5 (α0.5), α1.0 ≈ 0 but censored by the 11 failures
(n 36→29 tokens). Dose-responsive abolition replicates at n=13 pairs;
creation weak; still no localisation.

Mismatched-donor falsifiers: BLOCKED by tool contract —
`activation_patching` preflight refuses specs whose donor_captures do
not cover exactly the selected pairs ("missing=['<target>'],
extra=['<donor>']"). All 6 cells FAILED at preflight (no generation).
The specificity falsifier needs a tool mode change (donor override),
new instrument surface → deferred with design note, not hacked around.
