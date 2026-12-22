# A3 C9 smoke verification (2026-12-22, dgx2)

Entry SA-E1-DGX2-A3-C9-1 (alpha=0, tgt Delta, L12, A1 k=1): raw
COMPLETE rc=0 (queue INCONCLUSIVE only because the entry lacked
expect/pass_statuses; fixed in the batch generator f1c763a0).
patch_run.json status COMPLETE, steering provenance recorded per item
(delta file path+sha256, held-out, estimators, layer, norms).

Bit-equality (the C9 falsifier): all 15 patched wavs sha256-identical
to the clean Gate-0b host generations
(PTPREFILL-CAPTURE-GATE0B/evaluator, __base records): exact 15/15.
Verified on dgx2 via cpu.sh (first attempt looped on an ad-hoc
hasher bug — reopening the file per chunk; PID killed, rerun with a
single handle: exact 15/15 above).

Verdict: smoke PASS. Batch (C1-C8, C10-C12) released on dgx2.
PROVISIONAL until readout; F6 limitation carries.
