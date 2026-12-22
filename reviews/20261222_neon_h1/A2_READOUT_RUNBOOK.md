# A2 readout runbook (dgx1, after A2-C9 smoke + batch complete)

Prerequisites deployed on dgx1 (hashes verified 2026-12-22 night):
- `~/upb/reviews/20261218_ptnasal/` exporter set (73a3e6b0/1db156b2/6fe1c27d)
- `/tmp/ptnasal18/r1_hidden{,_meta,_pools}.npz/jsonl` (from dgx2, read-only transfer)
- `~/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B/evaluator/` (clean wavs/results)
- `/tmp/readout_a2.py` sha 71a83130 (== repo reviews/20261222_neon_h1/readout_a2.py)
- `~/upb/experiments/prosody/activation_patching.py` d590aa14 (symmetric)

Command (CPU via cpu.sh):
    ~/fable-upb-staging/cpu.sh /tmp/readout_a2.py \
      ~/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl \
      ~/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B \
      ~/upb-runtime/exp/nc1 \
      /tmp/ptnasal18/r1_hidden /tmp/ptnasal18/r1_hidden.jsonl \
      ~/upb/reviews/20261218_ptnasal \
      ~/upb-runtime/stit/8b9631f/src \
      ~/upb-runtime/exp/nc1/A2_READOUT.json

Gate before batch readout: A2-C9 identity — readout's embedded
decide_a2 voids the batch unless C9 per-pair deltas are exactly 0
(mean and per-token). Also verify smoke patch_run items mode=patched
and wav hashes equal clean host generation outputs where available.

Smoke-first order is procedural (FIFO + depends): batch entries
SA-E1-DGX-A2-C{1,2,3}-1 depend on SA-E1-DGX-A2-C9-1 PASS.
