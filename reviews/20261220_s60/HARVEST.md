# §60 harvest runbook (execute on watcher completion; chains started 2026-12-20T21:00Z)

Decision tree: `docs/SUPERVISED_TRACK.md` §60. Envelope cap 5.0 GPU-h;
no promotion in §60 regardless of outcome.

## 0. Terminal check (both workers)

- dgx: all 19 `SEQSTEP5R1AR` entries terminal. Record PASS/FAILED/
  BLOCKED per entry honestly; a FAILED train invalidates the curve.
- dgx2: all 12 B3EOS entries terminal (EOSDUMP pv11/pt11, PV47S53–71
  GEN+SCORE). Verify score expect-globs matched (188 wavs/seed).

## 1. R1 readout (dgx, via cpu.sh)

1. Record SHA-256 of checkpoint_000500/001000/001500/002000 (R1 train dir).
2. Assemble FILES_DIR: step4_de/es/pt/ar.json + step4_pv500.json from the
   R1 SCORE recognition outputs (naming per corrected_readout.py
   ARM_FILES); parent_*.json + arfs0.json copied (hash-verified) from the
   §59 B3 files dir (same parent TRIM25P-S23).
3. corrected_readout.py v2 (verify sha256 `c4cb7d42…` on the copy used;
   repo source `reviews/20261219_step5read/corrected_readout.py`):
   `cpu.sh corrected_readout.py NC1_ROOT FILES_DIR r1_corrected2.json`
   with NC1_ROOT=~/upb-runtime/exp/nc1. Gate forms unchanged (§59 decl).
4. B3b FA cluster CI-up (owed since §59): compute with the same
   cluster-bootstrap form used for A1/A2; report alongside.

## 2. Dose curve probes (dgx)

q/ʕ at 500/1000/1500 (2000 = B3b-comparable cell from step 1 AR leg +
probe at 2000): follow the §59 B3 probe procedure
(`reviews/20261220_neon14/REPORT.md`: ar_probe_score.py sha `acaae40d…`,
probe_delta_cluster.py) on AR500C500/C1000/C1500 score outputs.
Report q recall/AUC/FA + ʕ retained per step; classify curve shape
per Neon #15 Q4 (still-rising / plateau / collapse) — shape decides
with the tree, not the endpoint alone.

## 3. B3b EOS completion (dgx2)

1. Diagnose: `run_diagnose_s59.sh <B3b ckpt 43a46714…> <base> <out>` on
   the new PV11/PT11 dumps → receipt; PV late vs parent/A1/A2
   50.0/44.1/46.0 (official diagnose estimand; the CPU re-analysis
   estimand differs — do not mix).
2. Caps: `caps8_count.py` (reviews/20261220_neon14/) over PV47 seeds
   47+53/59/61/67/71 → 8-seed caps rate vs parent/A1/A2 Stage-1 counts.

## 4. Judge + write up

- Apply the §60 tree verbatim (replicate / fluctuation / plateau).
- Write `reviews/20261220_s60/REPORT.md`; add §60 results addendum to
  SUPERVISED_TRACK; FINDINGS lines; STATE/PLAN updates; commit+push.
- Queue the next justified diagnostic immediately (queue continuity):
  candidates in Neon #15 order — Track C mismatched falsifier cells
  (after pairing-map review+deploy), Q5 gradient-cosine probe,
  target-end-truth EOS arm design (§61 preregistration first).
- NOT verified until done: every number above.
