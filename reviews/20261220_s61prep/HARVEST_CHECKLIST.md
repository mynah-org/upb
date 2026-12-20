# D3a/D3b harvest checklist (prepared 2026-12-20T23:55Z)

Fires when watcher reports TRAIN terminal on each worker. Read
artifacts directly (queue labels unreliable per S61-02).

## Per train (D3a on dgx, D3b on dgx2)

1. Train artifacts: `exp/nc1/SEQSTEP5D3AAR-S23/train/` (dgx) /
   `SEQSTEP5D3BAR-S23R1/train/` (dgx2): checkpoint_{500..3000}.pt
   present (save-every LIST), results.json COMPLETE.
2. Panels: DE/ES/PT/AR/PV500 + PV47 GEN/SCORE entries terminal;
   corrected_readout v2 vs B3b arms (same readout hashes as §60).
3. Curve probes: AR500C{500,1000,2000,2500} GEN/SCORE (3000 =
   AR500 panel) scored via ar_probe_score relay pattern (§60
   HARVEST.md); q|k recall/AUC + ʕ|ħ per checkpoint; speaker-cluster
   CIs via probe_delta_cluster pattern.
4. EOS dumps: R1B retries on dgx (EOSDUMP-S60-R1B pv11/pt11) →
   diagnose via run_diagnose_s59.sh pattern; D3A-C1000/C2000/C3000
   dumps on dgx will have failed on the mkdir defect (S62-02) →
   enqueue fixed retries (fresh out dirs EOSDUMP-S61-D3AR1-*,
   no mkdir) then diagnose; D3B-C3000 dumps (D3BR1) built fixed.
5. Dose falsifier (predeclared): D3a@3000 vs @2000 plateau =
   delta recall <= +0.02 AND AUC <= 0.87 on the CURRENT panel →
   dose line closes (curve still decides before §62 enlarged panel).
6. Judgement vs B3b/R1 endpoints on current panel (54): q form legs
   (recall>=.40 / delta+CI-lo, FA, AUC), PT dual, AR PER, ʕ form.
   Promotion stays halted regardless (five Neon gates).
7. §62 enlarged-panel generations queue only after panel freeze
   (done: sha256 48744a7c... both workers) AND steps 1-6 recorded.

## Records owed at harvest

- `reviews/20261220_s61prep/D3_REPORT.md` (numbers + tree judgement)
- SUPERVISED_TRACK §61 addendum outcome; STATE top section; FINDINGS
  curve/endpoint lines; ledger S62-01..03 status -> VERIFIED only
  with GPU evidence on final revisions.
- Budget re-read (guard) after chains complete.
