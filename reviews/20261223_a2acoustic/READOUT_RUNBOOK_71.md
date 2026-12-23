# §71/§71b readout runbook (execute when chain cells PASS on dgx1)

All GPU outputs on dgx1 under ~/upb-runtime/exp/nc1/. Copy tf/ dirs to Mac
/tmp/tf71/<cell> and /tmp/tf71b/<cell>, then run q2_readout locally
(same pattern as sec.66 wake-up check). Keeper: q2_readout.py takes
<panel> <base_tf_dir or cell dirs...> — check its CLI (`--help`/main args)
at execution time; sec.66 usage was:
`q2_readout.py <panel> <base_tf> <cells...>` with TF_RECEIPT.json per dir.

## §71 cells (D3A3000, deployed tree sha 9a722d1a3174c42c)
- TFEOS-S71/D3A3000/{pvdeleteabs,ptdeleteabs,pvfreeze50,ptfreeze50,pvftrunc50,ptftrunc50}/tf
- BASE cells: reuse sec.66 BASE tf dirs (TFEOS-S66/D3A3000/{pvbase,ptbase}/tf)
  — same checkpoint/panel/items; verify receipt checkpoint sha matches.
- Panels: pv (primary), pt. Compare medians/windows/dlogits vs sec.66 cells
  (FREEZE_TRUNC25, DELETE) and locked predictions in SUPERVISED_TRACK sec.71.
  Report matched common-sample BASE rates (Neon finding) — q2_readout
  paired stats already restrict to common items; state denominators.

## §71b cells (staged tf_eos sha 0cea1c38…, ~/upb-runtime/staging/tf_eos_71b.py)
- TFEOS-S71B/D3A3000/{pvtrunc,pttrunc,pvslow,ptslow}/tf
- Decisions per sec.71b locked predictions (TRUNC_ONLY d_manip~0 vs >=+12;
  RATE_SLOW d_manip~0 vs <=-0.10*Tend). Joint pattern with §71 DELETE_ABS
  convergence decides timer-vs-progress reading; H8-lite only via sec.64c trigger.
- After chain completes: deploy staged tf_eos to ~/upb/experiments/r9/next/
  (idle worker), verify sha256 == 0cea1c38413c55c670f0be3d55190877826f0618a39238870cbcb1f72c4f615b,
  record in STATE. Do NOT deploy to dgx2 (Pocket Duplex allocation).

## Part A free-run decomposition (CPU dgx1 via cpu.sh, after dumps PASS)
- pv: EOSDUMP-S71-D3A3000/pv11 ; pt: EOSDUMP-S71-D3A3000/pt11
- items: TFEOS-S66/items_gt_{pv,pt}.jsonl ; lv60 snapshot ae45363b…;
  STIT ~/upb-runtime/stit/8b9631f/src
- cmd: cpu.sh freerun_decomp71b.py <dump> <items> <snap> <stit> /tmp/decomp_<panel>.json --threads 3
- Trigger (§71b locked): >=50% pt early stops (<-0.1 s) with genuine missing
  terminal phones (align=omission) OR >=50% pv late stops with tail_lag>0.6 s
  after complete realisation (align=complete). Denominators = classified
  early/late stops; abstentions reported, excluded from trigger fractions
  with counts stated.

## Close-out
- Receipt §71/§71b readout + Part A trigger evaluation; ledger findings
  (new S71-01… as warranted); STATE update; budget guard re-read (both
  workers' guard files via standalone/budget.py); dgx2 queue read-only
  confirmation (zero UPB entries touched); consolidated recap.
