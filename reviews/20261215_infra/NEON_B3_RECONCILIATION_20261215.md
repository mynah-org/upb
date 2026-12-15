# Neon B3 validation — reconciliation (2026-12-15)

Prompt: `PROMPT_NEON_B3_PREREG_20261215.md`; raw: `NEON_B3_RAW_20261215.txt`
(marker + 4 files confirmed). Verdict: **PASS-WITH-FIXES**. All six fixes
applied to `docs/SUPERVISED_TRACK.md` §25 before any launch:

- F1 (parity): §25 said "replay subset 3000 stratified" — CTRL-11 config on
  dgx verified `replay_stratified: False`, 2,997 rows. §25 corrected to
  unstratified with the full invariant flag list (parent `0eedf70c…`,
  encoder `e01aa348…`, donor `c9a10496…`, replay `44005561…`).
- F2 (CTRL@2k unconditional): Stage-0 evals queued on dgx 20:15 UTC
  (`SA-B3S0-DGX-FR2000E/R-GEN+SCORE`, `PV2000-GEN+SCORE`,
  `SPLITLOSS-CTRL2000`); D3 *Implicated* now requires beating CTRL@2k, with
  mirroring-a-clean-CTRL@2k classified dose-delay (no seed-23).
- F3 (stability anchor + RAW): trough `t_min ∈ {500,1000}` with acquisition
  floor vs CTRL@500; FR RAW mandatory before *Implicated*; second
  panel_test8 seed clause restored; caps-only PV failure routes EOS-side.
- F4 (split-loss): added for CTRL@2k and B3@{500,1000,4000}.
- F5 (budget): Stage-0+seed-11 sub-cap 4.0 GPU-h, hard ceiling 7.0 GPU-h
  (was 2.5/5.0, under-budgeted once RAW/1k evals are included).
- F6 (preflight, verified in source by coordinator): sampler draws exactly
  2+6 at share 0.25 (`n_donor = round(8 × 0.25)`, acquire3); flow loss is a
  flat frame-mean over all batch rows (`vec.mean()`, objective3) so donor
  gradient weight falls to its frame share; `run.sh` forwards
  `--donor-share` to the trainer (B1 entries carried it explicitly);
  CTRL-11 PV4000 calibrated caps recorded = 2 (b1_d1_pv.json); PROVISIONAL
  PER-only status stated in §25. Remaining preflight at launch: 6-step
  smoke read (config donor/replay rows per step = 2/6, diff vs CTRL config
  = donor_share only) before the train entry is queued.

Confirmed (C1–C4): donor-share is the justified named fallback once scoped
to 11.1 passes / 3:1 replay; direct paired PV4000 contrast is the right
panel_test8 decision statistic; seed-11-first adaptive design acceptable
within the n=1 paired / n=2 within-arm claim boundary; the falsified
OR-clause and EOS-side pivot are correct.

Not verified by Neon (not inlined): trainer/wrapper source (inspected by
coordinator above), live budget (guard COMPLETE 124.179 used / 255.571
remaining after the C15E2 stage at 20:02 UTC; Stage-0 guard COMPLETE
124.241 / 254.859 after 0.9 at 20:15 UTC).
