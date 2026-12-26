# AR mitigation arm readout (PREREG_V3 v3.1) — 2026-12-26

Arms: KAEJ2AR2-S23 (ka donor, replay pool + 360 AR train rows,
panel-disjoint) and KAEJ2FS0AR-S23 (replay-only control, same pool).
Both trainings PASS COMPLETE first attempt after receipted disk
reclaim (gate 375G; freed 26.6G, parent sha verified). D1000 primary.

## Arabic leg — PASS

Paired vs parent (ar_nat, 100 items, retention_ar_armit_v1.json):
- KAEJ2: PER .3079, median dPER 0.0000, aggregate −0.0053
  (err 1239->1218) — vs unmitigated KAEJ1 D1000 +.062/+306.
- FS0AR control: PER .3185, median 0.0000, aggregate +0.0053 —
  no active-training masking (flag < −.015 not triggered).
- EOS: caps 0 all arms; duration medians stable (AR .848->.850).

Anchoring hypothesis supported at diagnostic level: restoring AR
replay exposure (which v2 had frozen at zero rows) removes the
dose-dependent AR degradation without FS0AR-side improvement.

## Georgian leg — FAIL (Pareto tradeoff, pre-registered form)

Frozen probes, ka_panel (readout_ar2_d1000_v1.json, coverage .57 parity):
- lab: EJ .562 (9/16) ≥ .40 ✓; Δ vs FS0AR +.500 (Fisher p=.0059) ✓;
  ASP-FA .115 > .10 ✗ (3/26); VOI-FA 0 ✓.
- vel: EJ .357 (5/14) < .40 ✗; Δ +.214 (p=.38) ✗; ASP-FA .032 ✓.
- FS0AR: lab .062, vel .143 (vel ASP-FA .508 = parent shortcut).

Vs unmitigated D1000 (lab .625 / vel .500): AR protection costs
velar acquisition and raises labial ASP-FA at this dose/share.

## Collateral legs — PASS

PT/DE/ES retention for KAEJ2 (paired median dPER: PT +.0031,
DE −.0078, ES .0000; aggregates ≤ |.009|). Replay-FA: PT PLAIN
lab .006/cor .015/vel .004; DE cor .163 (baseline range); ES
lab .131/cor .217/vel .037 (≤ parent). EOS caps 0.

## Verdict (pre-registered form)

Mitigation PASS form (AR ≤ +.01 AND ka recall ≥ .40 lab+vel AND
ASP/VOI-FA ≤ .10 AND Δka ≥ +.30): **NOT MET** — AR leg passes,
ka velar/Δ and labial ASP-FA point gates fail. Pareto outcome as
pre-registered: report, no share sweep under this amendment.
Scientific reading: AR anchoring and ka velar acquisition compete
at donor-share .25 / 1000 steps in this recipe; the tradeoff
frontier (share × dose) is now the design question, requiring a
new preregistration (e.g. intermediate AR share, or donor dose
extension under protection — EXTEND rule was DRAFT-only).

Receipts: readout_{ar2,fs0ar}_d1000_v1.json, retention_ar_armit_v1.json,
retention_{pt,de,es}_ar2_v1.json, replayfa_{pt,de,es}_ar2_v1.json.
Budget: guard COMPLETE 222.552 used / 157.438 remaining at close
(pre-arm snapshot 224.736 used — guard merges peer ledgers whose
charged hours shift between runs; wall-clock tonight ~1.2 GPU-h
for trainings+gens). Disk 358G free after arms.
