# R1 (seed11 @2000) EOS diagnose (2026-12-21T02:04Z)

Official diagnose (`run_diagnose_s59.sh`, receipt
`eosdiag_r1_receipt.json`): verdict **EOS_PATHOLOGY** (both kinds),
recommendation PROCEED-TO-REPAIR. Checkpoint sha256 prefix
`bfbc2e96…`; dumps EOSDUMP-S60-R1B pv11/pt11 (retry entries, S62-02
fix). PROVEN replay (prove_max_abs_diff 3.3e-06).

| arm | PV11 late | PV11 prem | PT11 late | PT11 prem (judged n) |
|---|---|---|---|---|
| PAR | .500 | .071 | .174 | .174 |
| B3b s23@2000 | .360 | .060 | .130 | .304 (23) |
| **R1 s11@2000** | **.393** | .143 | .125 | **.250 (24)** |

Reading: PV late = inherited parent-class pathology in both seeds
(.36–.39 vs parent .50). PT premature-stop is elevated in BOTH
seeds at 2000 steps (.25–.30 vs parent .174) — training-modulated,
not a seed-23 fluke (small judged n=23–24: treat as directional).
D3@1000/2000/3000 dump trajectory (running) adjudicates dose
dependence. §61.3 remains not fired (PV late <40% condition uses
the primary arm B3b .36; R1 .393 also below .40).
