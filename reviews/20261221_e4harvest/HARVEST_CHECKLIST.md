# E4 harvest checklist (prepared 2026-12-21 night, before terminal)

Fires when watcher session 1229 reports all 27 E4-chain ids terminal on dgx.
Read artifacts directly (queue labels unreliable per S61-02); assert checkpoint
paths in GEN commands carry checkpoint_003000.pt (S62-04 lesson).

## Chain contents (dgx, keeper to ~04:28Z)

- E4 train: duration-weighted PT replay, seed23 @3000 (matched recipe vs D3a).
- 6 preserve panels (DE/ES/PT/AR/PV500/PV47) + EOS dumps pv11/pt11 @3000.
- §62 seed11 cell (GEN+SCORE) behind the train.
- Caps PV47S{53,59,61,67,71} gens×5 for D3a@3000 caps8 completion.

## Harvest steps

1. Train artifacts: checkpoint_003000.pt present; results COMPLETE; GEN
   commands for endpoint panels assert _003000 (grep, do not trust labels).
2. Panels: corrected_readout v2 (sha c4cb7d42…) on E4 arms vs
   d3a3000_corrected2.json (reviews/20261220_s61prep/). Endpoints:
   PT dual delta, AR pooled/PER, DE/ES dual, PV valid — same panels as D3a.
3. EOS diagnose (PRIMARY): run_diagnose_s59.sh on EOSDUMP-S62-E4-C3000
   pv11/pt11. Compare PT premature_rate on identical items vs D3a@3000
   (pt11 .28 in eosdiag_d3a3000_receipt.json) and PV late vs inherited
   .42-.47. Paired item-level delta, not just rates.
4. AR probe: ar_probe_score (sha acaa e40d…) on E4 AR panel wavs (54-item
   preserve panel — like-for-like vs D3a curve C3000 cell, NOT the §62
   enlarged panel): q recall/FA/AUC + ʕ|ħ retention.
5. Caps: caps8_count NC1_ROOT token SEQSTEP5D3AAR-S23 suffix -3K-EMA
   (PV500 11/29 + PV47 47 + PV47S{53,59,61,67,71}) → D3a@3000 caps8 verdict.
6. §62 seed11 cell: probe tokens for the new cell; extend compute_s62 with
   parent11/r1_11 tokens (s62_tokens/) under the §62 estimand (disjoint
   extension, Holm 97.5%, FA=0 non-degenerate bound). Record whether the
   seed11 @3000 enlarged-panel verdict joins the seed23 PASS.
7. Judgement (frozen before harvest): E4 adoption requires PT premature
   materially below D3a on paired items AND q/retention guardrails not
   degraded. If falsified: Neon consult, next hypothesis from
   EOS_MECH_RECEIPT (trajectory-level), no gate edits, no repair mandate.
   Promotion stays HALTED until clean-EOS + caps8 + capability matrix +
   spec review gates all pass; HF only with owner GO.

## Records owed

- reviews/20261221_e4harvest/E4_REPORT.md (numbers + tree judgement).
- SUPERVISED_TRACK §63 addendum; STATE top section; FINDINGS lines;
  ledger entry only for NEW defects (S62 statuses stay PATCHED absent
  revision-bound evidence); capability matrix E4 note.
- Budget guard re-read; symmetric deploy of prefill files to dgx when idle.
