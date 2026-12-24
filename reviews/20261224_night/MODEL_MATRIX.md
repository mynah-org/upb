# Best-model matrix (2026-12-24 night, coordinator)

Question: what is the best current UPB model, as distinct identities?
Owner listening feedback (non-blind, qualitative): "R1/D3b sound
particularly good" — treated as preference signal, not a verdict.

## Candidates (only materially distinct checkpoints)

| # | Identity | Checkpoint | Genealogy | Languages demonstrated | Key measured evidence | EOS / limits | Status |
|---|---|---|---|---|---|---|---|
| 1 | G1.1 public anchor ("A0 EMA" in gallery v3 generations) | A0b@2000 on dgx1 (`exp/nc1/A0b/train/checkpoint_002000.pt`); release-manifest cross-check PENDING | 7-language UPB-native anchor (cs en hi it sw xh yo), then DE/ES/PT acquisitions qualified two-of-three-seeds (PDF overview v3) | anchor 7 + de/es/pt | public release generations in gallery v3 (seed 11, cfg 2) | EOS defects present but this is the validated public generation; Arabic absent | BEST VALIDATED PUBLIC MODEL |
| 2 | D3a@3000 | dgx1 `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt` sha256 cdcf1bf1… (index-verified 2026-12-24); parent SEQSTEP3TRIM25P-S23@500 donor_admission_fork | G1-lineage parent + Arabic natural dose 3000 steps, seed 23 (replica S11 exists) | = #1 + ar (/q/ acquisition) | /q/ recall .167→.556 dose curve; enlarged panel (213 marked/81 spk) rec .446 ΔCI-lo +.338 PASS; dose-primary D3a−B3b +.103 CI975 excl. 0 | EOS_PATHOLOGY at all doses (PT premature .24–.32, PV late .42–.47); clean-EOS gate FAIL | promotion HALTED; AR recipe frozen here per §59 |
| 3 | D3b@3000 replica R1 | dgx2 `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` sha256 ee831b2b… (copied to dgx1 2026-12-24, hash-verified both sides); original S23 on dgx2 | D3a recipe + PT replay context-expanded (196 rows/52 spk) | = #1 + ar | enlarged panel rec .502 ΔCI-lo +.386 PASS (q-form both estimands); PT retention better than D3a (−.0056 vs −.0189); context effect +.056 CI incl. 0 INCONCLUSIVE | same EOS pathology class; caps/EOS gates not passed | research candidate; owner listening preference (non-blind) |
| 4 | E4@3000 | dgx1 `SEQSTEP5E4AR-S23/train/checkpoint_003000.pt` | D3a + duration-weighted PT replay | = #1 + ar | q|k .556 identical to D3a; dual gates PASS; seed11 replica PASS | PT premature 0.238 vs 0.280 (noise); caps8 pooled 2.26% > 2.0% FAIL | NOT adopted (§63) |
| 5 | R1 (SEQSTEP5R1AR-S11) | dgx1 `SEQSTEP5R1AR-S11/train/checkpoint_002000.pt` (provenance in SEQ62R1_11 gen) | Arabic-lineage replica arm, seed 11, generation cell "R1_11" | = #1 + ar (partial dose) | §62 generation cells exist; no independent superiority evidence over #2/#3 | same lineage EOS issues | generation replica, not a distinct recipe |

Resolved labels: "R1" in owner listening = D3-family generation
replicas (SEQ62D3B23R1 / R1_11 cells), not a separate architecture.
D3b original arm lives on dgx2; dgx1 holds D3a + E4 + R1AR + A0b.

## Selection

- Best validated public model: #1 G1.1/A0 anchor generation.
- Best current research candidate: #3 D3b@3000-R1 for the listening
  gallery main demo (owner preference + better PT retention + enlarged
  panel PASS), explicitly labelled research candidate with EOS
  limitation; #2 D3a@3000 is the frozen AR recipe reference.
- Release candidate: NONE today. Promotion of the Arabic line is
  HALTED by EOS gates (clean-EOS FAIL, caps8 FAIL on E4 form). A
  research preview distinct from stable release would still need the
  EOS blocker addressed or explicitly scoped out with owner GO;
  see §5 evaluation in the night recap. No HF publication without GO.

Training seed vs generation seed: S23/S11 above are TRAINING seeds;
gallery generations use generation seed 11, cfg 2, EMA weights.
