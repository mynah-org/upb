# B-LAYER-MERGE: what to check (one page)

Status: the measurement script is NEW code (no training, no generation). It is queued as W2-BLAYER-INTERF (GPU,
authoritative per PREREG_BLAYER_A1) because the coordinator asked to keep the GPU busy; the panel evaluation reuses the
existing generator / probes / readout primitives unchanged. A blocking finding stops W2-BLAYER-EVAL (it requires
INTERF READY) or invalidates the selection; please flag anything that would change SELECTION.json.

1. Train-only data: DEV_ROWS.json = 64 ta + 64 kab target/twin rows and 96 replay rows (round-robin over 23 languages)
   from the joint_b30u training roles; no evaluation panel is read. These rows are in-sample for B11 / KC (their training
   rows). Is in-sample training loss an acceptable interference criterion, or should held-in-but-unfitted training rows
   be preferred?
2. Pairing: every weight variant uses the same batches and a per-batch fork_rng seed (noise, flow time); CFG dropout off
   (text present). Is anything in plain_losses still variant-dependent besides the weights?
3. Variants: weights = Mixed23 + a_k*B11[k] + b_k*KC[k]; ops per layer HK (KC x .5), HT (B11 x .5), A (both x .5); the
   text table always sum11 (a = b = 1) for merges, its own coefficients for base / B11 / KC references. Correct?
4. Rule: dBal = .5 mean_ta + .5 mean_kab of loss(op) - loss(sum11); eligible if dBal upper < 0 and dRep upper <= .25 |dBal|;
   best op per layer, top 6 layers, greedy combined check. Speaker-cluster bootstrap within role (2,000). Overshoot
   observed in the smoke (every halving lowers all losses): does the rule then mostly select "largest-norm layers", and
   is the NMS control (c = ||LS layers|| / ||sum11 layers||, table unchanged) the right separation of layer choice vs
   norm? Would a per-layer norm-matched control be better?
5. Gradient compatibility (diagnostic): cosines of ta / kab / replay gradients per layer at sum11, first-order predicted
   halving effects. Signs / factors correct (-.5 <g, delta>)?
6. Build (wk2_build_ls.py): audits B11 + KC == preserved sum11 bitwise, LS coefficients from SELECTION, NMS norm match.
7. Evaluation: blayer_eval.sh (wk_gen, 36-clip bitwise tie vs B25 controls, combined sets, PER) and blayer_readout.sh /
   blayer_decide.py (gate v2 per cell, H-layer rule). The decide step was smoked on B30U-S stand-in readouts only
   (smoke/decide_on_B30US_standins_DECISION.md is NOT a result). Any mismatch with PREREG_BLAYER.md?
