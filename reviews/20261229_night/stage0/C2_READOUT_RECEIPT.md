# C2 shootout readout — verdict (2026-12-29)

Arms: A0/A1 500 steps from D3A3000-EMA on labeled D1-clean pools
(C2_ARMS_RECEIPT.md). Battery: preserve panel_test8, EMA weights,
seeds 11+29, 188 gens/arm (`c2_battery.json`, STIT speech_bounds
trails via analyze_battery.py; paired readout c2_readout.py).

Paired endpoints A1 − A0 (item bootstrap 95% CI, n=188):
- trail>2s: −1.06pp [−4.26, +1.60] — CI includes 0
- trail>5s: −1.06pp [−3.19, +1.06]
- capped: −0.53pp [−1.60, 0.00] (A0 4/188, A1 3/188)
- dur_ratio<0.6 proxy: −1.06pp [−2.66, 0.00]
- trail medians identical 0.34 s; p90 3.10 s (A0) vs 2.48 s (A1)
- flow loss steps>50: A0 0.2855 vs A1 0.2884 (+1.04%)

Kill criteria (SHOOTOUT_PREREG, frozen):
- (ii) FIRED: primary trail>2s CI includes 0 (caps point-improve
  but CI touches 0). No credited improvement.
- (iii) not fired: flow degradation +1.04% < 2%.
- (i) free-running progress accuracy MEASURED afterwards (capture
  SA-N28-C2CAP-S12, `c2_auc.json`, 83/94 items): head MAE 0.039 vs
  clock 0.144 (diff CI95 [-0.115, -0.085]) — the representation IS
  present free-running and far better than elapsed-time. AUC for
  content-complete detection saturates at 1.0 for head, clock and
  ending head alike (diff CI [-0.012, -0.002]) and is uninformative
  as operationalized. So: representation present-but-unused (heads
  had no stop authority; joint TF training did not reshape stopping
  in 500 steps). Kill (ii) stands regardless; a future preregistered
  variant wiring the head into a controller, or M1 v2 on-manifold
  EOS training, would be a different mechanism — not a tuning of
  this one.

**Verdict: NEGATIVE for the tested form** (joint TF progress/ending
heads, weights 1.0/1.0, heads lr 1e-3, 500 steps). The heads fit
teacher-forced labels almost exactly (progress MSE 0.0995→0.0026)
yet free-running tails do not significantly move — the TF→FR
distribution shift again, now shown for progress supervision
exactly as for guided-EOS in the M0 pilot. No weight/lr tuning
(epilogue forbidden by prereg). Per adopted ordering the next
mechanism is M1 v2 (on-manifold, free-running externally-labelled
trajectories); the AUC capture lane remains scientifically useful
for M1 design (representation present-but-unused vs absent
free-running) and is queued as a diagnostic, not as a rescue.

Raw battery trails remain poor in absolute terms (p90 ~2.5–3.1 s):
the shootout does not change the interim controller picture
(torture gates stand: v1 not adopted).
