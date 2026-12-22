# TF v3 paired differential — analysis and sec.64c branch (2026-12-22)

Data: 8 cells COMPLETE (wrapper `5bea2315…`, review fixes F1-F9 +
clip amendment): D3A3000 on dgx, PAR23 on dgx2; panels pt
(100 items, 34 judged) and pv (202 items, 90 judged); per judged
item paired {trim 1.0, trim 0.5} x silence-25. Traces and receipts
in `v3/<ARM>_<panel>_f<frac>/`; machine-readable paired stats in
`v3/full_paired_analysis.json` (script `tf_v3_analysis.py`).

Exclusions (both, counted): clipped items (labelled Tend beyond
encoded GT; effective trim clipped, silence from physical audio
end) — pt 6/34, pv 13/90, identical item sets in both arms;
censored windows: 0 beyond clipped (every window filled).

## Measured (paired, per arm x panel)

| arm | panel | n | fire f1.0 | fire f0.5 | both | f10-only | f05-only | McNemar p |
|---|---|---|---|---|---|---|---|---|
| D3A3000 | pt | 28 | 9 (32%) | 2 (7%) | 0 | 9 | 2 | 0.065 |
| PAR23 | pt | 28 | 10 (36%) | 2 (7%) | 0 | 10 | 2 | 0.039 |
| D3A3000 | pv | 77 | 39 (51%) | 1 (1%) | 1 | 38 | 0 | ~7e-12 |
| PAR23 | pv | 77 | 37 (48%) | 1 (1%) | 1 | 36 | 0 | ~1.5e-11 |

Paired delta-logit Dl(k) = logit_Tend(trim+k) - logit_0.5Tend(0.5trim+k),
median [bootstrap CI95], all twelve CIs exclude 0:

| arm/panel | k3 | k6 | k12 |
|---|---|---|---|
| D3A pt | +8.05 [+6.41,+11.31] | +3.36 [+2.16,+5.66] | +3.22 [+1.81,+4.40] |
| PAR pt | +8.68 [+6.59,+11.72] | +3.84 [+2.56,+6.22] | +3.16 [+1.85,+4.25] |
| D3A pv | +9.61 [+8.36,+11.08] | +4.37 [+3.81,+4.84] | +3.02 [+2.61,+3.72] |
| PAR pv | +9.81 [+8.95,+11.04] | +4.65 [+3.94,+5.18] | +3.10 [+2.59,+3.59] |

Arm profiles are again near-identical (D3A3000 vs PAR23): the
paired differential, like TF v1/E6, does not isolate the PAR->D3A
EOS regression.

## Branch (sec.64c, preregistered): A1

The head fires after the Tend trim (+silence) at materially higher
paired rates than after the 0.5*Tend control (+identical silence)
on both panels and both arms — pv cleanly (f0.5-only = 0, both-fire
= 1 item/arm), pt with a minority caveat (2/28 items per arm fire
only at the 0.5 trim; Tend firing itself reaches only ~1/3 of pt
items within 12 silence frames vs ~1/2 on pv). Panels are
concordant in direction (no A1-vs-A2 discordance), delta-logits are
large positive everywhere. Per the locked branch rule this is the
**A1 pattern: content-completion-contingent response; do NOT run
H8-lite.** Routed next investigations (already partly executed):
H1 trailing-silence/target-end mismatch between training pools
(audit measured in the 2026-12-22 early window: replay trail
p90 1.0s vs AR donor 0.15s; `_eos_loss` label audit this window:
no drop — see EOS_LOSS_AUDIT.md), and free-run vs TF calibration.

Caveats (evidence classes): firing is probabilistic, not
deterministic — about half of pv and two-thirds of pt items do not
cross -1 within 12 silence frames even at Tend, although their
paired delta-logits are strongly positive. This design cannot
distinguish closed-loop content tracking from an open-loop
elapsed+length timer (Neon anti-leakage pause/stretch probe still
owed for any mechanism claim); the A1 routing follows the
preregistered branch definition as written. Clipped items
(pt 6/34, pv 13/90) are excluded from denominators; their f1.0
readings (silence from physical audio end) are in the traces for
descriptive use. Single seed (11), cfg=2, two arms, one checkpoint
pair — no cross-checkpoint/speaker generalization claim.

## NOT verified

- Branch robustness on the clipped-item subset (excluded by design).
- Pause/stretch closed-loop probe (owed before any H8-style claim).
- H1 causal role in the PAR->D3A regression (audit measured;
  intervention — STIT speech-bounds trimming of training pools —
  not yet run).
- Free-run vs TF calibration gap quantification.
