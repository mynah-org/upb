# D4 receipt — attention capture on TF EOS cells (2026-12-23 night)

Question (from §66-71b): EOS firing tracks content completion × acoustic
end, but the internal variable was never isolated. Instrument:
`experiments/r9/next/tf_attn.py` (SDPA attention capture, per-call
[B, heads, KV] npz), cells on checkpoint D3A3000, PT panel (100 items),
teacher-forced traces identical protocol to tf_eos S71B.

## Integrity
- BASE identity smoke (ptattn3, 3 items): trace rows bit-identical to
  the tf_eos ptorig run on all shared fields.
- Full-panel ptbase vs ptorig: 97/100 items exact on stop_frame/fired;
  the 3 smoke items differ in gt_len (trim: 144/147/133 vs 138/140/129)
  and one stop_frame by 1 (142 vs 141) with a genuinely divergent
  logit trajectory (max |dlogit| 14.2). Whether this is capture
  perturbation or evaluator run-configuration nondeterminism (batch /
  trim state) is NOT separated by tonight's data. All D4 comparisons
  below are within-instrument (ptbase/ptslow/pttrunc all captured),
  so the conclusions do not depend on cross-instrument identity.
- Capture structure verified: generation calls (2,16,KV) = exactly
  24 per kv_len (one per layer, execution order), kv = prefix + step;
  prompt-encoding calls interleave and are filterable by shape.

## Cells (all queue PASS)
| cell | manipulation | stop-gt delta median | mean |
|---|---|---|---|
| ptbase | none | 0 | -0.8 |
| ptslow | RATE_SLOW 1.25x content | +1 | -7.0 |
| pttrunc | TRUNC last 25 frames | +73 | +71.2 |

Replicates the §66 TF pattern under capture: firing follows the
manipulated content completion (slow: at stretched end; trunc: long
after truncated target end, near full-content end).

## Attention readout (descriptive, head/layer-averaged)
Per-step mass over prefix regions (mean over 24 layers x 16 heads x
2 CFG branches), matched trajectory fractions: at 0.5/0.9/1.0 the
three cells agree within ~0.03 on prefix mass (end: 0.494/0.489/0.498),
term10 mass (0.216/0.215/0.215) and recent-25 mass. Head-averaged
attention to the phoneme prefix does NOT visibly encode the
manipulation state that moves EOS by +73 frames. This is a
descriptive null for the aggregate statistic only — per-head /
per-layer terminal-token attention and content-matched (not
fraction-matched) alignment remain open analyses on the captured
data (`d4_attn_3cell.json` on the worker; analyzer
`d4_attn_analyze.py`).

## Per-head readout (descriptive, alignment-confounded)

At nominal content-end step (min(n_steps-1, gt_len)), per-(layer,head)
term10/prefix mass averaged over 100 items: cell means are close
(term10 0.260/0.257/0.278; prefix 0.531/0.520/0.565) but individual
heads flip by 0.3-0.7 between BASE and BOTH manipulated cells, often
in the same direction (e.g. term10 L1H9: 0.617 BASE -> 0.167 SLOW /
0.208 TRUNC; L23H3: 0.055 -> 0.410/0.449; L0H5: 0.020 -> 0.306/0.352).
Same-direction response to both manipulations points to
"trajectory off nominal" sensitivity rather than completion per se.
CONFOUND: for SLOW the nominal step gt_len precedes the stretched
content end (~1.25x), so step alignment differs by cell by design;
a BASE-at-0.8xgt_len control and aligned-step curves for candidate
heads (L1H9, L23H3, L0H5, L1H13, L21H13) are the required next
analysis. Analyzer: `d4_perhead.py` (deployed worker copy identical).

## Aligned-step curves (confound resolution, descriptive)

`d4_aligned.py`: term10 mass for candidate heads vs trajectory
fraction (step/stop_frame) and, for SLOW, vs content fraction
(step/(1.25*gt_len)). Findings:

- BASE: L0H5/L1H13/L21H13/L0H6/L11H13 hold term10 ~0.35-0.48 through
  fraction 0.9 then collapse at firing (0.99 bin: 0.15/0.06/0.04/0.29/
  0.24). L1H9 does the opposite (0.16 -> 0.37 at firing).
- SLOW (content-aligned): the same heads collapse at stretched
  content completion (0.9 content bin: L0H5 0.03, L21H13 0.00,
  L1H13 0.06; L1H9 rises to 0.58). The nominal-step confound of the
  previous readout is resolved in favour of content alignment: the
  pattern tracks content completion, not trajectory fraction.
- TRUNC: the heads decay after content end (from ~0.4 trajectory
  fraction, content having ended near ~0.65 of the late trajectory)
  with partial end recovery; L1H9 rises mid-trajectory.

Descriptive synthesis: a head set behaves as if gated by remaining
content (high terminal-prefix attention while content remains,
collapse at completion; L1H9 complementary). Correlational only —
causal ABL-TERM / SHIFT-END interventions remain the test. Curves
data: worker stdout of this run; analyzer `d4_aligned.py`.

## Causal ablation follow-up (queued 2026-12-23 night)

Fork `experiments/r9/next/tf_attn_abl.py` adds `--ablate L:H,...`
(terminal-prefix mask, width 10). Cells queued on dgx1 behind the
D2B training: ablcollapse (L0H5,L1H13,L21H13,L0H6,L11H13), ablrise
(L1H9), ablall (six). Readout: paired stop-frame deltas vs ptbase.
Worker tests caught two kv0 shape bugs in the new mask helper
before any GPU run (tests/test_tf_attn_abl.py, 5/5 pass after fix).

Readout (paired stop deltas vs ptbase, 100 items each): ablcollapse
median 0 (92 exact, range -18..+49), ablrise median 0 (90 exact,
-21..+15), ablall median 0 (85 exact, -21..+11); fired 100/100 in
all cells. No systematic firing shift from terminal-prefix ablation
of the candidate heads; non-zero deltas are bidirectional. Controls
ablbase (fork, no flags) and ablctrl (non-candidate L5H0) queued to
bound fork/trim background. Controls now read: ablbase 100/100 exact
(fork identity perfect vs ptbase — so ptbase-vs-ptorig 97/100 is a
capture-vs-nocapture effect, not fork noise) and ablctrl (non-candidate
L5H0) 100/100 exact. Candidate-head masking therefore has a REAL
perturbation effect (8-15 items move, bidirectionally) that a random
head does not — the heads are functionally coupled to the trajectory —
but with no directional firing-time control. First TFABL attempt failed at evaluator
argparse (--ablate leaked into ev_rest); fixed via tested
strip_own_flags and rerun as TFABL2 (above numbers). Receipt
"ablate" field landed in the end-receipt dict after ablcollapse/
ablrise had already spawned (their spec is in queue provenance).

Pre-existing finding (untouched tf_attn.py, sha 249827c1…):
5 tests in tests/test_tf_attn_capture.py fail on dgx1
(test_captured_weights_* shape expectations: got [B,H,KV] nested,
expected [H,KV]). Not caused by the abl fork (file unchanged);
recorded here for the ledger/backlog, not fixed tonight.

**Resolved 04:35 (receipt amendment)**: re-run on dgx1 gives
3 failed / 20 passed with the deployed test, but the deployed
test file (sha 016d0132…) is an older revision than local main
(2aabc3d3…); the local test against the identical impl
(249827c1… both) passes **24/24** on the worker. Root cause is
deploy skew of tests/ on dgx1, not a capture defect: capture
values and the [B,H,KV] contract are correct in the current
pair. No code change; worker tests/ sync remains pending.

## Costs / storage
3 cells x 100 items, ~41 GB attn npz per cell (123 GB total;
360 GB free on dgx1 after capture, guard >= 100 GB OK). GPU time
counted in the cumulative guard (see STATE budget line).

## Not claimed
No causal claim about attention; no per-head conclusion.
Cross-instrument (tf_attn vs tf_eos) panel identity is 97/100 with
the divergence caveat above.
