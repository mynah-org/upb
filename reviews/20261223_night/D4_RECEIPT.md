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

## Costs / storage
3 cells x 100 items, ~41 GB attn npz per cell (123 GB total;
360 GB free on dgx1 after capture, guard >= 100 GB OK). GPU time
counted in the cumulative guard (see STATE budget line).

## Not claimed
No causal claim about attention; no per-head conclusion.
Cross-instrument (tf_attn vs tf_eos) panel identity is 97/100 with
the divergence caveat above.
