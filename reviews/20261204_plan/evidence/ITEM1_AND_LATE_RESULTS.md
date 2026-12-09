# Facts after the audit snapshot (20:30 UTC)

## Item 1 of the alpha listening pack: Polish replay `pl__3492_2857_000019`, seed 11

| system | duration | PER | audible repetitions ("o o o o") |
|---|---|---|---|
| b11_stock (Tamil adapter B11 lora4000) | 7.84 s | .79 | yes |
| b11_F (same adapter, six-frame EOS floor) | 7.92 s | .79 | yes |
| base_F (Mixed23 with the floor) | 5.36 s | .46 | no |

The adapter, not the floor, produces the defect. The frozen preservation gate passed: the pooled delta over 460 items
was −.0195. An automated per-clip triage of all 170 pack clips is running now (CPU).

## The 7 "F-divergent" pairs

All 7 are non-Tamil replay items (es, it, nl ×2, pl, pt ×2). The floor changes some non-Tamil outputs.

## Queued follow-ups (see QUEUE_STATE)

- **DGX1:**
  - CC seed 2 (+ summary with an absolute donor floor);
  - N15 neutral control;
  - CC encoder realignment + encoder-path evals;
  - P-DOSE replications: zˤ (26 carriers, low power) and Tamil retroflex (11 speakers).
- **DGX2:**
  - U7G full eval (in-language running; panel next);
  - C-MERGE amendment-2 readout: tolerance parity; the one differing key is a fixed difference between generators;
  - G2P OLD / NEW micro-train (5 jobs, ≈2 h 45 min, needs an exclusive GPU), queued after U7G.
- The coordinator's retraction of CC "SUCCESS" is in AUDIT_CROSS_REVIEW.md.
