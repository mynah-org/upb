# Phase 0 check 1 — Tend clock audit (2026-12-22 night, dgx1 CPU)

Question (Neon H-clock): are `items.jsonl` content-end bounds labelled
on GT reference audio or on generated dumps? If the latter, every TF
trim/classify cut is misaligned to the GT stream being fed.

## Provenance (code + file evidence)

- `experiments/r9/next/eos_label_dump.py` docstring: bounds are
  computed on a **head-silenced EOS dump's generated audio** (model
  free-run to cap, recogniser CTC alignment), explicitly because
  free-run dumps stop at cap and hold whole text plus post-text tail.
- `TFEOS-S64/items.jsonl` rows carry `"group": "head_silenced_dump"`.
- `tf_eos.py` trims **GT latents** at those bounds. The two clocks are
  different audio (generated vs reference) with different speaking
  rates. Neon H-clock: CONFIRMED by provenance before any measurement.

## Measurement (dgx1, cpu.sh, STIT pin 8b9631f speech_bounds)

Script: tend_audit (measurement details in EDITORIAL/this dir's
`tend_audit.json`, 124 judged rows pt34+pv90). Tend_items = midpoint
of [end_min,end_max]; GT speech end/total from
`stit.speech_bounds.measure_file` on the manifest GT audio.

| panel | n | misalign median | IQR | min–max | \|mis\|>0.5s | Tend beyond GT total |
|---|---|---|---|---|---|---|
| pt | 34 | −0.960 s | [−2.190, +0.300] | −5.01 … +6.62 | 29/34 | 7 |
| pv | 90 | −0.360 s | [−1.350, +0.240] | −4.00 … +13.80 | 58/90 | 14 |

GT trailing silence (for scale): pt median 0.32 s (p90 0.69);
pv median 0.62 s (p90 2.17). speech_found: pt 34/34, pv 88/90.

## Implications (evidence classes)

- MEASURED: items-Tend is misaligned to its GT stream by ~1 s
  median (pt) / ~0.4 s (pv) with ±2–14 s tails; 21/124 judged items
  have Tend beyond the GT recording entirely (the TF v3 "clipped"
  items are the latent-frame subset of this set).
- TF v3 branch A1 was taken under the preregistered items clock and
  stands as recorded; but its firing rates are depressed/mis-sliced
  by this misalignment (f1.0 cuts landed ~1 s before GT speech end
  at pt median), so mechanism magnitudes must not be read off the
  items-Tend numbers. The v1 headline "fires at audio end"
  (stop vs gt_len_full, not vs Tend) is unaffected. TF v1/v3
  good/early/late class counts are descriptive only.
- CONSEQUENCE for tonight (adopted): every new TF cell anchors to
  **Tend_GT** = STIT speech_end on the GT audio (items_gt file),
  primary denominator Tend_GT ≥ 35 frames (2.8 s). Clipping should
  collapse to framing edges (±1 frame) under Tend_GT.

## NOT verified

- Per-item generated-vs-GT rate ratio decomposition (misalignment
  measured, its item-level causes not attributed).
- speech_bounds accuracy on these pools at 10 ms grid (energy
  heuristic; H1 pool audit must still validate bounds before any
  training-data trim — Phase 0 check 3a).
- Whether a Tend_GT-anchored rerun of the v3 differential changes
  the A1 pattern (the Q2 BASE cell tonight tests exactly this).
