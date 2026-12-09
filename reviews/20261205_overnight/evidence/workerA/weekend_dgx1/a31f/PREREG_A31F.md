# A31F — target-prompt drop within the mixed-donor setting (pre-registered 2026-12-04 ~21:35 UTC, before any A31F training)

Why A31F and not A30 / A31: A30 is blocked prelaunch (a30/A30_STATUS.md: no re-keyed English-24L IPA parent, no CPE-adapter
backbone trainer, ta3/hi rows not staged). A31 (speaker-summary projection to 4 slots + shared-noise twin margin) needs new
trainer code (train_vi.py has --target-voice-drop / --cross-speaker-prompt / --two-prompt only) plus prefix/EOS smokes, which
the plan forbids building tonight. Plan fallback A31F applies.

Arm d: `train_vi.py --arm lora --target-voice-drop 0.5 --seed 20261202`, 1,500 steps, on the A10 b manifest
(weekend/donor/u7_b, Kabyle core2 + 20 Arabic speakers), every other setting = A10 (r16/a32 all layers + table, batch 8,
target .5, dropout .2 -> total target voice drop ≈ .60, replay .2, warm-up 200, w_eos .1, LR 1e-4/2e-4, trim .10/.15).
Matched neutral: the A10 b checkpoint (train_r1.py, same manifest, seed, steps). train_vi.py draws the extra drop from a
separate RNG, so the row sampling is identical (verified by code diff train_r1 vs train_vi, recorded 21:3x UTC).
Estimand: effect of prompt dropout within the mixed-donor setting; no interaction estimate (no single-donor pair).

Evaluation: identical to A10 (U7S2 native donor panel seeds 11/12; strict held-out host q|k panel h1_qk_held seeds 11 and 12,
pooled; eval_replay preservation with the frozen gate, reference base). base/a/b/c outputs reused from the A10-eval run (same
items, seeds, code); d generated on the same panels; readout a31f_readout.py (u7_readout s2/panel unchanged, contrast b-d).

Decision (A31 absolute rule, plan): PASS iff host Δd(d − b) ≥ .10 with lower 95 % > 0, donor d(d) ≥ .30 and ≥ 90 % of b,
upper plain FA increase ≤ .05, frozen preservation PASS. FAIL if donor or preservation degrades (d(d) < .9 × d(b) with b competent,
or gate FAIL), or a powered competent host result excludes +.10 (upper < .10). INCONCLUSIVE for insufficient calibration,
precision or failed parity. Host cells are calibrated for false alarm only: any acoustic reuse claim stays INCONCLUSIVE.
Branches: any verdict -> A40 (N15 already trained+evaluated) / A40F within the remaining cap, then Saturday review.
Budget: shares the A30 slot cap 2.80 GPU-h (training ~11-12 min + generation of one system ~25 min + preservation ~6 min).
