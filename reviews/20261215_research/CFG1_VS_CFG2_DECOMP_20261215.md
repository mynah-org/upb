# CFG=1 vs CFG=2 decomposition — FX3-500 French panel (2026-12-15)

Coordinator CPU/Gate-0 follow-up. Same checkpoint (FX3 EMA 500), panel
(n=100), seed 11, temperature 0.3, EOS threshold −1.0, cap 240 frames; only
CFG differs (2.0 vs 1.0). Generation artifacts already existed for cfg=2
(R0R4 smoke4); cfg=1 was generated at takeover (R0G0-FX3-500-CFG1) and
scored with `UPB_PRESERVE_CONDITION=upb_true_cfg1`. Decomposition by
Levenshtein alignment of recogniser phone strings (`cfg_decomp.py`,
worker receipt `readout-input-r0r5/cfg_decomp.json` on dgx);
`tail_ins` = insertions after the last matched reference token;
EOS trace = guided-logit journal from the pinned evaluator.

## Corpus results

| subset | cond | ins | del | sub | edits/ref | hyp/ref | mean dur (s) | EOS last mean | EOS max mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (100) | cfg1 | 212 | 488 | 885 | 0.1679 | 0.972 | 16.57 | −3.05 | −1.61 |
| all (100) | cfg2 | 177 | 189 | 620 | 0.1045 | 1.000 | 9.77 | +0.91 | +0.94 |
| completed both (46) | cfg1 | 94 | 198 | 424 | 0.1693 | 0.977 | 13.49 | +0.58 | +0.58 |
| completed both (46) | cfg2 | 93 | 102 | 282 | 0.1128 | 1.001 | 9.25 | +0.97 | +0.97 |
| cfg1 capped (54) | cfg1 | 118 | 290 | 461 | 0.1668 | 0.968 | 19.20 | −6.14 | −3.48 |
| cfg1 capped (54) | cfg2 (same items) | 84 | 87 | 338 | 0.0977 | 1.000 | 10.21 | +0.86 | +0.91 |

Caps: cfg1 54/100, cfg2 1/100. Correction (Neon review, 2026-12-15): the
single cfg2 cap (`fr__7239_2432_000061`, capped under both, EOS peak ≈ −2.78
then falling to −5.48) sits inside `cfg1_capped`, not in completed-both;
the completed-both n=46 is identical by construction in both summaries.

## Readings (hypotheses, pending Neon investigation)

- The cfg1 PER penalty is **not** cap inflation alone: on the 46 items
  completed under both conditions, cfg1 still has 0.1693 vs 0.1128
  edits/ref, driven by deletions (198 vs 102) and substitutions
  (424 vs 282) with insertions nearly equal (94 vs 93).
- Capped cfg1 items are not post-end babble by these measures: tail
  insertions are tiny in both conditions (cfg1 capped tail_ins total 3),
  hypothesis/phone ratio is 0.968 (recogniser hears *fewer* phones), and
  the crude tail-repetition proxy is identical (0.045). Stage-0 v2 split
  (Neon-requested): of the cfg1 deletion excess, tail deletions after the
  last matched reference token are 82 total (63 on capped items) vs 1 at
  cfg2 — a real truncation component — but internal deletions still
  dominate (404 vs 186). The extra ~9 s of audio on capped items is largely
  non-phone content for the recogniser (silence/drift/repetition below
  phone level — to be checked acoustically). STIT bounds on cfg1 WAVs:
  effective speech 13.15 s mean, trail mean 2.74 s (median 0.94, p90 7.36 —
  bimodal), acoustic active 8.95 s, phones/active 7.37 (slower than real
  8.27), RMS −32.7 dBFS (much quieter than cfg2 −27.1 and real −26.2).
  Capping is strongly speaker-clustered (fr-8582 6/6, fr-12541 7/8,
  fr-8778 7/8, fr-13634 6/8 vs fr-12981 0 caps).
- EOS behaviour splits cleanly: cfg2 guided logits end at +0.91 mean
  (crossing −1.0 triggers the countdown stop); cfg1 capped items end at
  −6.14 with max −3.48 (never approach the threshold), while cfg1 items
  that do complete cross late (last +0.58, duration 13.5 s vs 9.2 s for
  the same items at cfg2).
- Implementation note for the mechanism review: at cfg=1 the evaluator
  runs a single conditional row (`use_cfg = cfg != 1.0` drops the
  unconditional row entirely), and `out_eos` is applied to the *guided*
  combination at cfg≠1 but to the conditional output at cfg=1. Decoupled
  flow/EOS guidance is therefore an evaluator-loop change, not a model
  change.

Status: `PROVISIONAL` measurement; causal interpretation is the subject of
the parallel Neon High investigation (bundle `PROMPT_NEON_CFG1_20261215.md`).
No checkpoint, threshold or serving change is authorised by this receipt.
