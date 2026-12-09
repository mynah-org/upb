# A20 — learn a held-out conjunction across backbone AND interface (/ðˤ/), pre-registered 2026-12-04 ~21:45 UTC,
# before any A20 training or generation. Source: weekend plan § A20 + owner amendment (genuine compositional acquisition:
# verify the ðˤ holdout across ALL training and supervision paths and record the audit before training).

## Holdout definition and audit (VERIFIED on CPU before training; `audit_build.json`, `audit_supervision.json`, status PASS)
Alias rule (any of): IPA regex `ð[ːˑˈˌ]*[ˤˁ̴ˠ]` (ðˤ, ðˤː, ðˁ, ð̴, ðˠ with length/stress marks in between), or orthographic
ḍ / d+U+0323 (the Kabyle G2P maps ḍ to ðˤ). STIT stit.ipa-seg/1 segment count (ignore_length) as a second counter.
| path | held arm | how |
|---|---|---|
| backbone targets | 0 alias rows, 0 ðˤ tokens (ceiling: 538 rows / 595 tokens) | a20_build.py removal + matched refill |
| backbone voice prompts | 0 alias prompt rows (both arms) | prompts drawn only from alias-free same-speaker recordings |
| replay labels (1,320 kab1b corrected replay rows) | 0 alias rows; 1,045 replay prompts point to Mixed23-language recordings outside the kab1b manifests (no Mixed23 language has ðˤ; Mixed23 atlas: no labelled exposure) | scan |
| realised fed stream (exact sampler replay, seed 20261202, 1,500 steps) | ðˤ 0 of 6,000 fed target rows (ceiling 1,332 tokens) | u7_sampler replay |
| encoder realignment rows (U3 data/ho, HO + SH arms) | 0 alias text rows, 0 alias prompt rows; rows without a manifest prompt get one from the same manifest (alias-free) | scan; trainer --holdout-segments ðˤ,ðˤː must report removed_train_rows = 0 |
| distillation teacher | merged HELD backbone (never fed ðˤ, above) on the audited HO rows | by construction |
| encoder init | released UPB-23 seed1 (its pharyngealized column was never active in UPB-23 training, U3) / U3 shuffled copy | registered |
| eval prompts | alias-free same-speaker recordings only (a20_access.py) | by construction |
Dev manifests (diagnostic dev loss only) contain alias rows by design; they are never trained.
Deviation from the plan, stated now: Arabic rows are NOT used (Arabic ض is realised [ðˤ] by many readers, an acoustic alias of
the held-out phone that cannot be verified tonight; and ظ = ðˤ). The build is Kabyle-only + the kab1b replay.

## Backbones (Mixed23 08d0698a; train_r1.py unchanged, A10 recipe: lora r16/a32 all 24 layers + table, batch 8, target .5,
dropout .2, warm-up 200, w_eos .1, LR 1e-4/2e-4, trim .10/.15, seed 20261202, 1,500 steps, ckpt 500/1000/1500)
- ceiling: 2,632 Kabyle rows, 9,688 s, 143 speakers (salted hash order, ≤ 300 s per speaker).
- held: the same minus the 538 alias rows + 538 refills (484 same speaker), 9,644 s (−0.45 %), 143 speakers; refills matched on
  duration and ð(+ removed ðˤ), zˤ, sˤ, tˤ, rˤ, q, ħ, ʕ. Fed @1500: held / ceiling zˤ 569/582, sˤ 230/203, tˤ 682/724,
  rˤ 512/650, q 2057/1973, ð 6757/5866 (refill plain carriers), effective speakers 123.8/123.7.
Each delta is merged into its own research teacher (mk_kab_merged.py, CPU forward-equivalence check) — research only.

## Interface (KR2/U3 recipe unchanged: train_cpe_distill.py, 800 steps, lr 3e-4, batch 8, layers 4,12, d_enc 256, lang
dropout .4, z/layer/flow/EOS 1/.5/.25/.1, feature v1, seed 20261201)
- HO: held teacher, contextual_factorized, init released UPB-23 seed1, rows U3 data/ho, --holdout-segments ðˤ,ðˤː.
- SH: held teacher, contextual_shuffled_features, init = U3 init_shuffled (identical seed-1 weights, fixed derangement over 324 keys).
- CEIL: ceiling teacher, contextual_factorized, init seed1, KR2 rows data/kab_realign (includes ðˤ), no holdout.
Floor: held teacher + released encoder (no realignment). Descriptive: held+table, ceil+table.

## Evaluation
a20_access.py (= kab_access.py + env backbones + alias-free prompts): 100 items per role (eval_seen_word / novel / twin,
held-out kab_eval speakers), seed 11, null language; kab_probe_score.py unchanged (Kabyle L12 calibrated probes); readout
a20_an.py. Backbone preservation: eval_replay 120 × seeds 11/12, base / held / ceil table path, frozen preserve gate.

## Decision (copied from the plan; d = hit(ðˤ judged ðˤ) − fa(plain ð judged ðˤ) in the first validated cell; u3_an se method)
- PASS: ceiling d_C ≥ .50; seen-emphatic held+fac d(zˤ|z) ≥ .30 and ≥ .5 × ceilings; held-out arm d_HO ≥ .5 × d_C; lower 95 %
  (d_HO − d_SH) > 0; plain error increase upper 95 % (fa_HO − fa_F) ≤ .05; held backbone frozen preservation PASS and EOS
  (max-frame rate ≤ floor + .02). Reuse (host voice) is NOT claimed: no calibrated host-voice cell for ðˤ exists.
- FAIL: ceiling and control work and upper d_HO < .5 × d_C with upper (d_HO − d_F) < .15, or a confirmed specificity cost
  (lower (fa_HO − fa_F) > .05).
- INCONCLUSIVE: broken ceiling (d_C < .50), contaminated split, invalid control (d_SH ≥ .5 × d_C), < 20 tokens in a used cell,
  wide uncertainty or a missing part.
- Branches: PASS -> save factors + serving config for an independent seed replication; FAIL -> A31/A31F, hold representation
  scale; INCONCLUSIVE -> bank partial results, A31/A31F. A20F only on a prelaunch blocker.
- Budget: slot cap 2.55 GPU-h (2 × ~11-20 min backbone, 3 × ~17 min encoder, ~25 min generation + recognition).
