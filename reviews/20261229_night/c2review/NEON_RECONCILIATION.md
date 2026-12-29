# Neon High review reconciliation — C2 heads (2026-12-29)

Prompt/answer: NEON_PROMPT.md / NEON_ANSWER.txt (gemini-4-neon-high,
marker + 6 files confirmed). Verdict: ACCEPT WITH FIXES, 5 blocking.

| # | Finding | Classification | Disposition |
|---|---------|----------------|-------------|
| 1 | `nn.Linear` NameError in acquire3 (no nn import) | CONFIRMED (grep: only `import torch`) | Fixed: `torch.nn.Linear` |
| 2 | weights missing from RESUME_LOCKED; resume key-set mismatch crashes/misbehaves | CONFIRMED by code read | Fixed: locked + C2_DEFAULTS legacy 0.0 + exact key-set check |
| 3 | Coverage gate holes (pool reachability, empty lists, text_dropout=1) | CONFIRMED | Fixed: sampled pools only, non-empty required, dropout range gate |
| 4a | Collate silent reshape/slice, no value/length validation | CONFIRMED | Fixed: ndim/finite/[0,1]/length±1 fail-closed |
| 4b | Full-tensor head eval: dtype mismatch + NaN*0 risk | CONFIRMED (pattern) | Fixed: index z[mask].float() like sel_z |
| 4c | acoustic_done positives may vanish on D1-clean pools; 1-frame causal offset | HYPOTHESIS (Neon) | Both adopted: (i) labels now use frame-START semantics (remaining_fraction/word_remaining shifted one frame; z[t] predicts frame t from history <t) with updated tests; (ii) pool-build contract: labels on trimmed wav, acoustic_done positive-fraction reported, degenerate-lane flag in prereg |
| 5a | Gradient test survives z.detach() mutation | CONFIRMED (test read) | Fixed: detach-killing comparison per head |
| 5b | No keep_text exclusion test | CONFIRMED | Fixed: force_null test |
| 5c | No collate/acquire3 C2 tests | CONFIRMED | Fixed: collate fail-closed tests + resume-lock tests; acquire3 main-path still exercised only via 6-step smoke gate before training |
| 6 | Heads lr = backbone lr (1e-5) undertrains fresh heads in 500 steps | HYPOTHESIS (Neon, credible) | Adopted: --lr-progress-heads default 1e-3, resume-locked |
| 7 | cache_audio_rows label passthrough unverified | RESOLVED by direct read: `{**r, ...}` at train_cpe_distill.py:178 preserves fields; trim_edges means labels must be built on trimmed audio (contract now in prereg) | — |
| 8 | clip_stats missing heads entry; config coverage counts; ending_weight unfrozen | CONFIRMED minors | Fixed: clip_stats.add, c2_label_coverage config key, weights frozen 1.0/1.0 in prereg |

Retrospective impact: the NameError meant no C2 run ever started
(weights>0 path unexecuted); no results exist to invalidate. The
resume/coverage holes were latent (no C2 checkpoint exists).
Tests after fixes: test_objective3.py 50 passed (9 C2);
test_objective6/test_upbn_encoder/test_progress_labels 64 passed.
tests/test_anchor_vel.py + test_anchor_eos28.py: 20 failures, all
the pre-existing Mac-torch `randn_like(generator=)` TypeError on an
untouched line (r8 anchor, beb8673e; absent from this diff) — CI
Linux passes them (1108 passed history); not a C2 regression.

Status: implementation fixes applied; training remains gated on
(a) this reconciliation landing + CI green, (b) D1-clean labeled
pool build with coverage receipt, (c) 6-step ONE-entry smoke.
