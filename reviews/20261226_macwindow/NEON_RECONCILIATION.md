# Neon reconciliation — Mac window 2026-12-26 (frontier / EOS / domain-shift)

Bundle: NEON_PROMPT.md (3 excerpts: REPLAY_DESIGN §4, EOS_TAXONOMY §4,
DOMAINSHIFT_PROTOCOL §§2–3) + measured context. Answer:
NEON_ANSWER_raw.txt (marker-confirmed, 3 files). Verdicts:

## Q1 Frontier staging — HOLD (accepted, binding)

Neon arithmetic: at n=14 a true-.45 candidate false-fails 33.7% of
the time; the celebrated velar "drop" 7/14->5/14 is 2 tokens
(Fisher p≈0.70 unpaired — note: my earlier p=.38 was Δ-vs-FS0AR
paired-arm test, consistent). Two branching errors confirmed by
coordinator arithmetic: B1/B2 share AR:donor ratio 0.1685≈0.1688
(B1 AR-fail → B3, not B2); B3 on (ka✗, AR✓) is a dominated cell.
Amendment applied in REPLAY_DESIGN §7: Stage-0 panel enlargement +
re-scoring existing checkpoints BEFORE any B training; corrected
branching; continuation-over-retrain if constant-LR verified.

## Q2 EOS primary — PROCEED WITH CHANGES (accepted)

Primary A (residual-content aux head, frozen, elapsed-matched)
confirmed as correct first test; Fallback B dominated first.
Tightenings applied in EOS_TAXONOMY §4.3: (t, Lsym) matching,
Z-MLP as acoustic ceiling (not confirmation), EOS-tap inclusion,
active-speech contrast, text-disjointness + nested CV, G2 split.

## Q3 Domain-shift protocol — PROCEED WITH CHANGES (accepted)

Recovery gates as drafted insufficient (supervised Procrustes can
mask label lag; mean-shift is AUC-invariant). Binding additions in
DOMAINSHIFT_PROTOCOL amendment: decisive Z_mimi(GEN_audio)
re-encode control first, label-pipeline parity, unsupervised-only
recovery gates with lag=0, Z-hook code inspection, lag sweep
{−6..+6}, m3_complete_head split re-verification (missing
prompt_speaker fallback confirmed in code by both Neon and the
protocol author).

Rejected: none. All changes are pre-LAN preregistration tightenings;
no gate was weakened, no running experiment affected (Mac-only window).
