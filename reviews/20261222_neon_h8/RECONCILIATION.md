# Neon H8 consult reconciliation (2026-12-22)

Bundle PROMPT.md (21,770 bytes, marker confirmed, 4 files, rc=0);
answer ANSWER_raw.txt. Verdict: HOLD H8-lite training.

Classification:
- CONFIRMED (checked locally after): stop-gt_len==0 is a real crossing
  (34/34 logit[stop] > -1 on D3A3000 pt judged) — not censoring.
  Early items TF==free-run on 6/7 (item-intrinsic premature locus).
  D3A anchors: anchor-z-weight 0, anchor-eos-weight 0.01,
  anchor-vel 1.0 (no z pull-back blocking H8; text-dropout absent).
- CONFIRMED NEW (Neon catch): naive TF v2 trim does NOT discriminate
  (causality: pre-trim states bit-identical to v1). Corrected design
  required: paired Tend-trim vs 0.5*Tend-trim negative control +
  silence continuation, both panels, uncensored firing endpoints.
  The queued pt11v2 smoke (free-tail continuation) is demoted to a
  descriptive data point; sec.64b decision bands are SUPERSEDED by
  the paired-differential design (amendment owed next window).
- CONFIRMED by audit (Rank 1 executed tonight): H1 trailing-silence
  mismatch is real in the tail — replay pool trail p90 1.00s, 17.4%
  > 0.6s (hi median 0.74s) vs AR donor p90 0.15s, 0% > 0.6s; AR donor
  leading silence median 0.66s vs replay 0.08s (n=300+300, STIT
  speech_bounds measure_file, h1_audit.json on dgx TFEOS-S64/).
- ADOPTED (design): H8 target = capped countdown clip((L-t)/H,0,1),
  H~25-30 frames, on exact z, masked mask & keep_text; lambda
  calibrated to 2-5% of flow_loss in a 100-step check (not 0.1/1.0
  sweep); discard aux head at inference, keep in training state;
  TF pause/stretch anti-leakage probe required before promotion;
  single-seed 3000 screen only after Rank1-2 diagnostics.
- NOT verified: pv TF profiles (pv11r2/PAR pv r2 queued), 0.5*Tend
  control behaviour, donor/replay EOS-label audit (_eos_loss drop on
  longest-in-batch), history_noise branch prior (low, E6 drift null).
