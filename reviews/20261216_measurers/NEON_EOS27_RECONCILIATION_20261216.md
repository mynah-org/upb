# Neon §26/§27 consultation — reconciliation (2026-12-16)

Prompt: `PROMPT_NEON_EOS27_20261216.md`; raw: `NEON_EOS27_RAW_20261216.txt`
(marker + 3 files confirmed). Verdicts: **§26 FAIL as written for GPU
stages (A0 PASS-WITH-FIXES); §27 PASS-WITH-FIXES; trait-general programme
PASS-WITH-FIXES.** All fixes applied as §26.1/§27.1 amendments in
`docs/SUPERVISED_TRACK.md` before any GPU launch under either section.
Headline structural correction (CONFIRMED by Stage-A0 data): PV500 caps
and PV4000 macro PER are different failures — caps are clean-ending EOS
non-firing on a shared item set at 500 steps; PV4000 macro is
interior-error dominated (sw deletions +48, tail −2). EOS-head grafts
target @500 caps; @4000 macro localisation goes through conditioning /
cross-trajectory audit, not head grafts on a 3-vs-2 cap count.

Applied: F1 A0 hard gate completed at zero GPU (decomposition, taxonomy,
overlap, weight trajectories incl. out_eos bias/rotation, replay-pass
uniformity refuting the sw/xh pass-count hypothesis). F2 split targets
(B3@500 caps, B3@4000 macro; CTRL@4000 grafts dropped). F3 seam controls
S1 CTRL@2k compatibility, S2 reverse transplant, S3 zero-seam Δb/affine +
Procrustes probe, with module boundaries verified in checkpoint keys
(cpe 36 / transformer 192 / flow_net 66 / out_eos 2; prefix conditioning).
F4 cross-trajectory TF audit (both models × {GT, Y_p, Y_c} EOS logits +
parent flow-loss OOD) replaces naive rollout divergence; rollout demoted
to secondary with end-anchored Δ grid and dual nulls (W2, CTRL@2k) plus
explicit H3 falsifiers. F5 D1 three regimes with QUOTABLE /
CODEC_CALIBRATED / CODEC_FRAGILE tiers and operating-point gates.
F6 D2 conditions disentangled (seen/unseen donor-speaker, unseen parent
speaker cross-language) + speaker-leakage instrument required before any
voice-invariance claim (none exists today — D2 first readout descriptive).
F7 D3 attention routing from the start (cursor/entropy/final-token and
target-token mass under prefix self-attention), TF+free-running captures
on A0 failing-vs-clean items, same-checkpoint patching validation first.
F8 D4 union-manifest absence check + DIAGNOSTIC labelling without a
D1-closed probe. F9 nasalization then quantity/gemination as the first
trait-general measurers (panels/gates per Neon Q7; inventory in
`TRAIT_MEASURER_INVENTORY.md`). F10 programme instruments recorded:
recogniser prior-bias audit, unified error-locus decomposer (A0
decomposition is its prototype), speaker-leakage metric, 2-hop bench.

Zero-seam note: S3's Δb scan is inference-only on existing checkpoints
(bias offset applied at generation via evaluator EOS threshold equivalent
— implemented as threshold-shift generation arms, not weight edits) and
can run before any graft code exists. Neon is scientific input, not
approval; launches still require smoke reads + budget guard per section.
