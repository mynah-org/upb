# Rule for the "strongest merged checkpoint" (declared 2026-12-05 ~01:42 UTC, BEFORE the pooled-seed supplementary B25
# readout, any B30 result and any B30M result were seen; owner directive via coordinator 01:40 UTC)

Candidates: the four frozen B25 merge deltas (sum11, c75_75, c1_75, conflict; weekend/shared/b25_deltas, preserved copy
weekend/shared/preserved_b25_merges/).
Data: the preregistered B25 dev readout ONLY (seed 11, out/B25_dev/cand/<arm>/CMERGE.json); the supplementary pooled-seed
readout is not used.
Rule: among variants with generation parity PASS, take for each variant the minimum over the evaluable target cells
(ta + kab cells that report a candidate - Mixed23 comparison, "vs_base") of the POINT delta d over Mixed23; pick the variant
with the highest such minimum. Ties (equal to 3 decimals) -> sum11 (the historical C-MERGE), then larger coefficient sum.
Stress signatures (item1_type / continuation / loop) are unconfirmed and do not enter the rule; they are recorded next to
the choice. The B25 FAIL verdict (specialist non-inferiority not established on dev) stays unchanged; the gains over
Mixed23 in both donor languages are recorded as partial cumulative-acquisition evidence only.
