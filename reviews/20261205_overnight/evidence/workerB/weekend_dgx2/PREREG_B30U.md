# PREREG B30U - upweighted lost-cell consolidation (amendment to PREREG_B30 / B30M; written 2026-12-05 03:08 UTC per worker
`date -u`, before any B30U data was trained or evaluated; coordinator / owner directive 03:00 UTC)

Question: starting from the same merged checkpoint as B30M (c1_75), does upweighting the cells the merge lost (ta ɻ|r, ta ɭ|l,
kab ðˤ|ð) in the consolidation data recover them, without trading away kab q|k?
- Plan weekend/shared/joint_b30u (wk_b30u_build.py; plan sha 789d2707): the B30M plan (targeted) with 75 of 300 rows per
  donor replaced by unused specialist training rows: Tamil - 75 plain-l twin rows without ɻ -> ta3 train_target rows carrying
  ɻ (all carry ɭ); Kabyle - 75 twin rows without q and without ðˤ -> kab1c train_target rows (all ðˤ, q preferred).
  Carriers before -> after: ta ɻ 77 -> 150, ta ɭ 150 -> 225, plain l twins 150 -> 75; kab ðˤ 157 -> 232, kab q 80 -> 155,
  kab ħ 74 -> 56, h rows 46 -> 37 (the KC h:ħ hinge sees fewer rows: reported). Replay positions identical (480), 600
  unique target rows, target frames within 1.14 %; duration bins matched where possible; same exclusions, viability and
  audio / prompt hash screen as B30; coverage guard (no sole phone carrier removed). STIT preflight rc 0; STIT coverage vs
  the B30M plan: no phone lost (STIT_COVERAGE_COMPARE.json PASS); HOLD = Tamil byte-fallback chars (as every arm).
- Training, steps, seed, init, export, evaluation, controls and decision rule: identical to B30M (train_r1_twin.py KC recipe,
  600 steps, seed 20261201, scratch base Mixed23 + c1_75, export vs Mixed23 with numeric parity, dev seed 11 + stress, 12-clip
  bitwise tie, frozen cmerge_readout vs the specialists, B30 selection rule).
- Primary comparisons (paired, same frozen readout, comparator in the "single" role; clip tails by triage): B30U - c1_75 and
  B30U - B30M on ta ɻ|r, ta ɭ|l, kab ðˤ|ð, kab q|k (also reported vs B30 targeted). Recovery credit needs lower 95 > 0 on a
  lost cell with kab q|k (B30U - c1_75) lower 95 >= -.10; otherwise direction + interval only.
- Second seed (20261202) unless seed 1 is a CLEAR FAIL: point delta (B30U - c1_75) <= 0 on all three lost cells, or kab q|k
  (B30U - c1_75) upper 95 < 0 (wk_b30u2.sh). Seed 2 is reported as replication (rep - seed 1 per cell), no re-selection.
- B40: a B30U arm becomes a B40 candidate only through the same dev rule (none of B25 / B30 / B30M qualified); hold stays
  untouched otherwise. Research lineage, never production.
