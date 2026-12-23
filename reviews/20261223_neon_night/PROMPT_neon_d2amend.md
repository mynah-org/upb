You are an independent ML/scientific co-reviewer (Neon High). Read-only: no edits, no commands. First line confirm marker END OF INPUT and file count (0 inlined; self-contained). Classify facts vs hypotheses. End with a clear verdict.

CONTEXT (measured, dgx1 tonight): D2 completeness battery (lv60 p_complete via stit.ctc_tail.verify) on 196 real PT pool rows. Classes COMPLETE_REAL vs defects TRUNC_ONLY_30, DROP_LAST1, DROP_LAST2, WRONG_FINAL; controls LAST1/LAST2. Preregistered lock: recall>=0.90 over ATTEMPTED positives (abstain = not complete) AND false-complete<=0.10 over pooled defects.
RESULT: LOCK_FAILED (no feasible tau). 138/196 rows (70%) abstain at row level because map_phones has >=1 unmapped/dropped phone somewhere in the row (lv60 vocab gaps); recall over attempted is capped at 0.30 for any tau. On the 58 measured rows separation AUCs (complete vs defect, by p_complete): TRUNC_ONLY_30 0.999, DROP_LAST2 0.890, WRONG_FINAL 0.907, DROP_LAST1 0.715 (expected_missing 0.700, margin_raw 0.717 — no better statistic). Complete-row p_complete quartiles [0, 0.187, 0.93, 0.994, 1.0] (bimodal). Descriptive best-Youden tau=0.122: recall(attempted) 0.235, pooled false-complete 0.056, DROP_LAST false-complete 0.102.

PROPOSED AMENDMENT (not yet applied; EOSDUMP rows still unread for any selection):
(a) Lock over MEASURED rows only (58 positives), with row coverage (30%) reported separately and propagated as missing-item bounds in every downstream Part A rate;
(b) defect pool for the lock = TRUNC_ONLY_30 + DROP_LAST2 + WRONG_FINAL (omissions >=2 phones); DROP_LAST1 excluded from the pooled gate but reported with its measured sensitivity (AUC 0.715) as a known blind class;
(c) recall>=0.90 and false-complete<=0.10 gates unchanged, now over measured denominators.

QUESTIONS:
Q1: Is this amendment legitimate (denominator correction + explicit sensitivity scoping), or is it gate-shopping after seeing LOCK_FAILED? What additional safeguards (e.g. pre-registered coverage floor, sensitivity-weighted Part A rates, dual-denominator reporting) would make it defensible?
Q2: On measured rows, is a feasible tau likely to exist under (a)+(b)? Estimate from the AUCs/quartiles given; what false-complete/recall tradeoff do you predict, and which defect class binds?
Q3: DROP_LAST1 at AUC ~0.72: is 1-phone omission identification fundamentally limited at 20ms CTC frames, or is there a statistic (final-phone posterior mass, boundary-frame energy+CTC joint, forced-align duration prior) worth testing before accepting blindness? Be concrete about implementation cost.
Q4: If the amendment is rejected, what is the cheapest valid path to a Part A completeness measurer (segment-level battery? row-segment restriction? different recogniser)?

END OF INPUT marker: END-OF-INPUT-NEON-D2AMEND-20261223
