# Neon D2-amendment consultation — reconciliation (coordinator)

Source: ANSWER_d2amend.txt (marker confirmed). Verdict: REJECT the
measured-denominator + DROP_LAST1-exclusion amendment.
- Accepted: D2_v1 LOCK_FAILED stands permanently; 30% coverage cannot
  be rescued by bounds (70pp intervals, non-MCAR abstention);
  pooled-defect dilution by TRUNC_ONLY_30 is a real hazard (per-class
  caps required in any future scoped lock); DROP_LAST1 weakness is
  primarily lv60 PT mismatch + final-phone reduction, not frame stride.
- Adopted instead (Neon's diagnostic step 1, executed): phone census
  found a single unmapped phone (U+028A U+0303, all 138 abstentions);
  battery v2 adds only a declared equiv mapping rule, gates and
  attempted denominators unchanged. This is a mapping correction with
  a measured root cause, not a denominator/gate change.
- Deferred: PT-native pure-CTC recogniser swap (next instrument step
  if v2 fails); tail non-blank-mass statistic (only if v2 shows
  DROP_LAST1 binding after coverage is fixed); final-phone
  stratification of low-p_complete rows (items lack final-phone field;
  not verified).
- Rejected: locking on measured denominators at 30% coverage;
  excluding DROP_LAST1 from the pooled gate on the same rows used to
  select it.
