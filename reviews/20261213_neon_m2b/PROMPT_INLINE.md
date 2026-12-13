# Neon High review — M2b stop forensics

This is a read-only independent scientific and implementation review. Do not run experiments or modify files. Read the
actual proposed evaluator source and tests below. Return a compact but concrete review: defects, missing controls,
statistical or contract risks, and whether the resulting M2b table can support a branch decision. Keep tool/instrument
failure separate from model or codec failure. Suggest any new mechanism or follow-up that the evidence supports.

## Binding context

M2 was rejected because it used the wrong panel and its recognizer-based classes contradicted raw audio tails. M2b must
use the specified parent languages (`cs,en,hi,it,sw,xh,yo`) and keep Kabyle as a separate labelled stratum. Its primary
measure is recognizer-independent: `tail_s = duration_s - trail_s_est` from STIT `observe-audio`. Frozen thresholds are:
SILENT TAIL `tail_s >= 2.0 s`; BABBLE at least 1.0 s of estimated speech after the final expected phone; STALL below
80% exact recognition while speech continues to within 1.0 s of the cap. Recognizer-dependent classes are unsupported
where validity is false. A raw-table self-check must reject a contradictory or non-discriminating branch.

Live input audit before analysis: manifest has 1,440 rows: 940 parent rows (120 each for `cs,en,hi,it,sw,xh,yo`)
and 500 Kabyle rows; five systems have 288 rows each. Cap hits are present in every system, including 41 G1-RAW,
11 K0Lb, 10 G1-EMA, 10 K0Xb4k-EMA and 9 K0L. The worker has 745 GB free and the GPU is idle. No generation or
training is authorized by this prompt.

## Proposed source

```python
{SOURCE}
```

## Proposed pure tests

```python
{TESTS}
```

## Questions

1. Is the energy-primary contract implemented correctly and fail-closed? Identify concrete source-level defects.
2. Are the class thresholds, recognizer validity handling, alignment, grouping and self-check scientifically defensible?
3. What must be fixed before running or citing the M2b result? If it is sound, state the exact limits.
4. Based on the supplied input audit, propose the most informative interpretation of possible outcomes and any
   mechanism that should be added to the next UPB priority list.

End with `READY`, `FIX FIRST`, or `INCONCLUSIVE`, and confirm this is not authorization for GPU work.
