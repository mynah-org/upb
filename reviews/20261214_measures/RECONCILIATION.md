# Review reconciliation

| finding | reconciliation | evidence |
|---|---|---|
| M1 recognizer and twin false alarms omitted | CONFIRMED NEW, fixed with gate | `m1_codec_analysis.py` emits target recall and twin false-alarm rates; invalid parent/Kabyle recognizer cells make the overall result UNSUPPORTED |
| M1 incomplete joins / duplicate panel rows | CONFIRMED NEW, fixed | recognizer and probe pairs require both conditions, matching metadata, and valid target/twin coverage; the generator rejects conflicting duplicate metadata |
| M1 sanitized WAV collisions | CONFIRMED NEW, fixed | the generator rejects distinct filenames mapping to the same sanitized output |
| M2 fail-open timing and joins | CONFIRMED NEW, fixed | duplicate/empty manifest, observation, and EOS keys are refused; the rerun has zero missing joins |
| M2 final substitution and timing tolerance | CONFIRMED NEW, fixed | completion requires aligned equality and BABBLE uses speech end strictly after text end; a pure regression covers the final substitution |
| M2 branch omitted | CONFIRMED NEW, fixed | result contains the literal threshold fractions, selected branch, and constant-frame trigger |
| M3 incomplete panels / invalid recognition | CONFIRMED NEW, fixed | equal item sets, matching references, item statuses, Swahili validity, and max-frame coverage are checked; three truncated K0X4k-EMA items make the overall table UNSUPPORTED |
| M3 per-phone table omitted | CONFIRMED NEW, fixed | every paired reference type now has baseline and candidate error rates plus paired change data |
| M4 “clean” count unsupported | CONFIRMED NEW, fixed | hard-sound counts require measured, non-silent, unclipped audio with SNR ≥20 dB and both edge measures ≤0.5 s; all-row counts remain separate |
| M4 scan/input fail-open | CONFIRMED NEW, fixed | normalized joins, duplicate-key refusal, scan status counts, required rows/panels, missing-row counts, and top-level status are emitted; missing corpus metadata makes the result UNSUPPORTED |
| output safety | CONFIRMED NEW, fixed | all worker-side output CLIs require a path below the measures audit root |
| full provenance hashes | PARTIALLY CORRECT | worker receipts and STIT outputs retain their own evaluator/source metadata, but the new summary JSON tables do not hash every input and code file; this remains a limitation and is not claimed VERIFIED |

The final independent follow-up found no remaining concrete source blockers. It
confirmed the explicit parent set, strict joins, exact donor cardinality, clean
thresholds, panel coverage, and filename collision gate.
