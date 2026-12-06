# Donor admission readiness

## Kabyle

- Existing `run/kab1b` training inventory: 9,793 audio paths resolve on DGX2.
- Existing `run/kab1b/eval.jsonl` supports the ðˤ→ð paired access probe; the
  produced manifest has 8 rows / 4 pairs and SHA-256
  `1867e25606c3ae32fae2c0035755b820faefb79ee146d45bdb9377bfc5564a21`.
- Available evidence: prior target/twin plan and real-speech material; the
  current generated probe is operationally valid but exploratory.
- Missing before native donor training: bind the exact local audio rows to a
  pinned source/license receipt, record speaker and lexical disjointness, and
  bind a calibrated generated-audio contrast cell.
- Remediation: complete the receipt/disjointness manifest and reuse the
  existing calibrated real-speech probe; no dataset rebuild is required.

## Tamil

- Existing `run/ta2/eval.jsonl` and `data/ta2_realign` are present; the
  previously calibrated /ɖ–d/ real-speech probe has AUC approximately 0.999
  over 11 held-out speakers.
- The matched access manifest has 8 rows / 4 pairs and SHA-256
  `a26f3618e733b4f1b26ded4ea72255fc06a11d4daa786c84015c05ed0c4bba9f`.
- Available evidence: valid source paths, an existing calibration result and
  matched B/C generated panels.
- Missing before native donor training: the same pinned source/license receipt
  and explicit train/eval speaker/lexical disjointness binding. The generated
  waveform probe still needs a calibrated recognizer application.
- Remediation: attach the existing calibration registry entry to the generated
  evaluation and retain the exact manifest; no repeated real-speech calibration
  is needed unless the evaluator configuration changes.

## Shared implementation blocker

The current native trainer/checkpoint schema has stable rows for the seven
parent languages (`cs,en,hi,it,sw,xh,yo`) but no verified schema morph for
adding `ta` or `kab` while preserving existing encoder rows, optimizer state,
resume semantics and inference parity. This is the actual blocker to the
three-arm native donor-adaptation comparison, not a blocker to the access
probes or to unrelated research.

Estimated remediation: a bounded CPU implementation and smoke test, followed
by roughly 0.5–1 GPU-hour for a matched 250/500/1K-step admission pilot once
license and disjointness records are bound. Do not initialize a new donor row
or declare acquisition until that contract test passes.

