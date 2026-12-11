# Evaluation, STIT and calibration

- **Generation**: the hash-pinned evaluator `eval_upb_native.py` on the workers (the repository's
  `scripts/eval_upb_native.py` differs: it has `--resume`). One guidance value (from the selection file) and seed 11
  in the standard wrappers. Its contract checks must all PASS for a readout to count.
- **Pair probe** (`kab_probe_score.py` on the workers): forced alignment independent of the label, then a calibrated
  score per pair. Validated cells: zˤ|z, sˤ|s (medial), q|k, ħ|h, ħ|χ, ʕ|ħ. Rejected: tˤ|t, and ðˤ|ð, ʕ|ʁ pooled.
  A pair without a validated cell is INCONCLUSIVE. It measures "judged marked at the expected position", not identity.
- **Every readout reports**: recall on the marked member AND false alarm on the plain twin, alignment coverage,
  paired differences on common tokens, bounds with every missing token counted against / for the system
  (`experiments/r9/acq/xz/xz_table.py`, `xz2_contrasts.py`).
- **Panels**: built without model outputs, prompts independent of the target (`acq/xz/build_xz_panel2.py`,
  `next/build_twin_panel.py`).
- **Holdout gate** (`next/holdouts.py`): READY only with probe validity, token and speaker counts, exposure audit
  (`next/exposure_audit2.py`), feature-level exposure, identity rule, minimum detectable difference.
- **Interventions** (`next/intervene.py`): causal edits of the encoder through the pinned evaluator; results carry
  another schema and never a standard name. **Access verdict**: `next/access_gate.py`. **EOS**: `EOS_PLAYBOOK.md`,
  `next/eos_*.py`.
- **STIT** (https://github.com/mynah-org/mynah-stit): check its capabilities before writing an evaluator; what exists
  for which contrast and how well calibrated: `STIT_CAPABILITY_MATRIX.md`. New measurements are validated on real
  speech with negative controls before they decide anything.

## Where the measurement tools live (recovered from session notes; verify on the machine before relying on it)
- **STIT on the workers**: a copy under `~/stit-integration/`, run as `$STAGE/cpu.sh ~/stit-integration/stit_cli.py ...`;
  `stit capabilities --format json` lists what exists. The two workers held different STIT revisions on 2026-12-05
  (`STIT_CAPABILITY_MATRIX.md`, section 4): record the revision in every job's provenance.
  Helpers: `jobs/stit_preflight.sh RUN_DIR` (exit 1 = do not start), `jobs/stit_regress.sh EVAL_DIR CANDIDATE BASELINE`.
- **STIT development**: its own repository; an integration branch (`integration/2026-12`) carries the UPB-related
  additions that are not on its main branch yet.
- **Listening laboratory**: `tools/listening_lab` (a small local web page over a pack of generated and reference
  audio). Packs are built and served on worker 1 inside the lab network; the pack of 2026-12-11 is `listen_v1`.
  No listening judgement is cited as evidence anywhere in `FINDINGS.md`.
- **Campaign report** (9-11 December): sources in `reviews/20261211_morning/report`; it must be rebuilt after the
  day's results are read.
- The probe scorer differed between the two workers on 2026-12-11 (ledger OWN-41): panel readouts are done on
  worker 1 so that one evaluator and one scorer are used.
