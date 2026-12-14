# OpenCode/Muse-Ember review — ZT intervention readout — 2026-12-14

## Invocation receipt

The implementation review was run through `tools/review/opencode_review.sh` on a
`git archive` export plus the uncommitted prompt. It used
`opencode/muse-ember-1.1-free#max` through the verified local OpenCode v2.5.1
binary. The invocation returned `rc=0`, used only `glob`, `grep` and `read`, and
reported `workspace unchanged`. No login, installation, credential access or
file mutation was requested. The raw provider transcript remains outside the
repository; this file is the sanitized, reconciled record.

## Independent implementation findings

Muse/Ember found that the launcher is mostly safe for the already completed ZT
panel, but is not a complete fail-closed contract for future authoritative use:

1. A non-null run is accepted when it touches only `>0` tokens; it does not
   require the expected selected-token count from the panel.
2. The launcher does not itself require parity, effect or locality receipts, and
   `run_iv_panel.sh` does not invoke the parity/effect comparison used by the
   validation path.
3. Provenance is useful but not checked end-to-end: checkpoint, panel, raw and
   normalized spec, evaluator, launcher and encoder/schema hashes are not all
   cross-compared by the launcher.
4. Several falsy/null spec values are silently normalized or dropped, and the
   `note` field is not retained in the normalized specification. Existing ZT
   specifications are clean, so this is a forward contract defect, not a reason
   to invalidate the historical table.
5. `standard_readout_guard` is covered by tests but has no production call site
   in this export; consumers must continue to keep intervened outputs out of
   standard readers. The documented kill-window around result quarantine also
   remains real.

Required before reusing this path for a stronger claim: expected-count gating,
same-checkpoint null parity and locality/effect receipts, automatic provenance
cross-checks, strict rejection tests for falsy/null specification fields, and a
consumer-side standard-readout guard.

## Scientific reconciliation

The old ZT artifact remains **EXPLORATORY / narrow measured evidence**, exactly
as already recorded in `FINDINGS.md` and `NIGHT_READOUT.md`:

- null marking: `0.036` on 111 plain-`z` tokens;
- `mod_pharyngealized=1`: `0.486`;
- the same injection with the interaction term disabled: `0.477`;
- norm-matched random controls remain at approximately `0.027–0.036`.

This supports only the statement that, on that one checkpoint/panel, the
intervention can trigger the calibrated marking probe at the selected site.
It does not establish consonant identity, base preservation, cross-seed or
cross-parent generality, current paired/twin validity, an audio-level mechanism,
or a publication-level capability. In particular, the `s` and `q` numbers in
the prompt are not ZT twin cells and are not borrowed as ZT false-alarm
evidence. The interval for the interaction comparison is not an equivalence
proof.

No finding was promoted or weakened by this review. Geodesic and G-ctl remain
**HELD** until the reviewed pre-context launcher and contract-valid identity/
twin controls are complete.

## Local validation and workers

The following pure-Python regression files passed in this session:

`tests/test_intervene_spec.py`, `tests/test_eval_contract_check.py`,
`tests/test_completion_calib.py`, `tests/test_eval_upb_native_contract.py`,
`tests/test_nc1_paired_recognition.py` and `tests/test_nc1_paired_weights.py`:
**101 passed**. Torch/GPU correctness was not tested on the development Mac.

At the live worker check (2026-12-14 08:18 UTC):

| worker | host / arch | root free | GPU | standalone queue | keeper |
|---|---|---:|---:|---|---|
| `dgx` | `spark-950f` / aarch64 | 741 GB | GB10, 0% | no RUNNING; PASS 213, FAILED 12, BLOCKED 34, SKIPPED 10 | LIVE, latest rounds idle |
| `dgx2` | `edgexpert-944a` / aarch64 | 865 GB | GB10, 0% | no RUNNING; PASS 325, FAILED 13, BLOCKED 37, SKIPPED 2 | LIVE, latest rounds idle |

The queue-worker processes visible in `ps` are campaign infrastructure and are
not active training/generation/evaluation entries. No GPU work was launched by
this session. The last recorded budget guard state remains 111.24 GPU-hours
consumed, 0 committed, 68.76 hours below the hard cap of 180; no new GPU-hours
were added here.

