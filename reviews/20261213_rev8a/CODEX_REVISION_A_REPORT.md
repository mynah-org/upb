Implemented revision A locally on `trainer-rev8a`; no push, network, worker contact, or model tests.

(a) Commits

- `ab49f60` — Refresh audit ledger outputs
- `14a4081` — Add checkpoint resume refusal checks
- `03dcda7` — Wire trainer resume and save invariants
- `f0c6e50` — Bind dose receipts to parsed source bytes
- `d3bff3e` — Close resume index and result hash gaps
- `19cd59f` — Record trainer revision A state

(b) Items

1. DONE — resume/input, checkpoint-chain, EMA/RNG checks: `upbn/acquire3.py:440`, `upbn/acquire3.py:569`, `upbn/acquire3.py:663`; helpers at `upbn/resume_checks.py:77` and `:117`.
2. DONE — save timing, telemetry, byte counts and result hashes: `upbn/acquire3.py:705`, `:724`, `:754`, `:878`.
3. DONE — empty-pool refusal and draw guard: `upbn/acquire3.py:609`, `:693`.
4. DONE locally — gradient/state finiteness checks: `upbn/acquire3.py:719`, `:847`, `:877`. Torch validation still requires a worker.
5. DONE — receipt/source binding: `experiments/s1/build_dose.py:44`, `:204`.

(c) Specification/code mismatches

- `resume_checks.py` lacked reusable existing-checkpoint and EMA/RNG-presence helpers; added them.
- The cached-row implementation was unavailable, but trainer call sites support the specified six digest fields; no mismatch found.
- Existing telemetry requires one training record per step, so per-save records use `checkpoint_save_telemetry.jsonl`; logged save steps also carry `checkpoint_save`.
- A final review found and I fixed malformed JSON-index acceptance and missing hashes on no-op resumes.
- Timing currently excludes index-file and telemetry-file writes; this remains an explicit measurement-scope caveat.

(d) Tests

`python3 -m pytest tests/test_resume_checks.py tests/test_build_dose_receipt.py -q`

Result: `13 passed, 1 skipped`.

The receipt tests were skipped because STIT is unavailable. Torch-dependent tests, `test_objective3.py`, and `test_objective6.py` were not run here and require a worker; both objective files remain unchanged. Final independent review found no remaining concrete defect.

(e) Open questions

- Confirm the intended timing scope: whether index and telemetry writes belong in save overhead.
- Run worker validation and stage-gate review before any deployment.
- Confirm the separate STIT-side “receipt from parsed buffer” change is not required in this workstream.

(f) Next step

End-to-end worker measurement needs a fixed recipe/seed, save cadence, peak-memory method, and acceptance artifact for the under-2% decision. The recovery writer still needs its qrecover integration, same-tree rollback/quarantine semantics, atomic retention ordering, disk-failure behavior, cleanup policy, and interruption accounting specified before implementation.