# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 12:20 UTC. Nothing runs. Campaign lanes EMPTY; standalone queues idle.

## START HERE (handover entry point for the next session)
1. `AGENTS.md` (rules), this file, then `FINDINGS.md` from "MEASURED on 2026-12-12" to "What 'validated' means".
2. What to do next: `docs/NEXT_CYCLE.md` (four stages, prepared, NOTHING launched). How to run it:
   `docs/STANDALONE.md` ("Launching work", "Execution contract"). Which weights: `docs/MODEL_REGISTRY.md`.
3. Before acting on a worker: `date -u`, `python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json`,
   `df -h /`, and the budget: `. standalone/env.sh && $UPB_PY standalone/budget.py 0.3 ~/upb-runtime/guard/read.json`.
4. One bounded experiment, end to end (machine 1, from `~/upb` after `git pull --ff-only`):
   - prepare: one queue entry per step, pattern `standalone/validation/make_entries.py` / `run.sh`; **entry ids
     start with `SA-`** (the budget guard counts by that prefix and refuses a standalone queue holding any other
     id); decision rule written in the plan BEFORE the run; `UPB_STAGE_ESTIMATE_H` set per GPU step;
   - review: the entry list and any code change go to an independent reviewer before the queue (Neon: `agy -p
     "$(cat PROMPT.md)" --effort high` on the development machine; Codex there);
   - launch: gate `python3 experiments/r9/v3/audit_ledger.py gate $UPB_LEDGER NC1 OUT.json --evidence-root
     ~/fable-upb-staging/regression/upb_native_r9`, then `UPB_GATE_RESULT=OUT.json standalone/run_train.sh RUN
     PARENT [options]` inside the entry; add with `python3 experiments/r9/qadd.py QUEUE < entries.json`;
   - monitor: `qstat.py`; one background waiter, no polling;
   - score: `standalone/run_generate.sh` (set `UPB_EVAL_UPBN_REV` to the training commit for a checkout-trained
     arm), `standalone/run_score.sh`, tables with `experiments/r9/next/iv_table.py`, base identity with
     `identity_extract.py` + `identity_summary.py` — report marking AND base jointly, recall AND twin false alarms;
   - retain: `standalone/retain.py RUN/train QUEUES --remove-full`, `standalone/audio_to_flac.py GEN --remove-wav`;
   - document: readout section, `FINDINGS.md`, ledger (`build_ledger.py`), this file; sanitised evidence only.
5. The first full-length arm from the checkout is itself a test (never run at 1,000 steps from there): read it
   against an existing arm of the same recipe before launching the rest.

## Repository
- Canonical home of UPB since 2026-12-11, public at https://github.com/mynah-org/upb. Commit ids from the first
  affected commit on differ from older records: resolve with `docs/provenance/COMMIT_MAP_20261211.tsv`.
- The former nested checkout (`mynah-s2s/research/upb`) is an archive: never edit or commit there.
- Both workers hold a checkout at `~/upb`; new work runs from it (`docs/STANDALONE.md`). The campaign tree
  (`~/fable-upb-staging/regression/upb_native_r9`) is the record of R9 / R10 and holds the anchors, the pinned
  trainer revisions and the gate evidence: read, never edited.

## Research anchors (owner's designation, 2026-12-12: research anchors, NOT releases; `docs/MODEL_REGISTRY.md`)
**W2-HYBRID** primary; **W2-HYBRID-P2** independent alternative; **W2-FLAT** scientific control. Index hashes,
configurations and paths are in the registry. Never overwritten; `retain.py` refuses anything outside the standalone
runtime root.

## Science (details: `reviews/20261211_evening/NIGHT_READOUT.md` sections 8-24; report
`reviews/20261211_morning/report/UPB_REPORT_20261209_12.pdf`)
- ESTABLISHED: modifier MARKING of held-out emphatic sibilants by the hybrid design (three acquisition seeds, two
  parents for zˤ), with a causal account (the pharyngeal feature is necessary and sufficient for the mark).
- NOT a realised phoneme: read jointly with the decoded base (exploratory), held-out zˤ is marked AND z in 80 / 25 /
  65 of 150 over three seeds against flat 7 / 26 / 17 (real recordings 121). Failed prediction, recorded.
- NEGATIVE: a held-out q (core lane) is not composed; it is realised as k. The SEEN arm's q is probe-marked but
  decoded q in 27 of 434: unverified reference (ledger D12-10).
- INCONCLUSIVE: relational parents. OPEN: retention after a second acquisition, stopping, other voices.
- No checkpoint holds two acquired capabilities; nothing is a release candidate.

## Safeguards (validated 2026-12-12; `docs/STANDALONE.md`)
- Every standalone GPU launcher runs the budget guard itself (campaign lanes + standalone queues of both machines,
  owner's ceiling file) and stops without a stage estimate; a standalone queue with an entry the guard would not
  count is refused.
- A training of more than 10 steps needs a passing gate from the installed ledger, for a stage whose trainer
  revision equals the checkout's trainer files. Stage for the next cycle: `NC1` (revision 5). Validated on machine
  1 with a real gate (refusal of another revision's gate, acceptance of `NC1`, 12 steps).
- Default retention: one final checkpoint; finished arms are reduced to snapshots; smokes end with a cleanup;
  generated audio is retained as verified FLAC. The automated pruning tool stays PARKED (not verified, not used).
- The launchers are a checked path, not an access control: a shell can still call the trainer directly. Do not.

## Budget
68.97 of 80 GPU-hours by the guard (12:07 UTC: measured use + its 0.5 h margin); **11.0 remain**. Stages 1-2 of the
next cycle fit; the whole cycle needs a new authorisation. No public model upload without the owner's approval.

## Storage (measured 12:11 UTC)
Free: machine 1 **991.5 GiB**, machine 2 **1,136.1 GiB** (118.6 / 290.1 at the start of 2026-12-12). Thresholds:
healthy ≥ 1 TiB, preferred 1.5 TiB — machine 1 is 32.5 GiB under the healthy line. Evidence of every removal:
`reviews/20261212_storage/operations/`.

## Blockers and open points (in order of weight)
1. **Machine 2 cannot run a gated training**: revision 5 of the trainer is not deployed there, so the gate of `NC1`
   fails (correctly). Deploy and validate it there (`reviews/20261210_neon_r3_audit/validation_scripts/make_v5.sh`,
   `validate_v5.sh`; a few GPU minutes) or keep trainings on machine 1. Panel readouts stay on machine 1 anyway
   (scorer identity, ledger OWN-41).
2. **The q reference is unverified** (D12-10): listen to the seen q arm in the day pack and measure place before
   any q result is used; calibration case for the q|k probe cell in STIT.
3. **No calibrated identity rule**: the base-consonant decode is exploratory; the voicing rule failed calibration.
4. Not yet shown from the checkout: a 1,000-step acquisition; power-cut recovery of the standalone lane.
5. Machine 1 storage: 32.5 GiB under 1 TiB; what remains is model caches of other projects (per-model audit needed)
   and `~/itsnap` (27 GiB per machine; only copy of an Italian mix: owner's word needed).
6. Old lanes on machine 2 (`dgx2r9t`, `dgx2r9y`) hold PENDING entries of abandoned plans: never start a worker on
   them.
7. Owner-only, deprioritised by the owner: Codex login on worker 1, Antigravity on the workers. The workflow is
   Codex Remote on the development machine with SSH to both workers and Neon through `agy` locally.

## Ledger
385 findings (rebuilt and installed on both workers on 2026-12-12, sha256 `18b8ee8b…d387`):
`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`; where each open one can be resolved:
`reviews/20261211_afternoon/LEDGER_TRIAGE.md`. Findings of the day: series D12-01 … D12-12.
