# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-12 13:10 UTC. **Cycle NC1 is RUNNING on both workers** (standalone queues, entries `SA-nc1-*`).

## START HERE (any agent: Codex Luna, Neon, Fable — the repository is the memory, not a conversation)
1. `AGENTS.md` (rules), this file, `FINDINGS.md` (what is established, corrected, rejected).
2. The two objectives are judged apart (`docs/RELEASE_POLICY.md`): **A — a usable model** (`docs/MODEL_CAPABILITY.md`,
   `docs/RELEASE_REGISTRY.md`, candidate `releases/v0.2.0-preview.1/`) and **B — composition and incremental
   acquisition** (`docs/NEXT_CYCLE.md`, readout `reviews/20261211_evening/NIGHT_READOUT.md` sections 22-27).
3. Canonical documents: scientific state = this file + `FINDINGS.md`; active experiments = "Running" below +
   `docs/NEXT_CYCLE.md` (cycle NC1, rules fixed before the readouts); ledger = `reviews/20261210_neon_r3_audit/`;
   anchors and genealogy = `docs/MODEL_REGISTRY.md`, `docs/GENEALOGY_AND_RELEASE_ROADMAP.md`; releases =
   `docs/RELEASE_REGISTRY.md`; storage = `docs/storage.md`; budget = "Budget" below (read it with
   `standalone/budget.py`); the three repositories = `docs/ECOSYSTEM.md`; how to run = `docs/STANDALONE.md`;
   independent reviews and their dispositions = `reviews/20261212_nc1/review/RECONCILIATION.md`.
4. Workflow: Codex Remote on the development machine, Neon through `agy` locally, SSH to both workers. No agent runs
   on the workers.

## Running (verify before acting: `python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json` on each worker)
| worker | chain (in order) | expected end |
|---|---|---|
| 1 | A-only (DONE: A acquired, 110 of 150) → its readouts → A→B → C_A → A→J → A→B with the encoder frozen → export parity of the release candidate | about 15:45 UTC |
| 2 | B-only (trained) → B→A → generations → C_B → swap seeds 2 / 3 → modifier strength 0.65 / 0.80 on seed 2 → swap seeds 1 / 2 → A→replay only | about 16:15 UTC |
Generations made on worker 2 are scored and decoded on worker 1: copy `~/upb-runtime/exp/nc1/<ARM>/gen_*` there, then
`bash experiments/nc1/analyze.sh TAG ARM...` in tmux (CPU). Tables land in `~/upb-runtime/exp/nc1/tables/`.
When an arm's readouts are in the repository: `experiments/nc1/run.sh retain ARM` (snapshot + FLAC).
**To do when the chains end**: analysis of every arm by the rules of `docs/NEXT_CYCLE.md` (identity by the
one-against-the-rest rule, `~/upb-runtime/exp/nc1/calib2/`), readout section 28, `FINDINGS.md`, retain the arms,
install the ledger (389 findings) on both workers, remove the two CPU equivalence runs on worker 2
(`runs/ACQ3-R5EQ-M2-V4`, `-V5`: 7 GiB, by the manual allowlist procedure).

## Next experimental decisions (proposed, in order; nothing here is launched)
1. Corrected twin term (detach the plain twin's branch, anchor it to the parent): new trainer revision, smoke,
   review, stage; then one seen arm read on the q panel (ledger D12-16; 0.43 GPU-hours).
2. Codec (copy-synthesis) condition for the identity rules; direction of the modifier across seeds (CPU).
3. Retention recipe chosen from NC1's outcome: small rehearsal / function-space anchoring to the first stage.
4. The product evaluations of `docs/MODEL_CAPABILITY.md` section 6 (matched panel with Mixed23 and generation 0,
   speaker similarity, listening pack, speed and long utterances, loader).
5. Owner decisions: the weight-merging diagnostic (not run: standing instruction); pushing the documentation
   branches `docs/ecosystem` of STIT and mynah-s2s (committed locally, not pushed); approval of any release.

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

## Science (details: readout sections 8-27; report `reviews/20261211_morning/report/`)
- ESTABLISHED: modifier MARKING of held-out emphatic sibilants by the hybrid design (three seeds, two parents for
  zˤ), with a causal account. Evaluator: identity rules calibrated on real speech, speaker-disjoint, one against the
  rest (q, z).
- NOT a realised phoneme: with the base required, held-out zˤ is 94 / 30 / 67 of 150 over three seeds against flat
  8 / 31 / 18 (real 132): one seed of three at the flat level; that seed's zˤ has lost its sibilant frication.
- q: the held-out arm is k; the SEEN arm's q is a partial acquisition (judged q in 0.35 of the tokens; real 0.97).
- The twin-margin term can be met by damaging the plain twin (code reading; plain k and h change in the seen arm).
- INCONCLUSIVE: relational parents on marking; with the base required the bounded one loses it. OPEN: retention
  after a second acquisition (cycle NC1 running), stopping, other voices.
- As a TTS model: the anchor is at the recogniser's real-speech floor on cs en it sw, weakly evaluated on hi xh yo,
  yo stopping fails; nothing is released from generation 1 (`docs/MODEL_CAPABILITY.md`).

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
68.99 of 80 GPU-hours by the guard at the launch of cycle NC1 (12:26 UTC: measured use + its 0.5 h margin). The
cycle as queued uses about 7 more; **about 4 will remain**. Read the current figure with `standalone/budget.py`.
No public model upload without the owner's approval of the exact files.

## Storage (measured 12:11 UTC)
Free: machine 1 **991.5 GiB**, machine 2 **1,136.1 GiB** (118.6 / 290.1 at the start of 2026-12-12). Thresholds:
healthy ≥ 1 TiB, preferred 1.5 TiB — machine 1 is 32.5 GiB under the healthy line. Evidence of every removal:
`reviews/20261212_storage/operations/`.

## Blockers and open points (in order of weight)
1. Machine 2 now runs gated trainings (revision 5 deployed and checked there on 2026-12-12, ledger D12-13). Panel
   scoring and decoding stay on machine 1 (scorer identity, ledger OWN-41).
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
389 findings in the repository (series D12-01 … D12-16 are today's); the workers hold the 386-finding build until
the chains end (installing a ledger changes its hash; running entries make their own gate at start).
`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`; triage of open ones: `reviews/20261211_afternoon/LEDGER_TRIAGE.md`.
