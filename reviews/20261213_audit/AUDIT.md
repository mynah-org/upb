# Operational integrity audit of the experiments of 13 December (first pass, 08:19-08:25 UTC; nothing was interrupted)

Evidence is read from the ARTEFACTS on the workers, not from queue statuses or DONE markers. Tools (read-only, CPU):
`experiments/nc1/audit_entries.py` (every queue entry since 06:50 UTC against what it left on disk),
`experiments/nc1/audit_pairs.py` (every raw / EMA pair being collected), `experiments/nc1/audit_pending_outputs.py`
(the reuse path: does a pending entry's output already exist). Raw outputs: `entries_worker*_0819.json`,
`pairs_worker*_0822.json` (home paths replaced). Classes: VERIFIED / FAILED / REUSED / INCOMPLETE / UNVERIFIED.

## 1. Every entry that completed since 06:53 UTC (43 of 124 queued; the rest was pending or running)
| class | worker 1 | worker 2 | what |
|---|---|---|---|
| VERIFIED | 20 | 23 | 2 smokes, 41 generations (4 of them with scoring inside the entry) |
| FAILED | 0 | 0 | — |
| REUSED | 0 | 0 | — |
| UNVERIFIED | 0 | 0 | — |
| INCOMPLETE | 39 | 42 | pending or running at the time of the pass (one generation and one training running) |

What VERIFIED means for a generation (all 41): the directory's `results.json` was written INSIDE the entry's own
start-finish window (so nothing was reused); the evaluator's status is COMPLETE and every contract check PASS; the
checkpoint path it recorded is the one given and the file's SHA-256 NOW equals the recorded one (ten distinct
checkpoints hashed); the weights it recorded are the weights asked (raw for the five anchor-raw entries, EMA for
36); the launcher's panel hash equals the panel file's hash now; the records are exactly the panel's sentences
(0 missing, 0 foreign; 146 / 58 / 100 / 407, 188 for the parent-language panel); every record has a non-empty
audio file; the inference configuration is the standard one (guidance 2, temperature 0.3, stop threshold −1,
frame cap 240, seeds 11 or 11 + 29); the evaluator bundle's revision is the one given. No attempt was set aside
(`*.failed_*`: none). The queue itself marks every entry `artifact_state: UNVERIFIED` ("no expect spec"): it never
checked artefacts — this audit is the only check of them.
**Smokes** (one per worker, 06:53 UTC): 6 of 6 steps, status COMPLETE, 25.9 s and 26.2 s of trainer time (earlier
smokes of the same kind: 20-29 s), losses finite, weights removed after it (4.7 GiB each). Not unusually fast.
**Trainings**: NONE had completed at the time of the pass (`K0X` at step ~2,000 of 4,000). Every training of the
day is INCOMPLETE here and is audited by the same tool when it ends (steps, finite logs, checkpoint hashes against
their index files, gate file, elapsed against the queue window).

## 2. The reuse defect of the runner (a complete generation directory is reused if the recorded WEIGHTS match; the checkpoint is not compared)
- Completed entries: no reuse occurred (41 of 41 written inside their window, and each recorded checkpoint equals
  the one given, by path and by hash). VERIFIED.
- Pending entries: for none of the 69 pending entries with an output path does that path exist (33 + 36 checked
  at 08:24 UTC): the reuse branch cannot be taken by what is queued. VERIFIED at that time; the defect itself is
  still in the runner and is to be closed at an idle boundary.
- Nothing is quarantined: no result is ambiguous on checkpoint, weights, panel or configuration.

## 3. The raw / EMA pairs being collected (36 pairs present on a worker)
Both sides of a pair must name the SAME checkpoint hash, raw on one side and EMA on the other, the same inference
configuration, the same record set (sentence, seed, text, language), the same panel hash, and the same bytes of
the evaluator and of the encoder package.
| class | pairs | note |
|---|---|---|
| VERIFIED | 32 | worker 2: 22 of 22; worker 1: 10 |
| VERIFIED for the bytes the evaluator loads, with a CORRECTION | 3 | `K0` on the zˤ, sˤ, ħ panels: the raw side's bundle was built at a revision whose `upbn/acquire3.py` and `upbn/objective3.py` differ from the EMA side's. The pinned evaluator imports only `upbn.encoder`, `upbn.phonetics_v2`, `upbn.schema_v3` (read in its source), and those three are byte-identical at both revisions. **The statement in `reviews/20261213_ema/RECONCILIATION.md` that the package is "byte-identical at the seven revisions the raw partners recorded" was WRONG**: eight revisions were recorded, and the eighth (`9a2c9a4`, K0's three panels) differs in the two trainer files. The diff that showed it was on the screen and was not read. Corrected there. |
| INCOMPLETE | 1 | `K0` full q panel: its raw side was running |
The raw sides of the arms were generated on 12 December; the anchor's raw and EMA sides both today.

## 4. Time: estimates against measurements, and GPU activity
| | worker 1 | worker 2 |
|---|---|---|
| wall time of the completed entries | 1.35 h | 1.07 h |
| evaluator / trainer time inside them | 0.87 h | 0.99 h |
| estimates the budget guard was given | 3.18 h | 3.65 h |
- **The estimates are about three times the measured time** (a generation takes 1-6 minutes against estimates of
  6-15). The earlier statement "measured times run at about 60 % of the estimates" and the forecast "work in the
  queues until about 13:00 UTC" were WRONG: at the measured rates both queues empty at about 11:00 UTC. The next
  reviewed chain must be queued before that, not in the afternoon.
- **GPU idle inside entries, worker 1, 06:54-07:31 UTC**: the four entries that scored on the CPU inside the
  queue entry (`read`) took 2,249 s of which 707 s were generation: about 26 minutes with the GPU idle while the
  queue was "running". Found at 07:27 and removed for the pending entries (step `gen`); these four had run.
- Entries follow each other with 1 s gaps on both workers since 06:53 UTC; inside a generation entry about 90 %
  of the wall time is the evaluator's own measured time (the rest is loading).
- **Utilisation over time was NOT recorded before 08:21 UTC** (no sampler existed; the only running `nvidia-smi`
  wrote to a terminal). For 06:53-08:21 the statements above are from timestamps of artefacts, not from the GPU:
  UNVERIFIED as utilisation. Since 08:21 a sampler writes one line every 30 s on each worker
  (`~/upb-runtime/audit/gpu_util.csv`, tmux `upb-gpu-sampler`): first lines 72-73 % (generation) and 94-96 % (training).
- The run identifiers' time stamps carry a `Z` but are LOCAL time (one hour ahead of the entries' own
  `started_at`, which is UTC): a labelling defect of the worker, harmless and misleading; the audit uses `started_at`.

## 5. The feature-vector equality of the trainer branch (`trainer-rev7`, `475543f`; NOT used by any run)
- Effective holdout contract on the data in use: for the four exclusions the campaign has used, the new rule and
  revision 6 remove the SAME rows, row for row (0 of 9,793 differ in each). VERIFIED.
- Collisions: over the real inventories — Kabyle training rows (67 distinct segments, 217,806 tokens), the replay
  pool (158; 707,650), the French dose (56; 83,279) — NO two segments that differ by more than length share an
  identity under the flat or the structured featuriser, and no token is unreadable. VERIFIED on these corpora:
  nothing is silently merged there.
- In general (spellings these corpora do not hold): UNVERIFIED and not ready. The review of the rewrite
  (`reviews/20261213_rev7/`, last pass) found leaks for tokens with two different length marks at once, a tied
  geminate that carries its modifier once, and items it should refuse. The branch stays pinned to no stage.
  Every run of today uses the revision-6 exclusion, audited by parsed segments for block C1.

## 6. What this pass did NOT verify
Audio content (no listening, no recogniser in the audit); the scoring outputs (they are made by the readout
chains after the generations and are audited when they exist); GPU utilisation before 08:21 UTC; any training.
