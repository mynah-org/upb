You are an independent adversarial auditor. READ ONLY; the workspace is an export of the repository at the commit
under review. An operational integrity audit of today's GPU executions was written from artefacts on two workers:
reviews/20261213_audit/AUDIT.md with its raw evidence entries_worker1_0819.json, entries_worker2_0819.json,
pairs_worker1_0822.json, pairs_worker2_0822.json, made by experiments/nc1/audit_entries.py, audit_pairs.py,
audit_pending_outputs.py. The runner is experiments/nc1/run.sh (+ standalone/run_generate.sh, run_train.sh,
queue_worker.py); the queue specifications are reviews/20261213_ema/specs, reviews/20261213_n2/specs,
reviews/20261213_trackc/specs. The pinned evaluator's later revision is scripts/eval_upb_native.py.
Do NOT trust the audit's conclusions: check them against the JSON evidence and the code. Most severe first, concrete:
1. Recompute from the JSON: counts per class and worker; for every completed generation whether checkpoint_given,
   checkpoint_recorded, checkpoint_sha256_recorded / _now, weights_asked / _recorded, panel hashes, records,
   bundle revision are consistent with the SPECIFICATION entry of the same id (arm, checkpoint, panel, revision,
   weights variable) — the audit compared artefacts with the queue command, not with the specification file: find
   any entry whose queue command differs from its specification, any specification entry absent from the evidence,
   any id in the evidence that no specification has. Check the time windows: overlapping entries on one worker,
   gaps, an entry whose results were written outside its window, implausible durations per record
   (evaluator_elapsed_s / records) across entries.
2. What the audit tool CANNOT see and therefore must not call VERIFIED: read audit_entries.py line by line —
   a check that can pass vacuously (missing field, empty list, `None == None`, a path that does not exist, the
   `preserve` panel, records of `gen-lang`, a `read` entry's scoring), mtime-based freshness (what else could
   write results.json inside the window; clock; the 2 s tolerance), hashing the checkpoint NOW rather than at
   generation time, the cached hash, exceptions turned into UNVERIFIED. Same for audit_pairs.py (e.g. its test of
   a fetched copy, the panel-hash comparison when the two sides use different panel paths, equal record sets).
3. The reuse defect in run.sh (`read|gen` skip generation when results.json exists): is the audit's claim
   "the reuse branch cannot be taken by what is queued" sound? Consider retries of a failed entry, the `.failed_*`
   move, `preserve` / `gen-lang` (no skip path), two entries writing the same directory within one specification
   or across specifications (search the specifications for duplicate (arm, panel) targets), the raw entry
   `K0-RAW-QX` writing into an existing raw arm, the strength-sweep arms and their `cleanup`.
4. The timing section: are the totals right; is "about three times" right per step kind; anything the estimates
   imply for the budget guard (over-reservation refusing work?) or for dependencies (a dependent entry starting
   before its dependency's artefact is complete).
5. Section 5 (feature-vector equality on a trainer branch): is "VERIFIED on these corpora" claimed more widely
   than the evidence described supports?
6. What is missing from an integrity audit of this kind that could hide a wrong result (name the concrete check).
Classify each point CONFIRMED DEFECT OF THE AUDIT / EVIDENCE CONTRADICTS THE AUDIT / GAP / NOTE. End with which of
the audit's VERIFIED statements you would downgrade, and to what. Brief; no praise.
