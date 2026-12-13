# Operational integrity audit of the experiments of 13 December (passes at 08:19, 08:34, 08:41 and 08:52 UTC; nothing was interrupted)

**Read section 9 first**: it is the last pass, after a second adversarial review, and it separates four things
that the earlier sections sometimes ran together — artefact integrity, generation provenance, evaluation
completeness, scientific validity. Sections 1-8 are kept as written at their times (each is a snapshot).

Evidence is read from the ARTEFACTS on the workers, not from queue statuses or DONE markers. Tools (read-only, CPU):
`experiments/nc1/audit_entries.py`, `audit_pairs.py`, `audit_pending_outputs.py`. Raw outputs here: first pass
`entries_worker*_0819.json`, `pairs_worker*_0822.json`; second pass, with the stronger checks,
`entries_worker*_0834.json`, `pairs_worker*_0832.json`, `pending_worker*_0832.txt` (home paths replaced).
**The first pass was reviewed adversarially** (`PROMPT_MUSE.md`, `MUSE_ADVERSARIAL.md`: an independent reviewer in
an enforced read-only workspace recomputed it from the JSON). It found the tool weaker than the text claimed, one
wrong number and several conclusions wider than their evidence. Section 7 lists what changed. Every class below
is the SECOND pass, and each says what it covers — "VERIFIED" never means more than the checks named beside it.

## 1. Every entry that completed since 06:53 UTC (45 at 08:34; 83 pending or running)
| class | worker 1 | worker 2 | what |
|---|---|---|---|
| VERIFIED (scope below) | 22 | 23 | 2 smokes, 43 generations (4 of them scored inside the entry) |
| FAILED / REUSED / UNVERIFIED | 0 | 0 | — |
| INCOMPLETE | 37 | 46 | pending or running |

**A generation is VERIFIED here when all of these hold** (43 of 43): the command the worker DISPATCHED (its own
run record) equals the queue's command; `results.json` AND every audio file were written inside the entry's own
start-finish window; the evaluator's status is COMPLETE with every contract check PASS; the evaluator's bytes are
the pinned ones; the checkpoint it recorded is the path given, the file's SHA-256 now equals the recorded one,
and its recorded step is the step in the file name; the recorded weights are the weights asked; the panel hash
recorded by the EVALUATOR and by the launcher both equal the panel file's hash now, and the panel path is the one
given; no sentence-and-seed occurs twice; for the Kabyle panels the records are exactly the panel's sentences
(146 / 58 / 100 / 407; 0 missing, 0 foreign, texts equal); for the parent-language panel every record is a row of
the panel with its text, every chosen sentence has both seeds and the count is the evaluator's own (94 sentences,
188 records); every record has a non-empty audio file; the inference configuration is the standard one; the
bundle revision is the one given. Eight distinct checkpoints were hashed (3 on worker 1, 5 on worker 2).
**What that does NOT prove:** that the audio says what was asked (no recogniser, no listening in the audit); that
the checkpoint at the path was the intended one before the evaluator read it (the hash is compared with the hash
at load, and for the arms with the training's own index — not with an independent record of intent); the
evaluator's self-reported contract checks are trusted, not recomputed.
**Smokes** (06:53 UTC, one per worker): 6 of 6 steps, COMPLETE, trainer time 25.9 s and 26.2 s (earlier smokes:
20-29 s), recorded options equal the command's with the smoke's own row bounds, parent hash equal to the anchor's,
losses finite and — first and last — identical on the two machines, weights removed. They have no specification
file in the repository (written on the workers): recorded as such.
**Trainings: none had completed.** INCOMPLETE. The tool now ASSERTS for a training: status and steps, recorded
options against the command (seed, exclusion, row caps, twin weight, rates, parent weights), parent hash against
the parent file, every log value finite, last logged step, every checkpoint present, written inside the window
and equal to its index, the gate file written inside the window with the stage asked. It is run when each ends.

## 2. The reuse defect of the runner (a complete generation directory is reused when the recorded WEIGHTS match; the checkpoint is not compared)
- Completed entries: every result and every audio file was written inside its own window, with the checkpoint
  given. No reuse occurred. VERIFIED for the 43.
- Pending entries: none of the 71 pending entries with an output path had that path at 08:32 UTC, and an
  independent search of the specifications found no two entries with the same (arm, panel) target on a worker.
  This is a SNAPSHOT: it does not cover a retry after a failure (a `read` that fails in scoring leaves a complete
  directory that a retry would reuse without comparing the checkpoint), nor a directory made by hand. So: no
  reuse can come from the queue as it stands; the defect is OPEN and each completed entry is re-audited, which
  is what detects a reuse (class REUSED) if one happens.
- Nothing is quarantined: no completed result is ambiguous on checkpoint, weights, panel or configuration.

## 3. The raw / EMA pairs being collected (37 pairs present on a worker at 08:32)
Both sides must name the same checkpoint hash (raw on one side, EMA on the other), the same inference
configuration, the same records (sentence, seed, text, language, condition; none twice), the same panel hash AS
RECORDED BY THE EVALUATOR, the same foundation-model hashes, and the same **sources the evaluator itself declares
it loaded** (its contract lists and hashes them: the evaluator, the encoder package's three files, the serving
bridge, the runtime batch code). A field missing on a side fails the pair (the first version let two missing
fields compare equal).
| class | pairs |
|---|---|
| VERIFIED (recorded equality of all of the above) | 37: worker 1 15, worker 2 22 |
| of which with a NOTE | 3: `K0` on the zˤ, sˤ, ħ panels — two files of the bundle DIRECTORY differ between the sides (`acquire3.py`, `objective3.py`, trainer files); they are not among the evaluator's declared sources, which are equal |
Not covered: audio content; that the raw sides of 12 December were generated locally rather than copied (no
side is a fetched copy by the transfer records; the raw sides' own windows were not re-audited).
**Scoring path, checked (08:40 UTC):** the raw sides of the arms were scored on 12 December inside their generation
entry, the EMA sides are scored today by the collection chain. One raw panel of 12 December (`K0`, sˤ panel, 58
generations) was copied aside and scored again with today's checkout: 856 of 856 token records identical (every
field but the file path), probe summary identical. The two scoring times give the same output on the same audio:
VERIFIED for that panel; the other raw panels use the same scorer bytes (hash-checked on every call).
**Correction of an earlier statement** (`reviews/20261213_ema/RECONCILIATION.md`, corrected there): "the package
is byte-identical at the seven revisions the raw partners recorded" was wrong. The pairs' evidence holds NINE
revision strings on the raw side; at one of them (`9a2c9a4`, K0's three panels) two trainer files of the bundle
directory differ from the EMA side's bundle ("seven" was the number checked by hand that morning, not the number
of revisions in use).
was on the screen and was not read.

## 4. Time: estimates against measurements, and GPU activity
| step kind (second pass) | entries | wall | evaluator / trainer time | estimate | estimate / wall |
|---|---|---|---|---|---|
| generation (`gen`) | 31 | 5,243 s | 4,873 s | 18,936 s | 3.4-3.75 |
| parent-language panel | 8 | 1,886 s | 1,793 s | 4,320 s | 2.3 |
| generation with scoring inside (`read`) | 4 | 2,249 s | 707 s | 2,412 s | 1.07 |
| smoke | 2 | 100 s | 52 s | 360 s | 3.6 |
| training | 0 completed | — | — | — | the one running (`K0X`, 4,000 steps) was at about half after 21 minutes: at its estimate, not faster |
- The estimate is the reservation the budget guard adds for the NEXT stage only; it is not summed over the queue.
  Its excess per decision is a few minutes: near the ceiling it could refuse a stage that fits.
- **Wrong earlier statements**: "measured times run at about 60 % of the estimates" and "work in the queues
  until about 13:00 UTC". Generations take a third to a half of their estimate; trainings take about their
  estimate. A rough per-kind sum puts the end of both queues between 10:30 and 11:15 UTC — a FORECAST, not a
  measurement. The next reviewed chain must be queued before that.
- **GPU idle inside entries, worker 1, 06:54-07:31 UTC**: the four `read` entries took 2,249 s of which 707 s
  were generation — about 26 minutes with the GPU idle while the queue showed "running" (the guard also counted
  them as GPU time). Removed for the pending entries at 07:30; these four had run.
- No two entries overlap on a worker; consecutive entries are about 1 s apart since 06:53 UTC; 0.69-1.09 s of
  evaluator time per generated record on the Kabyle panels, 1.05-1.38 s on the parent-language panel: no entry is
  implausibly fast.
- **Utilisation over time was not recorded before 08:21 UTC** (no sampler existed). For 06:53-08:21 everything
  above comes from artefact time stamps: UNVERIFIED as GPU utilisation. Since 08:21 a sampler writes a line every
  30 s on each worker (`~/upb-runtime/audit/gpu_util.csv`; tmux `upb-gpu-sampler`).
- The run identifiers' time stamps carry a `Z` but are local time (one hour ahead of the entries' `started_at`,
  which is UTC). The audit uses `started_at` and file times.
- Dependencies: a dependent entry starts when its dependency's ENTRY passed; the queue does not check artefacts
  (`artifact_state: UNVERIFIED` on every entry). The three weight-mix generations do not depend on an entry at
  all (their files were derived by hand): the audit checks each derived file's own record against the source's hash.

## 5. The feature-vector equality of the trainer branch (`trainer-rev7`, `475543f`; NOT used by any run)
What was run (on worker 1, from an export of the branch; the outputs are in the session, not in files — so this
section is ASSERTED WITH THE METHOD STATED, not evidenced by an artefact here; `reviews/20261213_rev7/` holds the
reviews):
- Holdout contract on the Kabyle training rows: for the four exclusions the campaign has used ({zˤ, sˤ};
  {q, ħ, ʕ}; the five pharyngealised consonants; {ħ, ʕ}) the new rule and revision 6 gave the same decision for
  every one of the 9,793 rows.
- Collisions among the DISTINCT SEGMENTS that occur (each read in isolation, as the rule reads a token): Kabyle
  rows 67 segments, replay pool 158, French dose 56 — no two segments that differ by more than their length
  share an identity under either featuriser (segments differing only in length share a core BY DESIGN: the item
  says which lengths it excludes), and no token is unreadable.
- Not shown, and known not to hold in general: spellings these corpora do not contain. The last review of the
  rewrite found leaks for a token with two different length marks, for a tied geminate that carries its modifier
  once, and items that should be refused. **The branch is not ready and is pinned to no stage.** The runs of
  today use the revision-6 exclusion; for block C1 it was audited by parsed segments BEFORE queueing (its
  trainings had not run at the time of this audit).

## 6. What these passes did not verify
Audio content; the scoring outputs (made later by the readout chains: audited when they exist); GPU utilisation
before 08:21 UTC; any training; the raw sides' own generation windows of 12 December; the evaluator's
self-reported checks.

## 7. What the adversarial review changed
| its finding | class | done |
|---|---|---|
| "ten distinct checkpoints" — the evidence has eight | EVIDENCE CONTRADICTED THE AUDIT | corrected |
| the parent-language entries were not checked against their panel at all | CONFIRMED DEFECT OF THE AUDIT | checked now (rows of the panel, both seeds, the evaluator's own count) |
| checks that could pass on missing fields (pairs: two missing values equal; no provenance; panel line absent) | CONFIRMED | a missing field fails; the evaluator's own panel hash and declared sources are compared |
| freshness by one file's time only; dispatch command not compared; evaluator bytes not asserted; checkpoint step, duplicates, the `read` scoring recorded but not asserted | CONFIRMED | every audio file's time, the dispatched command, the pinned evaluator hash, step, duplicates and scoring are asserted |
| the smoke directory and the gate file were picked by name order | CONFIRMED | picked by the entry's window |
| "the reuse branch cannot be taken" inferred from a snapshot | CONFIRMED | restated as a snapshot with what it does not cover |
| three pairs called verified on "the bytes the evaluator loads" without the evaluator's import list in evidence | CONFIRMED | replaced by the evaluator's own declared and hashed sources |
| "about three times" mixed step kinds and denominators; the forecast applied generation ratios to trainings | CONFIRMED | per-kind table; forecast labelled as such |
| section 5 wider than its evidence | CONFIRMED | restated with scope; no artefact |
| trainings "audited by the same tool" although the tool asserted little | CONFIRMED | assertions added before any training ended |
| not done: audio hash against a generation journal (the evaluator records none), foundation-model re-hash, an independent recomputation of the evaluator's contract | GAP, open | listed in section 6 |

## 8. Addendum, 08:41 UTC: the first training that completed
`SA-n2-K0X-TRAIN` (worker 2), audited from its artefacts by the same tool after it ended: VERIFIED. Window
07:58:20-08:40:02 UTC (2,502 s; trainer's own time 2,359 s; estimate 2,880 s); status COMPLETE, 4,000 of 4,000
steps; the recorded options equal the command's; the parent's hash equals the anchor file's; progress log 17
lines to step 4,000 and telemetry 90 lines to step 4,000 with no non-finite value; loss 0.289 at step 1, 0.240
at the last logged step; the three checkpoints asked (2,000 / 3,000 / 4,000) present, each written inside the
window and equal to its index file's hash; gate file of stage `R6P`, COMPLETE, written inside the window. At
the same pass: 48 completed entries VERIFIED on the two workers, 39 raw / EMA pairs VERIFIED, nothing failed or
reused. GPU samples since 08:21: worker 1 mean 70 % (1 of 43 samples under 10 %), worker 2 mean 90.5 % (0 of 44).

## 9. Last pass (08:52 UTC) after the second adversarial review, and what each level does and does not establish
Review: `PROMPT_MUSE_SECOND.md`, `MUSE_SECOND.md` (it recomputed sections 1-8 from the JSON: counts, the eight
checkpoints, the time table and the training of section 8 recompute; it found one check named but not enforced,
three statements without an artefact in this directory, a wrong count of revisions, and a class that could not
occur). Evidence of this pass: `entries_worker*_third.json`, `pairs_worker*_third.json`, `gpu_util_worker*.csv`
(every sample since 08:21 UTC), `rescore_K0_sx.txt`. Negative controls: `tests/test_nc1_audit_entries.py` (9 tests).
**Result of the pass: 50 completed entries VERIFIED (worker 1: 26, worker 2: 24 — two smokes, one training, 47
generations), 49 raw / EMA pairs VERIFIED by recorded equality (27 + 22), 0 FAILED, 0 REUSED, 0 UNVERIFIED; 96
entries pending or running.**
| finding of the review | class | done |
|---|---|---|
| the dispatched command was stored, not enforced: an entry could be VERIFIED without it | CONFIRMED DEFECT | part of the class now: another command fails the entry, no dispatch record leaves it UNVERIFIED |
| REUSED could never be returned (stale audio made the entry FAILED first) | CONFIRMED DEFECT | results and every audio file older than the entry = REUSED; a mixture = FAILED; control added |
| a Kabyle panel with a sentence missing was only noted | CONFIRMED DEFECT | a missing sentence fails the entry; control changed |
| a generation's checkpoint was never compared with the index its training wrote | CONFIRMED GAP | compared whenever the index sits beside the checkpoint; control added |
| no control for trainings and smokes; the smoke correction untested | CONFIRMED GAP | controls added: wrong seed, twin weight, exclusion, row caps, rate, batch multiplier, a stopped run, a non-finite log value, a short log, a missing checkpoint, a wrong index, another parent, a missing parent, a wrong gate; a smoke with other row bounds than the runner's, or another seed, fails. **The "missing parent" control found a real defect: such a training was returned VERIFIED** (its "not re-checked" note was ignored); fixed — it is UNVERIFIED |
| the smoke correction | CONFIRMED RIGHT by the review | the recorded caps must equal the runner's own (200 / 70); it is not a waiver |
| statements without an artefact here: the pairs and GPU numbers of section 8, the re-scoring check | CONFIRMED | the files are in this directory now |
| "seven revisions" | CONFIRMED wrong | corrected in section 3 |
| sections 1, 4, 6 describe 08:34 and section 8 supersedes parts of them | CONFIRMED | stated at the top |
| still without a control: the pair tool, the derived-file checks, the main loop | GAP, open | not added today |

**The four levels, for the evidence of this pass.** Passing one does not establish the next.
| level | established | NOT established |
|---|---|---|
| **Artefact integrity** — files exist, hashes agree, written when they should have been | for all 47 generations and the training of the day: results and every audio file inside the entry's window, non-empty; checkpoint and panel hashes now equal those recorded at generation; the evaluator is the pinned one; the training's checkpoints equal their index and were written in its window; logs finite | that a file time proves generation rather than a copy made inside the same window; the audio's content (the evaluator keeps no hash of what it wrote); the raw sides of 12 December as FILES now (only their records were compared) |
| **Generation provenance** — this checkpoint, these weights, this panel, this configuration | the evaluator's own record names the checkpoint given (path, hash, step, and the training's index), the weights asked, the panel given (path and hash), the standard configuration, the bundle revision; the worker dispatched the queue's command | that the file at the path was the INTENDED one before the evaluator read it, beyond its training's index; the truth of the evaluator's self-reported fields (trusted, not recomputed); the raw sides' own windows |
| **Evaluation completeness** — every intended item generated and scored, nothing dropped | generation: every sentence of every Kabyle panel has its record and audio, every chosen sentence of the parent-language panel has both seeds, no duplicates. Scoring: only the four entries that scored inside themselves, plus the one re-scored panel | the scoring of the other generations (made by the readout chains afterwards and audited when their tables exist); that the panels are the right panels for the question |
| **Scientific validity** — the numbers mean what a readout says | nothing, by this audit | everything: the audit does not listen, does not recognise, does not judge a rule or a prediction. A VERIFIED entry is an eligible INPUT to a readout, not a result |

**Still open after this pass**: the runner's reuse path (closed at an idle boundary); controls for the pair tool and
the derived-file checks; GPU utilisation before 08:21 UTC is not recoverable. No further review round is planned:
the tool is re-run before any table is quoted, and a result is used only if its entry is VERIFIED in that run.
