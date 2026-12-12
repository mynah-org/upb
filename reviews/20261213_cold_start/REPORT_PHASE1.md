# Cold-start phase 1 report

Date of observation: 2026-12-12 17:55 UTC on the workers; repository checkout date is the
2026-12-12/13 handover. This is a read-only audit. I did not queue, release, start, stop,
move, delete, or run a GPU job. The only file written by this session is this report.

Sources are cited as `path:line` where practical, and by section where line numbers would be
misleading. Worker observations are identified by the command and its timestamp.

## 1. Objective, tracks, and conclusions that are forbidden

UPB is trying to build one compact shared phonetic backbone that acquires capabilities from
real speech, retains them, composes identities and modifiers including unseen combinations, and
reuses them across languages and speakers, with one model and no extra inference-time module or
per-language model. Pocket TTS is only the present experimental foundation.
(`AGENTS.md:5-9`; the numbered formulation is also `docs/objectives.md:3-11`.)

The two separately judged tracks are:

- Track S, supervised model evolution: ordinary flow matching on new real speech plus balanced
  replay, measured data budgets, promotion gates, and one shared checkpoint promoted generation
  by generation. This is the usable-model line; a new loss, module, or adapter needs a matched
  comparison against the plain baseline. (`AGENTS.md:11-16`; `docs/SUPERVISED_TRACK.md:6-15`.)
- Track C, called Track R in some current planning text: compositionality and mechanisms—held-out
  composition, sequential acquisition, and causal interventions. Success in Track C is not a
  prerequisite for promoting a supervised improvement; Track C is re-tested on every promoted
  generation. (`AGENTS.md:17-22`; `PLAN.md:15-17`.)

Current evidence must not be read as demonstrating a universal or ten-language backbone, a
realised unseen phoneme, identity-preserving composition, core-lane composition, retention after
a second acquisition, cross-speaker access, reliable stopping after continuation, or a release.
The strongest composition result is calibrated modifier marking, not consonant identity; the
held-out q result is negative for the tested form. The project rules explicitly say that high
recall alone is not capability, modifier detection is not segment identity, a missing validated
cell is inconclusive, and a smaller donor-host gap caused by a worse donor is not voice
independence. (`AGENTS.md:44-55`; `FINDINGS.md:112-118,133-148`; `docs/GENEALOGY_AND_RELEASE_ROADMAP.md:82-101`.)

## 2. What is established, negative, inconclusive, and unsupported

“Established” below means measured within the named scope, not that every dependent evaluator is
fully authoritative. The phone-error scorer remains provisional as code (`docs/REVIEW_STATUS.md:15`).
“Unsupported” means the experiment has no valid decision cell/control; it is not a negative result.

### Established / measured

1. **Seen Kabyle acquisition is measured in the tested arms.** Seen q and the z-marked rate
   gained over matched replay-only controls, with the reported q and z differences and false
   alarms. This establishes the measured probe behaviour, not a canonical q phoneme.
   (`FINDINGS.md:6-14`.)
2. **Held-out emphatic modifier marking has a causal account in the calibrated marking probe.**
   Removing the pharyngeal feature or modifier lane removes the mark, and injecting the feature
   on plain z is sufficient for marking; the readout explicitly scopes this to modifier marking,
   not identity. (`FINDINGS.md:30-45`; `FINDINGS.md:112-118`.)
3. **The G1 inference export and standalone loader match the reference evaluator in their tested
   scope.** The export and loader each produced 12/12 identical items; the parity result is marked
   valid in the review status. (`releases/v0.2.0-preview.1/RELEASE.json:40,101-110`;
   `docs/REVIEW_STATUS.md:19`.)

### Negative, for the tested form only

1. **Held-out q was not composed.** It scored 0.05 against the parent’s 0.09 and the seen arm’s
   0.78, with the stated limits of one parent/seed and no matched flat q-holdout.
   (`FINDINGS.md:73-77`.)
2. **The symmetric utterance-level twin margin was negative for its tested form.** q recall was
   -0.33 relative to the one-way margin; this does not reject every possible contrast objective.
   (`FINDINGS.md:150-155`.)
3. **The tested cross-voice invariance term A3/A4 was negative for that implementation.** The
   underlying principle remains open; the recorded negative is for the gradient/host-prompt form
   tested. (`FINDINGS.md:150-155`.)

### Inconclusive

1. **Parent-language phone preservation is underpowered.** Preservation deltas are about
   -0.02 to +0.03 with intervals mostly containing zero; this is not evidence of equivalence or
   absence of regression. (`FINDINGS.md:157-159`; `docs/objectives.md:16`.)
2. **The “phonetically true cores are needed” parent-level result is inconclusive.** The free and
   bounded relational maps disagree: +0.08 [−0.01, 0.17] versus +0.37 [0.28, 0.47].
   (`FINDINGS.md:66-68`.)
3. **Access from other voices is inconclusive.** q marking appears at 0.61-0.79 with donor
   voices and 0.26-0.47 with host voices, but voice-shift probe validity and speaker similarity
   are not bounded. (`FINDINGS.md:140-143`; `docs/objectives.md:20`.)

### Unsupported / no valid verdict

1. **Capability B, the ħ contrast in the NC1 pilot, is unsupported.** Its never-trained control
   failed the written evaluator rule, so all B statements are labelled unsupported rather than
   “absent” or “acquired.” (`docs/NEXT_CYCLE.md:169-181`; `STATE.md:41-44`.)
2. **The seen q arm is not an established q identity.** The probe marks many tokens, but calibrated
   decoding found only 27 q tokens and mostly p/k; the q|k cell and place check need further
   calibration/listening. (`FINDINGS.md:87-90,98-103`; `docs/NEXT_CYCLE.md:51-64`.)
3. **G1 claims for hi, xh, and yo beyond the weak recogniser readout are unsupported by a
   calibrated evaluator.** Their real-speech floors are too high to certify them, and yo also has
   a stopping failure; the candidate manifest explicitly says they are weakly evaluated.
   (`docs/MODEL_CAPABILITY.md:31-34,48-55`; `releases/v0.2.0-preview.1/RELEASE.json:118`.)

## 3. Anchors, generations, public artifacts, and candidate blockers

The foundation is the public OSS English Pocket TTS 24-layer model. The current UPB-native
research anchors are:

- **W2-HYBRID**, G1, primary research anchor;
- **W2-HYBRID-P2**, independent alternative parent; and
- **W2-FLAT**, scientific control.

The registry records their 8,000-step checkpoints and states that they are research designations,
not releases. (`docs/MODEL_REGISTRY.md:7-25`.)

Generation 0 is the public `v0.1.0`: UPB encoders over the frozen Mixed23 backbone. The older
EU14, AFR7, and Mixed23 inference artifacts are also public legacy generations. UPB-native G1 is
`v0.2.x`; G2 is not started. No current UPB stable release exists, and no acquisition arm is an
anchor: each arm has only one acquisition and a regressed stop head. (`docs/RELEASE_REGISTRY.md:6-15`;
`docs/MODEL_REGISTRY.md:27-50`; `docs/RELEASE_POLICY.md:19-39`.)

`v0.2.0-preview.1` is the prepared G1 candidate, not public and not owner-approved. Its export,
loader, and parity are recorded, but publication is blocked by: owner listening; speaker
similarity; yo stopping or an explicit unsupported-language treatment; xh/data, weights, and
consented example-voice licensing; and the owner’s approval of the exact hashed files.
(`releases/v0.2.0-preview.1/RELEASE.json:94-116`; `releases/v0.2.0-preview.1/DATA_LICENCES.md:33-34`.)

The larger research candidate is also blocked by consolidation, retention, identity-preserving
composition, core-lane composition, stopping, cross-speaker behaviour, coverage, listening, and
runtime compatibility. (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md:82-101`.)

## 4. What is running or queued on the workers, and differences from STATE.md

I ran the prescribed queue command on both workers at 2026-12-12 17:55 UTC:

`python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json`

The active and pending entries were:

| worker | RUNNING | PENDING immediately behind it |
|---|---|---|
| 1 (`dgx`) | `SA-nc1-FP1-TRAIN` (started 17:42) | `FP1-GEN-FR1000`, `FP1-GEN-FR0500`, `FP1-PRESERVE`; then `FR3-TRAIN` plus its two French generations and preservation; then `FR1b-TRAIN` plus its two generations and preservation; then `FP1b-TRAIN` plus its two generations and preservation |
| 2 (`dgx2`) | `SA-nc1-K0s-TRAIN` (started 17:45) | `K0s-GEN-ZX`, `K0s-GEN-SX`, `K0s-GEN-HX`, `K0s-PRESERVE` |

All other entries shown by qstat were already PASS, FAILED, or BLOCKED historical attempts,
not current work. Worker 1’s preceding FS0 and FR1 chains are complete. Worker 2’s B6d/B6
revision-6 screen, B-only q generation, second-seed K0b training/readouts, and their listed
diagnostics are complete; the live queue has moved on to K0s.

Differences from `STATE.md` are:

1. `STATE.md:3` says both workers are running queued work, which is still true, and its worker-1
   chain (`STATE.md:23-31`) agrees with the live FP1 position and the named French successors.
2. The worker-2 state row (`STATE.md:23-27`) still describes the revision-6 B6d/B6 stage as the
   active chain. Live qstat shows that chain completed and worker 2 now runs K0s, after K0b. K0b
   and K0s are not named in that state row.
3. `STATE.md` is timestamped 16:45 UTC; live qstat is 17:55 UTC. The transition above occurred
   after the state update.
4. `STATE.md:32-34` says K0, A→J, ABE0, seed 2, and the merge arms are “not yet read.” Their
   queue entries are now completed, but completion is not the same as a human/CPU readout being
   read and incorporated. I therefore treat this as an operational difference, not proof that
   the state’s “not yet read” sentence is false.

The worker CPU tmux sessions mentioned in `STATE.md:28-31` were not independently inspected;
the required queue-status check only establishes the queue work above.

## 5. GPU budget

I sourced the standalone environment and ran the repository’s budget reader on each worker:

`source ~/upb/standalone/env.sh; python3 ~/upb/standalone/budget.py 0 /tmp/cold_start_budget.json`

Both workers returned the same snapshot at `2026-12-12T17:55:26Z`:

| ceiling | used | remaining | peer margin reported |
|---:|---:|---:|---:|
| 140.000 GPU-h | 79.031 GPU-h | 60.969 GPU-h | 0.5 h |

The owner authorisation in the output is the evening 2026-12-12 extension to a cumulative
140-hour maximum, with indicative 30 Track S / 24 Track R / 6 reserve. This agrees with
`STATE.md:61-62` on the ceiling but not its earlier 16:35 reading: STATE says 76.5 used and
63.5 remaining, so live use increased by 2.531 GPU-hours.

The older `PLAN.md:20-23` repeats the 140-hour ceiling but its historical NC1 subsection
(`PLAN.md:69-70`) still says 68.97 of 80 used and 11.0 remaining. `docs/NEXT_CYCLE.md:89-94`,
`docs/STANDALONE.md:76-82`, and `docs/dgx.md:25-30` also contain the earlier 80-hour/NC1
description. Those are stale relative to the current budget reader and state.

## 6. UPB, STIT, and mynah-s2s boundaries

- **UPB** owns representations, encoders, trainers/objectives, acquisition/composition/preservation
  research, checkpoint compatibility, experiments, manifests, scientific gates, and versioned
  research/release artifacts.
- **STIT** owns reusable, model-agnostic speech analysis: calibration, identity/modifier and
  acoustic measurements, dataset integrity, coverage and selection, completion/EOS diagnostics,
  and regression tooling.
- **mynah-s2s** owns runtime integration, streaming/serving, performance, and duplex speech-to-
  speech behavior.
  (`docs/ECOSYSTEM.md:7-24`; `docs/boundaries.md:5-12`.)

A measurement that is reusable across models or languages goes to STIT first, with fixtures, a
real-speech calibration record, negative controls, and a regression case. UPB then pins the STIT
commit, reruns affected readouts, and appends the new verdicts beside the old ones.
(`docs/ECOSYSTEM.md:26-30,34-44,51-62`; `docs/evaluation.md:19-21`.)

A model reaches the runtime only through a published release: inference export, model card,
reproducible inference example, and IPA/input contract. The runtime does not read UPB’s training
tree. G0 has that public path; G1 has a verified UPB standalone loader but no mynah-s2s runtime
integration yet. (`docs/ECOSYSTEM.md:26-32`; `docs/RELEASE_POLICY.md:62-69`.)

## 7. Prepared bounded experiment (not launched)

### Selection and status

The next unstarted plan item that is both explicit and below 0.5 GPU-hours is **X2**, the
cold-start end-to-end handover: smoke, a gated 12-step training, readout, and retention, listed
at 0.1 GPU-hours in `PLAN.md:37-38`. K0 is already trained/read in the live queue, K0s is
running, and the next conditional Track R stage R2 is estimated at 0.8 GPU-hours
(`PLAN.md:27-35`; live qstat above). I would target worker 1 after its current queue is empty;
I would not append this entry now because worker 1 and worker 2 both have active/pending work.

This is a provider/standalone execution-contract experiment, not evidence that a 12-step arm
acquired a capability. Its hypothesis is: “the current checkout, revision-6 gate, standalone
launcher, pinned evaluator/probe, and retention path complete one bounded acquisition from the
immutable W2-HYBRID anchor.” A scientific capability result is explicitly **INCONCLUSIVE** at
12 steps; the output is diagnostic only.

### Exact cycle-runner specification

The following is the JSON consumed by `experiments/nc1/entries.py`. `<WORKER_HOME>` is a deliberate
non-personal placeholder for the target worker’s home directory; it must be replaced with the
literal machine-local home path when the command is actually prepared. The spec uses the same
parent and Kabyle panel paths as the already observed worker entries.

```json
{
  "tag": "cold13-x2",
  "hypothesis": "Bounded standalone cold-start contract: revision-6 gated training, pinned Kabyle readout, and verified retention complete from W2-HYBRID.",
  "entries": [
    {
      "id": "SMOKE",
      "step": "smoke",
      "gpu_h": 0.05,
      "timeout_s": 1800,
      "args": [
        "COLD13",
        "<WORKER_HOME>/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
        "--scope", "joint", "--max-donor-rows", "3000", "--max-replay-rows", "3000",
        "--flow-batch-multiplier", "4", "--seed", "20261213", "--twin-weight", "0",
        "--parent-weights", "ema"
      ]
    },
    {
      "id": "TRAIN",
      "step": "train",
      "env": {"UPB_GATE_STAGE": "R6P"},
      "gpu_h": 0.10,
      "timeout_s": 3600,
      "depends": ["SMOKE"],
      "args": [
        "COLD13",
        "<WORKER_HOME>/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
        "--scope", "joint", "--max-donor-rows", "3000", "--max-replay-rows", "3000",
        "--flow-batch-multiplier", "4", "--seed", "20261213", "--twin-weight", "0",
        "--parent-weights", "ema", "--steps", "12", "--eval-every", "6", "--warmup", "2"
      ]
    },
    {
      "id": "READ",
      "step": "read",
      "gpu_h": 0.15,
      "timeout_s": 3600,
      "depends": ["TRAIN"],
      "args": [
        "COLD13",
        "<WORKER_HOME>/upb-runtime/exp/nc1/COLD13/train/checkpoint_000012.pt",
        "zx",
        "<WORKER_HOME>/upb-runtime/exp/nc1/panels/kab_zx2.jsonl"
      ]
    },
    {
      "id": "RETAIN",
      "step": "retain",
      "gpu_h": 0.0,
      "timeout_s": 1800,
      "depends": ["READ"],
      "args": ["COLD13"]
    }
  ]
}
```

The estimates sum to 0.30 GPU-hours; retention is CPU/I/O. The 12-step training is above the
fixed 10-step smoke cap, so it must ask for **R6P**, not NC1: the current checkout is revision 6,
the ledger maps R6P to r6, and the current v6 source digest was observed on both workers as
`922655d9…4055`. `STATE.md:55-60` and the ledger stage map (`AUDIT_LEDGER.json` top-level
`stage_revision`) provide this binding. Asking for NC1 would use the stale revision-5 binding and
should be refused.

### Commands that would add it (not executed)

After the checks below, on the selected worker and only when its existing lane is idle:

```sh
cd ~/upb
python3 experiments/nc1/entries.py /tmp/cold13-x2.json > /tmp/cold13-x2.entries.json
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < /tmp/cold13-x2.entries.json
```

The generated command uses `experiments/nc1/run.sh`, which in turn invokes the standalone
launchers. `train` creates a fresh R6P ledger gate; it is not valid to hand-write or reuse an old
NC1 gate. The generated `read` step uses the pinned evaluator and then the pinned Kabyle probe
scorer. (`experiments/nc1/entries.py:1-29`; `experiments/nc1/run.sh:29-48`;
`docs/STANDALONE.md:18-38,75-103`.)

### Scoring, verdict, and retention

The readout would retain the existing evaluator contract, target recall, plain-twin false alarm,
alignment/scored-token coverage, and missing-token bounds. The measurement is zˤ|z marking on
`kab_zx2`; it is not a base-identity verdict. (`docs/evaluation.md:3-11`.)

The execution verdict is PASS only if all four queue result files are `COMPLETE`, the smoke
checkpoint exists, the training has checkpoint 12 plus its source/gate/budget records, the read
has evaluator and probe/token outputs, and retention writes `retention.json` with an equality
proof. Any failed step is FAILED; no failure is converted into zero capability. The scientific
verdict is INCONCLUSIVE regardless of the 12-step score because X2 has no pre-registered
capability threshold and the run is intentionally a path smoke. I would not send `COLD13` to
`experiments/nc1/verdicts.py`: that plan is the NC1 A/B capability plan and requires a calibrated
joint or margin cell (`experiments/nc1/verdicts.py:1-20,58-131`).

After the readout, `experiments/nc1/run.sh retain COLD13` is the canonical retention action. It
would create and verify `snapshot_000012.pt`, write `retention.json` containing both the original
checkpoint hash and the derived snapshot hash, and only then remove the full short-arm checkpoint
if no queue entry names it. Generated audio is converted to verified FLAC. The original anchor is
never touched. (`standalone/retain.py:1-15,44-78`; `docs/STANDALONE.md:99-110`.)

### Checks before queueing

I would require all of the following, in this order:

1. Re-run `git status --short`, `git diff --name-only`, and `git log -5`; resolve the currently
   changing launcher/test worktree and pin the exact reviewed checkout. Do not queue from a moving
   tree. The first status read in this session showed only untracked review material; a later read
   showed seven tracked files modified by the ongoing code-review work.
2. Confirm the target worker is idle at the point of addition, qstat both workers, and confirm one
   GPU job per machine. Do not add this chain while FP1/K0s or their pending GPU successors are
   still active unless the owner explicitly chooses the queue position.
3. Read the budget on both workers again, with `env.sh` sourced; require the full 0.30-hour
   estimate plus the peer margin and the owner’s 140-hour authorisation. Recheck free disk; the
   live values were about 925 GiB on worker 1 and 1.1 TiB on worker 2, above the 350 GiB standalone
   launch reserve and the 100 GiB safety minimum.
4. Verify the W2-HYBRID checkpoint file against its adjacent index and the registry hash
   `0eedf70c…29e5`; never overwrite it. Verify the target checkout’s v6 source digest against
   `922655d9…4055`, and verify the installed ledger has 397 findings and sha256
   `9b5a4a29…97b4`.
5. Confirm the R6P gate is present in the ledger, bound to r6, fresh, evidence-checked, and made
   from that exact ledger. The queue entry must carry R6P; NC1 is not an acceptable substitution.
6. Confirm the default Kabyle donor, replay pool admission, `kab_zx2` panel, and panel hash are
   present and unchanged. Because this spec uses the default Kabyle donor, it must not silently
   introduce a French/custom manifest or omit a required receipt.
7. Validate the JSON through `entries.py` and inspect its generated commands before `qadd`; check
   unique IDs/dependencies, quoted paths, exact step count 12, estimates, and the expected
   checkpoint path. Use the queue tool’s dry-run/read path if available; do not release multiple
   entries of an untested wrapper at once.
8. Resolve the independent follow-up review first. `docs/REVIEW_STATUS.md:10-12` says the
   launchers/cycle runner/verdict tool are PATCHED with follow-up pending, and the untracked
   `reviews/20261213_code_review/NEON_FOLLOWUP.md:7-25,169-210` still reports critical/high
   guard and runner defects. Until reconciled and verified, any result is PROVISIONAL.
9. Confirm no owner approval is newly required for this already planned bounded check, and do not
   treat its output as a release, generation promotion, or public artifact.

At the present observation time these checks fail closed at least on items 1, 2, and 8, so the
specification is prepared only; it is not queued.

## 8. Independent reviewer request

From a sanitised copy preserving the repository paths, the exact Neon command is:

```sh
agy -p "$(cat PROMPT_FOLLOWUP.md)" --effort high
```

This is the command prescribed by `docs/agent-workflow.md:11-21` and `docs/REVIEW_POLICY.md:15-17`.
The first review target should be the actual current source and tests, in this order: the launcher
step-count/gate binding and budget path (`standalone/guards.sh`, `standalone/run_train.sh`), the
cycle-runner/fetch/retention path (`experiments/nc1/run.sh`, `fetch.sh`, `entries.py`), then the
fail-closed verdict validation and its tests (`experiments/nc1/verdicts.py`, the named tests).
The reviewer should specifically reproduce the overflow, cross-stage gate, donor-manifest, and
queue/dependency cases reported in the follow-up, and state fail-before/pass-after plus retrospective
impact. No agreement or passing unit test alone makes the run authoritative.

## 9. Improving an evaluator without erasing historical evidence

The reusable fix is made in STIT with fixtures, real-speech calibration, negative controls, and a
regression case. UPB records the new STIT commit, reruns affected readouts, and appends new
versioned verdicts beside the old ones. It does not silently rewrite old tables or change the
meaning of an old evaluator hash. (`docs/ECOSYSTEM.md:51-62`; `docs/REVIEW_POLICY.md:19-39`.)

If the evaluator later fails a control, retain the failed verdict and identify every affected
experiment, metric, comparison, and candidate. Mark each affected result `VALID` if shown
unaffected, `SUPERSEDED` if recomputed under the corrected evaluator, `INVALID` if the old result
cannot stand, or `REQUIRES RE-EVALUATION` if the impact is not yet resolved. Prefer CPU rescoring
of retained generations over new GPU training. A cell without valid calibration is fail-closed as
INCONCLUSIVE/UNSUPPORTED, never as zero or success. (`AGENTS.md:24-29,44-55`; the concrete
selector example is `reviews/20261213_code_review/RECONCILIATION.md:7-17,40-42`.)

## 10. Decisions requiring the owner

The owner must approve:

- any upload, public release, tag/card, exact model/checkpoint files, or generation promotion;
- a budget-ceiling change;
- deletion or retirement of anything beyond an explicitly authorised scratch/retention operation;
- the weights’ licence, data/voice licensing disposition, and publication examples;
- changes to another repository (STIT or mynah-s2s), and any materially expanded training campaign
  or new trainer/objective choice outside the already authorised matched plan.

The owner’s promotion decision remains separate from the mechanical gates. (`AGENTS.md:62-74,99-103`;
`STATE.md:80-83`; `docs/RELEASE_POLICY.md:62-74`.)

## Uncertainties, disagreements, missing paths, and guesses

This is the most important part of the handover. I did not smooth over these points:

1. **The ledger is not generated at the current checkout HEAD.** `git rev-parse HEAD` returned
   `4b074ecd…`; `AUDIT_LEDGER.json` and `AUDIT_LEDGER.md` identify their final repository commit
   as `ce731b2` (`AUDIT_LEDGER.md:3-7`). The local ledger hash does match both workers’ observed
   `9b5a4a29…97b4` and contains 397 findings, but I did not rebuild it because the read-only hard
   limit permits writing only this report. Therefore I cannot claim a fresh ledger/HEAD
   consistency check.
2. **Current revision/gate documentation is split.** `STATE.md:55-60` and live entries use
   revision 6/R6P; `docs/NEXT_CYCLE.md:6-8,89-94` and `docs/STANDALONE.md:83-98,125` still say
   revision 5/NC1, including a statement that worker 2 cannot pass that gate. Live worker 2 has
   completed B6d/B6 R6P entries, so the old text is stale for current work.
3. **The R6 document still says the GPU pilot has not run.** `docs/OBJECTIVE_R6.md:1-7,136-146`
   calls revision 6 proposed and “NOT yet run on a GPU,” while worker qstat shows completed B6d,
   B6, and their GPU generations. The results may still be unread scientifically; the sentence is
   nevertheless stale as an operational statement.
4. **G1 loader status contradicts itself inside `MODEL_CAPABILITY.md`.** Its candidate table says
   G1 has only the research evaluator and no standalone loader/export (`:8-19`), while its later
   capability and readiness sections say export/loader parity is DONE/VERIFIED (`:58-61,101-111`).
   I used the later parity record, `RELEASE.json`, and `REVIEW_STATUS` because they include the
   2026-12-12 parity evidence.
5. **Budget text is stale in several canonical-looking documents.** The live reader is 140/79.031/
   60.969; `NEXT_CYCLE`, `STANDALONE`, and the NC1 part of `PLAN` still describe the earlier 80-hour
   budget. `STATE.md:61-62` has the new ceiling but the older 76.5/63.5 reading.
6. **The documented direct budget command was incomplete.** Running the state-file form
   `python3 ~/upb/standalone/budget.py 0 /tmp/...` without sourcing the environment exited with
   `KeyError: UPB_RUNTIME`. Sourcing `~/upb/standalone/env.sh` made it work. The report’s worker
   budget is therefore based on the corrected command, not the literal undocumented environment.
7. **I initially checked the wrong guessed v6 path.** `$R9/audit/v6/SOURCES.sha256` did not exist;
   the ledger’s `sources_file` is relative to `$R9`, so `$R9/v6/SOURCES.sha256` was the valid path
   and hashed to the expected `922655d9…4055` on both workers. This was a path interpretation
   error in my audit, not a missing deployment.
8. **The worktree changed while I was reading.** The first `git status --short` showed only the
   untracked 20261213 review/report material. A later status showed seven tracked files modified:
   `standalone/guards.sh`, `standalone/run_train.sh`, `experiments/nc1/{fetch,run,verdicts}.py`,
   and two test files. Their diff is clearly the follow-up fixes, but I did not write them and did
   not revert them. This means the checkout was not stable during the audit.
9. **The follow-up review is not closed.** `REVIEW_STATUS.md:10-12` and
   `RECONCILIATION.md:1-5` call the changes PATCHED and pending verification, while the present
   untracked `NEON_FOLLOWUP.md:7-25,169-210` reports a critical step-overflow gate bypass and
   high-risk stage/donor issues. The ledger’s R6P summary says zero unresolved blocking findings,
   but these newer follow-up findings are not reflected there. I therefore treat new launcher or
   verdict results as provisional.
10. **Entry status policy disagrees with the generator.** `AGENTS.md:88-90` says entries are
    generated HELD and released only after validation, but `experiments/nc1/entries.py:22-24`
    hard-codes generated entries as `PENDING` and has no held-reason field. I did not invent a
    manual HOLD transformation; this is why the X2 add command is documented but not executed.
11. **STIT commit references disagree.** `docs/ECOSYSTEM.md:23-30` names new-work STIT as
    `986d853` in its interface table but also mentions `04d042e` for `stit.identity/select`;
    `docs/SUPERVISED_TRACK.md:202,260` mentions `04d042e` and `2c0efc7`, while
    `RELEASE.json:90` and `STANDALONE.md:16` pin `986d853`. The newer code-review/reconciliation
    text refers to still later selector bytes. I did not choose a new STIT pin or rerun a readout.
12. **Storage thresholds differ by document.** Live `df` showed about 925 GiB free on worker 1
    and 1.1 TiB on worker 2. `STATE.md:77` calls worker 1 about 960 GiB and uses a 1 TiB healthy
    line; `docs/storage.md:24-28` defines healthy as at least 500 GiB. The live disk is above the
    launch reserve, but the stated health threshold is not consistent.
13. **“Not yet read” versus completed queue entries is ambiguous.** qstat shows completed K0,
    A→J, ABE0, seed-2, and merge entries, while `STATE.md:32-34` says they are not yet read. I
    interpreted “read” as the human/CPU scientific readout rather than queue completion; this is
    an interpretation, not a verified state transition.
14. **No scientific 12-step acceptance rule exists for X2.** I therefore defined only an execution
    PASS/FAIL and explicitly classified the phonetic result INCONCLUSIVE. Assigning an invented
    acquisition threshold would violate the pre-registration and fail-closed rules.
15. **No model or release conclusion was inferred from the prepared candidate.** G1 remains a
    research anchor and `v0.2.0-preview.1` remains unpublished. I did not inspect private worker
    audio, weights, credentials, or personal data, and did not verify listening, speaker
    similarity, long-utterance quality, or owner approval.

## What this phase did not verify

It did not verify the current modified worktree, close the follow-up review, rebuild the ledger,
run tests, run a new GPU arm, read the current K0s/FP1 results, validate a new evaluator cell,
confirm human listening or speaker similarity, promote a generation, or publish any artifact.

