Read-only onboarding report. No files were modified, and no command importing Torch was run. The worktree already had the untracked `reviews/20261211_migration/` directory.

## 1. Scientific objective

UPB aims to develop one compact phonetic backbone that can acquire capabilities from real donor speech, retain prior capabilities, compose unseen combinations of identities and modifiers, and reuse them across languages and voices without per-language models or added inference modules.

It is not a multilingual TTS fine-tune, a collection of language-specific models, or merely a better phonetic label encoder. Pocket TTS is only the current experimental foundation.

Sources: `AGENTS.md`, `docs/objectives.md`.

## 2. Current architecture

- Backbone: 24-layer Pocket TTS FlowLM with flow matching over codec latents at 12.5 frames/second. EOS uses a 1,025-parameter head.
- Encoder: IPA segmentation, per-segment representation, normalization, low-rank language FiLM, two context blocks, projection, and normalized output.
- Arms: `atomic_fixed`, `flat_v2`, `hybrid_v3`, and `hybrid_v3_shuffled`.
- Hybrid representation: additive core features, gated modifier lane, and low-rank interaction residual.
- Schema v3: 129 features divided into `core`, `modifier`, `tone`, `state`, and `unknown` lanes. An emphatic/plain pair differs by `mod_pharyngealized`; voicing is privative.
- Acquisition: `acquire3.py` performs a 1,000-step continuation from a parent EMA using donor rows plus replay, with optional exclusions, twin pairs, margin loss, scope, freezing, anchors, and voice dropout. The matched control is replay-only with the same seed.

Sources: `docs/architecture.md`, `upbn/encoder.py`, `upbn/schema_v3.py`, `docs/training.md`, `upbn/acquire3.py`.

## 3. Evidence and unresolved questions

Demonstrated within stated scope:

- Corrected acquisition of Kabyle `q` and `zˤ` against matched replay-only controls, with target recall gains and reduced twin false alarms.
- Shuffled encoders can acquire seen segments, so acquisition alone does not demonstrate meaningful feature structure.
- Seen-language phone error is similar across encoder codes.
- CPU resume of the corrected trainer is bit-exact.
- Parent frame caps are largely explained by prompt level and trailing target silence.

Measured once:

- With `zˤ` held out, hybrid recall was `0.73 [0.66, 0.80]`, twin false alarm `0.04`, over 150 tokens and 122 speakers. Flat was `0.20`, shuffled `0.22`, and atomic-with-analogy `0.27`.
- This was one seed; replications and controls were not read here.

Important limits:

- The pair probe measures “judged marked at the expected position.” It does not establish that the generated consonant has the correct identity. Identity calibration is unfinished.
- The historical shuffled control is defective: 28/67 Kabyle segment types, representing 12.1% of tokens and every emphatic, retain true vectors. Its hybrid-minus-shuffled gap cannot isolate phonetic truth from other factors.
- Cross-voice access is only partial: `q` recall is reported as 0.61–0.79 under donor voices and 0.26–0.47 under host voices. Probe validity under voice shift and speaker similarity are missing, so no voice-independence claim is justified.
- EOS worsens after continuation, with as many as 114/551 items reaching the frame cap. Head refitting is only a hypothesis; free-running confirmation has not occurred.
- All code under `experiments/r9/next/` is still unverified on a worker. CPU tests would not establish GPU correctness.

Sources: `FINDINGS.md`, `docs/evaluation.md`, `docs/objectives.md`, `reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md`.

## 4. Experiment and lab-machine state

As last documented, R10 was running autonomously on both DGX workers with:

- held-out `zˤ` replications and shuffled/flat controls;
- `sˤ` holdout;
- cross-voice reuse panels;
- EOS threshold `−3` exploratory runs;
- day-level result tables.

The last recorded budget was 33.8/60 GPU-hours at 09:35 UTC, with approximately 15.5 hours estimated in the queue. Workers use pinned deployed trees, not this repository, and still hold the older 260-finding ledger. The repository ledger has 346 findings.

Before trusting this state, re-check worker UTC time, both queues, budget guard, free disk, deployed source hashes, ledger revision, evaluator contracts, and every result’s recall, twin false alarm, coverage, paired common-sample result, and missing-token bounds.

Sources: `STATE.md`, `docs/dgx.md`, `docs/coordinator.md`, `docs/reproducibility.md`, `reviews/20261211_afternoon/TONIGHT_PLAN.md`.

## 5. Outstanding implementation validation

Required order:

1. Re-read the ledger, queues, budget, disk, and current results.
2. Stage the code into the isolated worker directory:

   `bash experiments/r9/next/validation/stage.sh dgx`

   This should produce `gap_cycle_20261211/REVISION` and `SOURCES.sha256`.

3. Run worker CPU validation:

   `bash experiments/r9/next/validation/run_validation_cpu.sh`

   It runs staged tests, shuffled-map audits, checkpoint compatibility checks, EOS derivation self-tests, shuffle derivation self-tests, and identity extraction. The evidence is `runs/CPU/SUMMARY.json`.

4. Read the CPU audit outputs and update `NDR01_SHUFFLED_CONTROL.md`.

5. Generate the four HELD GPU validation entries:

   `experiments/r9/next/validation/make_validation_entries.py`

   Add them through the queue and release in dependency order:

   `V-BASE → V-PARITY → V-CAUSAL`, with `V-EOSDUMP` after `V-BASE`.

   Read each result directory before releasing the next entry.

6. After the validation package passes, run:

   `experiments/r9/next/validation/run_prep_cpu.sh`

   This produces inventories, exposure audits, corrected shuffle maps, panels, modifier norms, and atomic `<unk>` drift under `runs/PREP`.

7. Only then consider the prepared research entries in `experiments/r9/next/make_tonight_entries.py`, all of which remain HELD.

Sources: `reviews/20261211_gap_cycle/VALIDATION_RUNBOOK.md`, `experiments/r9/next/validation/stage.sh`, `run_validation_cpu.sh`, `make_validation_entries.py`, `run_prep_cpu.sh`.

## 6. Audit ledger

The repository ledger contains 346 findings:

- 48 `CONFIRMED`
- 31 `DEFERRED`
- 125 `PATCHED`
- 19 `REJECTED`
- 123 `VERIFIED`

`PATCHED` is not `VERIFIED`. Verification requires evidence on the final revision; GPU-dependent findings require GPU evidence. Rejected findings retain their rationale, and deferred findings retain mitigation.

The rebuild command is:

```sh
python3 reviews/20261210_neon_r3_audit/build_ledger.py
```

It writes `AUDIT_LEDGER.json` and `AUDIT_LEDGER.md` and should print `ledger consistent`. I did not run it because this task is read-only and the command rewrites generated files.

Three especially important findings for tonight:

1. `NDR-02` — identity is uncalibrated. Without it, a high marked rate may represent the wrong consonant or a garbled token.
2. `NDR-01` — the historical shuffled control is not a clean structure-versus-no-structure control. Its results must not be interpreted as evidence that phonetic truth is irrelevant.
3. `NDR-08` — cross-voice results cannot establish voice independence until probe drift and speaker similarity are measured under voice shift.

Sources: `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`, `docs/agent-workflow.md`, `reviews/20261211_afternoon/LEDGER_TRIAGE.md`.

## 7. Highest-value next research task

The highest-value immediate task is the causal necessity-plus-sufficiency test for held-out `zˤ`, after worker validation and identity calibration.

Decision rule:

- Necessity is supported only if removing the feature reduces marked recall to the plain twin’s false-alarm level without increasing unread rate, while an additive norm-matched random vector leaves recall near the untouched arm.
- Sufficiency is supported only if injecting the modifier into plain `z` exceeds both the untouched panel and the random-vector control.
- If feature removal leaves recall clearly above false alarm, stop the remaining composition tests.
- Any result without identity, coverage, and missing-token bounds remains limited to modifier detection.

Sources: `PLAN.md`, `reviews/20261211_afternoon/TONIGHT_PLAN.md`, `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md` entries `NDR-02` and `NFF-05`.

## 8. Independent review procedure

Use a complete copy of the relevant tree preserving repository paths.

Codex:

```sh
codex exec -m <model> -c model_reasoning_effort="max" \
  -s read-only --skip-git-repo-check -o OUT.md \
  "Read REVIEW_PROMPT.md in the current directory and carry out the review it describes in full. Read-only." < /dev/null
```

Antigravity:

```sh
agy -p "$(cat PROMPT_INLINE.md)" --effort high
```

Keep the inline bundle below 150 KB; inputs above approximately 190 KB may be silently truncated. Put important files first and end with a marker the reviewer must confirm.

Sanitise bundles by removing home paths, addresses, user names, client/person names, credentials, provenance archives, and unrelated files. Save the prompt and answer together under `reviews/<date>_<topic>/`.

Source: `docs/agent-workflow.md`.

## 9. Documentation defects

- `reviews/20261211_afternoon/TONIGHT_PLAN.md:11` says the repository ledger has 320 findings, while `AUDIT_LEDGER.md`, `STATE.md`, and the triage report say 346. The plan needs updating.
- `docs/testing.md:5` says the 270-test pure set is listed in part 3 of `TONIGHT_PLAN.md`; part 3 does not list that test set. It needs a real manifest or a corrected pointer.
- `docs/coordinator.md:22` claims the fresh-agent onboarding is verified, but `reviews/20261211_migration/onboarding_run1/answer.md` is empty. That status should remain pending until a completed report and evidence exist.
- `reviews/20261211_afternoon/LUNA_IMPL_REVIEW2.md:13-16` claims several test files are absent, but those files exist in the current checkout. The review bundle was incomplete or stale and should be reconciled against the actual tree.
- `docs/testing.md:6-7` distinguishes pure and Torch tests, but `run_prep_cpu.sh:32` runs the entire staged test directory through `run_pytest.py`, which enables model tests. The runbook needs to state this explicitly or use a pure-test allowlist.
- `docs/architecture.md` describes EOS threshold `−1`, while `TONIGHT_PLAN.md:23` uses exploratory threshold `−3` without clearly labeling it as an override. The default and experiment-specific thresholds should be distinguished.
- I opened roughly 25 substantive files for sections 1–8. Unnecessary files included the duplicate `ONBOARDING_TASK.md`, the empty onboarding `answer.md`, its prior `log.txt`, and the large STIT capability matrix; the broad source/review dumps were useful only for cross-checking inconsistencies.

## NOT VERIFIED

- Current worker time, queue state, budget, disk, network connectivity, and live experiment results.
- Any worker CPU or GPU validation.
- Any Torch test, staging run, shell-wrapper run, or ledger rebuild.
- Identity calibration on real and copy-synthesised speech.
- Probe validity under voice shift and speaker-similarity measurements.
- EOS refitting and free-running confirmation.
- Corrected shuffled controls or the relational shuffled parent.
- No files were modified, committed, pushed, or released.