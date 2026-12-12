Read-only handover check. Using ONLY the repository text below, answer in at most 14 lines: (1) which checkpoint is the research-anchor candidate, its independent alternative and its control; (2) what is validated today and what is not; (3) the exact commands to start the standalone worker on a machine and submit entries; (4) one thing the standalone validation did NOT cover. Do not invent anything that is not in the text.

=== docs/MODEL_REGISTRY.md ===
# Model registry (2026-12-12)

One line per model that matters. Classes: `GENEALOGY_AND_RELEASE_ROADMAP.md`. Paths are relative to the worker's
home; `$R9` = `fable-upb-staging/regression/upb_native_r9`. A hash named "index" is the sha256 in the checkpoint's
index file beside it (`checkpoint_N.json`).

## Foundation
| model | where | identity |
|---|---|---|
| OSS English Pocket TTS, 24 layers | `upb-runtime/foundation/english24l/` on both workers (hard links to the hub cache files) | `kyutai/pocket-tts` revision `db04f0e`, `languages/english_2026-09_24l`; `model.safetensors` sha256 `778b53db…9f9a`, `tokenizer.json` `f498428e…6687` |

## Current UPB (UPB-native, seven languages cs en hi it sw xh yo)
| model | class | status | where (final checkpoint) | evidence |
|---|---|---|---|---|
| **W2-HYBRID** (hybrid parent 1, 8,000 steps) | RESEARCH_ANCHOR **candidate** | not a release; not yet confirmed as anchor by the owner | worker 1: `$R9/runs/W2-HYBRID/train/checkpoint_008000.pt` | held-out zˤ and sˤ marking replicated on three acquisition seeds; causal table; `FINDINGS.md` |
| **W2-HYBRID-P2** (hybrid parent 2) | alternative anchor candidate | independent parent | worker 1: `$R9/runs/W2-HYBRID-P2/` | held-out zˤ 0.78 (one seed) |
| **W2-FLAT** (flat parent) | control anchor | control | worker 2: `$R9/runs/W2-FLAT/train/checkpoint_008000.pt` (copies on worker 1 under `FROM-PEER`) | held-out zˤ 0.06 / 0.23 / 0.12 |
| REL1, REL2 (relational parents) | EXPERIMENTAL | verdict INCONCLUSIVE | gap-cycle `runs/PARENT/` | readout sections 19-21 |
| W2-ATOMIC, W2T-FLAT, W2-SHUF, W2B-FLAT, W2H-FLAT | EXPERIMENTAL | baselines and historical controls | `$R9/runs/` | reports of 9-11 December |
| acquisition arms (`ACQ-*`, `R10-*`: seen, held-out XZ / XJ / XZS / XQ, seeds 2-3, controls) | EXPERIMENTAL | each holds ONE acquisition; stop head regressed | `$R9/runs/<ARM>/train/checkpoint_001000.pt` (final only; intermediates named by a record are kept, the others were removed on 2026-12-12) | `reviews/20261211_evening/NIGHT_READOUT.md` |

No STABLE_RELEASE exists for current UPB. "Universal10" is a goal, not an artifact.

## Legacy generations (not resumed; retention proposal in the roadmap, section 7)
| model | published | local | identity |
|---|---|---|---|
| EU14 (`recipe_eu` s9@15000) | `pocket-tts-phonemes-multilang` revision `7066fc3` | `frankenstein-lab/phon/frozen/eu14-s9-15000/` | published `model.safetensors` sha256 `1049b3ed…2061` = local file (verified 2026-12-12) |
| AFR7 (`recipe_africa` a6@11000) | `pocket-tts-phonemes-africa` revision `8169de4` | `frankenstein-lab/phon/frozen/africa-a6-11000/` | sha256 `d938c4d1…c9bd` = local file (verified 2026-12-12) |
| Mixed23 N@14250 (inference weights) | `pocket-tts-phonemes-multilang` branch `v3-wip` @ `56a57cf`, tag `v3-mixed23-n-14250` @ `ebb705d` | `frankenstein-lab/phon/hf_upload_v3_wip_20261129/model.safetensors`; training state: the step-14250 files kept under `langemb_exp` and `g2p_microtrain` | sha256 `08d0698a…0d7e` = local file (verified 2026-12-12) |
| Mixed references R2@13000, B2@10000 (`v3_060`) | NOT published | `frankenstein-lab/phon/v3_060/` (hard-linked milestones, `candidates_20261126/`) | unique unpublished models; backbone of the pre-R9 experiments in the protected archive |
| per-language deltas | `pocket-tts-deltas` revision `d831bfd` | — | published |
=== FINDINGS.md (section) ===
## What "validated" means today (do not overstate)
VALIDATED: modifier MARKING of held-out emphatic sibilants by the hybrid design (three seeds, two parents for zˤ),
with a causal account of the mark. NOT validated: complete phoneme realisation (the base consonant degrades above
the trained modifier strength and is not z in the joint holdout), composition in the core lane, retention after a
second acquisition, stopping after a continuation, access from other voices. No checkpoint holds two acquired
capabilities; nothing is a release candidate (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`).

### EXPLORATORY the same night (uncalibrated recogniser decoding of the base consonant; large effects, no intervals)
=== docs/STANDALONE.md ===
# Running UPB from this checkout (standalone execution; validated 2026-12-12 on both workers)

From 2026-12-12 new UPB work is launched from the checkout `~/upb` on a worker. The campaign tree of R9 / R10
(`$R9`, hash-pinned) stays as the record of what ran; it is not edited and not needed to launch new work.

## What is where
| thing | where | note |
|---|---|---|
| code (trainer, encoder, launchers, queue tools, worker) | this checkout | `upbn/`, `standalone/`, `experiments/r9/q*.py`, `runtime/cpe/` (encoder package the trainer imports), `runtime/probe/` (Kabyle probe scorer) |
| machine configuration | `config/local.env` (git-ignored; template `config/standalone.env.example`) | every path outside the checkout is named there; a missing variable is an error |
| Python environment | `~/upb-env` | made by `standalone/make_env.sh` from an existing environment by HARD LINKS: no second copy of torch / CUDA; `~/upb-env/requirements.lock` lists the 211 packages (torch 2.10.0+cu130, Python 3.12.3) |
| foundation | `~/upb-runtime/foundation/english24l/` | hard links to the hub files of `kyutai/pocket-tts` @ `db04f0e`; `SHA256SUMS` beside them |
| runtime (queues, worker state, runs, validation) | `~/upb-runtime/` | queue `queues/standalone.json`, worker runs under `worker/standalone/runs/` |
| Pocket TTS training tree, phoneme serving tree | paths in `local.env` (pinned copies kept in place) | imported by path; third-party / lab code, not vendored here |
| data, manifests, probes | `UPB_STAGE` (kept in place) | nothing is copied |
| STIT | historical: `~/stit-integration/src` (commit `ff68d3d`; every R9 / R10 readout); canonical for new work: `~/upb-runtime/stit/current` = public `main` @ `986d853` | the historical tree is untouched; the probe scorer still reads it (its paths are part of the pinned bytes) |

## Launching work
```
cd ~/upb && git pull --ff-only
bash standalone/start_worker.sh                      # one tmux worker on ~/upb-runtime/queues/standalone.json
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < entries.json
python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
```
- Training: `standalone/run_train.sh RUN_DIR PARENT [acquire3 options]` (same contract as the campaign's launcher:
  admitted replay pool, donor receipt, source hashes; records the commit).
- Generation with the pinned evaluator: `standalone/run_generate.sh OUT CHECKPOINT PANEL CFG`. It rebuilds the
  campaign's evaluator bundle out of git history (evaluator of commit `0e369e6`, sha256 `e1108354…`, beside the
  `upbn` package of `UPB_EVAL_UPBN_REV`, default `16ceef2` = the encoder every R9 / R10 checkpoint records). For a
  checkpoint trained from this checkout set `UPB_EVAL_UPBN_REV` to the training commit. The evaluator's own contract
  check decides; it refused both wrong pairings during validation.
- An entry is a JSON object with `id`, `command`, `result_file`, `pass_statuses`, `timeout_s`, `depends`; the command
  must write a result file with a `status`. Pattern: `standalone/validation/make_entries.py` and `run.sh`.
- Bounded retention: a smoke or validation directory is cleaned with `standalone/validation/cleanup.py DIR OUT.json`
  (weights removed after their names, sizes and recorded hashes are written; logs and results stay). A training
  launcher refuses to start under `UPB_MIN_FREE_GB` (350) plus its own need.
- One GPU job per machine: do not run the standalone worker and a campaign lane with pending GPU entries at the
  same time (the campaign lanes are empty since 2026-12-12).
- The budget guard counts the campaign queues, NOT the standalone queue: until it does, add the standalone GPU time
  by hand (validation: about 0.06 GPU-hours per machine).

## Validation of 2026-12-12 (queue entries `SA-m1a-*`, `SA-m2a-*`; evidence `reviews/20261212_standalone/`)
Every step ran as a queue entry of the standalone worker, from the checkout, on BOTH machines.

| step | machine 1 | machine 2 |
|---|---|---|
| CPU unit and integration tests (`pytest tests`) | 664 passed, 2 skipped | 664 passed, 2 skipped |
| trainer initialisation + 6-step GPU acquisition from a real parent, two saves | PASS (hybrid parent) | PASS (flat parent) |
| stop at step 3, resume to 6 (checkpoint save and restore) | PASS | PASS |
| straight versus resumed, final weights (reported, not judged) | largest difference 1.2e-7 (model), 6.4e-7 (encoder) | 6.1e-7, 1.2e-6 |
| pinned evaluator on an existing campaign checkpoint, 12 panel rows | PASS | PASS |
| **parity with the previous execution path** (same checkpoint, rows, seed, guidance) | **12 of 12 audio files byte-identical** | **12 of 12 byte-identical** |
| snapshot of the smoke's final checkpoint: identity proof | every model, EMA and encoder tensor equal; names its source | same |
| **generation from the snapshot versus from the full checkpoint** | **4 of 4 byte-identical** | **4 of 4 byte-identical** |
| queue submission, dependency chain, result collection | PASS | PASS |
| smoke weights removed after validation | 5 files, 8.2 GiB | 5 files, 8.2 GiB |

Failed attempts on the way, kept in the queue records (`queue_outcomes.json`): the training launcher refused to
resume a stopped run (launcher defect, fixed); the evaluator refused the checkout's encoder for a campaign
checkpoint and the campaign's encoder for the checkout-trained smoke (correct refusals: the launcher now selects the
revision explicitly); a failed attempt's output directory blocked the repeat (now moved aside).

What this does NOT show: a full-length acquisition from the checkout; the probe scoring stage from the checkout (the
scorer's bytes and STIT pin are in place, the stage was not part of this validation); power-cut recovery of the
standalone lane; the budget guard and the ledger gate wired into standalone entries (campaign entries have them in
their commands; a standalone experiment entry must add them the same way).

## Agents on the workers
- Codex CLI 0.177.1 on the login PATH of both workers (`~/.local/bin/codex` → `~/agent-cli/codex/`, official release
  archives, sha256 recorded in `docs/coordinator.md`). Worker 2: logged in. Worker 1: NOT logged in — the owner runs
  `codex login --device-auth` there once. Sandbox limit on both: unprivileged user namespaces are restricted, so the
  sandboxed tool runner fails (`docs/coordinator.md`).
- Antigravity (Neon): the official installer supports ARM64 Linux (`curl -fsSL https://antigravity.google/cli/install.sh`,
  installs `~/.local/bin/agy`, verifies a sha512). Downloaded and read on worker 2 (`~/agent-cli/antigravity/install.sh`,
  sha256 `62966c07…5042`), NOT run: the owner runs `bash ~/agent-cli/antigravity/install.sh` and signs in. Until then
  the supported route is the development machine: `agy -p "$(cat PROMPT.md)" --effort high` from a checkout there
  (`docs/agent-workflow.md`), with the review bundle sanitised.
