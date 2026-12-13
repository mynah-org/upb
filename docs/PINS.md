# Pins and installed revisions — the canonical record (one place; other documents point here)

Written 13 December 2026, 14:00 UTC, from commands run on the workers. When any line changes, change it HERE in the
commit that changes the thing, and re-run the verification command. Documents that state a pin (`docs/ECOSYSTEM.md`,
`docs/STANDALONE.md`, `docs/REVIEW_STATUS.md`, `docs/MODEL_CAPABILITY.md`, `FINDINGS.md`) are historical where they
differ from this file.

| what | value | where | verify |
|---|---|---|---|
| UPB checkout on worker 1 | `3068d54` | `~/upb` | `git -C ~/upb rev-parse --short HEAD` |
| UPB checkout on worker 2 | `ef1cb71` (six commits after `3068d54`; no difference under `standalone/`, `experiments/r9`, `experiments/nc1/run.sh`, `experiments/nc1/entries.py`, `upbn/`, `runtime/`) | `~/upb` | the same; `git diff --stat 3068d54 ef1cb71 -- standalone experiments/r9 upbn runtime` |
| UPB `main` | ahead of both workers; NOT installed: the budget wrapper and guard refusals, `$HOME` in environment values, the N2 plan with the second chain, the paired tool for partial readouts, the stop-trace accounting, `readout_f2.sh` | repository | `git log --oneline <worker revision>..main` |
| how `main`'s tools run on a worker without installing | an export: `git archive HEAD | ssh WORKER "mkdir -p DIR && tar -x -C DIR"`, then copy the worker's `~/upb/config/local.env` into `DIR/config/` | `~/upb-runtime/readout-src.<commit>/`, `~/upb-runtime/releases/stage-src.<commit>/` | — |
| STIT on both workers | `fac6630` (branch `feature/dataset-receipt` of the STIT repository) | `~/upb-runtime/stit/current` | `git -C ~/upb-runtime/stit/current rev-parse --short HEAD` (or the directory's recorded revision) |
| STIT, not installed | THREE local commits on that branch on the development machine (`33b7816`, `97a8efe`: paired bound on units, attempted-population bound; `6f0e545`: agent notes), worktree `~/source/personal/mynah-stit-wt-ecosystem`; not pushed, not merged, not installed — review, merge, push, installation and the update of this table are the main agent's (`STATE.md`, checklist G, first line; owner's delegation of 13 December 2026) | development machine | `git log --oneline fac6630..feature/dataset-receipt` |
| STIT used by historical scoring | `ff68d3d` (readouts before 12 December) | recorded in each readout's provenance | — |
| trainer | revision 6; stage gate `R6P`; audit ledger installed on 12 December (the rebuild with 419 findings is NOT installed) | `~/upb/upbn/`, `~/upb-runtime/ledger_install/` | the gate file written in each arm: `~/upb-runtime/exp/nc1/<ARM>/gate_R6P.*.json` |
| trainer revision 7 | branch `trainer-rev7` at `475543f`, local, unpushed, pinned to no stage | development machine | — |
| pinned evaluator | `scripts/eval_upb_native.py` of commit `0e369e6`, sha256 `e1108354…` | `~/upb-runtime/pinned/eval_e1108354_upbn_<rev>/` | the launcher checks the hash at every call |
| encoder package pin of the generations | `c89b99e` (argument of every generation entry since 12 December) | `~/upb-runtime/pinned/eval_e1108354_upbn_c89b99e` | `standalone_provenance.txt` in each generation directory |
| recogniser | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` @ `2c73378` | worker 1 | `recognition.json` → `recogniser` |
| anchor G1 | W2-HYBRID step 8,000, sha256 `0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5` | worker 1 `runs/W2-HYBRID/train/`, worker 2 `runs/FROM-PEER/W2-HYBRID/` | the `.json` index beside the checkpoint |
| second hybrid parent | W2-HYBRID-P2 step 8,000, sha256 `d6dd111c…3f51` | worker 1 `runs/W2-HYBRID-P2/train/`, worker 2 `runs/FROM-PEER/W2-HYBRID-P2/` (copied 13 December, hash-checked) | the same |
| flat control parent | W2-FLAT step 8,000, sha256 `43d28723…9c26` | both workers `runs/W2-FLAT/train/` | the same |
| release export | `model.safetensors` sha256 `0cb301cc3dc027a613ceac1c5b4d4f9f7d80f4fff9f1e9a398a8c7fbea4ebe06` | worker 1 `~/upb-runtime/releases/v0.2.0-preview.1/` | `releases/v0.2.0-preview.1/RELEASE.json` |
| staged release directory | 39 files, `SHA256SUMS` sha256 `4d844c2b2a5dd23760ff44436f6bc4bf84812837d82a84ad094abb8339cf569e` | worker 1 `~/upb-runtime/releases/v0.2.0-preview.1-staging.20261213T092442Z/` | `sha256sum -c SHA256SUMS` in it |
| sample environment | `torch 2.10.0+cu130`, numpy 2.5.4, pocket-tts 4.0.1 (byte-identical samples in a clean environment with these) | worker 1 `~/upb-runtime/releases/worker_env_packages.txt` | `releases/v0.2.0-preview.1/DECISION.md` section 6 |
| keeper | cron every 10 minutes; LIVE on both workers (13 December: worker 1 13:52 UTC, worker 2 14:38 UTC); first restarts observed at 15:00 and 15:10 UTC | crontab of each worker | `crontab -l | grep upb-keeper-standalone` |
| budget ceiling | HARD 180 GPU-hours, SOFT 140 (owner, 13 December; `ceiling_h: 180`, `soft_cap_h: 140` in the file; the soft cap is a coordinator's rule, `STATE.md` "Budget rule") | `~/fable-upb-staging/regression/upb_native_r9/audit/budget_ceiling.json` on each worker | `standalone/budget.py 0 OUT.json` |
