# Repository boundaries and external dependencies

Decided by the owner on 2026-12-11. One implementation per function; a second copy is a defect to remove.

| repository | owns |
|---|---|
| **UPB** (this one) | trainers and objectives; phonetic representations, encoders, modifier mechanisms; acquisition, composition, preservation; reference inference and checkpoint compatibility; EOS research, distillation and UPB-specific optimisation; experiments, configurations, manifests, scientific gates; UPB research coordination and its documentation |
| **STIT** (`mynah-org/mynah-stit`) | reusable speech evaluation, phonetic and acoustic analysis, calibration, integrity checks, regression tooling |
| **mynah-s2s** | the composable speech-to-speech runtime: duplex behaviour, engine integration, serving, end-to-end performance |

A new measurement that is not specific to a UPB experiment goes to STIT first (`docs/evaluation.md`). Datasets,
checkpoints and run directories stay on the lab machines; nothing here moves them.

## What UPB still takes from outside (audit of 2026-12-11)

| dependency | where it is today | state | what closes it |
|---|---|---|---|
| Python environment of every job | `~/mynah-s2s/.venv-v2` on both workers (85 references in scripts) | shared with the runtime project; ARM64, torch 2.10 | a UPB-owned environment with a lock file, built beside it and proved equal on the test suite and one readout before any script changes its path |
| model cache | `~/mynah-s2s/hf-v3` (27 references) | shared, read-only use | an environment variable set in one place (`config/`), same cache |
| Pocket TTS source | `~/upb-remote-evacuation-20261129/upb-pocket-tts` (and `~/mynah-s2s/third_party/xproj/pocket-tts` in older scripts) | third-party, patched fork; licence in `THIRD_PARTY.md` | pin by commit and patch file in this repository |
| pinned evaluator | `$R9/v2/eval_upb_native.py` on the workers, sha256 `e1108354…ed52f` | **in this repository's history**: `scripts/eval_upb_native.py` at commit `0e369e6`; the file at HEAD is a later version and is NOT the pinned one | `tools/pinned.json` names the commit; a readout's provenance carries the hash |
| Kabyle pair probe and scorer | `~/fable-upb-staging/regression/kab_acq/kab_probe.py` (`e121f233…`), `kab_probe_score.py` (`c9eca6c9…`) | byte-identical copies are tracked only under `reviews/20261204_audit/evidence/workerA/regression/kab_acq/` | they are reusable measurement: move to STIT with their calibration cells; until then `tools/pinned.json` |
| EOS head refit (D1 fit / offline replay) | lab copy of the former lab repository, sha256 `454547ed…33cc` | **vendored on 2026-12-11**, byte-identical: `tools/eos/eos_head_refit.py` (its `label` step needs the runtime project's recogniser and stays there) | UPB's adapter (`experiments/r9/next/eos_fit_adapter.py`) calls this copy once it is deployed with a hash |
| contextual encoder root passed to the evaluator | `~/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder` | lab-only path of an earlier audit | resolve whether the evaluator still needs it; if so vendor it |
| STIT on the workers | `~/stit-integration` (plain copies made 2026-12-03, no `.git`) | **recorded 2026-12-11 by comparing the 60 Python files of `src/stit` with STIT's history: worker 1 = commit `ff68d3d`, worker 2 = commit `440efd3`** (they differ in `capabilities.py` and `rescore.py`; a note with the revision is beside each copy). The package is not importable from the lab environment: jobs call it by path. The pair-probe scorer of the campaign is NOT part of STIT and also differs between the workers (`c9eca6c9…` against `51e2df00…`), which is why panel readouts run on worker 1 only | install ONE pinned commit of `mynah-stit` on both workers, move the probe scorer into it, and write the commit in every job's provenance |
| queue worker and coordinator scripts | `~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx` | deployed copy of `scripts/queue_worker.py` and `queues/` of this repository's history | unchanged until the standalone checkout is validated (`docs/coordinator.md`) |

Nothing in this repository imports from `mynah-s2s` source code. The former nested checkout
(`mynah-s2s/research/upb`) is an archive and is not read by any script.

## Checkouts on the lab machines

Both workers hold a clone of this repository at `~/upb` (2026-12-11). It is read-only reference until validated:
jobs still run from the hash-pinned tree `$R9` and from stagings made by `stage.sh`. Verified so far: the full test
suite passes there on CPU with the lab environment (510 passed, one module needs `UPB_MODEL_TESTS=1`). Not yet
verified: running a trainer or the evaluator from `~/upb` against the same checkpoint with identical output — the
condition for retiring `$R9` as the source of code (its run directories stay where they are).
