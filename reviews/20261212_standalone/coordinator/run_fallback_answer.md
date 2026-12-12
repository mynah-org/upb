1. **Checkpoints** (`$R9` = `fable-upb-staging/regression/upb_native_r9`, relative to worker home): research-anchor candidate **W2-HYBRID** (hybrid parent 1, 8,000 steps; worker 1: `$R9/runs/W2-HYBRID/train/checkpoint_008000.pt`, not yet confirmed by owner); independent alternative **W2-HYBRID-P2** (hybrid parent 2; worker 1: `$R9/runs/W2-HYBRID-P2/`); control **W2-FLAT** (flat parent; worker 2: `$R9/runs/W2-FLAT/train/checkpoint_008000.pt`, copies on worker 1 under `FROM-PEER`).
2. **Validated today**: modifier MARKING of held-out emphatic sibilants by the hybrid design (three seeds, two parents for zˤ), with a causal account of the mark; standalone execution from `~/upb` was also validated on both workers (2026-12-12).
   **Not validated**: complete phoneme realisation (base consonant degrades above trained modifier strength and is not z in the joint holdout), composition in the core lane, retention after a second acquisition, stopping after a continuation, and access from other voices; no checkpoint holds two acquired capabilities, and no STABLE_RELEASE or release candidate exists.
3. **Exact commands to start the standalone worker and submit entries**:
```
cd ~/upb && git pull --ff-only
bash standalone/start_worker.sh
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < entries.json
```
4. **One thing standalone validation did NOT cover**: a full-length acquisition from the checkout.

**NOT VERIFIED**
Anything outside the supplied excerpts—including the actual repository files on disk, git state, checkpoint existence/hashes, and live worker, queue, budget, or disk status—was not checked.
