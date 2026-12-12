Research-anchor candidate: **W2-HYBRID** (not yet owner-confirmed; not a release).  
Independent alternative: **W2-HYBRID-P2**. Control: **W2-FLAT**.  
Validated today: held-out emphatic-sibilant marking by the hybrid design, with a causal account.  
Also validated: standalone queue execution, GPU smoke acquisition, stop/resume, evaluator/parity, snapshots, and cleanup on both machines.  
Not validated: complete phoneme realisation, core-lane composition, retention after another acquisition, continuation stopping, or access from other voices.  
No checkpoint holds two acquired capabilities; no release candidate exists.  

```sh
cd ~/upb && git pull --ff-only
bash standalone/start_worker.sh
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < entries.json
```

## NOT VERIFIED

The standalone validation did not cover full-length acquisition from the checkout.