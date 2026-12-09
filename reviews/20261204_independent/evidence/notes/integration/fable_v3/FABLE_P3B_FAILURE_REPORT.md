# Fable P3b bounded retry — infrastructure/measurement failure

Run: `FABLE-P3B-MLS-GPU-guided-relabel-compact-20261130T154633Z`
Worker: `dgx1` (`spark-950f`), queue canonical commit `91fa20f`

## Exact command

```text
/home/gabriele/mynah-s2s/.venv-v2/bin/python /home/gabriele/fable-upb-staging/fable-experiments/bin/contrastive_guidance.py --model-dir /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3 --pocket-root /home/gabriele/mynah-s2s/third_party/xproj/pocket-tts --phoneme-root /home/gabriele/upb-remote-evacuation-20261129/upb-remote --manifest /home/gabriele/fable-upb-staging/data/mls4/eval.jsonl --contrasts /home/gabriele/fable-upb-staging/fable-experiments/examples/contrasts_mls.json --out /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/FABLE-P3B-MLS-GPU-guided-relabel-compact-20261130T154633Z --device cuda --max-items 4 --parity 2 --n-bins 4006 --max-frames 375 --temp 0.3 --cfg 1.0 --eos-threshold -4.0
```

Environment: Python 3.12, torch 2.10 in `~/mynah-s2s/.venv-v2`, NVIDIA GB10, CUDA 13.0 driver; model SHA `08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`.

## Failure

The mandatory gamma=0 serving parity check aborted before any free-running records:

```text
upb_iface.vocab.ContractError: sampler parity with the serving decoder failed:
{'checked': 2, 'max_abs_latent_diff': 5.957242012023926,
 'same_length': False, 'status': 'FAIL'}
```

Artifacts: `parity_failure.json`, `process.log`, and `provenance.json` in the run directory. No WAVs or scientific result were produced; `returncode=1`.

The earlier CPU check covered only 10 frames and no EOS event. This full-EOS retry used explicit `temp=0.3`, `cfg=1`, `eos=-4`, `max_frames=375`; it therefore exposes a serving/non-streaming sampler or EOS/length parity defect. Do not bypass `--parity` or interpret this as a model negative. The package author should first isolate the first divergent frame and branch/EOS state, then rerun the parity contract before any guidance interpretation.
