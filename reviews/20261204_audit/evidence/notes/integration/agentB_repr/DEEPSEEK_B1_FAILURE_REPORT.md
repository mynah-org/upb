# DeepSeek B1 execution failure report

Status: implementation/infrastructure failure; no scientific result. C07 full retry is intentionally skipped.

Environment: DGX2 `edgexpert-944a`, CUDA device GB10 (compute 12.1; installed PyTorch warns support through 12.0), Python `/home/gabriele/mynah-s2s/.venv-v2/bin/python`, Pocket source `/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts`, Mixed23 `hf_v3` model and original 4006-row tokenizer. Package mirror: `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/agentB_repr/deepseek-experiments`. Data: verified DoReCo `eng+bej`, `train_fit.jsonl`/`test_fit.jsonl`, path map `/root/upb-remote=/home/gabriele/upb-remote-evacuation-20261129/upb-remote`.

## C02/C04

The first run failed in `upb_lab/checks.py:check_table_copy`: `torch.equal` compared CPU original rows with CUDA expanded rows. After the path-map correction, C04 failed in `MaskedEmbedding.forward` because embedding weights remained CPU while indices were CUDA. The local integration patch changed `expand_embedding(..., device=None)` to default to the existing embedding weight device; pure tests and 9/9 real-model CPU tests pass after that patch.

## C06

Exact command:

```text
/home/gabriele/mynah-s2s/.venv-v2/bin/python /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/agentB_repr/deepseek-experiments/pkgB_rekey/rekey_gap.py --model-dir {root}/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts --vocab-manifest /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/train_fit.jsonl --manifest /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/test_fit.jsonl --rows 4 --batch-size 4 --device cuda --path-map /root/upb-remote=/home/gabriele/upb-remote-evacuation-20261129/upb-remote --out {run_dir}
```

Traceback terminates at `pkgB_rekey/rekey_gap.py:132` → Pocket `training/modules/model.py:68` → `training/modules/conditioner.py:77`, with CUDA `vectorized_gather_kernel` assertion `ind >= 0 && ind < ind_dim_size`; the reported Python line is `v_len_cpu.to(device)`, but the asynchronous failing operation is an earlier gather. Run identity: `C06-deepseek-b1-device-smoke-devicefix-20261130T143954Z`.

Requested package-side correction before any retry:

1. On CPU, assert every `student_tokens`/conditioner index is in `[0, expanded_embedding.num_embeddings)` immediately before `backbone_z`.
2. Print and validate `vocab.n_rows`, `pad_id`, `fill_id`, all marker IDs, max/min token IDs, and the expanded embedding row count.
3. Verify `restack` and the serialized vocabulary contract use the same row identity; do not reconstruct learned row indices.
4. Re-run the 4-row smoke with `CUDA_LAUNCH_BLOCKING=1` only after these checks pass, then provide the corrected package and command.

Affected integration points: `pkgB_rekey/rekey_gap.py`, `upb_lab/vocab.py`, `upb_lab/sequences.py`, `upb_lab/batch.py`, `upb_lab/model.py`; Pocket call site `training/modules/conditioner.py:build_sequences_with_conditions`.

## v2 retry

The supplied v2 package passed the corrected actual-device preflight on DGX2:
`DS0R-deepseek-device-check-normalized-retry-20261130T150941Z` (`mimi_on_device`, expanded-table device, sampler reproducibility, teacher sampler and finite training step all passed). The first retry `DS1R` was only a queue timeout defect (`timeout_s=4`); the corrected `DS1R2` then reproduced the same CUDA gather assertion:
`DS1R2-deepseek-b1-smoke-v2-timeout-fix-20261130T151115Z`.

Exact v2 command:

```text
/home/gabriele/mynah-s2s/.venv-v2/bin/python /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/deepseek-experiments-v2/pkgB_rekey/rekey_gap.py --model-dir /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3 --pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts --vocab-manifest /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/train_fit.jsonl --manifest /home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/test_fit.jsonl --device cuda --path-map /root/upb-remote=/home/gabriele/upb-remote-evacuation-20261129/upb-remote --rows 4 --batch-size 4 --out {run_dir}
```

Environment is unchanged from above. No B1 measurement is valid; `DS2R` full run remains blocked. The package author should add the requested pre-gather ID assertions and inspect serialized row identities before another GPU retry.
