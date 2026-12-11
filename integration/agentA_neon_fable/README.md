# Agent A: Neon Exp1 + complementary Fable P3

This is an isolated integration copy. Canonical UPB plans, state, and queue
manifests are out of scope. Fable P3 is retained for comparison and scoring;
the DGX1 execution path runs Neon Exp1 only after the shared gamma=0 parity
gate passes, so the two three-branch CFG samplers are not run as duplicate
oracles.

## Current gate

Do not use DGX1 while B43 is running. Run the preflight on CPU first:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 \
  research/upb/integration/agentA_neon_fable/bin/agentA_preflight.py \
  --model-dir "$UPB_RESEARCH_ROOT/hf_v3" \
  --pocket-root "$UPB_POCKET_ROOT" \
  --phoneme-root "$UPB_RESEARCH_ROOT" \
  --voice es_spk1 "$UPB_RESEARCH_ROOT/voices/alba-mackenna/casual.wav" \
  --voice it_spk1 "$UPB_RESEARCH_ROOT/voices/alba-mackenna/announcer.wav" \
  --out "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/preflight.json"
```

The preflight requires `model.yaml`, `model.safetensors`, `tokenizer.json`,
the exact Pocket checkout, importable `hybrid.tts.phonemes.batch`, and real
voice WAVs. It checks natural-carrier cases, `n_bins=4006`, `cfg=2`,
`temp=.3`, `eos_threshold=-1`, `eos_countdown=1`, `n_steps=1`, `voice_sec=5`,
and gamma=0 latent equality with the canonical serving call.

Stage the isolated copy to the remote shared directory only after confirming
the host and runtime variables; this command is prepared, not executed here:

```bash
rsync -a --exclude '__pycache__' \
  research/upb/integration/agentA_neon_fable/ \
  "$UPB_DGX1_HOST:$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/"
```

## DGX1 command prepared, not submitted

After B43 is COMPLETE and the preflight is PASS, stage this command under the
remote shared directory and report it before execution:

```bash
CUDA_VISIBLE_DEVICES=0 python3 \
  "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/neon_exp1/bin/run_contrastive_cfg_oracle.py" \
  --model-dir "$UPB_RESEARCH_ROOT/hf_v3" \
  --pocket-root "$UPB_POCKET_ROOT" \
  --phoneme-root "$UPB_RESEARCH_ROOT" \
  --voice es_spk1 "$UPB_RESEARCH_ROOT/voices/alba-mackenna/casual.wav" \
  --voice it_spk1 "$UPB_RESEARCH_ROOT/voices/alba-mackenna/announcer.wav" \
  --contrasts es_rhotic \
  --splits train,heldout \
  --gammas -0.75,0.0,0.5,1.0 \
  --random-dir-gamma 1.0 \
  --eos-source pos_cfg \
  --seed 11 --seed 29 \
  --out "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/exp1a_oracle"
```

This is a minimal Neon oracle: natural carriers only, two seeds, and no
training. It must be followed by independent ASR/listening before any
on-policy arm is prepared. Fable P3 remains a complementary comparison and
is not launched when this oracle runs.

## C01 serialization retry

C01 generated WAV/PT files but failed before writing `results.json`. Preserve
that run for forensics; do not reconstruct a scientific manifest from it. The
prepared [retry_C01_command.sh](retry_C01_command.sh) repeats the original
four-contrast, two-split, four-seed scope and writes to a new sibling run
directory. It does not delete or overwrite C01 partial outputs.

Copy only the corrected oracle file into the isolated remote Agent A tree:

```bash
rsync -a \
  research/upb/integration/agentA_neon_fable/neon_exp1/bin/run_contrastive_cfg_oracle.py \
  "$UPB_DGX1_HOST:$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/neon-experiments/exp1_contrastive_cfg_and_onpolicy/bin/"
```
