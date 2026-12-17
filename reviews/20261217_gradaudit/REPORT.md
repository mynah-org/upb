# grad_audit.py — ARCH-02 Phase A tool (night-3 implementation report)

Date: 2026-12-17. Owner subagent scope: `experiments/prosody/grad_audit.py`,
`tests/test_grad_audit.py`, one section appended to `docs/RESEARCH_TOOLS.md`,
this report. No other files edited; no queue entries created.

## What was built

`grad_audit.py` implements the upgraded ARCH-02 Phase A of Neon #5 Q4
(`reviews/20261217_neon5/NEON_RAW5_20261217.txt`, Q4): at one checkpoint,
zero weight updates, no optimiser (hence weight-decay-free by construction),
per-parameter-group gradients of the trainer's flow+Eos loss on named
batches, raw + reference-projected-out cosine matrices, band summaries
(`L0_5/L6_11/L12_17/L18_23`, `encoder_cpe`, `flow_net`, `out_eos`, …), and
optional per-layer activation drift between two checkpoints on a reference
batch (mean hidden state over batch + valid frames; no subspace/covariance
overlap in v1).

Reuse, per the task: model/encoder loading mirrors `upbn/acquire3.py`
(`upbn.train.make_model`, base-model sha check vs checkpoint config, strict
EMA overlay, `objective3.fix_flow_weight`, `build_encoder` on a private
config copy); batch preparation mirrors the trainer (`read_manifest`
semantics with a build_dose `id` fallback, `assign_independent_prompts`,
`cache_audio_rows`, `featurize_texts(unknown_language="error")`,
`train.collate`/`train.assemble`); the unmasked loss IS
`objective3.native_loss3` (eval mode, dropouts 0, fbm=1). The masked loss is
a local mirror of `native_loss3`'s body (same `assemble`/`_backbone_z`) with
both flow and EOS terms restricted to the selected frames, because
`native_loss3` has no frame-selection parameter. Grouping mirrors
`objective3.group_of` in pure code (objective3 imports torch): backbone
blocks `bb_L00..bb_L23`, `cpe.` → `encoder_cpe`; subgroups additionally split
blocks into `_attn/_mlp/_other` by name. Seeds are matched per micro-batch
position across named batches (torch reseed + flow-RNG snapshot restore);
micro-batch gradients are frame-count weighted.

Masking approximation (documented in the tool docstring, JSON `limits`, and
RESEARCH_TOOLS): each IPA segment (checkpoint segmenter) owns an equal share
of the row's frames; a frame is selected iff its segment exactly matches a
mask token (NFC + leading-stress strip; no base-char tolerance). Rows with
no mask token are dropped from masked batches (counted); zero selected
frames fails closed.

## Tests

`python3 -m pytest -q tests/test_grad_audit.py` → **35 passed** (dev machine,
pure/numpy only): import discipline (no torch at import), batch-spec parse +
refusals, grouping/banding edges (L0_5…L24_plus), flattening, cosine/projection
arithmetic (zero vector → `None`), common-mode removal on a synthetic case
where the raw cosine is hidden by the shared direction, grouped-set/shape
validation, band summaries, named→summary end-to-end, activation mean/drift
(incl. zero-reference `rel=None`), token-frame mask (uniform attribution,
exact-match rules), CLI `--help` + fail-closed paths (missing checkpoint,
duplicate batch names, refuse-overwrite leaves the file untouched).

## Worker validation (exact commands + outputs)

Queue state first (2026-12-17 ~07:31 UTC): dgx2 campaign queue has no
RUNNING/PENDING entries; `nvidia-smi` 0% GPU. Per task rules exactly ONE
tiny direct smoke was run on dgx2 (no queue entry; coordinator queues runs).

Deployment (new staging dir, deployed trees untouched; worker's pinned
`~/upb/upbn/train.py` sha `2378d34c…` differs from local `08e8bc07…`, so the
local `upbn/` was rsync'd in):

```
dgx2:~/fable-upb-staging/grad_audit_20261217/{upbn/,experiments/prosody/grad_audit.py}
grad_audit.py sha256 b0c4f669… (matches local at smoke time; one post-smoke
device fix was then redeployed — see below)
```

`--help` on dgx2 (venv python, `UPB_CPE_ROOT=/home/gabriele/upb/runtime/cpe`):
exit 0, all flags present.

Smoke command (run 1 failed on a real bug: CPU accumulator added to a CUDA
tensor — `RuntimeError: Expected all tensors to be on the same device`;
fixed to CPU accumulators, tests re-passed, file redeployed, run 2 passed):

```
cd ~/fable-upb-staging/grad_audit_20261217
UPB_CPE_ROOT=/home/gabriele/upb/runtime/cpe \
/home/gabriele/mynah-s2s/.venv-v2/bin/python experiments/prosody/grad_audit.py \
  --checkpoint ~/upb-runtime/exp/nc1/DEAR2-S11/train/checkpoint_000500.pt \
  --batch DE_all=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl \
  --batch DE_cx=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl:mask=ç,x \
  --batch PV_replay=/home/gabriele/fable-upb-staging/data/r9pool7s/train.jsonl \
  --model-dir ~/upb-runtime/foundation/english24l \
  --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --weights ema --rows 4 --micro-batch-size 2 --device cuda \
  --out ~/fable-upb-staging/grad_audit_20261217/smoke_audit.json
```

Output (run 2):

```
[grad_audit] DE_all: rows=4 frames=787 loss={'flow': 0.2873, 'eos': 0.00066, 'total': 0.2874} params_without_grad=0
[grad_audit] DE_cx:  rows=4 frames=28  loss={'flow': 0.3347, 'eos': 1.9e-05,    'total': 0.3347} params_without_grad=0
[grad_audit] PV_replay: rows=4 frames=122 loss={'flow': 0.2410, 'eos': 0.0136, 'total': 0.2424} params_without_grad=0
[grad_audit] wrote .../smoke_audit.json
```

JSON verified: schema `upb-grad-audit/1`, 31 groups, loss paths
(`objective3.native_loss3` unmasked / masked mirror), finite cosines with
`None` only where a projected reference vanishes. **These 4-row numbers are
plumbing evidence only — no scientific reading.** (DEAR2-S11 was used
because it is the DE checkpoint present on dgx2; the Phase A checkpoint is
DEACQ-S11 on dgx1 — see coordinator command.)

NOT verified: the `--drift-checkpoint` capture path has not run on any
worker (the one-smoke budget was spent on the gradient path; `drift_stats`
is pure-tested). FR batches at a checkpoint whose encoder lacks `fr` fail
closed with an explicit message by design (no `add_language`).

## Coordinator: queue this for the full Phase A (dgx1, where the checkpoints live)

Pre-step (CPU, once): split FR R3 into nasal-final / non-nasal manifests
(segmenter: last segment of the row carries a nasalized vowel, i.e. segment
text ends with U+0303 or contains `æ̃/ɑ̃/ɔ̃/ɛ̃/ɪ̃/ʊ̃/œ̃/ʏ̃`):

```bash
# on dgx1, via $STAGE/cpu.sh (CPU-only); segmenter comes from the checkpoint's
# own cpe_config so the split matches the encoder that will read the rows:
python3 - <<'PY'
import json, sys, torch
sys.path.insert(0, "/home/gabriele/upb")          # deployed tree with upbn/
from upbn import phonetics_v2 as v2
ck = torch.load("/home/gabriele/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt",
                map_location="cpu", weights_only=False)
# EncoderConfig.to_json() is flat (stress/keep_punctuation fields); the
# segmenter property derives SegmenterConfig(stress, feature_version=2, ...):
cfgj = ck["cpe_config"]
seg_cfg = v2.SegmenterConfig(stress=cfgj.get("stress", "attach"), feature_version=2,
                             keep_punctuation=cfgj.get("keep_punctuation", True))
rows = [json.loads(x) for x in open("/home/gabriele/upb-runtime/exp/s1/fr_dose/R3.jsonl")]
nasal = lambda r: any("̃" in t.text for t in v2.segment_utterance(r["ipa"], seg_cfg)[-1:])
import os
out = "/home/gabriele/upb-runtime/exp/s1/fr_dose"
for name, part in (("fr_r3_nasal.jsonl", [r for r in rows if nasal(r)]),
                   ("fr_r3_nonnasal.jsonl", [r for r in rows if not nasal(r)])):
    with open(os.path.join(out, name), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    print(name, len(part))
PY
```

(If the split is not ready, drop the two FR batches — the remaining five
answer Q4's PCGrad gate. Note the tool itself fail-closes if the DEACQ
encoder has no `fr` language; then FR batches must wait for a checkpoint
that has it, or be dropped and recorded as such.)

Full Phase A (queue entry on dgx1; deploy `grad_audit.py` + current `upbn/`
to a fresh staging dir there first, symmetric-deployment rule):

```
<venv-python> experiments/prosody/grad_audit.py \
  --checkpoint ~/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt \
  --batch DE_all=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl \
  --batch DE_cx=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl:mask=ç,x \
  --batch ES_all=$HOME/upb-runtime/exp/s1/es_dose/R1.jsonl \
  --batch ES_r=$HOME/upb-runtime/exp/s1/es_dose/R1.jsonl:mask=r,ɾ \
  --batch PV_replay=/home/gabriele/fable-upb-staging/data/r9pool7s/train.jsonl \
  --batch FR_nasal=$HOME/upb-runtime/exp/s1/fr_dose/fr_r3_nasal.jsonl \
  --batch FR_nonnasal=$HOME/upb-runtime/exp/s1/fr_dose/fr_r3_nonnasal.jsonl \
  --model-dir ~/upb-runtime/foundation/english24l \
  --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --weights ema --rows 64 --micro-batch-size 8 --seed 11 --device cuda \
  --drift-checkpoint ~/upb-runtime/exp/nc1/SEQDEESR-S11/train/checkpoint_000500.pt \
  --drift-batch DE_all \
  --out <run_dir>/grad_audit_phaseA.json
```

Verified on dgx1: DEACQ-S11 and SEQDEESR-S11 `checkpoint_000500.pt` (5.0 GB
each), `de_dose/R1.jsonl`, `es_dose/R1.jsonl`, `fr_dose/R3.jsonl`,
`r9pool7s/train.jsonl` all exist. Read-out per Neon Q4: `cos(g_DE_all,
g_ES_all) < -0.10` (or DE_cx-vs-ES `< -0.15`) in ≥4 blocks of L0–17 reopens
targeted PCGrad; `-0.05..+0.20` with high drift in L0–17 closes Phase B
permanently and points at ARCH-03 soft preconditioning / distillation on the
top-drift blocks. This tool reports; it does not decide.

## Files

- `experiments/prosody/grad_audit.py` (tool; pure core + lazy torch runner)
- `tests/test_grad_audit.py` (35 pure tests)
- `docs/RESEARCH_TOOLS.md` (table row + `grad_audit.py` section, Experimental)
- `reviews/20261217_gradaudit/REPORT.md` (this file)
