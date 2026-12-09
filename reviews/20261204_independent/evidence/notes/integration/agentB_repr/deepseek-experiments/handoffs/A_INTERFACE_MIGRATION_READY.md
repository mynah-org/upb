# A — genuine phonetic interface migration: READY for integration

Status: implemented and CPU-preflighted end-to-end on the real Mixed23 snapshot
(model load → contract → Mimi cache → teacher-forced stack → optimizer step →
held-out evaluation → checkpoint → free-running generation → WAVs). The
GPU-side step is the matched arm matrix below. Date: 2026-11-30.

## Package location

```
pkgA_interface/train_interface.py    one arm per invocation (spec in arms.json)
pkgA_interface/evaluate.py           free-running evaluation of a checkpoint
pkgA_interface/arms.json             7 matched arms
upb_lab/*                             shared modules (see README)
```

## Hypothesis

**H-A**: the acoustic knowledge in Mixed23 can be re-keyed from SentencePiece
pieces to a segment-level id sequence, without modifying any backbone weight,
because the frozen sampler head reads only the per-frame backbone output `z`, and
`z` can be recovered under the new input by distilling the *frozen model's own*
`z` on the original input.

Competing explanations the design separates:

| explanation | separated by |
|---|---|
| E1 the reader cannot read a different segmentation at all | `seg_seq_all` (table only) after training; falls back to `seg_seq_lower2` |
| E2 the invented rows are the obstacle | `seg_seq_newrows` (only invented rows train) vs `seg_seq_all` |
| E3 the backbone's positions/attention need to adapt | `seg_seq_lower2` (layers 0–1 train) |
| E4 the gain is prefix length / position, not symbols | `control_scramble` (same length, same symbol marginal, order destroyed) and B1's `voice_pad` |
| E5 the gain is the objective, not the interface | `control_no_distill` (flow + EOS only) |
| E6 the texts do not need the deleted information | `control_seg_base` (modifiers deleted) |

## What makes this different from B24/B30 and from Fable's P1

1. **Not a residual on the same tokens.** The student reads a different id
   sequence: `▁` marker, stress, base, and one symbol per modifier. Token ids,
   sequence length and (in `seg_seq_newrows`) the pretrained rows themselves all
   differ from the baseline.
2. **The word marker is a symbol, not a glued prefix.** For this tokenizer most
   `▁X` rows do not exist; gluing invents a row per word-initial symbol. Measured
   on the illustrative inventory: `seg_comp` needs 20 invented rows,
   `seg_seq` needs 8, `seg_comp_fused` (glued) needs 21 (see README table).
3. **Matched structural control.** `control_scramble` is trained identically on a
   permutation of the student's own symbols. Fable's `p_compact=0` arm is a
   harness no-op, not a structural control, so it cannot attribute a gain to
   phone-level structure.
4. **The distillation target is the frozen head's input**, not a proxy: `z` is
   what `flow_net` reads. A zero `z` gap at every frame *is* behavioural
   equivalence, frame by frame.
5. **The z-MSE mask is the frame's own validity** (`z_t` conditions frame `t`).
   The upstream distillation path weights it with a right-shifted mask, which
   drops the last valid frame and includes the EOS frame; that is documented in
   `upb_lab/objectives.py` and is a deliberate deviation.
6. **Every arm writes a full check report** and aborts before training if any
   `PASS` turns into `FAIL`.

## Trainable parameters (measured on Mixed23)

| arm family | trainable | notes |
|---|---:|---|
| table only (`table=all`) | 4,103,168 + 9·1024 per invented row | 4007 pretrained rows × 1024, plus invented rows |
| table (`table=newrows`) | invented rows only | 8 rows ⇒ 8,192 params on the illustrative inventory |
| + layers 0–1 | + 25,174,016 | 12,587,008 per dense layer |
| frozen backbone (always) | 0 | all 316 M backbone weights frozen except the selected layers |

## Commands

```bash
D=~/upb-independent-reviews/deepseek-experiments
M=${UPB_MODEL_DIR}; P=${UPB_POCKET_ROOT}; DATA=<manifests dir>; RUN=<run dir>

# 0. CPU-only: tests + contract cost
python3 -m pytest $D/tests -q
python3 $D/bin/audit_contract.py --tokenizer $M/tokenizer.json --n-bins 4006 \
    --manifest $DATA/train.jsonl --out $RUN/contract_audit.json

# 1. GPU dry run: builds everything, runs every check, two steps, no checkpoint
python3 $D/pkgA_interface/train_interface.py --model-dir $M --pocket-root $P \
    --train-manifest $DATA/train.jsonl --dev-manifest $DATA/dev.jsonl \
    --test-manifest $DATA/test.jsonl --out $RUN/A_dry --arm seg_seq_all --dry-run

# 2. the matched arms (same seed, steps, eval rows, noise schedule)
for ARM in seg_seq_all seg_seq_newrows seg_seq_lower2 seg_comp_all \
           control_scramble control_no_distill control_seg_base; do
  python3 $D/pkgA_interface/train_interface.py --model-dir $M --pocket-root $P \
      --train-manifest $DATA/train.jsonl --dev-manifest $DATA/dev.jsonl \
      --test-manifest $DATA/test.jsonl --out $RUN/A_$ARM --arm $ARM
done

# 3. free-running evaluation of the primary arm (serving decoding: temp .3, eos -1)
python3 $D/pkgA_interface/evaluate.py --model-dir $M --pocket-root $P \
    --manifest $DATA/test.jsonl --contract $RUN/A_seg_seq_all/interface_contract.json \
    --checkpoint $RUN/A_seg_seq_all/seg_seq_all.safetensors \
    --out $RUN/fr_seg_seq_all --rows 32 --seeds 11,29
```

`evaluate.py` also takes `--asr-command "<cmd> --wavs {wavs} --manifest {manifest} --out {out}"`.
The command must write JSON with `"cer": {"student": x, "teacher_cfg2": y}`;
without it the verdict is `INCONCLUSIVE_NOT_MEASURED` (never PASS). The same
command should be run on the teacher's own WAVs first: an uncalibrated recogniser
on generated speech is the campaign's most repeated measurement failure.

## Artifacts

| file | content |
|---|---|
| `interface_contract.json` | the vocabulary contract (symbol → row, native/invented, init sources) + digest |
| `results.json` | spec, schedule, trainable count, model/manifest/tokenizer hashes, check counts, `before`/`after` held-out gap, relative gap closed, retention on the original ids, logs, per-row gaps |
| `<arm>.safetensors` + `.json` | only the tensors an interface can change, with the contract digest |
| `latents/` | Mimi latent cache (shared with B1/B2) |
| `checks_*.json` | written only when a check fails |

## Primary readout (pre-registered)

`results.json:z_rel_mse_mean` on held-out rows, per arm, plus:

* `relative_gap_closed = 1 − after/before`;
* `retention.delta_z_rel_mse` — the *same* model evaluated on the **original**
  ids before and after training. Any negative value means the migration moved
  shared pretrained rows; this is the catastrophic-forgetting probe, and it is
  the reason `seg_seq_newrows` exists.

`before` on the primary arm is itself the "table-only migration" number: the
student with the pretrained weights reading `seg_seq` ids. On the CPU fixture it
was 0.0049 relative (0.5 %), but that fixture is tones — the real number is what
B1 measures properly with its wrong-transcript normaliser.

## Decision criteria (pre-registered)

| verdict | criterion |
|---|---|
| `VALID_POSITIVE` | `seg_seq_all` (or `_newrows`) held-out `relative_gap_closed` ≥ 0.5, **and its after-gap is at most half of `control_scramble`'s after-gap**, **and** free-running CER delta vs teacher ≤ +2 points absolute, **and** frame-limit hit fraction ≤ 0.25 |
| `VALID_NEGATIVE` | the primary arm's gap closure is within the scramble control's (bootstrap CI includes 0) **and** B1 reports `R(seg_seq) ≥ 0.7` |
| `INCONCLUSIVE` | gap closes but free-running CER is not measured, or the scramble control closes as much |
| `INVALID_IMPLEMENTATION` | any check `FAIL` (parity, gradient routing, EOS, prompt, table copy, OOV) |
| `INVALID_MEASUREMENT` | the recognition scorer is not calibrated on the teacher's own WAVs, or `before` differs from B1's `seg_seq` condition at the same rows/seed |
| `INFRASTRUCTURE_FAILURE` | model/data load, OOM, timeout |

A completed arm with a flat gap is a **negative about table-only migration at
that step count**, not about the model's capacity: the same code with
`seg_seq_lower2` and 1,500 steps is the follow-up.

## Estimated GPU cost

Measured base rate from the campaign's own ledger: ≈0.15 s per optimizer step for
one row of ≈250 frames on a DGX worker. With `batch_size=8`, ≈1.2 s/step.

| item | estimate |
|---|---|
| one arm, 400 steps, batch 8 | ≈8 min |
| 7 arms | ≈1 GPU-h |
| `seg_seq_lower2` (backward through layers 0–1) | +20 % |
| evaluations (before/after/retention, 64 rows, 3 passes each) | ≈2 min per arm |
| free-running eval, 32 rows × 2 seeds × 3 arms, 375 frames | ≈15 min |
| **total** | **≈1.5–2 GPU-h**, plus 0.2 GPU-h for B1 |

Scale-up (1,500 steps, 16 rows/batch, 4 languages, 800 rows) multiplies the
training part by ≈10 ⇒ ≈12 GPU-h, which is the campaign's whole remaining
envelope; do not start it without B1's verdict.

## Data requirements (the hard part)

The campaign's existing corpora are small, one-utterance-per-speaker, and their
`speaker` column is not always a speaker. This package's contract will **silently
produce zero usable rows** on such a corpus (it drops and counts them), so:

* ≥ 2 utterances per speaker per split (a prompt must exist);
* ≥ 4 trained languages, ≥ 300 train rows, ≥ 60 held-out rows, ≥ 3 held-out
  speakers;
* `transcript` present, so the prompt-text leak check can run;
* rows ≤ 20 s (longer ones are rejected, never cropped).

If the corpus cannot satisfy this, the honest next step is corpus preparation and
not a training run: a one-speaker corpus makes the voice prompt a constant and
the student can absorb speaker identity into the text table (the D3 defect).

## CPU preflight already run (evidence)

| item | result |
|---|---|
| 53 pure tests | PASS |
| 9 real-model CPU tests | PASS |
| `--dry-run` on the synthetic fixture (12 train / 4 dev rows, tones) | COMPLETE; all static/data/model checks PASS; `before` `z_rel_mse` 0.00487, `after` 0.00487 after 2 steps |
| 3-step run + checkpoint | COMPLETE, 4,104,192 trainable params, contract + checkpoint + sidecar written |
| `evaluate.py` on that checkpoint (2 rows × 3 arms, max 30 frames) | COMPLETE, 6 WAVs, paired duration deltas, verdict `INCONCLUSIVE_NOT_MEASURED` |
| retention probe | `z_rel_mse` on original ids: 0.0 before, 1.4e-9 after 3 steps (parity is exact on real weights) |

## Remaining GPU-side validation

1. Confirm all checks PASS on real manifests (in particular
   `prompt_independence`, `holdout_disjointness`, `vocabulary_coverage`).
2. Confirm `retention.before == 0.0` exactly on the real model (it was 0.0 on
   CPU; a nonzero value would mean the expanded table is not an exact copy).
3. Run the 7 arms and read `relative_gap_closed` against `control_scramble`.
4. Run `evaluate.py` with a calibrated scorer and check `max_frames_hit_fraction`
   before believing any CER comparison.
5. A second seed on the primary and control arms (the campaign has been bitten by
   single-seed conclusions repeatedly).

## Known limitations

* Teacher-forced z-matching is a *precondition*, not a phonetic result. The
  free-running readout is a separate measurement with its own failure modes.
* `seg_seq` sequences are ≈23 % longer than the teacher's pieces on the
  illustrative inventory. Rows above the 50-token serving limit must be reported
  separately (`length_compat` does) and never silently truncated.
* The eval uses the plain (unscrambled) scheme for every arm, including the
  scramble control; the *matched* gap comparison lives in `train_interface.py`.
* No `E_lang` arm is included: the campaign has no evidence that language tags
  help, and adding one doubles the matrix. It is a one-line change (`--arm` spec)
  if B1/B2 justify it.
* The invented-row initialisation (mean of the tokenizer's own pieces for that
  symbol) is a design choice; `seg_seq` needs few of them, `seg_comp` many, so
  the comparison between the two schemes is partly an initialisation comparison.
  The contract records every initialisation source so this is auditable.
