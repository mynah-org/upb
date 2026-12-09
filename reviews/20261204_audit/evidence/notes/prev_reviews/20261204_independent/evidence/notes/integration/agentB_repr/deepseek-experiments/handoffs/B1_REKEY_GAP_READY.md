# B1 — teacher rekey gap: READY for integration

Status: implemented, CPU-preflighted end-to-end on the real Mixed23 snapshot
(forward-only, no training). GPU-side work is **one command per dataset**.
Author: DeepSeek workstream. Date: 2026-11-30.

## Package location

```
~/upb-independent-reviews/deepseek-experiments/
  pkgB_rekey/rekey_gap.py         the experiment
  upb_lab/{ipa,features,vocab,sequences,batch,model,data,checks}.py
```

## Scientific hypothesis (and its competitor)

With the **pretrained weights untouched** and the **same audio**, does the
per-frame backbone output `z` change much when the same IPA string is presented
with a different segmentation?

* **H-R** — the reader is close to segmentation-invariant ⇒ a phonetic interface
  migration is a *re-keying* problem worth solving with table training.
* **H-R′** — the reader is bound to its piece dictionary ⇒ a new segmentation is
  as foreign as wrong text ⇒ the backbone itself must be adapted.

The measured quantity is an effect *ratio*, not a raw loss:

```
R(condition) = gap(condition) / gap(wrong_transcript)
gap          = sum_t ||z_cond(t) - z_orig(t)||^2 / sum_t ||z_orig(t)||^2
```

The denominator exists because raw `z` gaps are dominated by everything both
conditions share (audio, voice prompt, positions). Without it, a 0.5 % raw gap
looks like invariance when it is dilution.

## Conditions (all on the same audio rows)

| condition | what it is | why it is here |
|---|---|---|
| `orig` | the teacher's own SentencePiece ids | must be exactly 0 (instrument check) |
| `seg_seq` | marker + stress + base + one symbol per modifier | the interface this package proposes |
| `seg_comp` | marker + bundled segment | the canonical compact scheme |
| `seg_base` | modifiers deleted | information ceiling |
| `scramble` | `seg_seq` with the symbols permuted | order-sensitivity control |
| `voice_pad` | `orig` ids behind `k` extra voice frames | absolute-position control |
| `wrong` | another row's transcript | the normaliser (1.0 by construction) |

`seg_seq`/`seg_comp` ids go through the **expanded** table (pretrained rows are
copied bit-for-bit, invented rows are initialised from the tokenizer's own
pieces). At step 0 `model.flow_lm` *is* the pretrained reader, which the check
suite verifies (`table_copy` bitwise, `zero_init_parity` on pretrained ids).

## Prerequisites

* A released snapshot directory with `model.safetensors`, `model.yaml`,
  `tokenizer.json` (Mixed23 `v3-wip`, `n_bins=4006`). The script fails loudly if
  the tokenizer size and the config disagree.
* A Pocket checkout with `pocket_tts/` **and** `training/` (verified against
  `9e8413e`; `training.modules.builders.build_models`,
  `TrainableTTS.backbone_z`, `trainable.flow.loss`).
* Two JSONL manifests: `--vocab-manifest` (the rows the symbol contract may use;
  use the *training* manifest so the contract matches Package A) and `--manifest`
  (the rows to measure, held out). Each row: `audio`, `ipa`, `language`,
  `speaker`, optional `transcript`.
* Audio must be readable by `soundfile`; rows longer than 20 s and rows without a
  same-speaker prompt are dropped and counted.

## Commands

```bash
D=~/upb-independent-reviews/deepseek-experiments
M=${UPB_MODEL_DIR}          # snapshot directory
P=${UPB_POCKET_ROOT}        # pocket-tts checkout
DATA=<dir with train.jsonl / dev.jsonl / test.jsonl>

# 0. CPU, no GPU: contract cost + pure tests (seconds)
python3 -m pytest $D/tests -q
python3 $D/bin/audit_contract.py --tokenizer $M/tokenizer.json --n-bins 4006 \
    --manifest $DATA/train.jsonl --out $RUN/contract_audit.json

# 1. the experiment (~0.2 GPU-h: 64 rows x 7 conditions, forward only)
python3 $D/pkgB_rekey/rekey_gap.py \
    --model-dir $M --pocket-root $P \
    --vocab-manifest $DATA/train.jsonl --manifest $DATA/test.jsonl \
    --rows 64 --batch-size 8 --device cuda \
    --out $RUN/B1_rekey
```

If the manifests use `/root/upb-remote/...` paths, pass
`--path-map /root/upb-remote=/path/to/evacuation` (repeatable) rather than
editing the manifests.

## Artifacts

| file | content |
|---|---|
| `results.json` | per-condition `R`, paired bootstrap 95 % CI, mean cosine, flow loss, last-frame EOS logit, verdict + reasons, all per-row records |
| `checks` block | `static`, `eos`, `table_copy` counts (must be all PASS) |
| `latents/` | cached Mimi latents (reused by Package A for the same rows) |

## CPU preflight already run

| check | result |
|---|---|
| 53 pure tests | PASS |
| 9 real-model tests (Mixed23, CPU) | PASS, including bitwise table copy, zero-init parity, gradient routing, Mimi round-trip, free-running sampler |
| end-to-end on the synthetic plumbing fixture (4 rows, CPU) | COMPLETE, verdict `INCONCLUSIVE_ORDER_INSENSITIVE` — see below |
| end-to-end on real audio | **not run** (no local corpus). This is the GPU-side step. |

The fixture's numbers are meaningless (tones, 4 rows); what it validates is the
plumbing, the ratio arithmetic, the bootstrap and the classifier. It also
demonstrates that the classifier can *refuse* to interpret a measurement: on the
fixture, `scramble/wrong` was 0.437 < 0.8, so the verdict was not "H-R holds"
but "the metric cannot separate symbol identity".

## Decision criteria (pre-registered)

| verdict | criterion |
|---|---|
| `VALID_POSITIVE` (H-R) | `R(seg_seq) <= 0.35` **and** `R(seg_comp) <= 0.35`, bootstrap 95 % CI upper < 0.60, and `R(scramble) >= 0.80` |
| `VALID_NEGATIVE` (H-R′) | `R(seg_seq) >= 0.70` with CI lower > 0.50 |
| `INCONCLUSIVE` | `0.35 < R(seg_seq) < 0.70`, or CI too wide |
| `INCONCLUSIVE_ORDER_INSENSITIVE` | `R(scramble) < 0.80`: the reader barely reacts to symbol order. This is **a finding about the reader**, not a failed run — see the follow-up below |
| `INVALID_MEASUREMENT` | `orig` gap ≠ 0, or a condition missing |
| `INVALID_IMPLEMENTATION` | any static/EOS/table-copy check fails |

## GPU-side validation that remains

1. Run on ≥ 64 held-out rows from ≥ 4 languages (one of them non-Latin-script,
   e.g. `yo`/`zu`, so the tone path is exercised).
2. Confirm `orig == 0.0` and `R(wrong) == 1.0` exactly.
3. Report `R(voice_pad)`: if it is close to `R(seg_seq)`, the segment-id effect is
   *positional* rather than symbolic.
4. Read `R(seg_base)` against `R(seg_seq)`: on the fixture they were nearly
   equal; on real speech `seg_base` should be clearly worse. If it is not, the
   texts do not exercise the deleted marks and the arm must be re-chosen.

## The order-spectrum follow-up (`--mode order`)

If the scramble control fails, the same script answers *why* without new code:

```bash
python3 $D/pkgB_rekey/rekey_gap.py ... --mode order --rows 64 --draws 3 --out $RUN/B1_order
```

It corrupts the teacher's own id sequence in two orthogonal ways and reports the
gap normalised by the wrong-text gap, as a curve over the number of corrupted
units:

* **swap** — `k` disjoint transpositions: the symbol multiset is preserved, order
  is destroyed;
* **substitute** — `k` symbols replaced by other symbols of the vocabulary: order
  is preserved, identity is destroyed.

`VALID_POSITIVE_ORDER_WEAK` = one swap already produces ≥ 0.8 of the wrong-text
gap (the per-frame state is close to a bag of symbols; text-side local control
has no lever, which *predicts* that only an explicit timeline/occupancy injection
at the flow boundary can work). `VALID_NEGATIVE_ORDER_GRADED` = one swap ≤ 0.5 and
the full permutation ≥ 0.7 (order matters; the campaign's negative local-control
results need another explanation). Artifacts: `results_order.json` with both
curves, realised unit counts and per-row records. Cost: another ≈0.1 GPU-h.

## What a failed scramble control means

If `R(scramble) < 0.8` on the real corpus, the frozen reader is nearly
order-invariant at the `z` level. That has two consequences, both large:

* it explains why single-token steering, local residual adapters and
  per-phone conditioning all produced global changes: the reader barely
  represents token order, so "put the phone here" has no lever;
* it *predicts* that a timeline/occupancy mechanism (which injects position
  explicitly at the flow boundary) must beat any text-side intervention — which
  is what Phase 8's atomic timeline arm weakly showed.

Follow-up in that case: measure order-invariance directly (permutation spectrum:
`R` vs number of swaps, per layer, per frame), and re-run C24/C25-style
attention/ablation with the permutation baseline. Do **not** start Package A's
long arms before this is settled.

## Follow-ups by outcome

* **H-R positive** → run A with `table=newrows` first (cheapest), expect the gap
  to close quickly; then test whether `seg_seq` (fewest invented rows) beats
  `seg_comp` at equal steps.
* **H-R′ negative** → A's `seg_seq_lower2` arm is the informative one; also
  measure the teacher with *randomised row order* (a permutation of the table)
  to show the reader is bound to row identity rather than to segmentation.
* **Positional** (`R(voice_pad)` large) → the migration needs a positional
  correction (e.g. pad the text prefix to the length the model saw in training),
  which is a cheap architectural fix worth testing before any weight adaptation.

## Known limitations

* Teacher-forced only, and only on the frames of the given audio; nothing here is
  free-running evidence.
* `R` is defined against *one* reference (a wrong transcript from the same
  batch). With a single row per batch the reference is the row itself and the
  ratio is undefined — use `--batch-size >= 4`.
* Rows are dropped (counted) when they have no same-speaker prompt or exceed
  `max_seconds`; a corpus of single-utterance speakers yields zero rows by
  design. This is the same contract Package A uses.
* The invented rows are initialised from the tokenizer's own pieces; a different
  initialisation would change `R(seg_seq)` somewhat. The initialisation is
  recorded per row in the contract, so the experiment is reproducible.
