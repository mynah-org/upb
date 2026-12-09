# DeepSeek independent experiment workstream — UPB

Third independent workstream for the Universal Phonetic Backbone campaign.
Everything here is self-contained: **no canonical document, no Fable/Neon
directory, and no remote laboratory state is modified.**

```
upb_lab/                shared implementation (one copy, used by every package)
  ipa.py                IPA segmentation: marker / stress / base / modifiers
  features.py           factorized features + collision and one-feature-pair audits
  vocab.py              symbol -> pretrained-row contract (native reuse or invention)
  sequences.py          per-arm id sequences, including the length-matched scramble control
  batch.py              collation with exact EOS supervision; voice-pad position control
  objectives.py         teacher-z distillation + flow anchor + EOS; matched noise
  model.py              real Pocket plumbing: expand table, gradient masking, sampler
  data.py               manifests, same-speaker prompt contract, latent cache
  checks.py             the correctness suite (14 checks)
  samples.py            illustrative IPA inventory (labelled; not corpus statistics)
bin/
  audit_contract.py     CPU: contract cost per scheme (no weights, no GPU)
  make_plumbing_fixture.py  CPU: synthetic WAV fixture for pipeline tests only
pkgA_interface/         A: genuine phonetic interface migration (train + evaluate)
pkgB_rekey/             B1: the teacher rekey gap (zero training)
pkgB_features/          B2: counterfactual feature directions (zero training)
tests/                  53 CPU tests + 9 real-model CPU tests (skipped without a model)
handoffs/               READY handoffs, one per package
```

## Handoffs

| file | package | state |
|---|---|---|
| `handoffs/B1_REKEY_GAP_READY.md` | B1 teacher rekey gap | READY, CPU-preflighted, ~0.2 GPU-h to run |
| `handoffs/A_INTERFACE_MIGRATION_READY.md` | A interface migration | READY, CPU-preflighted end-to-end, ~1.5–2 GPU-h |
| `handoffs/C_CHECKS_AND_B2_FEATURES_READY.md` | C checks + B2 feature directions | READY, CPU-preflighted, ~0.3 GPU-h |
| `handoffs/CPU_PREFLIGHT_LOG.md` | — | the exact commands and outputs behind the claims above |

One-command preflight: `MODEL_DIR=… POCKET_ROOT=… ./bin/preflight_cpu.sh`.

## Why these experiments

The campaign's negative results share one structure: an intervention is applied
to a *conditioning path* whose influence on the frozen generator has not been
separated from (a) how the model reads its input, (b) where the input sits, and
(c) which part of the output the measurement can see. Every package here is
built so that one of those separations is the experiment.

| package | separates | cost |
|---|---|---|
| B1 rekey gap | "the reader is segmentation-invariant" vs "the reader is bound to its piece dictionary" | ~0.2 GPU-h, no training |
| B2 feature directions | "features are a transferable basis in the pretrained table" vs "rows are arbitrary" | ~0.3 GPU-h, no training |
| A interface migration | "re-keying is learnable" vs "sequence-length/position adaptation" (via a length-matched scramble control) | ~3–5 GPU-h for 7 arms |
| C checks | implementation validity from measurement validity | CPU |

B1 runs **before** A on purpose: if the pretrained reader is nearly
segmentation-invariant, A is a cheap re-keying problem; if it is not, no amount
of table training without backbone adaptation will do, and A must be designed
differently. A can be launched in parallel, but its interpretation is gated on
B1.

## Quick start (CPU, no model)

```bash
cd ~/upb-independent-reviews/deepseek-experiments
python3 -m pytest tests -q                     # 53 pure tests
python3 bin/audit_contract.py --tokenizer <tokenizer.json> --n-bins 4006 \
        --manifest <data>/train.jsonl --out runs/contract_audit.json
```

## With a released snapshot (CPU is enough for the preflight)

```bash
export UPB_MODEL_DIR=/path/to/hf_v3        # contains model.safetensors, model.yaml, tokenizer.json
export UPB_POCKET_ROOT=/path/to/pocket-tts # contains pocket_tts/ and training/
python3 -m pytest tests/test_real_model.py -q          # 9 real-model checks
python3 bin/make_plumbing_fixture.py --out runs/fixture
python3 pkgA_interface/train_interface.py --model-dir $UPB_MODEL_DIR --pocket-root $UPB_POCKET_ROOT \
    --train-manifest runs/fixture/train.jsonl --dev-manifest runs/fixture/dev.jsonl \
    --out runs/A_dry --arm seg_seq_all --device cpu --dry-run
```

## What the numbers already say (CPU, no GPU, no training)

Measured on the real Mixed23 tokenizer (`n_bins=4006`) over the illustrative
inventory in `upb_lab/samples.py` (61 short words, 8 languages; *not* corpus
statistics):

| scheme | symbols | native rows | invented rows | mean length | teacher length |
|---|---:|---:|---:|---:|---:|
| `seg_seq` (this package) | 64 | 56 (87.5 %) | **8** | 6.03 | 4.90 |
| `seg_comp` (canonical bundled) | 70 | 50 (71.4 %) | **20** | 5.66 | 4.90 |

The canonical compact scheme bundles every modifier into the segment key, so it
needs a pretrained row per *bundle*; most do not exist (`rː aː tː ɛː iː ɔː ɑː yː
ɔ̃ r̝ r̩ k͡x ...`). Emitting the word marker as its own symbol and the modifiers as
their own symbols (`seg_seq`) instead reuses nearly every pretrained row. With
the `▁`-glued word-initial style the invented count rises again
(`seg_comp_fused`: 21, `seg_seq_fused`: 9).

Implication for Package A: **the interface design choice changes how much of the
text table has to be relearned by a factor of 2.5** on this inventory. That is a
testable claim, not an aesthetic one — B1 and A measure whether the invented rows
are what limits the migration.

## Scientific classification (used by every package)

Each script writes one of these verdicts into `results.json`, with the reasons.

| verdict | meaning |
|---|---|
| `VALID_POSITIVE` | pre-registered criteria met with a matched control and a paired interval |
| `VALID_NEGATIVE` | pre-registered negative criteria met; the hypothesis is rejected for the tested scope |
| `INCONCLUSIVE*` | measurement missing / interval too wide / a control failed to separate the explanations |
| `INVALID_IMPLEMENTATION` | a contract, gradient, EOS, prompt or parity check failed: **no scientific reading is allowed** |
| `INVALID_MEASUREMENT` | the instrument itself failed its own control (e.g. the `orig` condition is not zero) |
| `INFRASTRUCTURE_FAILURE` | the model/data/GPU could not be loaded |

A run that completes is not a run whose hypothesis was tested. The check suite
runs before training and aborts with `INVALID_IMPLEMENTATION` (exit 2) without
writing a checkpoint.

## Where I disagree with the other workstreams

1. **Fable's P1 control arm is the untouched interface, not a structural
   control.** `control:0.0` (student reads the original pieces) measures whether
   the harness is a no-op; it cannot separate "the student learned phone-level
   structure" from "the student learned to read a prefix of a different length".
   A is built around a **length-matched scramble** (same length, same symbol
   marginal, same word-marker positions, order destroyed) plus a
   **voice-padded position control**, so the two explanations are separable.
2. **The canonical `▁X` word-initial style is expensive and unnecessary.** For
   this tokenizer, `▁` is a standalone piece and most single-letter word-initial
   pieces do not exist; gluing the marker invents a row per word-initial symbol
   (see the table above). Emitting the marker as a symbol is closer to what the
   tokenizer itself does (`encode("r")` → `▁`, `r`) and needs an order of
   magnitude fewer invented rows. Measured, not asserted.
3. **Neon's factorized-frontend proposal presumes features are the right
   basis.** B2 tests the pretrained table directly: do single-feature difference
   directions transfer to held-out symbol pairs, and do two directions superpose?
   If not, an atomic segment table is the honest design and a factorized frontend
   has no basis to compose on. The package also keeps an explicit
   collision audit: `seg_comp` collides `n`/`n̪` and `r`/`r̝` in feature space,
   which is exactly the PanPhon failure mode that invalidated the earlier P4.
4. **Codex's queue entries report `INCONCLUSIVE` for completed diagnostics.** I
   keep the distinction the campaign needs: `INCONCLUSIVE` is a scientific
   outcome, `INVALID_IMPLEMENTATION` is not, and a *completed* zero-training
   measurement (B1/B2) is neither — it is a measurement whose verdict is one of
   the two pre-registered outcomes.

## What nothing here can conclude

* No acoustic or intelligibility claim comes from a teacher-forced z-gap. A
  small z-gap is a *precondition* for behavioural equivalence, not a phonetic
  result.
* `VALID_POSITIVE` in B1/B2 is a statement about the *frozen reader*, not about
  generated speech.
* A synthetic fixture run (`runs/fixture`) is plumbing evidence only.
* A failed arm at 400 steps is not an architectural ceiling.
