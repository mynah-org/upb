# C + B2 — correctness suite and counterfactual feature directions: READY

Two deliverables in one handoff: the reusable check suite that every experiment
here calls (**C**), and a zero-training representation experiment (**B2**).
Date: 2026-11-30.

## C — `upb_lab/checks.py`

Fourteen checks, each mapped to a historical failure it prevents. Every script
calls them before training and writes the counts into `results.json`; a `FAIL`
aborts with `INVALID_IMPLEMENTATION` and no checkpoint.

| check | prevents |
|---|---|
| `table_copy` | an "expanded" table that does not reproduce the pretrained rows bit-for-bit |
| `zero_init_parity` | a factorized/expanded path that is not a no-op at init (teacher ids ⇒ same `z`, tolerance 1e-5, measured 0.0 on Mixed23/CPU) |
| `token_range` | a symbol sharing a row with the padding row or the masked-fill row |
| `native_reuse` | a "native" row that does not match `token_to_id`, or an invented row with no recorded source |
| `word_boundary` | the marker not once-per-word, or doubled |
| `feature_collisions` | a *pre-registered* contrast that the features cannot represent (the PanPhon `r`/`ɾ` failure) |
| `preprocessing_parity` | two code paths producing different ids for the same text (the two divergent feature functions of B24) |
| `vocabulary_coverage` | a held-out symbol encoded through a zero row instead of being dropped and counted |
| `eos_supervision` | no positive EOS target (the all-valid mask defect), a hole in the valid prefix, or a valid frame after the EOS target |
| `gradient_paths` | a trainable tensor with no gradient, a frozen tensor with one, or a frozen table row moving (bitwise 0 required) |
| `matched_noise` | flow-loss noise that is not a pure function of `(seed, step)`, so arms are not matched |
| `prompt_independence` | a voice prompt that is the target itself, or another speaker's |
| `holdout_disjointness` | a speaker shared by train and test |
| `length_compat` | sequence lengths against the 50-token serving limit (recorded, never used to crop) |

In addition, `upb_lab/vocab.py` refuses an edited contract (`digest` mismatch),
`upb_lab/data.py` rejects (never crops) over-long rows and rows without a
same-speaker prompt, and `upb_lab/batch.py` guarantees exactly one EOS slot per
row.

Run: `python3 -m pytest tests -q` (53 pure tests) and
`python3 -m pytest tests/test_real_model.py -q` (9 real-model tests, need
`UPB_MODEL_DIR` + `UPB_POCKET_ROOT`).

## B2 — `pkgB_features/feature_directions.py`

**Hypothesis H-F**: the pretrained text table contains linearly transferable
directions for declared phonological features. Competitor **H-F′**: rows are
effectively arbitrary and only per-symbol rows carry information — in which case a
factorized frontend has no basis to compose on and an atomic segment table is the
honest design.

Method (no training, teacher-forced):

1. from the contract's symbols, take pairs differing in **exactly one** declared
   feature (`features.single_feature_pairs`);
2. split per feature into fit / **held-out** pairs;
3. `d_f = normalise(mean(e_y − e_x))` over fit pairs, `e` = pretrained row;
4. for a held-out pair, in a fixed audio context and fixed carriers
   (`ˈka{k}a`, `ˈt{k}pa`):
   `dz_natural = z(y) − z(x)` vs `dz_intervention = z(x + d_f) − z(x)`; readout is
   their cosine;
5. controls: 5 matched-norm random directions (null) and the same direction
   applied to a symbol that does not carry the feature (wrong target);
6. superposition: `‖dz_{f+g} − dz_f − dz_g‖ / ‖dz_{f+g}‖`, reported only for pairs
   whose individual directions are effective (a linearity number over two
   ineffective directions is trivially 0/0 and is marked not interpretable).

```bash
python3 $D/pkgB_features/feature_directions.py --model-dir $M --pocket-root $P \
    --contract $RUN/A_seg_comp_all/interface_contract.json \
    --manifest $DATA/test.jsonl --rows 8 --device cuda --out $RUN/B2_features
```

Artifacts: `results.json` with per-feature held-out cosines, null distributions,
wrong-target controls, bootstrap CI, superposition residuals, collisions, verdict.
Cost: ≈0.3 GPU-h (a few hundred teacher-forced forwards of short prefixes).

| verdict | criterion |
|---|---|
| `VALID_POSITIVE` | ≥ 1 feature with held-out cosine ≥ 0.5 above the null p95, and superposition residual ≤ 0.5 for its interpretable pairs |
| `VALID_NEGATIVE` | every feature's held-out cosine inside the null |
| `INCONCLUSIVE_MIXED` | some features positive, others not (report per feature; do not average them) |
| `INVALID_IMPLEMENTATION` | no feature has ≥ `--min-pairs` native pairs, or a required contrast collides |

CPU preflight: end-to-end on the fixture, verdict `VALID_NEGATIVE` (tones, 2 audio
contexts — meaningless data, valid plumbing); superposition residual ≈0.02 on four
pairs, i.e. the *mechanism* is additive at the embedding level, which is exactly
why the "effective direction" guard exists.

Limits: a positive result is a statement about the frozen reader's input geometry,
not about generated audio; carriers are synthetic and fixed; the direction is a
mean over a handful of pairs, so per-feature variance is large and must be read
from the per-pair values, not only the mean.
