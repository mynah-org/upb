# Sol review request — A20H-v1 (hybrid base segment + gated pharyngealisation lane), worker A, weekend 2

**Ask:** independent implementation review before GPU. Look for bugs, confounds and mismatches between the code and the PREREG.
Do not frame the review around our expected outcome.

## What it is (PREREG_A20H.md)
- The A20 held teacher is frozen. ðˤ is held out of the backbone and of the interface.
- Three interface arms at matched capacity, data, steps and seed:
  - **fac** (existing A20-enc-ho, reused): the released factorised CPE.
  - **hyb**: hybrid_cpe.HybridCPE. The base path is the released encoder, fed the features with the "pharyngealized" column
    zeroed. One shared d_model event vector u is added at pharyngealised segments, gated by sigmoid(w·h_ctx + b).
  - **hybp**: the same architecture, but during training only the lane flags are permuted within the row and context class.
- Evaluation: the 297 A20 items, seeds 11 and 12, Kabyle L12 probes (validated cells only).
  - Seed-11 fac / upb / table / ceil outputs are the A20 wavs. They are rescored with --tokens-out after a bitwise regeneration
    check.

## Files
- **code/hybrid_cpe.py**: the new encoder.
- **code/train_cpe_hybrid.py** + **train_cpe_hybrid.diff**: a minimal patch of the released trainer.
- **code/a20h_gen.py**: generation.
- **code/a20h_an.py**: readout and decision rule.
- **code/a20h_*.sh**: job wrappers.
- **parity_cpu.json**: CPU parity results.
- **smoke/**: 2-step trainer smokes and the CPU generation smoke.
- **REQUIRES_A20H.txt / EXPECT_*.json**: the queue admission specs.

## Already verified on CPU
- **Factorised code path.** The original trainer and the patched copy give a bitwise-identical checkpoint after 2 steps.
- **Zero lane = released encoder.** Bitwise equal on 4,355/4,355 HO rows without a pharyngealised segment, and equal to the parent
  on base features for 765/765 rows with one.
- **Lane locality.** A nonzero lane moves only the pharyngealised positions.
- **Lane init.** No torch-RNG draw.
- **Parameter counts.** 896,514 vs 895,233 (+0.143 %).
- **Permutation.** Deterministic, absent in eval mode. HO train: 870 flags in 737 rows, 830 moved, 7 unmovable.
- **Hybrid trains.** Both hybrid arms train 2 steps and export hybrid_config.json.

## Please check in particular
1. **Lane placement.** The residual is added after the RMS × gain normalisation (output space). Is the output-space lane the right
   operationalisation of "a modifier state available to the decoder independently of the segment vector"? Is there a leak that
   lets the hybrid see ðˤ-specific information?
2. **Control strength.** The permuted control moves flags within the same row and context class (C/V × initial/medial/final). Is
   it a fair equal-capacity negative control, or so weak (or so strong) that hyb − hybp is uninformative? Alternatives worth
   preferring?
3. **Holdout path.** `--holdout-segments ðˤ,ðˤː` removes ðˤ rows. Are zˤ / sˤ / tˤ / rˤ rows (which train u) present as intended?
   Any path by which ðˤ reaches training?
4. **Reusing fac.** Is reusing the A20-enc-ho checkpoint as the factorised arm acceptable? Is the bitwise regeneration gate on
   3 items enough to reuse the seed-11 A20 wavs?
5. **Decision rule.** Does a20h_an.py match the PREREG? Points to check:
   - CC/MF handling;
   - the bootstrap resampling both systems together;
   - d = hit − fa on medial ∪ final;
   - the PASS / FAIL / INCONCLUSIVE logic;
   - the two-branch interpretation, fixed before the A20P outcome.
6. **Expected counts.** Is the census-based token universe right (expected tokens built from text with stit.ctc_tail and the
   kab_g2p flags)?
7. **Matching.** Anything that breaks matching between arms: the prompt draw, the language argument (null), decoding, delta
   application order (held, then ceil, in-place +/−, as A20).

Budget: about 45 GPU-min (2 × 12 min training + 21 min generation), booked 60.
