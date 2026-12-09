# CPU preflight log — what was actually executed

Machine: authoring laptop (Apple Silicon, Python 3.10, torch 2.7.1, CPU only).
Snapshot: local HF cache copy of `gabrione/pocket-tts-phonemes-multilang` `v3-wip`
(`model.safetensors` SHA-256 `08d0698a…840d7e`, `tokenizer.json` SHA-256
`d2acc81a…1f7d66`, `n_bins=4006`).
Pocket source: `.work/research-src/pocket-tts` (`9e8413e`), which contains both
`pocket_tts/` and `training/`.
Reproduce: `MODEL_DIR=… POCKET_ROOT=… ./bin/preflight_cpu.sh runs/preflight`.

**No GPU was used and no remote state was touched.**

## 1. Pure tests — 53 passed

```
tests/test_ipa.py           11 checks  segmentation, marker placement, schemes, no dropped marks
tests/test_features.py      10 checks  r/ɾ and e/ɛ separation, unknown handling, collisions, pairs
tests/test_vocab.py          8 checks  native reuse, invented-row provenance, OOV raises, digest
tests/test_sequences.py      8 checks  arms, scramble control invariants, mixed arm
tests/test_batch_objectives.py 12     EOS slot, masks, objective, gradient masking, parity
tests/test_checks.py         6 checks  prompt contract, holdout disjointness, lengths
```

## 2. Real-model checks — 9 passed (18.9 s)

Including: bitwise table copy, zero-init parity on pretrained ids, gradient
routing with a frozen table receiving exactly zero row gradients, Mimi
round-trip (`T × 1920` samples), free-running generation through
`TrainableTTS.generate`, and the factorized projection starting at zero.

Observed contract costs on the illustrative inventory (matches the README table):

```
seg_seq:  54–64 symbols, 52–56 native, 2–8 invented   (native share 0.95–0.88)
seg_comp: 60–70 symbols, 46–50 native, 14–20 invented (native share 0.77–0.71)
```

## 3. Contract audit (`bin/audit_contract.py`) on the real tokenizer

61 illustrative words, 8 languages. Teacher pieces: mean 4.90, p50 5, max 7.

| scheme | symbols | native | invented | mean len | max len | feature collisions |
|---|---:|---:|---:|---:|---:|---:|
| `seg_seq` | 64 | 56 | 8 | 6.03 | 9 | 1 (`ǃ` with bare combining marks, all unknown) |
| `seg_comp` | 70 | 50 | 20 | 5.66 | 8 | 2 (`n`/`n̪`, `r`/`r̝`) |
| `seg_base` | 62 | 55 | 7 | 6.03 | 8 | 1 |
| `seg_seq_fused` | 64 | 55 | 9 | 5.2 | 8 | 1 |
| `seg_comp_fused` | 70 | 49 | 21 | 4.9 | 7 | 3 |

Invented rows for `seg_seq`: `ʏ ɥ á à ā ́ ̀ k͡x` — i.e. characters the IPA
tokenizer has no row for, including precomposed tone-marked vowels (the Yoruba /
Xhosa / Shona tone path) and one Zulu click-affricate.

## 4. Package A dry run (synthetic plumbing fixture, 12 train / 4 dev rows, tones)

```
static checks  7 PASS / 0 FAIL
data checks    3 PASS / 0 FAIL   (prompts independent, speakers disjoint, EOS exact)
model checks   3 PASS / 0 FAIL   (gradient paths, parity, matched noise) + table_copy PASS
trainable      4,104,192  (conditioner.embed.weight only)
before z_rel   4.872e-3    after z_rel 4.871e-3   (2 steps)
retention      0.0 before → 1.4e-9 after (3-step run) on the original id path
```

The retention number is the useful one: with the real weights the expanded table
plus zero projection reproduces the pretrained model **exactly** on pretrained
ids (0.0), and three optimizer steps move that path by 1.4e-9 relative.

## 5. Package A free-running evaluation (same fixture checkpoint)

2 rows × 3 arms × 1 seed, `max_frames=30`, `temp=0.3`, `eos=−1`:
6 WAVs written, paired duration deltas computed, verdict
`INCONCLUSIVE_NOT_MEASURED` (no scorer), frame-limit hit fraction 0.67 (expected
for tones at 30 frames). This validates the plumbing and the *refusal* to
declare a result without intelligibility.

## 6. Package B1 rekey gap (same fixture, 4 rows, CPU)

```
orig 0.000   voice_pad 0.017   seg_seq 0.196   seg_comp 0.262
seg_base 0.209   scramble 0.437   wrong 1.000
verdict INCONCLUSIVE_ORDER_INSENSITIVE  (scramble/wrong = 0.437 < 0.8)
```

Numbers are meaningless (tones); what is validated is the ratio arithmetic, the
paired bootstrap, the `orig == 0` instrument check and the classifier's ability
to *refuse* an interpretation when the order control fails.

## 7. Package B2 feature directions (fixture, 2 audio contexts, CPU)

Four features had enough native pairs (`place:alveolar->palatal`,
`place:alveolar->postalveolar`, `voicing:voiced->voiceless`,
`voicing:voiceless->voiced`); verdict `VALID_NEGATIVE` on tones, superposition
residual ≈0.013–0.024 on four interpretable pairs. Same caveat: plumbing, not
evidence.

## Not run (requires the DGX workers / real corpora)

* Any training or measurement on real speech.
* Any intelligibility scorer (`evaluate.py --asr-command`).
* Manifests with real speaker ids: the local machine has no corpus, and the
  contract deliberately produces zero rows for one-utterance-per-speaker data.
