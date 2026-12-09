# A30 (English 24L vs Mixed23 ancestry × interface) — registration and feasibility, 2026-12-04 ~21:45 UTC (CPU only, ~30 min)

## Registered (VERIFIED on worker A, `register.json`, script `a30_register.py`)
- English 24L weights (voice cloning): HF cache kyutai/pocket-tts snapshot db04f0e653473e5c7333c69686ac92b7460b0c1d,
  `languages/english_2026-09_24l/model.safetensors`, 1,304,206,614 B, sha256 778b53dbb241068107362d9fc73e53751f5f1176ac4b690a7f96b4ad7d8b9f9a.
- English 24L weights (without voice cloning): kyutai/pocket-tts-without-voice-cloning snapshot a7056f505a4a8ca72d8b5fb1440071d6f1a35739,
  sha256 fc47778f1b4784638ce10a9417710607491dd765cd726e292ed24471fbbaff7a.
- Native tokenizer: same snapshot `tokenizer.json` (Unigram, 4,000 pieces, Metaspace; English text pieces, not IPA),
  sha256 prefix f498428e1eafee50 (full value in register.json); `tokenizer.model` d461765ae1795666….
- Config: archived Pocket TTS tree `upb-pocket-tts/pocket_tts/config/english_2026-09_24l.yaml` (pins weights rev 983151f1…,
  no-voice-cloning rev e7205b6e…, tokenizer rev 00eac05e…): 24 layers, d_model 1024, n_bins 4000, Mimi 24 kHz / 12.5 Hz.
- Licence: CC-BY-4.0 for the base model (as recorded in `upb-remote/labs/phoneme_tts/README.md`); Pocket TTS code MIT.
- Architecture parity with Mixed23 (08d0698a): 358 tensors each, identical names and shapes except the conditioner table
  (4,001 vs 4,007 rows). Mimi codec: 87/87 tensors bit-identical -> common codec/decoder settings are valid.

## Not feasible tonight (exact blockers) -> slot routed to A31/A31F per plan
1. Pieces path: the English parent reads English text pieces; the plans "archived English phonetic initialization recipe
   with original IDs intact" is the multi-stage IPA re-keying that produced the Mixed23 lineage (thousands of steps over
   the EU profile). No re-keyed English-24L IPA checkpoint at a dose comparable to Mixed23 is registered on the workers;
   1,500 matched steps from the raw English parent would measure IPA migration, not ancestry. Re-keying is excluded by the
   plan ("do not start a prolonged re-keying or infrastructure project").
2. Factorized-input path on the English parent: train_r1.py only trains the table/LoRA path; a CPE prefix adapter with a
   trainable matched-capacity text module and equal trainables (±1 %) does not exist in the trainers (train_cpe_distill
   trains only the encoder against a frozen teacher). Needs new code + two-step and full-EOS GPU smokes.
3. Data: `weekend/ancestry/*` needs corrected ta3 Tamil rows (on worker B; worker A has ta2 only) and quality-checked Hindi
   retroflex rows with audited identities; neither is staged on worker A.
4. English preservation anchors from a verified native replay source for the English parent are not defined.
What exists and is reusable: weights/tokenizer/config hashes above, codec identity, shape map (table only differs).

## Recovery attempt 2026-12-05 ~01:05 UTC (CPU only) — status stays BLOCKED (NOT TESTED), not failed
- Found on worker A: the EU phoneme recipe lineage from English 24L (`~/frankenstein-lab/phon/recipe_eu/s4..s10`, checkpoints from
  step 5000 on, `ipa_sp4000.json` IPA tokenizer, 8 European languages). These are IPA-migrated ANCESTORS of the Mixed23 lineage, not
  the English parent with original IDs: usable as a "lower-coverage ancestor" arm, not as the plans English-vs-Mixed23 contrast.
  The earliest stages s1-s3 (closest to the English parent) are not on disk (s4 is the first kept). Worker B: no re-keyed English
  checkpoint found (search of >1 GB safetensors since 2026-09-01).
- Still missing for A30 as specified: (1) an English-24L parent re-keyed at a dose matched to Mixed23 or the raw parent with a
  pieces bridge (English Unigram pieces cannot read IPA); (2) a CPE prefix-adapter backbone trainer with matched trainables; (3) ta3 Tamil
  rows on worker A (on worker B) and audited Hindi retroflex rows. Proposal for review: a 2x2 "ancestor (recipe_eu s4) vs Mixed23 ×
  table vs factorized" is executable with existing trainers only for the table cells; it answers a different question (coverage of the
  ancestor), so it needs a new preregistration and review.
