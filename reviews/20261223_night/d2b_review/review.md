Reviewing D2B trainer against the lock-test contract — tracing leakage paths, vocab/blank handling, and silent-failure routes.

# D2B implementation review

Scope note: `test_d2b_labels.py` is **not present** in this workspace (only the three modules and the design note exist), and neither `stit.ctc_tail`/`ipa_words` nor the battery script are in scope. Claims depending on those components' internals are flagged as unverified assumptions rather than confirmed bugs. The pure helpers in `d2b_labels.py` were checked manually (see "Verified correct" below).

---

## BLOCKING

### B1. Multi-shard filename collision silently mislabels training rows
`d2b_corpus_prep.py:73,101,145-146` — `process()` enumerates rows per parquet file (`i` resets each shard), and the output filename is `fleurs_ptbr_{split}_{i:05d}.wav` with no shard component. If any split arrives as more than one parquet shard, shard 2 overwrites shard 1's wavs (`sf.write`, line 116) while the manifest keeps both rows pointing at the same path with different IPA labels (lines 131-136). Result: a fraction of training rows have audio belonging to a different utterance — plausible-looking loss/PER, garbage labels. Latent tonight only if every split is single-shard, which nothing asserts or records. Same assumption corrupts the kept-count (`report["kept"][split_name] = kept`, line 138, overwritten per shard).

### B2. Battery decontamination does not establish zero leakage
- **IPA-string equality only** (`d2b_corpus_prep.py:52,89`): the exclusion compares raw NFC-normalized IPA strings from two different producers (battery pool IPA vs local espeak G2P output). Any producer difference — stress marks (candidate uses `keep_stress=False`, line 81; battery provenance unrecorded), dialect pronunciation (pt-PT battery vs pt-BR G2P), or whitespace (battery side is split/join-collapsed, line 52; candidate side is only `" ".join(...)`, line 85) — makes the same lexical item compare unequal. The check is sufficient when it fires but not necessary; it will miss dialect-variant matches. No phone-tuple comparison via `expected_phones` (already imported, line 33, but used only for inventory at lines 125/152), and no text comparison (the pool reportedly has no transcripts, design note lines 18-20, so phone-tuples + PCM hash are the available route-independent checks).
- **Audio md5 compares container bytes, not audio** (lines 56-61 vs 97): md5 of battery *file* bytes vs md5 of parquet `audio.bytes`. Identical PCM under a different container/header/encoder hashes differently, so this check will essentially never fire cross-corpus.
- **Battery sets fail open** (lines 50, 53-54, 56): rows with `language != "pt"`, empty IPA, or missing audio path are silently skipped — uncounted, unasserted. A language-tag mismatch (`pt-PT`, `pt_BR`, …) or wrong pool path empties both exclusion sets *and* the inventory union (lines 149-153) with no error. No assertion that the pt battery count is 196.
- **Speaker/recording-ID disjointness** (design note lines 29-31) is not implemented and cannot be from FLEURS (no speaker IDs, prep docstring lines 8-9). Cross-corpus speaker disjointness is plausible but is currently an unverified assertion, not a recorded check.

The prep report's `ipa_overlap_battery`/`audio_md5_overlap_battery` counts therefore cannot support a "zero leakage" claim.

### B3. Trainer silently drops OOV rows; empty training set still "succeeds"
`d2b_train.py:47-50` catches the `KeyError` that `encode_phones` deliberately raises fail-closed (`d2b_labels.py:19-21`) and drops the row. The caller only prints the *train* dropped aggregate (line 138); val drops are not directly reported, and there is no abort threshold. Since the manifest and `inventory.json` are independent CLI inputs (lines 94, 112), a mismatched inventory or a `stit` version drift between prep and train silently excludes every utterance containing the affected phone class — VAL PER computed on survivors looks healthy while the battery (which uses the full inventory) degrades. Worse, if all train rows drop, each epoch performs zero steps, `eval_per` still scores the random head, the first epoch "improves" on `inf`, an untrained checkpoint is saved (lines 161-169), and the run prints `DONE` (line 181). Empty-val is symmetric: PER is NaN, nothing saves, receipt records `best_val_per: Infinity` (line 175, non-strict JSON) and `DONE` still prints. No non-empty asserts exist on either dataset.

---

## MAJOR

**M1. Artifact completeness is conditional and never verified** — `d2b_train.py:167-169` copies `preprocessor_config.json` from the backbone dir only if it exists; there is no assert the destination exists, and stale files from a previous run in a reused `out_dir` can mask the omission. If the backbone snapshot uses the older `feature_extractor_config.json` name, the battery's feature extractor silently falls back to defaults that may differ from the extractor actually used in training (line 116). Fix is `fx.save_pretrained(out_dir)` rather than a conditional file copy. Relatedly, the saved config carries training-time augmentation into the consumer snapshot (`mask_time_prob=0.05`, line 120; dropouts, lines 118-119) — safe only if the battery calls `eval()`.

**M2. Blank/pad seam is assumed, not asserted** — `pad_token_id=0` is passed to `from_pretrained` (line 118) but never checked after load or after save/reload, and the correctness of `-100` label padding (line 72) depends on the installed transformers version treating `config.pad_token_id` as the CTC blank. Default wav2vec2 configs use 0, so this probably works — but it is exactly the convention the battery depends on, the transformers version is nowhere pinned or receipted, and no reload smoke-test exists before `DONE`.

**M3. Battery phones enter the vocab via union** — `d2b_corpus_prep.py:148-153` unions battery-pool phones into `inventory.json`. Coverage-motivated and disclosed here, but strictly it is calibration-set information flowing into the training output space; a zero-leakage statement must carve this out. It also creates untrained output classes (battery phones absent from FLEURS G2P output), which the battery will map to and the head has never been trained to emit — a recall risk that should be enumerated in the receipt. Cleaner: derive inventory from train G2P + UPB inventory, assert battery phones ⊆ inventory.

**M4. G2P invariants unchecked; provenance hardcoded and contradicted** — `d2b_corpus_prep.py:81-85` never asserts word-count alignment between `words` and `ipa_words_out`, so a phonemizer that drops/merges words produces silently truncated labels. Because VAL labels come from the same G2P route, VAL PER is self-consistent and *cannot* detect systematic G2P-vs-battery-route mismatch. Per-row exceptions/empties are counted (lines 82-88, good) but there is no abort threshold — a broken backend yields a "successful" empty manifest. The route string at line 135 hardcodes "espeak-ng 1.51" rather than measuring it, and it sits unresolved against the design note's "never eSpeak substitution" (design note lines 27-28): if `ipa_words`' espeak backend *is* the UPB route, that needs stating in the receipt; the 60/60 verification claimed at line 6 is not encoded as an artifact. `quarantine_g2p` (line 38) is initialized and never updated — always 0.

**M5. VAL PER (the sole selection metric) is biased and truncated** — `d2b_train.py:79-90,161`: evaluation is capped at `max_batches=20` over a `shuffle=False` loader (line 140), so `val_n > 320` silently selects on the first chunk in manifest/parquet order (default `val_n=200` mitigates, line 109). Hypotheses are collapsed over the full padded batch length (lines 86-89) with no per-row trimming, so post-speech pad frames contribute spurious insertions to PER. Selection-only impact, but it is the metric that picks the checkpoint.

**M6. STIT QC gate is loosened by OR logic** — `d2b_corpus_prep.py:122` drops a row only if `not speech_found AND max|x| <= 0.01`; any loud non-speech passes the "speech presence" gate the docstring claims (line 12). Low impact on clean FLEURS audio, but the implemented gate is not the documented gate. Also, wavs are written before QC (line 116 vs 118-124), leaving orphan files for quarantined rows (harmless for manifest-driven training, messy for audits).

**M7. Pre-registered corpus gates unenforced** — design note lines 36-38 require ≥1.5 clean hours / ≥20 speakers or stop. Prep computes hours (lines 165-166) but prints `DONE` and exits 0 regardless of kept count/hours; speaker count is unknowable from FLEURS and never approximated. The trainer has no equivalent gate.

**M8. Receipts incomplete for provenance** — prep docstring promises hashes (line 14); `prep_report.json` contains none (no parquet names/hashes, battery-pool hash/count, code versions). Trainer receipt records the backbone *path* only (line 174), not the hash-pin the design note requires (lines 41-42, 110-111); missing inventory hash (only `n`), batch/`val_n`/`max_rows`, library/`stit` versions, feature-extractor config, and checkpoint weight hash. A third party cannot reproduce or audit the run from these receipts.

**M9. Checkpoint saves are non-atomic direct overwrites** — `d2b_train.py:165-169` writes the model straight into `out_dir`, then truncates `vocab.json` in place. A crash mid-save destroys the previous best checkpoint and can leave a new model beside a stale/missing vocab or preprocessor file. Save to a temp directory and rename; write vocab/preprocessor as part of the same unit.

---

## MINOR

- Trainer usage docstring omits the 5th positional `stit_src` (lines 9-12 vs 94); unknown `--flags` are silently absorbed into `opt` (lines 98-100).
- `--val-n`/`--max-rows` take first-N in file order (lines 109-111) — fine for smoke runs, biased if used as a real subsample.
- `--unfreeze-topk K` with K > layer count silently unfreezes the whole encoder (line 129).
- Seeds are set (lines 101-103) but no cudnn-deterministic flags and no DataLoader generator/worker seeding (line 139); bitwise reproducibility, especially for the unfreeze arm, is not guaranteed.
- `zero_grad()` after forward (line 155) is unconventional but correct; no NaN-loss guard (line 159).
- `assert sr == 16000` (line 53) and prep's `assert cand` (line 144) are disabled under `python -O`.
- Whole dataset is materialized in RAM in `Rows` (lines 51-55); `sys.path.insert` runs per construction (line 42); manifest audio paths are cwd-relative (prep line 102), resolved against the trainer's cwd, not the manifest location.
- `build_vocab` has no NFC normalization and no `<pad>`-collision guard (`d2b_labels.py:12-15`) — relies on prep/train/battery sharing one `expected_phones` version, which is unpinned (see M8).
- Prep shard discovery is prefix-matching on filenames (line 143) — could pick up unintended files in a shared directory.
- PER is a macro (per-row) mean (line 90) — acceptable convention, worth recording.
- VAL is utterance-disjoint only; FLEURS speakers may span train/test, so VAL PER is optimistic for speaker-generalization (recorded limitation, design note lines 93-95).

## Verified correct

- Vocab convention: `<pad>=0`, codepoint-sorted deterministic ids (`d2b_labels.py:10-16`); trainer builds vocab from the inventory and passes `num_labels=len(vocab)` (`d2b_train.py:112-119`).
- CTC label padding with `-100` and attention masks in `collate` (lines 64-75).
- Frozen backbone: all `wav2vec2` params frozen, only head (+ explicitly unfrozen top-K at 0.1× LR) in the optimizer (lines 122-145). Wav2Vec2 has no BatchNorm running stats (GroupNorm/LayerNorm are per-sample), so `model.train()` dropout/time-masking (lines 120, 151) acts as SpecAugment-style augmentation — consistent with the design note — and `eval_per` correctly switches to `eval()` under `no_grad` (lines 78-80). No VAL gradients; best checkpoint selected by VAL PER only (lines 161-165); trainer ignores any non-TRAIN/VAL split rows (lines 108-109), so the battery has no direct path into training.
- `collapse_greedy` correctly merges repeats while preserving blank-separated repeats, and resets `prev` on blanks (`d2b_labels.py:24-32`); the Levenshtein PER DP is correct (lines 35-50).
- Prep: sample-rate mismatch is fail-closed and counted (lines 109-111); decode/G2P/QC failures are counted per reason (lines 82-124); split mapping test→VAL, else TRAIN (line 130) matches the documented design; inventory output is sorted (line 158).

---

## Minimum fixes before a full run's results can be treated as authoritative

1. **Filenames/counts (B1):** shard-aware or global-counter filenames; assert path uniqueness; assert `input_rows == kept + Σexcluded` per split.
2. **Decontamination (B2):** phone-tuple equality via `expected_phones` on both sides; decoded-PCM hash comparison on both sides; assert battery pt count = 196, both sets non-empty, every battery audio path exists; document the residual dialect-variant and speaker-overlap limitations instead of claiming checks that were not performed.
3. **Fail-closed trainer (B3):** abort on any OOV row (with examples), assert encoded train/val non-empty and manifest phones ⊆ vocab before training.
4. **Artifact verification (M1, M2, M9):** save the feature extractor actually used (`fx.save_pretrained`); save checkpoints atomically (temp dir + rename, vocab + preprocessor together); before `DONE`, reload model + extractor from `out_dir` and assert `config.pad_token_id == 0`, `vocab_size == len(vocab)`, `vocab.json` round-trips.
5. **G2P guards (M4, M7):** assert phoneme/word alignment per row (quarantine mismatches counted); abort if G2P failure rate or kept train hours breache the pre-registered minimum; record measured espeak/`ipa_words`/`stit` versions and reconcile the espeak route against the design-note prohibition in the receipt.
6. **QC (M6):** implement the documented speech-presence gate (or explicitly document the OR as deliberate); write audio only after QC passes.
7. **Selection metric (M5):** trim hypotheses to per-row output lengths; evaluate the full VAL (or a seeded random subset recorded in the receipt); record rows actually scored.
8. **Receipts (M8):** backbone config+weights sha256, inventory/manifest/prep-report hashes, battery pool hash and count, untrained-phone list (M3), full hyperparameters, library versions, checkpoint weight sha; strict JSON (no `Infinity`).

A smoke run for pipeline debugging is fine now, but its metrics must not be cited: B1–B3 each produce plausible-looking outputs while invalidating the result.

## Verdict

**APPROVE-WITH-FIXES** — the architecture and contract seams (vocab/blank convention, CTC padding, frozen-backbone handling, VAL-only selection, split filtering) are fundamentally sound, but fixes 1–4 are prerequisites for launching an authoritative run and 5–8 are prerequisites for citing its results. As the code stands, a full training run's lock-test outcome would not be trustworthy.