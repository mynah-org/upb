# Reconciliation — OpenCode review of D2B trainer/prep (2026-12-23 night)

Reviewer: opencode muse-ember-1.1-free#max via read-only wrapper
(`review.md`, tools read/glob only, workspace hash unchanged).
Verdict: APPROVE-WITH-FIXES. Fixes applied before any authoritative run:

- B1 (shard filename collisions): FIXED — per-split global counter +
  path-existence assert + in==kept+excluded accounting assert in prep.
  Tonight's splits are single-shard, but the manifest was rebuilt with
  the fixed script (d2b_corpus2) so code == artifact.
- B2 (decontamination): FIXED — phone-tuple equality via
  expected_phones both sides + decoded-PCM md5 at 16 kHz both sides;
  asserts battery pt count == 196, sets non-empty, all battery audio
  paths exist. Rerun exclusions: zero overlaps on either key (FLEURS
  sentences/recordings are disjoint from the battery corpora).
  Residual limitations (dialect-variant text matches, speaker overlap
  unknowable without speaker IDs) are recorded in the design note,
  not claimed as checked.
- B3 (silent OOV drops): FIXED — trainer aborts on any OOV row with
  examples; asserts encoded train/val non-empty.
- M1/M2/M9 (artifacts): FIXED — fx.save_pretrained (asserts
  preprocessor_config.json), atomic tmp+rename checkpoint saves,
  post-training reload smoke asserts pad_token_id==0, vocab_size and
  vocab round-trip. NOTE: smoke1 caught vocab_size staying 32 with
  num_labels-only construction; config now sets vocab_size explicitly.
- M4 (G2P guards): FIXED — word-count alignment quarantine counted,
  espeak version measured into report (1,51), abort if G2P fail rate
  > 1% or train hours < 1.5. Route reconciliation: the PT route in the
  hybrid frontend eu profile IS the declared "espeak" backend trained
  with libespeak-ng 1.51 (frontend.py TRAINED_ESPEAK); D2B uses that
  exact training route (ipa_words), convention-verified 60/60 exact
  against pool references — not a substitute frontend.
- M5 (selection metric): FIXED — full VAL_CTC evaluation (914 rows),
  hypotheses trimmed to per-row output lengths.
- M6 (QC gate): FIXED — STIT speech_mask presence required, evaluated
  on the array BEFORE writing the wav.
- M7 (corpus gates): FIXED — prep aborts below 1.5 train hours
  (actual 11.39 h); speaker-count gate not measurable from FLEURS
  (recorded limitation, unchanged).
- M8 (receipts): FIXED — prep_report gains parquet/battery/inventory/
  manifest sha256 + espeak version; train receipt gains backbone
  config+weights sha256, inventory sha, checkpoint file hashes,
  untrained-phone list, library versions, strict JSON.

Minor items: usage docstring fixed; unfreeze-topk bounds asserted;
NaN-loss guard; zero_grad before forward. Not addressed (recorded):
bitwise reproducibility flags, RAM materialization (fine at 4k rows),
macro-PER convention (kept, now recorded in receipt train/val counts).

Status: smoke run is pipeline debug only (reviewer: smoke metrics must
not be cited). Full training results become citable only with the
fixed code + reload smoke + receipts in place.
