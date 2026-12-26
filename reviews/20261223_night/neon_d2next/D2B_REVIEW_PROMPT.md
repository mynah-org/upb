You are an independent implementation reviewer (read-only). Review the
D2B recognizer training code in this workspace:
- reviews/20261223_night/d2b_train.py (trainer: frozen XLS-R-300M backbone,
  CTC head over UPB PT IPA inventory, output snapshot loadable by an
  existing battery script that reads vocab.json + Wav2Vec2ForCTC)
- reviews/20261223_night/d2b_labels.py (pure vocab/label helpers)
- reviews/20261223_night/d2b_corpus_prep.py (FLEURS pt_br corpus build:
  G2P via ipa_words espeak route, battery-overlap exclusions, STIT QC)
- reviews/20261223_night/D2B_DESIGN_NOTE.md (design + corpus audit)
- test_d2b_labels.py (pure tests at workspace root)

Scientific contract to check against:
1. The trained recognizer will be plugged into an unchanged pre-registered
   lock test (recall >= 0.90 AND pooled false-complete <= 0.10 on spliced
   real PT speech). Calibration items (196 battery utterances) must have
   ZERO leakage into training/selection: check corpus_prep exclusions and
   trainer data paths for any route by which battery items/speakers/text
   could enter training or VAL-based selection.
2. Vocab/blank convention must match the consumer: vocab.json token->id,
   "<pad>" blank = 0; battery computes log_softmax over model logits and
   maps IPA phones via the same vocab. Check trainer vocab construction,
   Wav2Vec2ForCTC pad_token_id handling, and saved artifacts completeness
   (which files must exist for from_pretrained + feature extractor).
3. Training correctness: CTC label padding (-100), attention masks,
   frozen backbone truly frozen (incl. dropout/masking behavior in
   train() mode for a frozen backbone), optimizer param groups,
   best-checkpoint selection by VAL PER only, no VAL leakage into grads.
4. Corpus prep correctness: G2P route fail-closedness, overlap exclusion
   logic (IPA-normalized equality, audio md5), split assignments,
   audio sample-rate assumptions, quarantine counting (silent drops?).
5. Any silent-failure paths: rows dropped without counting, exceptions
   swallowed, nondeterminism (seeds, shuffling), checkpoint saving races
   (best-epoch overwrite), receipt completeness for provenance.

Classify findings BLOCKING / MAJOR / MINOR with file:line references.
End with a verdict: APPROVE / APPROVE-WITH-FIXES / REJECT, and the
minimum fixes required before a full training run's results can be
treated as authoritative. Passing tests is not correctness: look for
semantic errors that produce plausible-looking outputs.
