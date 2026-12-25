Read-only scientific review. Do not edit files, run commands, or launch jobs.
Confirm receipt by printing as your FIRST line: END OF INPUT CONFIRMED <n> files.
Then classify every material statement as MEASURED (from the bundle),
HYPOTHESIS, or UNVERIFIED. End with a clear verdict section.

Bundle contents (in order):
1. PREREG_DRAFT.md — Georgian ejective trait-first acquisition screen
   preregistration draft (parent D3a@3000, dose 100/250/500/1000, gates,
   section 9 DO-NOT-QUEUE conditions).
2. SELECTION.md — candidate ranking (Georgian chosen over Kabyle/Amharic/
   Tamil), data receipts, worker-side verification list.
3. ATLAS.md — capability atlas graded (a)-(g) across the UPB hull.

New MEASURED facts since those documents were written (coordinator-verified
on the worker tonight, hashes in KA-GATE receipt):
- FLEURS ka_ge pinned rev 70bb2e84... downloaded; letter-route census:
  16,519 ejective tokens in 2,879 rows (tʼ 5753, kʼ 2842, pʼ 2652, tsʼ 2645,
  qʼ 2253, tʃʼ 374); 2,718 rows with ejectives in 1-20 s window; donor slice
  1,500 rows / 16,784 s built deterministically (id-hash holdout; FLEURS
  exposes no speaker id, so speaker-disjointness is NOT assertable from
  metadata — recorded limitation).
- Pinned recognizer facebook/wav2vec2-xlsr-53-espeak-cv-ft snapshot
  2c733782da...: its 392-token vocab contains NO ejective symbols (no ʼ
  tokens at all) and NEUTRAL has no ejective mappings. Therefore strict PER
  on ejective-bearing eval rows is UNMEASURABLE with this recognizer and
  representable() FAILS for ejectives. A collapse-PER (ejective refs mapped
  to plain twins before scoring) is being measured as a labelled diagnostic;
  preliminary row values suggest it may be high (~0.5), which if confirmed
  means the recognizer hears Georgian poorly even ignoring the laryngeal
  mark.

Questions for your independent judgement:
Q1. Given representable() FAIL + strict floor unmeasurable, does prereg
    section 9.2's alternative (hidden-probe validation on ka real speech)
    remain a sound path to a validated contrast measurer, and on which
    representation (recognizer hidden states vs codec latents vs both tiers)
    should the probe live? State the minimal validation protocol
    (splits, controls, codec tier) you would require before training.
Q2. If collapse-PER ends >0.40, is that a STOP for the screen (section 9.1
    reading), or evidence about the recognizer only, leaving a probe-only
    labelled screen legitimate? Distinguish recognizer inadequacy from
    hypothesis falsification.
Q3. Is the parent choice (D3a@3000 over D3b@3000-R1 and G1.1/A0b) and the
    dose/stop rules sound? Any confounder the draft's falsifiers miss
    (e.g. affricate substitution tʼ->tsʼ, prompt/voice leakage, donor
    passes at 1000 steps, FLEURS read-speech domain vs anchor pools)?
Q4. Speaker disjointness cannot be asserted from FLEURS metadata. What
    concrete audit (embedding clustering cap? gender+holdout?) makes the
    donor/eval split defensible, and what claim ceiling applies until then?
Q5. Alternative measurer for ejectives that does not depend on the pinned
    CTC recognizer: direct acoustic measures (closure voicing, burst
    spectrum, creak/F0 perturbation), peak-window scoring, or a small
    contrastive classifier on codec latents. Rank by calibration burden.
Q6. Anything in the draft that overstates, understates, or mislabels
    evidence? Flag exact section numbers.

Keep provenance/IPA-route caveats as written: IPA here is a deterministic
Mkhedruli letter route, NOT claimed MIT-frontend output; prereg section 9
item 3 requires a receipted route before training. Do not treat that caveat
as resolved.

Mark end of your answer with: END OF REVIEW
