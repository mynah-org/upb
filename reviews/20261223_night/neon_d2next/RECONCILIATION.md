# Reconciliation — Neon D2-next review (2026-12-23 night)

Source: `ANSWER_RAW.txt` (Neon High, gemini-4-neon-high, --effort high,
--mode plan; marker confirmed, 4 sections read). Verdict:
PROCEED-WITH-CHANGES.

## Confirmed / adopted
- Ranking adopted: F-pre autopsy + pool audit first (executed tonight,
  see D2_RECEIPT Phase-0 section), then A-modified (PT CTC head on a
  frozen *multilingual* backbone, UPB-exact IPA inventory), D as cheap
  control only, E only as labelled descriptive triage, C deferred,
  B rejected (wrong trade-off direction).
- v3 lock rule unchanged for the Option-A test; v3 LOCK_FAILED stands
  permanently. Any v4 contract is a new pre-registration (per-tier
  non-pooled gates, DROP_LAST1 stratified by excised duration >=80 ms
  salient vs weak, paired APPEND_BABBLE/REPEAT_TAIL leg).
- Identifiability: DROP_LAST1 pooled <=0.10 needs DROP_LAST1 <=~0.34
  if other defects go to ~0; unstratified sub-frame PT finals are
  plausibly non-identifiable — to be tested once with Option A before
  concluding, per Neon.
- Confounders accepted: abrupt-cut splice cues (optimistic bias),
  aligner circularity for DROP boundaries, coarticulation ghosting,
  WRONG_FINAL seam artefacts, real->Mimi-TTS domain shift, missing
  babble/repeat/mid-skip defects. Mitigations (fade+silence splice
  controls, independent aligner check, blind human audit of generated
  outputs) go into the D2B design.
- Phase-0 results support Neon: reduced-vowel finals dominate and
  are least identifiable (DROP_LAST1 FP 66% oral_vowel); nasal-vowel
  finals fail REAL 6/7; prefix drift on long items (28/185) confirms
  a scoring-formulation loss beyond the recognizer.

## Deviations / notes
- Neon assumed a ~3,021-row PT pool; audit shows the PT slice is
  exactly the 196 battery rows (0.79 h, 28 speakers). Option A
  therefore needs an external licence-clean PT corpus — larger work
  package than Neon estimated; recorded in D2B_DESIGN_NOTE.
- Excised-duration stratification (Neon Phase-0 item) not computable
  from the v3 output (durations not stored); deferred to the D2B
  battery rebuild where splice boundaries will be recorded.
- Option D control: no PT/multilingual CTC snapshot cached on dgx1
  (XLSR-53 en/it/nl only); deferred until backbone download.

## Risks (Neon top-3, owner-checked)
1. Pool leakage/narrow diversity — resolved negatively in-pool;
   external corpus must prove speaker+text disjointness vs battery.
2. Real-splice lock not transferring to generated-audio EOS failures
   — mitigations in D2B design.
3. Sunk-cost chasing sub-frame DROP_LAST1 — bounded by pre-registered
   abandonment criteria in D2B design.
