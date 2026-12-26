# Amharic pivot preparation — measurer-first checklist (2026-12-26)

Status: PREPARATION ONLY. No donor prep, no training queued. The
Georgian screen (KA_DOSE_READOUT_V1.md) closed with H1 point-pass at
D1000 and an AR-specific retention negative; Amharic is the next
candidate axis (glottalic/coronal ejectives + labialised velars) but
only through the same recognizer-independent measurer discipline.

## Verified dataset facts (snapwre/amharic-speech, rev 4861d644..., dgx1 hf-cache)

- 16,866 clips, 51.55 h, CC BY 4.0 (recorded in SELECTION.md §3.1);
  splits train 13,792 / validation 1,526 / test 1,548.
- 493 speaker_ids (real speaker-disjoint validation possible — unlike
  FLEURS ka pseudo-speakers); speech_start/speech_end bounds and LUFS
  present per clip in metadata.csv (trim/QC without new tooling).
- Ejective fidel census over `sentence` (recomputed 2026-12-26,
  matches RERANK addendum): ጠ /tʼ/ 12,368 tokens / 439 speakers;
  ጸ /tsʼ/ 2,597 / 325; ፀ /tsʼ/ 844 / 209; ጰ /pʼ/ 4 / 4.
  Amharic phonemic ejectives are coronal/sibilant only; no labial or
  velar place gate is possible (ጰ n=4 is loanword residue).
- Pinned-recognizer floor already measured INVALID (S72-02: strict
  PER unmeasurable, collapse-PER .483). PER route closed; probe route
  is the only path, mirroring ka.

## IPA route (blocking item, not yet built)

- No receipted Amharic route exists in UPB tooling (worker search,
  RERANK addendum 2). eSpeak `-v am` exists on dgx1 and was tested
  2026-12-26: it renders ጠ/ጸ/ፀ as plain t/ts (ejectives collapsed —
  "ጠበቃ" -> t`ˈəβək`a), so eSpeak cannot validate the trait-bearing
  mapping; at most it cross-checks base consonant/vowel series.
- Compliant path (same discipline as ka letter route): hand-built
  fidel table from a published Amharic inventory (series mergers
  h/ḥ/ḫ, s/ṣ, tsʼ-series variants documented), receipted per-row
  with route status LABELLED letter-route (never MIT-frontend
  claims). Labialised velar series (kʷ etc.) mapping must be decided
  explicitly (single phoneme vs cluster) before donor prep.

## Measurer plan (mirror ka, gates unchanged)

1. Token extraction on real audio (speaker-disjoint splits by
   speaker_id; sentence-disjoint), per-place multiclass probes
   (coronal tʼ / tsʼ places + plain/aspirated/voiced twins from the
   same series rows — Amharic plain series is unaspirated, so the
   aspiration-shortcut structure differs from ka and must be
   re-derived, not assumed).
2. Validation tiers in order: real-test AUC per place; codec
   round-trip tier (ka coronal failed here: lo .754 — Amharic
   coronal measurer inherits this risk and must pass before any
   readout claim); RT-hull false-alarm; TTS-domain FA with
   domain-adapted training frozen before readout.
3. Only with a validated measurer: donor prep (bounds-trimmed,
   prompt≠target panel, exposure receipt) + preregistered downgraded
   screen (coronal places primary by necessity; claim ceiling
   marking-level). No PER claims.

## Explicit non-goals / blockers

- No training before items 1–2 pass their gates.
- ጰ /pʼ/ and any labial/velar ejective claim: impossible on this data.
- Speaker-audit shortcut used for FLEURS (gender+split) is NOT needed
  here (real speaker_ids), but clip→speaker mapping must be audited
  for duplicates/near-dupes before splits are trusted.

Next concrete step when scheduled: build + receipt the fidel route
table, then extraction + probe validation (CPU, dgx1 staging).
