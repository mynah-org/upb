# D2B design note — PT-native completeness recognizer (Option A-modified)

Status: DESIGN (pre-registration draft). No training authorised by this
note alone; corpus acquisition + licence audit come first. Source:
Neon High review `neon_d2next/` (PROCEED-WITH-CHANGES) + Phase-0
autopsy in `D2_RECEIPT.md`.

## Hypothesis
The v3 LOCK_FAILED is dominated by (i) English-lv60 acoustic mismatch
on PT reduced/nasal finals and (ii) full-sequence prefix drift, not by
the verify contract. A CTC recognizer whose output inventory is
UPB's exact PT IPA set, on a multilingual SSL backbone, will reach
the unchanged v3 lock (recall >= 0.90 AND pooled false-complete
<= 0.10) on the same 196-item battery — or will show precisely which
defect class remains non-identifiable.

## Why not in-pool data
The replay pool PT slice is exactly the 196 battery items (0.79 h,
28 speakers, no transcripts). Training on it would leak calibration
items. External corpus required.

## Data work package (gate before any training)
1. Licence-clean PT speech corpus, multi-speaker: candidate Common
   Voice PT (recordings CC0; verify per-corpus terms at acquisition)
   or MLS-PT (CC-BY-SA 4.0). Record dataset receipt per
   `docs/reproducibility.md` (source URL, revision, licence, split).
2. Targets: UPB MIT-frontend IPA (candidate route, provenance per
   AGENTS IPA rules) — never eSpeak substitution.
3. Disjointness (strict, recorded in receipt): speaker ID + recording
   ID + normalized text + audio hash vs the 196 battery items and
   their 28 speakers must be zero-overlap. Partitions:
   TRAIN_CTC (~80% speakers) / VAL_CTC (~20% speakers, PER only for
   model selection) / CALIB_BATTERY (the existing 196, untouched
   during training/selection) / EVAL_AUTOPSY (generated TTS outputs,
   disjoint).
4. Minimum viable corpus: >= 1.5 clean hours and >= 20 speakers
   after QC (STIT audio instruments); target 3-6 h. Below minimum:
   stop and report (Neon precondition).

## Model
Frozen multilingual SSL backbone (XLS-R-300M or MMS-300M; download on
LAN, hash-pinned in receipt) + small CTC head (<2M params) over the
UPB PT IPA inventory + blank. SpecAugment + dropout. One follow-up
unfreezing top 2-4 blocks at 10x lower LR only if VAL PER plateaus
> 15-20%. lv60 frozen-features head = control arm if time permits.

## Test (unchanged lock)
Same battery construction (splices from the 196 real items; defects
TRUNC_ONLY_30 / DROP_LAST1 / DROP_LAST2 / WRONG_FINAL; controls
LAST1/LAST2), same `stit.ctc_tail.verify`, same 912-point tau grid,
recall >= 0.90 AND pooled false-complete <= 0.10, attempted
denominators. Battery rebuild must RECORD excised durations (v3 did
not) and splice boundaries, and add fade-out + matched-silence
splice controls (COMPANION_SPLICE) reported descriptively.

## Abandonment / branch criteria (pre-registered, Neon)
- VAL_CTC PER > 25-30% (speaker-disjoint): abandon tuning; corpus /
  G2P quality inadequate — fix data first.
- Abstentions <= 1% but REAL recall < 0.85 at pooled FC <= 0.10
  (or best-Youden recall < 0.82): acoustic ceiling is not lv60
  mismatch; inspect verify scoring / canonical-G2P mismatch.
- REAL >= 0.90, TRUNC/WRONG/DROP2 <= 0.05 each, salient DROP_LAST1
  (>= 80 ms or obstruent/stressed) <= 0.15 but weak DROP_LAST1
  (>= 0.40 false-complete): keep recognizer; open v4 contract
  (per-tier gates, duration-stratified DROP_LAST1, APPEND_BABBLE /
  REPEAT_TAIL leg). v3 LOCK_FAILED stands.
- Even salient DROP_LAST1 > 0.30 with VAL PER < 15%: abandon pure-CTC
  tail verification formulation.

## Transfer validation (before any generated-audio judgement)
Fade/silence splice controls + blind human audit on 50-100 generated
TTS utterances stratified by p_complete (disjoint from calibration)
before treating a real-speech lock as calibrated on Mimi-TTS audio.

## Cost estimate
Corpus acquisition/QC/G2P: CPU hours on worker (cpu.sh). Head
training frozen backbone: ~15-45 min GPU; optional unfreeze:
0.5-1.5 GPU-h. Battery scoring GPU variant: ~5-10 min. Total
< 2 GPU-h training-side. Budget guard re-read before launch.

## Corpus audit addendum (2026-12-23 night, dgx1 local assets)

- **In-pool PT**: exhausted (196 battery rows only; see Phase-0).
- **recipe_eu PT** (`frankenstein-lab/phon/recipe_eu/data/pt`):
  933 train + 100 valid rows, 3.9 h, transcripts + upstream-aligned
  IPA present, **single speaker** (audiobook-style). Fails the
  >=20-speaker precondition for TRAIN_CTC; usable as an auxiliary
  cross-speaker/cross-dialect validation slice (pt-PT, like the
  battery) — PER of a FLEURS-trained head on held-out recipe_eu
  utterances measures dialect transfer directly.
- **FLEURS pt_br** (cached on dgx1: 714 MB extracted wavs +
  HF snapshot metadata, CC-BY 4.0): multi-utterance Brazilian PT.
  Dialect mismatch vs the pt-PT battery is a recorded confounder
  (reduced-vowel finals differ); FLEURS exposes no speaker IDs, so
  VAL_CTC can only be utterance-disjoint (limitation recorded).
  Transcript join verified 2026-12-23 night: cached set is the
  919-utterance test split, wav<->tsv join exact (919/919).
  Train-split download is work-package step 1.
- **Common Voice 17 on HF**: empty since Oct 2025 (moved to Mozilla
  Data Collective, account-gated) — not a tonight path. A cached
  mirror stub (4.8 MB) holds no audio.
- **MLS-PT**: not yet examined (likely pt-BR LibriVox).

Decision for the work package: TRAIN_CTC from FLEURS pt_br
(utterance-disjoint VAL), recipe_eu pt-PT as transfer-validation
slice, CALIB_BATTERY unchanged pt-PT. If the lock fails under
criterion 2 (REAL recall < 0.85), dialect is the leading explanation
and a pt-PT corpus (CV via Data Collective or equivalent) becomes
the next acquisition — recorded now, not discovered later.
Backbone: download XLS-R-300M or MMS-300M on LAN (not cached;
XLSR-53 en/it/nl snapshots only), hash-pin in the dataset receipt.

## Confounders carried forward
Splice-cut cues, aligner circularity (use independent aligner for
boundary audit), coarticulation ghosting, seam artefacts, missing
babble/repeat/mid-skip defects (v4 leg), prefix drift (28/185 in v3;
if it persists with the new recognizer, scoring-formulation work
precedes any lock claim).
