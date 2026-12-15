---
license: cc-by-4.0
language: [cs, en, hi, it, sw, xh, yo]
pipeline_tag: text-to-speech
tags: [ipa, phonetic, experimental, research-preview]
---

# UPB v0.2.0-preview.2-rev3 — A0 recommended preview, A1 experimental variant

This corrected immutable research preview contains two matched 8,000-step UPB-native
variants trained from the same foundation and 11,412-row, seven-language
population. The root files are **A0**, the recommended conservative default;
`variants/a1/` contains **A1**, an explicitly experimental typed-boundary
variant. **G1-original remains unchanged** in `v0.2.0-preview.1`.

## Evidence and limits

On the matched 127-row EMA panel (`cfg=2.0`, temperature `0.3`, seed `11`, cap
240), cap rates are G1 `2.36%`, A0 `0.79%`, A1 `0%`. Long-tail rates are G1
`8.66%`, A0 `11.02%`, A1 `11.81%`. The cap reduction is promising, but the
long-tail result is not a regression-free improvement. Human listening reports
strong voice cloning, understandable Italian and a slight exploratory preference
for A0/A1 rhythm and implicit prosody; this was unblinded listening, not a
calibrated naturalness score.

This preview makes no claim of semantic punctuation control, directed pause
relocation, reliable stopping, universal phonetic composition, zero-shot
acquisition or production readiness. A1's typed-boundary relocation test was
negative for the tested form. ASR/forced-alignment completeness and calibrated
speech-boundary metrics remain unverified.

## Inference

Use the shipped `inference/upb_tts.py` loader with the pinned UPB modules and
the Pocket-TTS English 24-layer foundation. A0 accepts the ordinary no-boundary
contract. A1 requires complete `boundary_events` and `boundary_known` arrays;
missing typed inputs fail closed. The matched comparison used CFG `2.0`,
temperature `0.3`, seed `11` and a 240-frame cap.

## Reproducibility and licences

`RELEASE.json`, `DATA_LICENCES.md`, `requirements.txt`, source hashes and
`SHA256SUMS` identify the exact exports, foundation, trainer/evaluator lineage,
dataset receipt and frontend routes. The model weights use CC BY 4.0 with the
foundation and dataset attribution recorded in `DATA_LICENCES.md`. Dataset
training rights are not treated as blanket consent to clone corpus speakers;
use consented prompts only. G1-original, G1-recovered and G1-enhanced remain
separate identities.

The comparative listening pack is intentionally kept as a separate offline
owner-review artifact rather than silently redistributing corpus recordings.

## Dataset & Sources

This section separates dependencies actually used for this release from sources
used only for evaluation or diagnosis. The 11,412-row G1-original population is
shared unchanged by A0 and A1: cs 1,991, en 1,816, hi 1,518, it 2,000, sw
2,000, xh 348 and yo 1,739. The public metadata-only companion is the
[G1 reproducibility pack](https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.1-repro.1/reproducibility/v0.2.0-preview.1-repro.1).

### Sources used for training

- **FLEURS** — 7,621 rows from the train split of
  [`google/fleurs`](https://huggingface.co/datasets/google/fleurs), Hub
  revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; cs, en, hi, it, sw,
  xh and yo. Licence recorded in the source receipt: CC BY 4.0.
- **Common Voice 17** — 2,583 rows (cs and sw), joined historically by the
  corpus filename convention. Public source:
  [Mozilla Common Voice datasets](https://commonvoice.mozilla.org/en/datasets).
  The exact historical archive revision and archive hash were not recovered;
  this is an explicit reproducibility limitation. Licence recorded in the
  receipt: CC0.
- **Multilingual LibriSpeech** — 1,208 Italian rows, joined historically by
  filename convention. Public source: [OpenSLR 94](https://www.openslr.org/94).
  The exact historical archive revision and archive hash were not recovered;
  this is an explicit reproducibility limitation. Licence recorded in the
  receipt: CC BY 4.0.

The release does not redistribute those source recordings or raw transcripts.
The exact row counts, IDs, hashes, split evidence, historical exceptions and
licence notes are in `SOURCE_CATALOG.json`, `DATA_LICENCES.md` and the linked
reproducibility pack.

### Models, frontend and code

- **Foundation, tokenizer and codec:** Kyutai
  [`pocket-tts`](https://huggingface.co/kyutai/pocket-tts), revision `db04f0e`,
  `languages/english_2026-09_24l`. The foundation is CC BY 4.0; its model and
  tokenizer hashes are in `RELEASE.json`. The codec is the unchanged foundation
  codec and is not redistributed separately here.
- **G1/A0/A1 phonetic labels:** A0 and A1 inherit G1-original's historical
  labels from `pilot_xhsn/data_N/train_ipa.jsonl` through the recorded
  `data/r9pool7/pool_audit.json` and `v3_060/data_a70/train_ipa.jsonl` lineage.
  The historical route was frontend 2 / eSpeak-ng 1.51 with Yoruba rules and
  eSpeak routes for Swahili and Xhosa. It was not the later MIT relabelling.
- **UPB code and receipts:** the MIT-licensed source repository is
  [`mynah-org/upb`](https://github.com/mynah-org/upb). The relevant public
  references are [`docs/IPA_FRONTEND.md`](https://github.com/mynah-org/upb/blob/main/docs/IPA_FRONTEND.md),
  [`build_g1_sidecar.py`](https://github.com/mynah-org/upb/blob/main/experiments/prosody/build_g1_sidecar.py),
  [`phonetics_v2.py`](https://github.com/mynah-org/upb/blob/main/upbn/phonetics_v2.py),
  [`schema_v3.py`](https://github.com/mynah-org/upb/blob/main/upbn/schema_v3.py) and
  [`acquire3.py`](https://github.com/mynah-org/upb/blob/main/upbn/acquire3.py).
  The exact builder, frontend, table and tokenizer hashes are recorded in the
  release manifest and source catalog.
- **MIT candidate frontend:** the current sw/xh/yo MIT tables were evaluated
  only as a separate G1.1 inference/diagnostic route; they did not train A0 or
  A1 and are not an authoritative public dependency of this release. Their
  lineage/licence and anomaly review remain open, so the tables are not
  redistributed or presented as a verified MIT release frontend. There is no
  silent fallback.

### Sources evaluated only

STIT and the phonetic recogniser were used for diagnostics and matched
readouts, not as training sources. The recogniser is identified in the detailed
release receipts; its scores are not ground truth for naturalness, prosody or
speaker similarity. Candidate MIT relabelling, punctuation/prosody sidecars and
the offline listening pack are likewise separate research artefacts, not part
of the A0/A1 training pool.

### Checkpoint genealogy

`G1-original` is the immutable `v0.2.0-preview.1` W2-HYBRID step-8,000 anchor.
`A0` and `A1` are matched 8,000-step derivatives from the same foundation,
population and release lineage; A0 is the root recommended preview and A1 is
the typed-boundary experimental variant. Neither claims semantic prosody
control. Future `G1.1`/MIT and `G2` work remains separate and unreleased until
its own provenance, licence, evaluation and release-integrity gates pass.

All URLs, revisions and licences above are taken from the recorded release
catalogues. Where a historical revision was not recovered, that fact is stated
instead of being inferred.
