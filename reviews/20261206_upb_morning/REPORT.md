# UPB-native morning consolidation — saved-audio readout

Date: 2026-12-06. This is a bounded readout of the completed overnight B/C
campaign. It does not retrain, overwrite, promote or delete any checkpoint.

## Executed readout

The saved free-running WAVs from both DGXs were converted to
`stit.generation/0` manifests and scored in place with `genaudio@1` over
`acoustic@1`. The STIT source used for the readout is local `mynah-stit` HEAD
`7f6e7d10b9dac09331ea21f82ddeafb0274648ff`.

- Primary lane per DGX: 784 generated rows (seven conditions/seeds/milestones
  represented in the lane) plus 15 real-reference rows; 21,498 STIT
  observations; integrity verdict `PASS`.
- Additional Italian probe per DGX: 8 generated rows plus one reference;
  238 STIT observations; integrity verdict `PASS`.
- Matched `stit regress --exploratory` comparisons were run for original 2K →
  4K, 4K → 6K, 4K → 8K, and reduced-LR cumulative 4K/6K against their
  original counterparts. These are exploratory reports: audio integrity and
  timing gates are present, while content/phonetic gates are unsupported or
  inconclusive without the relevant calibrated observations.

The complete machine readout is in [`readout_with_italian/PER_LANGUAGE.md`](readout_with_italian/PER_LANGUAGE.md), with JSON in
[`readout_with_italian/per_language.json`](readout_with_italian/per_language.json).

## Coverage and the Italian correction

The overnight evaluation manifest declared `en,it,hi,xh,yo,sw,cs,rw`. Its
single Italian row had no independent prompt and was consequently absent from
the saved B/C records. I did not label that omission as a result. A separate
4K, two-seed probe was run with the same Italian target IPA and an independent
same-speaker prompt already present on disk:

- B atomic: median duration 4.48 s, no cap;
- C UPB-native: median duration 14.12 s, no cap;
- real target duration: 10.95 s.

This closes the listening-pack coverage but is not a full Italian learning
trajectory and is not mixed into the 1K/2K/4K/6K/8K trajectory claims.

## Main observations

The true-language pooled duration/cap readout was:

| arm | 1K | 2K | 4K | 6K | 8K | reduced-LR cumulative 4K | reduced-LR cumulative 6K |
|---|---:|---:|---:|---:|---:|---:|---:|
| C UPB-native median seconds | 6.00 | 7.44 | 7.24 | 6.04 | 6.84 | 6.60 | 6.96 |
| C true-language cap rate | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| B atomic median seconds | 4.56 | 5.48 | 6.32 | 7.00 | 8.12 | 4.56 | 5.92 |
| B true-language cap rate | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

These are not quality scores. The per-language table records the important
counterexamples: long tails, internal pauses, empty/early-end proxies and
duration ratios against each real reference. The original B 8K panel contains
visible language-specific deterioration, especially held-out `rw` and `xh`,
while C has no true-language cap in this small panel. The reduced-LR arms
improve the common teacher-forced dev/host deterioration, but the saved-audio
readout does not establish a C acoustic win.

## Content and phonetic evidence

The existing pinned XLS-R CTC readouts were reused for original 1K–8K WAVs.
They provide a content alignment with deletion/insertion/substitution counts.
Cells with a valid real-speech floor are limited to `cs`, `en`, `it` and `sw`;
the other languages, including held-out `rw`, remain exploratory. Reduced-LR
WAVs were not unnecessarily regenerated or re-recognised, so their content
status is explicitly `NOT_SCORED`.

No saved record contains a calibrated target-contrast observation. Therefore:

- intelligibility/content is a partial, language-qualified recogniser readout,
  not a universal intelligibility claim;
- missing/repeated content is reported only where the saved recogniser
  alignment supports deletion/insertion/substitution counts;
- duration, silence, trailing silence, internal pause, cap and early-end fields
  are STIT energy/timing estimates;
- EOS is only a cap/early-end proxy here because no independent calibrated EOS
  posterior trace was saved;
- phonological correctness and acoustic contrast acquisition remain
  `NOT_MEASURED`, not PASS and not FAIL.

## Held-out Kinyarwanda

The train/dev acoustic manifests contain exactly `en,it,hi,xh,yo,sw,cs` and no
`rw` rows. The train/dev/test `(language,speaker)` and `(language,filename)`
overlap audit is zero, and the explicit self-prompt target interval is
disjoint from its prompt interval. `rw` is therefore acoustically held out.

The `rw` true-language condition still supplies a Kinyarwanda voice prompt,
so it is not pure language-only zero-shot. It is an exploratory test of
cross-language phonetic composition under target-language prompt conditioning.
The table reports it separately and does not treat its exploratory CTC/PER as
phonetic evidence.

## Checkpoint choice for the next acquisition pilot

No checkpoint is promoted as an acoustic winner. Operationally, the reduced-LR
C cumulative-4K checkpoint is the first candidate because its free-running
true-language panel has no cap and its common loss deterioration is lower than
the original continuation. Its full resumable checkpoint is preserved at the
DGX1 fork and has SHA-256:

`0993aee45cd0d5515dcc81ea5b5e21e740bef53bbc19c19ee54a27bcdc0d5e23`

This is a research parent candidate only. The cumulative-6K checkpoint is also
preserved (`19f6935c693a581abec0014959f4e184e873f4c6d92afe69310b49104999b006`).
The next pilot must compare its capabilities against the original C 4K parent
and keep B as a representation control where needed.

## Listening pack

The compact local pack is:

[`index.html`](/Users/gabrielemastrapasqua/Desktop/upb_native_listening_pack_20261206/index.html)

It has eight language cards (`cs,en,hi,it,rw,sw,xh,yo`), real reference,
shared prompt, B, C, reduced-LR cumulative-4K variants, visible IPA and one
explicit original-8K failure case. The released manifest does not contain
orthographic text, so the HTML says so rather than reconstructing text from an
ASR hypothesis.

