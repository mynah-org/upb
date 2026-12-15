# UPB CPU audit results — EOS and MIT frontend

Date: 2026-12-15. These are read-only diagnostics on existing worker
artifacts. No checkpoint, G1-original pool, audio, or release was modified.

## EOS/cap forensics

The saved-output audit was executed through the worker CPU wrapper. Local and
deployed script SHA-256:
`5eed9d26db41a85b840643e851b341e39d95a1b74c1a12397c21873c473c8515`.

- Seed 11: 127 rows, 0 caps; exact identity against the existing A1 EMA
  baseline on all 127 rows.
- Seed 29: 10/127 caps.
- Seed 47: 8/127 caps.
- Every cap row ends at exactly 240 frames / 19.2 s. The EOS trace never
  crosses the configured `-1.0` threshold: seed-29 cap-row maxima range from
  `-3.733` to `-2.008`, seed-47 from `-3.713` to `-1.524`; final logits are
  also below threshold. Cap rows have 25–80 text segments.

Interpretation: the frame caps are genuine no-EOS events in the saved
conditions, not merely a post-stop tail or a seed-11 staging mismatch. This
supports the weak text-to-EOS/exposure-bias hypothesis, but does not identify
whether the cause is decoder stochasticity, prompt conditioning, or the
trained stop head. It is not evidence that a lower threshold is a valid fix.

## MIT unsafe-row stratification

The sidecar was audited with the final Neon-reviewed local/deployed script
SHA-256
`962066dc18048c7b0bc74caf9a9332e4dee5ed560844716799e35210b0b931e1`
against the deterministic v45a derivation. The receipt is
`MIT_UNSAFE_AUDIT_20261215_R3.json` (SHA-256
`07a2a8cd3aa4015c50111310bc4823b570d53192575cc9a84cbb0d1f119784c9`). The
row-level route table is unchanged:

| route | rows |
|---|---:|
| candidate clean | 3,464 |
| transform non-identity | 9 |
| unsafe transform | 612 |
| word-alignment mismatch | 2 |
| no candidate table (historical routes) | 7,325 |

| language | unsafe | alignment fail | dominant row-level causes |
|---|---:|---:|---|
| sw | 32 | 0 | edge punctuation 31, normalized-word change 32, hyphen 14 |
| xh | 119 | 0 | edge punctuation 117, normalized-word change 119, hyphen 110 |
| yo | 461 | 2 | edge punctuation 460, normalized-word change 461, pre-rewrite 434, hyphen 106, unmapped 184 |

The two Yoruba alignment failures are not missing audio or IPA: both have
historical/MIT content match, but 31 orthographic words versus 30 historical
full-IPA/source-word records (7 prompt, 23 target after the current split).

Event counts, which are not row counts, include 75 dropped combining marks,
54 diacritic-base fallbacks, 243 unmapped passthroughs, 115 punctuation
passthrough cleanups, 21 schema-unknown characters, 362 input hyphen removals,
72 word-count changes and 56 unexpected edge-punctuation cases. These are
fail-closed diagnostics, not permission to normalize rows into the training
pool.

The final audit also includes `control_cleanup_counts` and preserves previously
unrecognized keys explicitly. In particular, punctuation-token cleanup and
apostrophe-stripping keys are now visible as `unknown:<field>:<key>` rather
than silently folded into the dominant-cause table. The sparse absence of
`input_mutation_counts` is present only on the 7,325 `NO_MIT_TABLE` rows and is
explicitly recorded in the receipt; every routed row has that field.

## Scientific consequence

The MIT blocker is primarily an orthography/token-boundary and Unicode route
problem concentrated in Xhosa/Yoruba, with a smaller Swahili tail; it is not
evidence that the audio, historical IPA or source joins are missing. The next
repair should use deterministic source-word alignment and explicit NFD/NFC
normalization, admit a row only when the phonetic sequence and word mapping
are proven unchanged, and keep ambiguous Yoruba rows held. Acoustic superiority
of MIT labels remains completely untested.

The apparent `75` versus `77` combining-mark discrepancy is now reconciled:
the new receipt counts 75 combining-mark drops within the 612
`UNSAFE_TRANSFORM` rows, while the historical comparison counted all 4,087
routed rows and reported 77. The two additional drops are exactly one U+0300
on each of the two already quarantined Yoruba alignment failures:
`yo__r9__14056915563496964322` and
`yo__r9__17601648559372021236`. They are not clean or admitted rows, so this
does not change the route table or justify a repair.

## Saved-cap waveform forensics (provisional)

Neon reviewed the implementation and tests after three iterations; the final
follow-up is `NEON_CAP_FORENSICS_CODE_REVIEW_20261215.md` and returned PASS for
this provisional, waveform-only use. Local and deployed script SHA-256:
`2ac12e631cb7c2384e8f25b86a5f2ea3c5c5fe5bfe2f2483371d6b9580ebd454`.

The worker CPU wrapper completed the audit with status
`COMPLETE_PROVISIONAL_WAVEFORM_FORENSICS`: 18/18 cap rows, 18/18 seed-11 twin
records and audio files, and no missing paths. The immutable output receipt is
`CAP_WAVEFORM_FORENSICS_20261215.json` (SHA-256
`f14ca88a0f6813672ac0a28de9cbb67dfcd88f035f42dbb7f2cb5b587117f462`). The
18 rows are the expected 10 seed-29 and 8 seed-47 caps, covering cs (2), en
(1), xh (4) and yo (11); every capped waveform is 19.2 s / 240 frames.

Descriptive waveform summaries, not verdicts:

- relative active-frame fraction is 0.0506–0.2879 (median 0.1696);
- the final one-second RMS medians are −77.265 to −67.043 dBFS across rows;
- the relative tail-level field is defined for 15/18 rows and is not a VAD;
- short-lag periodicity is 0.611–0.974 (median 0.9368), with no calibrated
  interpretation as voiced speech, loop, babble or silence;
- paired seed-11 deltas are available for all 18 rows, but they are only
  waveform descriptors and are not used to label completion or naturalness.

This is consistent with the earlier EOS trace finding that caps are genuine
no-EOS events, but it does not classify the acoustic failure mode. No forced
alignment, calibrated VAD, ASR or human listening has been performed. The next
scientifically useful discriminator remains teacher-forced EOS/attention
tomography plus a small matched generation factorial, after the existing
waveform evidence is reviewed; no EOS threshold change is justified.

## Target/prompt split for the listened cases

The existing target panel was measured for A0, A1 and G1 through the verified
worker deployment of `experiments/prosody/stage0_audio.py` (SHA-256
`d53212567e32078b0a33b067b9e85da15e84aaa02d604573ea39810a03b06322`). It has
127 valid rows and the three target receipts are byte-identical because all
arms use the same human target audio. The prompt-only three-row receipt is
`PROMPT_AUDIO_A1_3ITEMS_20261215.json` (SHA-256
`b122700ce2210d04db4cbf53d3895341b6dd42a0f474a6ea6605be0fa69c2064`).

For `cs__10360961202165515166`, the target is 7.12 s with a 6.64 s active
span, 2.66 s of heuristic internal gaps and 0.48 s trailing; its prompt is
4.10 s with only 1.90 s active and 2.20 s leading low-energy span. The two
Italian targets are 11.74/11.83 s with 1.90/2.40 s internal-gap sums and
0.50/0.39 s trailing. Their independent prompts are 10.73/11.74 s, with
0.32/0.40 s leading and 0.07/0.50 s trailing. These are descriptive energy
values, not calibrated VAD, alignment or EOS ground truth. The full matched
comparison and interpretation are in
`TARGET_PROMPT_AUDIO_AUDIT_20261215.md`; it supports a prompt-aware EOS
diagnostic but not a causal prompt conclusion.
