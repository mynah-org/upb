# Fable independent review: IPA frontend and prosody

Date: 2026-12-14. The review was performed through the locally available
Claude/Fable CLI in read-only restricted mode. Fable did not edit files, run
training, or read credentials. The review is advisory and its recorded hashes
were not independently recomputed by Fable.

## Historical IPA frontend

Fable located the rule engine and word handling in the historical phoneme-TTS
frontend and identified the corresponding UPB evidence copies. It found several
distinct table generations rather than one interchangeable “MIT table” set:

- the frozen v1 lineage;
- the phon-v2 arm snapshot (`6e074bb`), whose arm receipt records Yoruba rules
  and eSpeak routes for Swahili/Xhosa;
- the later v7 relabel tool (`c3c7bd7+review-fixes` as recorded in the worker
  receipt);
- clean-room packs with different table hashes.

The exact G1 join remains the authoritative evidence for G1: all 11,412 rows
join to the historical `data_N` source with matching IPA, duration and split.
The arm receipt is not a per-row executable receipt, so it cannot prove the
historical route for every language or row. Fable specifically flagged an
unresolved Xhosa route conflict and a Yoruba v7 table that appears to precede a
later clean-room pack. These are provenance issues, not evidence that G1 is
corrupt.

The current CPU comparison correctly treats the v7 relabel as a separate
derivation. Its route status verifies execution and row-contract checks; it does
not by itself verify table lineage, licensing, or suitability for training.

## Missing language routes and licensing

Fable recommends keeping Czech, English, Hindi and Italian as frozen historical
controls until each receives an independently reviewed, pinned route. Suggested
future directions are clean-room owner tables for tractable rule languages, an
attributed lexicon route for English, and a literature-based Hindi schwa rule.
Each proposal requires source-level licence verification and an exact revision.
WikiPron/Wiktionary-like resources should remain measurement-only unless their
redistribution terms are explicitly compatible.

The review explicitly warns against copying eSpeak-ng or phonemizer code and
tables into an MIT-labelled frontend, and against treating AfricaG2P-tuned
tables as independent merely because the wrapper is owner-authored. Software,
tables, generated labels, source audio, foundation, codec and weights require
separate rights records.

## Small prosody probes

Fable proposed inexpensive, model-agnostic probes before a new training:

1. audit whether punctuation-linked pauses are removed by prompt/target splits;
2. measure trailing silence relative to the final word;
3. fit a leave-one-language-out pause predictor with shuffled-label control;
4. regress duration from segment, word, length and tone features;
5. compare envelope modulation and onset rate on references and stored renders;
6. measure prompt-rate coupling on existing renders;
7. calibrate pause detection against aligner gaps, especially for clicks,
   ejectives and geminates in African-language material.

These are exploratory measurements. They do not establish an acoustic model
claim without validated instruments and matched controls.

## Reconciliation

The review supports the repository policy: preserve G1-original, keep the MIT
derivation separate and provisional, close per-row route and rights gaps before
making it an authoritative training pool, and use the proposed CPU probes to
prioritize the next discriminating experiment. Neon High remains the required
independent reviewer for substantive implementation changes.
