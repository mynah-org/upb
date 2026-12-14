# Neon High review — ZS1 class readout

## Scope

Neon High reviewed the proposed class evaluator twice, with the complete source
inlined. The first implementation was discarded. The second implementation was
also held before execution.

## Verdict

`FIX-FIRST`. No C-core table from the old `recognition.json` files is
authoritative.

## Blocking findings

- The first implementation mixed C-mod base matches into C-core precision,
  ignored insertions and twin false alarms, pooled unreadable cells, and did
  not verify paired coverage. It was not run.
- The second implementation fixed several of those defects but still used word
  positions instead of lexical word identities for the readability gate,
  contaminated C-core precision with C-mod and other base-token matches, did
  not compute twin/non-target false-alarm rates, and defined coverage relative
  to the other arms rather than the panel.
- It also did not compute paired common-sample metrics or missing-sample bounds,
  could mark an `UNVERIFIED_PARITY` arm authoritative, and did not fully verify
  alignment/hypothesis invariants or recogniser/model provenance.

## Scientific consequence

The repaired ZS1 generation block is valid as a generation and provenance
result: all three entries were independently audited `VERIFIED`, with matched
rosters and 928 records per arm. The existing scorer output supports only an
exploratory T/per-language phone-error description, subject to each language's
real-speech floor. It does not support a C-core composition verdict or any
modifier-acquisition claim. C-mod can only be read as a base-token sanity check
until a modifier-sensitive, parity-receipted probe exists.

The correct next implementation must use one scoring function on real and
generated records, per-type × language readability, lexical-word and sentence
diversity, exact/nearest/other/deletion plus insertions, twin and non-target
false alarms, panel-relative coverage, paired common-sample tables and
missing-sample bounds, and hashes for the complete recogniser/evaluator stack.
