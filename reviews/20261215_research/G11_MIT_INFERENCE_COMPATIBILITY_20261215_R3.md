# G1.1 MIT inference-only compatibility — corrected CPU reconciliation (2026-12-15)

This is the corrected reconciliation of the original report
[`G11_MIT_INFERENCE_COMPATIBILITY_20261215.md`](G11_MIT_INFERENCE_COMPATIBILITY_20261215.md).
`G1-original`, A0 and all release tags remain immutable. The earlier report's
`3,681 / 23 / 381` route table is superseded by the later R3 sidecar audit; it
must not be used for current counts.

## Current full-population CPU sidecar

The R3 audit covers all `11,412` rows and has sidecar digest
`b9d252b1f7c25efaa15fbc34e950a281bd93cd8d342e2e61ae2d722a50bd2a8f`.
Its authoritative-for-audit, still non-promotional route counts are:

| route status | rows |
|---|---:|
| candidate MIT rule execution clean | 3,464 |
| transform non-identity | 9 |
| unsafe transform | 612 |
| word-alignment mismatch | 2 |
| explicit no-MIT-table historical route | 7,325 |

The unsafe and alignment rows remain quarantined. The audit is diagnostic,
not an authorization to repair labels or train. Its non-disjoint event
stratification shows that the dominant issues are orthographic/route
transformations (hyphen and edge punctuation handling), with concentrated
unmapped and diacritic/combining-mark cases in Yoruba; event counts are not
row counts and must not be summed as if disjoint.

## Existing-checkpoint serving result

The previously executed admitted-panel result remains valid as a separate
inference-only observation: `32/32` strict-IPA renders passed on G1 and A0,
with zero unknown-symbol rows, zero inference failures and `12/12` matched
frame-count equalities. This does not establish IPA equivalence, acoustic
superiority, phonetic correctness or a release claim. No MIT training is
required by this serving result, and no MIT relabel is promoted without a
larger matched acoustic/phonetic adjudication.

## Decision

G1.1 remains `HELD` for promotion. The next valid step is inference-only
matched acoustic/phonetic analysis on the admitted clean rows, while unsafe
and alignment rows remain separate. Any future repair must preserve the
original IPA, audio, split and row order, record the effective frontend and
normalization hashes, and distinguish equivalence/normalization from a real
phonetic change. No silent eSpeak fallback is permitted.

