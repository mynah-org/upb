# Independent Neon High review: G1 historical IPA versus MIT frontend

Act as an independent ML/scientific co-investigator. Do not merely approve the implementer's interpretation. Diagnose
alternative explanations and propose the minimum discriminating experiment. This is CPU-only evidence; no training or
deployment is authorized.

## Question

G1-original was required to use owner-authored MIT IPA tables, but its exact genealogy joins the immutable pool to
`pilot_xhsn/data_N/train_ipa.jsonl` and the historical arm-N frontend receipt: frontend 2, snapshot `6e074bb`,
eSpeak-ng 1.51, historical Yoruba rules, and eSpeak routes for Swahili and Xhosa. A separate MIT relabel was run with
tool revision `c3c7bd7+review-fixes`. Evaluate whether the following comparison is methodologically sufficient to say
that G1 did not use the requested MIT frontend, and how to separate IPA/G2P effects from prosody effects.

## Evidence

- Exact source join: 11,412/11,412 rows, zero misses and zero conflicting duplicate source records.
- G1 pool SHA-256: `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`.
- data_N SHA-256: `cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2`.
- MIT tables exist for G1 languages `sw`, `xh`, `yo`; no authorized MIT table was recovered for `cs`, `en`, `hi`, `it`.
- Route audit over all 11,412 rows:
  - MIT route with no detected transform: 3,751;
  - declared cleanup/diacritic transform: 151;
  - unsafe unmapped-character fallback: 185;
  - explicit `NO_MIT_TABLE`: 7,325.
- Fallback audit totals: 243 unmapped passthrough characters, 77 combining marks dropped, 54 base-letter diacritic
  fallbacks, 115 punctuation characters later removed by declared cleanup. No eSpeak or phonemizer was called.
- Per-language route coverage: `sw` 2,000, `xh` 348, `yo` 1,739; `cs` 1,991, `en` 1,816, `hi` 1,518,
  `it` 2,000 have no MIT route.
- Base-sequence equal rows: Swahili 1,936/2,000; Xhosa 41/348; Yoruba 150/1,739.
- Exact target IPA equal rows: Swahili 0/2,000, Xhosa 41/348, Yoruba 150/1,739.
- Historical versus MIT stress counts: Swahili 15,389 versus 0; Xhosa and Yoruba 0 versus 0.
- Historical versus MIT tone counts: Yoruba 30,631 versus 30,631; others 0 versus 0.
- Historical versus MIT combining marks: Swahili 812 versus 1,025; Xhosa 142 versus 142; Yoruba 7,423 versus 7,856.
- Largest aligned substitutions include Xhosa `b→ɓ` (515), `n→ŋ` (355), Yoruba `ŋ→n` (3,125), `u→ũ` (902),
  `ä→ã` (552), `i→ĩ` (446).
- The derived sidecar and STIT receipts were byte-identical across two fresh CPU builds. Unsafe rows remain
  non-authoritative; the pool and checkpoint were not changed.

## Review tasks

1. Assess whether the historical genealogy supports the conclusion that G1 is not an MIT-table model, and identify
   any overclaim in the evidence.
2. Critique the route/fallback audit and the distinction between declared cleanup and unauthorized fallback.
3. Explain which differences are likely representation/G2P artifacts versus possible stress/tone/prosody artifacts.
4. Propose the minimum matched experiment to decide whether an MIT relabel improves the model, including controls for
   missing languages, unsafe rows, stress/tone preservation, prompt/target alignment and prosody metrics.
5. Suggest any original mechanism or analysis that would make the MIT-vs-historical comparison more scientifically
   informative without mixing it with the existing pause/duration line.
6. State clearly what is MEASURED, what is PROVISIONAL, what remains INCONCLUSIVE, and whether a new training GO is
   justified. Do not authorize training yourself.

End your answer with the marker `NEON_MIT_IPA_REVIEW_END`.
