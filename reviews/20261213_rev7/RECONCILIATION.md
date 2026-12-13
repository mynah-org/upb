# Trainer branch `trainer-rev7`, third pass: two independent reviews and what was done (13 December 2026)

Reviewed at branch commit `5aa780c` (exclusion rewritten on the segmenter's canonical form; stop loss by class).
Reviewers, fresh sessions, same prompt (`PROMPT.md`): Neon, effort high, files inlined (`NEON.md`); Muse through
OpenCode in the enforced read-only workspace (`MUSE.md`). Both: GO WITH FIXES, not to be pinned as it was. The
branch is pinned to NO stage and nothing runs it; the revision-6 trainer is what every run of today uses, and its
exclusion was audited separately for the one holdout queued today (block C1: by parsed segments, no leak).
Fixes are in branch commit `eb75f17`; pure tests 54 (nine mutations of the new code each fail at least one),
torch tests on a worker's CPU 115 passed.
| finding (N = Neon, M = Muse) | class | what was done |
|---|---|---|
| N1, M7: ASCII g inside a precomposed letter (g + breve = one code point) keeps its ASCII base and escapes `g*`; `token_excluded("g")` false | CONFIRMED NEW (reproduced) | the canonical base maps g to the segmenter's letter; tests |
| N2, M2: a doubled segment is missed across a stress token of its own, a syllable break, a comma | CONFIRMED NEW (reproduced) | such tokens are skipped when neighbours are compared; tests |
| M3: a mark after the tie bar makes the segmenter split a tied segment in two, so the row cannot match | CONFIRMED NEW (reproduced) | the two pieces are joined before the comparison; the segmenter itself is untouched (it is pinned and shared); test |
| M4: a combining tone mark and the tone letters of one tone are different cores; a repeated tone letter too | CONFIRMED NEW | tone levels as the structured encoder reads them, repeats collapsed; test |
| N3, M8: a non-default segmenter configuration gives false removals or refusals | CONFIRMED NEW (unreachable today: every encoder uses one configuration) | refused with a reason; test |
| N5, M1: unknown combining marks accepted; a second dangling tie accepted; white space and, with punctuation dropped, punctuation accepted | CONFIRMED NEW | any unknown symbol, tie count, white space and punctuation checked on the item itself; tests. ç is a base under feature version 2, the only version the encoders use |
| N7, M5: "X* removes exactly the rows of revision 6" is false (half-long, extra-short, second spelling, modifier order) | CONFIRMED NEW | the text and the test state the superset and name the differences |
| N6: the class means multiplied by a mask can become NaN from a value outside both classes | CONFIRMED NEW | computed by indexing; a direct test with an infinite value outside the classes, asymmetric logits, no stop frame, inputs and random stream unchanged |
| N4, M6: no tests of the pair parser; the data-preparation module not in the recorded sources | CONFIRMED (ALREADY KNOWN from round 2) | parser moved to the pure module with tests; the module the trainer imports is hashed into the record |
| M9: the feature version as a default argument | CONFIRMED NEW | removed: one constant, the encoders' version |
| N8, M14: the idle check re-parsed every item per row; a resume did not compare the recorded exclusion | CONFIRMED NEW | hoisted; compared, with the reason a revision-6 holdout cannot be continued here |
| N11, M10: the dev totals weight the stop loss by rows and its classes by frames | CONFIRMED, documented | stated where the terms are computed; no check recombines totals |
| N9, M12-13: collapses by design (modifier order, two spellings, tie type) and arm-dependent distinctions | ALREADY KNOWN, by intent | stated in the function's description: it is the identity the featural encoders see |
| N12, M16: old manifest records trust key order; extra keys ignored | ALREADY KNOWN, low | unchanged |
| a 6-step smoke on a worker; an independent look at `eb75f17` | OPEN | owed before the branch can define a stage; the smoke waits for an idle boundary (one GPU job per machine) |

## Verification of `eb75f17` (Neon, effort high; `NEON_VERIFY.md`): GO WITH FIXES — one new defect of the fix itself
| finding | class | what was done (branch commit `bc35d41`) |
|---|---|---|
| joining the pieces of a tied segment could glue two words, swallow the next segment, and so let an excluded segment through (`at͡ sa` under `s*`; a doubled or lone tie; a dangling piece before a real affricate; a filler after a dangling piece) | CONFIRMED NEW (introduced by `eb75f17`; reproduced) | the repair is REMOVED. With an exclusion active a row holding a token that is not one well-formed segment is removed as unreadable, whatever the items; counted and recorded. On the real Kabyle manifest (9,793 rows) no token is unreadable and the three exclusions in use remove exactly the rows of revision 6 (1,218 / 6,350 / 5,081) — checked on a worker |
| a resume skipped the comparison when the record was absent; compared spellings, so two spellings of one exclusion were refused | CONFIRMED NEW | the comparison is on what is removed; an unreadable record is refused with the reason |
| punctuation between two identical short tokens counts as doubled also across a sentence end | CONFIRMED, by intent | stated in the rule as deliberate over-removal; a tone letter on punctuation is not a filler |
| a tone mark with a tone letter, or two tone marks, read wrongly | CONFIRMED NEW | marks read in written order; the ambiguous cases are refused in an item and make a row unreadable |
| a specification of commas only was silently empty; g inside a precomposed letter in the recorded item | CONFIRMED NEW | error; normalised |
| surviving mutations (unknown symbols on rows, falling against rising, the filler rule, quantity order) | CONFIRMED | tests added; thirteen mutations of the new code fail at least one test, one (punctuation inside a segment) is covered by the tie rule |
Torch tests on a worker's CPU after `bc35d41`: 115 passed. Still owed: a 6-step smoke at an idle boundary and
the definition of a stage; until then the branch runs nothing.

## Final pass on `bc35d41` (Muse, enforced read-only workspace; `MUSE_FINAL.md`): GO WITH FIXES — and a decision to stop patching
No malformed token escapes the "unreadable" rule (none found by the reviewer). What remains is of one kind:
READABLE tokens that the featural encoders see as the same segment and the hand-written canonical form keeps
apart — a repeated or reordered base inside a tied segment, a pre-composed velarised l against l with the
modifier, a repeated length mark, a tone contour whose middle the encoders do not read, the two prenasalisation
notations — plus the geminate written as one tied token.
| class | disposition |
|---|---|
| each listed pair | CONFIRMED by reading the two featurisers (not reproduced one by one) |
| **the canonical form itself** | **The approach is retired.** Enumerating spellings cannot be finished. The exclusion of revision 7 will be defined by ENCODER EQUALITY: a token matches an item when its feature vector — position, stress and annotation-state bits removed, quantity bits removed for `X*` and compared for an exact item — equals the item's under the flat or the structured featuriser (either: a superset, so only over-removal is possible); the doubled rule and the vocabulary check on the same predicate. This is a rewrite of `argcheck.py`'s exclusion with its tests, then ONE review; it is NOT done today |
| the idle check counted a doubled pair across an unreadable token; the removal counts are a priority partition | CONFIRMED NEW, small | to be closed in the same rewrite |
**Why stopping here is safe for what runs.** Nothing runs the branch. Every holdout of today and of the campaign
used the revision-6 exclusion, and for the manifest in use it was audited by the encoder's own parser, not by
strings: 1,218 rows hold a pharyngealised z or s, in four spellings, and all are removed; none of the classes above
occurs in it (no tied segment, no tone, no velarised l, no repeated length mark: the audit of `bc35d41` found no
unreadable token and the same row counts as revision 6 for the three exclusions in use). The defects are about
spellings a future corpus could bring, which is exactly why the branch is not pinned.

## The rewrite announced above was done the same morning (branch commit `475543f`)
The exclusion is now defined by encoder equality (`upbn/argcheck.py`: `identity`, `same_segment`): a token is "the
segment X" when its feature vector — without position, stress and annotation-state bits, quantity apart — equals
the item's under the flat OR the structured featuriser. The doubled rule and the vocabulary check use the same
identity; a geminate written as one tied token is covered; nothing is doubled across an unreadable token. Pure
tests 56 (ten mutations of the new code each fail at least one; each featuriser is also checked by itself, since
the OR would hide a bit wrongly kept in one), torch tests on a worker's CPU 117 passed. **On the real Kabyle
manifest the new exclusion and revision 6's remove the same rows, row for row, for the four exclusions the
campaign has used** ({zˤ, sˤ}: 1,218; {q, ħ, ʕ}: 6,350; the five pharyngealised consonants: 5,081; {ħ, ʕ}: 4,591;
0 rows differ). The one review of this rewrite is running; a 6-step smoke and a stage definition are still owed.
