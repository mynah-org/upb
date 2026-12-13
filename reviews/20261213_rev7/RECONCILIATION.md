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
