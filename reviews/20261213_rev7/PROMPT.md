You are an independent adversarial code reviewer. READ ONLY. Third pass on a trainer branch ("revision 7",
commit 5aa780c, NOT used by any run). Two earlier verification rounds refused its exact segment exclusion
(their list is quoted below). The exclusion was rewritten on a canonical form taken from the real segmenter's own
parser. Review ONLY correctness, most severe first, file:line, with a concrete input for every defect:
1. upbn/argcheck.py `canonical`, `_item_problem`, `exclusion_sets`, `token_excluded`, `row_exclusion` against the
   REAL segmenter upbn/phonetics_v2.py (included whole): for every way the segmenter can emit a segment (NFC/NFD,
   stress attached or separate, ties, prefix modifiers of feature version 2, tone letters, sequential_modifiers
   configuration, punctuation kept, ASCII g, ç under version 1 and 2), can a row that holds an excluded segment
   survive, or a row that holds none be removed, or two different segments collapse into one core (what does the
   parse lose: order of bases, duplicated modifiers, unknown characters, tones)? Is the doubled-segment rule right
   (adjacent short tokens of the same core when the LONG form is excluded; across word boundaries; with a stress
   mark or punctuation token between them; three in a row; half-long)? Is anything now excluded that revision 6
   would have kept for the SAME holdout written as X* (there is a test claiming equality: is the claim true in
   general, e.g. for a modifier-order variant or the second spelling of a modifier)?
2. upbn/acquire3.py: the call sites (the row filter, the "removes no row" refusal — per item, computed how — the
   vocabulary check `atomic_extension_problems` with `token_excluded`, the recorded `excluded_segments`, the
   resume path: does a resume recompute the same exclusion; is the recorded form valid as input again).
3. upbn/objective3.py `eos_parts` and its use, upbn/acquire3.py `eval_terms`: is it really telemetry only (no
   gradient, no change of any random stream, no change of the loss value, no in-place change of `mask`)? Is the
   recombination identity exact? Any dtype / device / None hazard in the JSON telemetry or in code that consumes
   the loss dictionary (e.g. something summing every value)?
4. `manifest_problem`: remaining holes.
5. Tests (tests/test_argcheck.py whole; the two changed tests of tests/test_objective3.py): surviving mutations,
   missing cases, anything asserted that is not actually true.
6. What is still missing before this can be a pinned trainer revision (the earlier list also named: tests for the
   pair parser `parse_pairs`, the new module in the pinned source list, the pin of the data-preparation code).
Classify BLOCKER / SHOULD FIX / NOTE. Verdict: GO (as a candidate for a pinned revision after torch tests and a
smoke) / GO WITH FIXES (list) / NO-GO. Brief; no praise.

===== The earlier round's list of what the branch still needed =====
(1) quantity marks handled after Unicode decomposition (a precomposed short vowel hides its breve) and the pure
tests rewritten against the REAL segmenter, not a stand-in; (2) exact-length matching on a canonical form, so that
a length mark before or after a tie bar or a secondary articulation is the same segment; (3) gemination written as
a doubled segment, within a word or across a boundary: either a corpus-level invariant that is checked, or
matching on token sequences; (4) an item must parse as a real segment (no punctuation, unknown symbol, dangling
tie, lone mark, stress); (5) the short-only form recorded as written, a non-object role record refused, tests for
the pair parser; (6) the torch tests and a 6-step smoke on a worker, the new module in the pinned source list —
together with the separate logging of the positive and negative stop loss and the pin of the data-preparation code.

