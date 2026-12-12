# Reconciliation of the independent review of trainer revision 6 (2026-12-12)

Reviewer: Neon, high effort, static reading only (it ran nothing). Prompt and full answer are beside this file.
Verdict: GO WITH CHANGES. Agreement of a reviewer is not experimental validation.

| # | finding | class | disposition |
|---|---|---|---|
| 1 | L_pos is a gated extra flow weight on the true text, not a contrast; it can stay active on every row when both errors fall together; single-draw gating is biased upward | E / H | ACCEPTED as a stated limit; `twin_active`, `twin_err_true`, `twin_err_twin` are logged per step and read in the pilot |
| 2 | L_keep sends no gradient to the flow head or the stop head: the twin can still be damaged there | E / H | ACCEPTED as a limit; the pilot's plain-twin rules measure the outcome; a flow-head swap is the follow-up diagnostic |
| 3 | the student's frame selection can drift, or fall on the first frames when the two texts give equal vectors | E / H | ACCEPTED as a limit (no alignment exists for these rows); not changed for the pilot |
| 4 | five simultaneous retention edits put the teacher off its distribution and starve zˤ | E / H | ACCEPTED: the pilot edits the two sibilants only |
| 5 | without repulsion the marked segment may not separate | H | ACCEPTED as the pilot's question (rule 3) with a pre-registered fallback (teacher-capped contrast) |
| 6 | the anchor under the donor language fights the new language's FiLM row | E | ACCEPTED: the anchor reads the twin text under the null language, student and teacher (one more student pass); test added |
| 7 | retention by edited text is a partial proxy (flow head, autoregressive history, stop head unanchored) | E / H | ACCEPTED as limits in the document; control `AB6n` added; flow-head swap named as follow-up |
| 8 | `--resume` of a revision-6 checkpoint without the flags continued silently as revision 5 | E, HIGH | FIXED: both directions refused (`revision6_resume_problem`), tested |
| 9 | a live tensor inside the metrics dictionary | E | FIXED: returned through `terms`; metrics are JSON-serialisable (tested) |
| 10 | NaN on an empty selection in the retention telemetry | E | FIXED, tested |
| 11 | `--retain-weight` without donor rows; malformed / self-mapping / reversed pairs; unvalidated frame share | E | FIXED, tested (reversed direction is detected against `--twin-pairs`) |
| 12 | graph kept on the twin branch when nothing differentiates through it | E | FIXED (`twin_free`) |
| 13 | retention rows / passes not logged; `assert` instead of an error; help text | E | FIXED |
| 14 | tests that survive mutations (wrong branch anchored, wrong text retained, selection by the student, missing scale, frame share ignored in the detach test) | E | FIXED: tests rewritten against independent computations; six behaviour mutations run on a worker CPU, all detected |
| 15 | no end-to-end trainer step in the tests; the weighting of the terms into the loss is untested | E | NOT FIXED in unit tests (the trainer needs real model files): covered by the 6-step GPU smoke of each recipe, whose telemetry must hold the terms; stated as a limit |
| 16 | the toy backbone has no dropout: the backbone random-stream restore is not exercised | E | NOT FIXED (unchanged from revision 3's tests; the real backbone has no dropout in this recipe) |
| 17 | pilot confounds: frame share unmatched between the two stage-1 arms; `AB6` against A→B changes four things | E | FIXED in the design: arms matched on the frame share; staged; `AB6n` added |
| 18 | rule on plain k too weak (16 tokens), k→ɡ damage not in the rules; no acquisition gate on the retention arm; no replay readout | E | FIXED in the design: 73-token rule on the q panel, acquisition gate, replay-dev losses listed |
| 19 | alternative bounded forms (teacher-capped contrast, detached z-separation, two-sided detached margin) | H | RECORDED; the first is the pre-registered fallback; none is implemented |
