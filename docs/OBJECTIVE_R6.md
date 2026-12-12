# Trainer revision 6: a contrast that cannot be met by damaging the plain twin (proposal, 2026-12-12)

Status (2026-12-13): **IMPLEMENTED as trainer revision 6 (merged; options off by default), independently reviewed
(GO WITH CHANGES, applied: section 6), validated on both workers' CPUs (bit-identical to revision 5 with the options
off), stage `R6P` in the ledger. Pilot stage 1 (`B6d`, `B6`) has RUN on worker 2; its readout is in the night
readout (`reviews/20261211_evening/NIGHT_READOUT.md`, section 30) once written — until then the scientific result
is NOT READ. Current operational state: `STATE.md`.** Ledger finding: D12-16. Revision 5 and its evidence are unchanged: with the new options off the
code draws the same random numbers and returns the same values (test
`test_options_off_draw_and_return_exactly_what_revision5_did`); the pinned revision-5 source list stays the record
of every arm trained so far.

## 1. The defect (revision 3-5)
Rows that hold a marked segment m (q, ħ, zˤ …) are read twice over the same real audio x: with the true text and
with the twin text where m is replaced by its plain twin p (k, h, z …). With e(text) the flow-matching error on the
selected frames, the term is

    L_twin = mean_rows relu(margin − (e(twin) − e(true)))        gradient through BOTH errors.

The gradient through e(twin) says "the text with p must predict the audio of m WORSE". Nothing says what the text
with p should produce instead, so any change of p satisfies it, damage included, and p's parameters are shared with
every other occurrence of p. What was measured (cycle NC1 and the arms before it, `FINDINGS.md`):
- plain h decoded as h: parent 17 of 31, real speech 22; after an acquisition with the pair ħ:h **0 of 31** (seen
  arm), **0 of 31** (B-only), 4 of 31 (the held-out {zˤ, sˤ} arm of seed 1, which trains the pair ħ:h);
- plain k: decoded ɡ in 26 of 73 in the seen arm; judged q by the calibrated rule in 3 of 16 (A-only);
- the pair probe counts a damaged twin as a successful contrast (it measures separation): q "marked" 338 of 433
  with q judged in 0.35 of the tokens.
The term is one-sided in its data too: it never shows the model a real p.

## 2. What was tried before and is NOT repeated
| earlier form | result | why revision 6 is a different thing |
|---|---|---|
| symmetric margin: both directions listed (`q:k,k:q`), utterance-level hinge, gradient through both errors | q recall −0.33 [−0.47, −0.22] against the one-way margin: NEGATIVE for that form | it doubles the repulsive gradient (each text is pushed away from the other's audio). Revision 6 has NO repulsive gradient at all |
| function-space anchor of the REPLAY rows (parent languages) to the parent | INCONCLUSIVE (preservation deltas −0.02 … +0.03) | it anchored other languages' rows, never the twin text in the donor language. Revision 6 anchors the twin text itself, on the frames of the contrast |
| weight interpolation parent → acquired | negative, one path | not a training term |
| cross-voice invariance term | negative for that implementation | unrelated |

## 3. The proposal
Notation: θ student, θ₀ the frozen model the stage starts from (the parent in a first stage; the first-stage arm in
a second stage), z_θ(text) the conditioning vectors the backbone gives the flow head on the audio frames, S the
frames selected for a row (the share `--twin-frame-frac` of its valid frames where the student's z differs most
between true and twin text; all valid frames at 0), sg[·] stop-gradient.

**(a) Positive supervision of the acquired segment** — unchanged flow loss on every donor row, plus the hinge with
the twin detached (`--twin-detach`):

    L_pos = mean_rows relu(margin − (sg[e_θ(twin)] − e_θ(true)))

Its gradient is that of e_θ(true) on the rows whose gap is still under the margin: extra weight on the true text
exactly where the model does not yet separate the two texts, and it switches off per row once the gap is open. It
cannot be reduced by changing what the twin text produces (test `test_detached_twin_cannot_be_met_…`).

**(b) Explicit preservation of the plain twin** (`--twin-keep-weight`):

    L_keep = mean_{frames in S} ‖z_θ(twin) − z_θ₀(twin)‖² / mean_{frames in S} ‖z_θ₀(twin)‖²

same audio history, same voice, same random draws for student and teacher, both under the NULL language (section 6).
The text with p keeps, in the contexts where m is being learned, the function it had before the stage. It is exactly zero at step 0 (test), it needs no
audio of p, and it is the piece the old term lacked: the "negative" of the contrast is ANCHORED instead of repelled.

**(c) Local contrast** — (a) and (b) act on the same selected frames S of the same rows. Together they define the
contrast locally: over the audio of m, the text with m must predict it better (a) while the text with p must stay
what it was (b); the gap e(twin) − e(true) then opens through e(true) only. Limit: S is chosen from the student's
own separation (no forced alignment exists for these rows); early in training that selection is noisy.

**(d) Preservation of capabilities acquired in an earlier stage** (`--retain-pairs p:m,… --retain-weight`): rows of
the current stage that hold the plain p of an EARLIER acquired m′ are read with p replaced by m′ (same segment
count). Student and stage-start model both read the edited text over the same history:

    L_ret = mean_{frames in S′} ‖z_θ(edit) − z_θ₀(edit)‖² / mean_{frames in S′} ‖z_θ₀(edit)‖²

with S′ the frames where the TEACHER separates the edited text from the true one most (it holds the capability, so
its selection is meaningful and does not move with the student). This is rehearsal of the function without any
audio of the earlier capability. Limits: the audio history under the edit is that of p, not of m′; it resists
drift, it is not positive supervision.

Total: L = L_flow + w_eos·L_eos + w_twin·L_pos + w_keep·L_keep + w_ret·L_ret (+ the existing optional terms).

What revision 6 deliberately does NOT have: a gradient that raises any text's error on any audio. If the marked
segment then fails to separate, that is a measured cost and is reported (section 5): the earlier "marking" may have
been produced partly by the damage itself.

## 4. Implementation
`upbn/objective3.py`: `contrast_terms3(..., detach_twin=False, keep=None)`, `local_anchor`, `retain_terms`;
`upbn/acquire3.py`: `--twin-detach`, `--twin-keep-weight`, `--retain-pairs`, `--retain-weight`,
`--retain-frame-frac`; the teacher is the existing frozen copy of the stage parent (same construction as the
replay anchor: the donor language added with the same initialisation). Revision-6 terms refuse `--resume` (their
options are not in the resume contract yet; runs of the pilot are single pieces of about 15 minutes). Tests:
`tests/test_objective6.py` (22 cases) and the unchanged `tests/test_objective3.py`.
Cost per step: one frozen forward of the contrast batch for (b), two frozen and one student forward of a second
small batch for (d); one more copy of the model in memory.

## 5. Matched pilot (small; staged; runs only after a stage gate for revision 6)
All arms: hybrid anchor W2-HYBRID, seed 20261209, 1,000 steps, the recipe of cycle NC1. Revision-5 B-only used
`--twin-frame-frac 0` (every valid frame); both revision-6 arms of the screen use 0.25, so the two differ in the
anchor ONLY, and their difference from B-only is "detached twin + local frames" together (stated, not separated).

**Stage 1 — screen (about 1.0 GPU-hour with its readouts)**
| arm | recipe | control | question |
|---|---|---|---|
| `B6d` | B-only + `--twin-detach --twin-frame-frac 0.25` | B-only (revision 5, exists), parent | without the repulsive gradient: is plain h kept, is q still acquired? |
| `B6` | `B6d` + `--twin-keep-weight 1` | `B6d` | does the anchor add preservation, and at what cost for q? |
Readouts for `B6d`, `B6` and B-only: ħ sub-panel and the FULL q panel (plain k: 73 tokens), zˤ panel; frames at
the cap; the trainer's replay-dev losses per parent language; per-step `twin_active`, `twin_err_true`,
`twin_err_twin`, `twin_keep`; norm of the new language's FiLM row at the end (does the anchor hold it back?).
Rules, fixed before any run:
1. **Plain h preserved**: decoded h ≥ 12 of 31 (parent 17, real 22, revision 5: 0). Below 6: NOT preserved.
   Between: PARTIAL. This is a bar against collapse, not proof of full preservation (12 of 31 and 17 of 31 have
   overlapping intervals).
2. **Plain k preserved**: decoded k ≥ 45 of 73 and decoded ɡ ≤ 8 of 73 on the q panel (parent: k 60, ɡ 0; seen
   arm of revision 5: k 26, ɡ 26).
3. **Acquisition not lost**: q judged q by the calibrated one-against-the-rest rule ≥ 0.32 of the q tokens (B-only
   0.42 on the sub-panel, minus 0.10; real 0.97; parent 0.02-0.03). Below 0.15: the positive-only contrast does
   not acquire q — recorded as the cost of removing the repulsion.
4. **Twin false alarm**: plain k judged q ≤ 4 of 73 (parent 0 of 16 on the sub-panel; the 16-token count is too
   small to decide and is only reported).
5. `B6` against `B6d` on rules 1-3 says what the anchor adds.
Capability B (ħ) stays UNSUPPORTED by its evaluator and decides nothing.
Predictions: (i) `B6d` already preserves plain h and k — the damage came from the repulsive gradient; (ii) q is
lower than in B-only in both arms but above 0.15; (iii) `B6` preserves at least as much as `B6d` and acquires q no
better. A failed prediction is recorded as such.
**Pre-registered fallback** if a twin is preserved (rules 1, 2) but q is lost (rule 3 below 0.32): the next form
to test is the reviewer's teacher-capped contrast — the twin's error enters the hinge as
min(e_θ(twin), e_θ₀(twin)), so a repulsive gradient exists only while the twin text predicts the marked audio
BETTER than the stage-start model did, and is exactly zero beyond that — not a return to the unbounded repulsion.

**Stage 2 — retention (about 0.8 GPU-hour; only if stage 1 meets rules 1 and 3 in at least one arm)**
| arm | recipe (from A-only, B's rows) | control | question |
|---|---|---|---|
| `AB6n` | the better stage-1 recipe, no retention term | A→B of revision 5 (89), C_A, A-only (110) | how much of A's loss was caused by the old twin term itself? |
| `AB6` | `AB6n` + `--retain-pairs z:zˤ,s:sˤ --retain-weight 1` | `AB6n` | does the edited-text anchor add retention? |
Only the two sibilants are edited (five simultaneous edits put the teacher on an all-pharyngealised text and let
the frequent segments take the selected frames from zˤ, the readout). Rules: rule 4 of cycle NC1 on joint zˤ (of
150: ≥ 100 RETAINED; within 18 of B-only's 5 FORGOTTEN; PARTIAL otherwise) AND, for the verdict to count, the
second stage must have happened: q judged q ≥ 0.32 and plain h ≥ 12 of 31 in the same arm (an arm frozen near
A-only would otherwise pass). One seed: a difference under 18 between `AB6` and `AB6n` decides nothing.
If `AB6` fails retention: read it with A-only's flow head swapped in (no training) to see whether the flow head,
which no anchor touches, carried the loss.

## 6. Independent review (Neon, high effort, 2026-12-12) and what was changed
Full text: `reviews/20261212_r6_objective/NEON_REVIEW.md`; dispositions: `RECONCILIATION.md` beside it. Verdict GO
WITH CHANGES. Reviewer agreement is not validation: nothing here has run on a GPU.
Accepted and applied before any run: both directions of `--resume` are refused; the anchor term no longer travels
in the metrics dictionary; an empty selection cannot write NaN; `--retain-weight` needs donor rows; pairs are
validated (malformed, self-mapping, reversed direction); the retention rows and passes are logged; the twin branch
builds no graph when nothing differentiates through it; **the anchor reads the twin text under the NULL language**
(under the donor language it would hold the new language's own FiLM row at its untrained value on every segment);
the tests were rewritten so that the six behaviour mutations the reviewer named are detected (run: all detected);
the pilot is staged, its arms are matched on the frame share, plain k has a rule with 73 tokens, the retention
verdict requires that the second stage was acquired, and a control without the retention term is added.
Known limits kept (stated, measured in the pilot where possible): L_pos is a gated extra weight on the true
text's flow loss, not a contrast by itself, and can stay active on every row; the frame selection is the
student's and can drift or, when the two texts give the same vectors, fall on the first frames; no anchor acts on
the flow head or the stop head; the history under an edited text is the plain segment's audio; the anchor pools
frames over the batch while the hinge averages rows.
