# Trainer revision 6: a contrast that cannot be met by damaging the plain twin (proposal, 2026-12-12)

Status: **PROPOSED, implemented behind options that are off by default, unit-tested on CPU, NOT yet reviewed, NOT
yet run on a GPU.** Ledger finding: D12-16. Revision 5 and its evidence are unchanged: with the new options off the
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

same audio history, same voice, same random draws for student and teacher. The text with p keeps, in the contexts
where m is being learned, the function it had before the stage. It is exactly zero at step 0 (test), it needs no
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
`tests/test_objective6.py` (8 cases) and the unchanged `tests/test_objective3.py`.
Cost per step: one frozen forward of the contrast batch for (b), two frozen and one student forward of a second
small batch for (d); one more copy of the model in memory.

## 5. Matched pilot (small; to run only after the independent review and a stage gate for revision 6)
All arms: hybrid anchor W2-HYBRID, seed 20261209, 1,000 steps, the recipe of cycle NC1. Controls already exist.
| arm | recipe | control (exists) | question |
|---|---|---|---|
| `B6` | B-only + `--twin-detach --twin-keep-weight 1 --twin-frame-frac 0.25` | B-only (revision 5), parent | is plain h kept while q is still acquired? |
| `B6d` | B-only + `--twin-detach` only | B-only, `B6` | is the anchor needed, or is removing the repulsive gradient enough? |
| `AB6` | A→B (from A-only) + the three options + `--retain-pairs z:zˤ,s:sˤ,t:tˤ,ð:ðˤ,r:rˤ --retain-weight 1` | A→B (89), C_A, A-only (110) | does the edited-text anchor retain A through the second stage? |
Readouts: ħ sub-panel (plain h decoded h of 31; q judged by the calibrated one-against-the-rest rule of 110; plain
k judged q of 16), zˤ panel (joint zˤ, plain z decoded z), frames at the cap. About 1.0 GPU-hour.
Rules, fixed before any run:
1. **Plain twin preserved**: plain h decoded h ≥ 12 of 31 in `B6` (parent 17, real 22, revision 5: 0). Below 6:
   NOT preserved. Between: PARTIAL.
2. **Acquisition not lost**: q judged q in `B6` ≥ 0.32 (B-only 0.42 minus 0.10; real 0.97). Below 0.15 (the parent
   is 0.02): the positive-only contrast does not acquire q — recorded as the cost of removing the repulsion.
3. **Twin false alarm**: plain k judged q ≤ 1 of 16 in `B6`.
4. `B6d` against `B6` on the three counts says whether the anchor adds anything.
5. **Retention** (`AB6`): rule 4 of cycle NC1 as it stands (joint zˤ ≥ 100 RETAINED; within 18 of B-only's 5
   FORGOTTEN; PARTIAL otherwise), against A→B's 89.
Capability B (ħ) stays UNSUPPORTED by its evaluator and decides nothing here.
Predictions: (i) `B6` preserves plain h (rule 1 met); (ii) q in `B6` is lower than in B-only but above 0.15;
(iii) `B6d` already preserves most of h — the damage came from the repulsive gradient; (iv) `AB6` is RETAINED.
A larger campaign (seeds, the A side, the joint recipe) only if rules 1 and 2 are both met.
