# PREREG B-TEACHER-QUAL: qualify B11 / KC as real-frame teachers (before any B-DISTILL training)

Written before the qualification run (timestamps / sha256 in RUNLOG.md). Track: worker B weekend2. CPU only (0 GPU-min).

## Why real frames
B30D (synthetic teacher renders) was BLOCKED: keep rate .462, Amendment 1 .847 < .90, and teacher clips carried 33 % fewer
frames than the real recordings, so exposure could not be matched. The adopted plan prefers same-noise/time
distillation on aligned REAL codec frames: the student and the teacher see the same real latents, text, prompt, noise
and flow time; the teacher supplies only its velocity prediction; EOS stays supervised by the real targets. Content,
frames and EOS are identical by construction, so the frame-bin (±5 %) and integrity gates of synthetic targets are met
exactly; what must be qualified is the teacher's competence on the real frames.

## Data and measure (wk2_teacher_qual.py)
- Every donor row of the joint_b30u plan (789d2707): train_target + train_twin, ta and kab (≈ 300 each), audio ≤ 20 s,
  prompts as assigned by the trainer (seed 20261201). Training rows only; no evaluation panel.
- Teacher-forced flow-matching loss per row (train_r1_twin.plain_losses, text present), noise / time fixed per batch
  (seed 20261206), for Mixed23, sum11 (student start 76faf5a6), B11 (a65b2fed), KC (1a900715).
- Row qualified: own-language teacher loss ≤ sum11 loss on that row (paired).
- Sanity: own-language teacher better than the other teacher on most rows (else the teacher signal is not
  language-specific); reported, not gating.

## Rule
- Language qualified iff qualified fraction ≥ .90 (the B-TEACHER-QUAL bar of the adopted queue). Report the
  speaker-cluster bootstrap CI and the per-role fractions (target / twin).
- Both languages qualified → B-DISTILL may proceed (its trainer still needs a Sol review before any GPU run).
- One language qualified → B-DISTILL restricted to that language's rows, other language real-only (declared before
  any distillation output), or BLOCKED if the coordinator prefers.
- Neither qualified → B-DISTILL BLOCKED (exact reason: fraction per language), with per-row gating ("distil only on
  qualified rows, identical real-only fallback elsewhere") recorded as the only admissible amendment, to be
  preregistered before any training and applied identically to the distillation and control arms.
- In-sample caveat: these rows are training rows of the specialists, so teacher losses are in-sample; the
  qualification measures what the teacher can transfer on the consolidation rows, not generalisation.

## B-DISTILL arms (design only; separate PREREG + Sol review before GPU)
Start sum11 (same scratch base 03078725), same joint_b30u plan, recipe, seed, 600 steps and trainables as B-CONFLICT.
(1) DISTIL: loss = real flow + EOS + λ · ‖v_student − v_teacher‖² on qualified donor rows (same noise / t; teacher by
row language); (2) REAL-ONLY: same forwards incl. the teacher call, λ = 0; (3) SELF-TEACHER: the frozen start sum11 as
the teacher with the same λ (regularisation control). Same gradient evaluations and compute per step in all arms.
Decision: a named lost cell gain ≥ .10 with lower > 0 vs both REAL-ONLY and SELF-TEACHER, no v2 material loss, triage
net harm lower ≤ .05.
