# EOS P0+P1 CPU prototypes (attention cursor × factorised heads)

Mac-only, synthetic-only mechanism prototypes for the LAN queue in
`PLAN.md` §13.41. Read-only inputs: `EOS_CANDIDATE_MECHANISMS.md`
(candidate D = P1 here) and `neon/RECONCILIATION.md` (P0 = Neon #6
attention-cursor diagnostic + on-manifold flow-feedback training;
P1 = factorised heads; P2 stop-gradient twin gated on `words[]` QA).
Rejected forms (recurrent in-loop state, NeuTTS FSM/event tokens) are
**not** reopened here. Nothing in this directory touches checkpoints,
workers, or the trainer; there is no flow loss, no `words[]`
dependency, and no serving code.

## Files

| file | role |
|---|---|
| `synthetic.py` | shared scenario generator + ground truth (one latent frame table drives both prototypes) |
| `cursor.py` | (a) P0 attention-cursor extraction + decodability readout |
| `factorised_heads.py` | (b) P1 heads: joint vs independent vs conditional, synthetic training loop |
| `combined.py` | (c) combined P0+P1 policy sketch with ablation switches |
| `test_cursor.py` / `test_factorised_heads.py` / `test_combined.py` | 28 pytest tests (all pass; see below) |

Run:

```
python3 -m pytest -q reviews/20261228_eos2/proto/
python3 reviews/20261228_eos2/proto/factorised_heads.py   # comparison table, both regimes
```

Observed 2026-12-28 (Mac, CPU): **28/28 pass in ~2.4 s**. The
conflation mutation check (scratch copy, `verified=True` on the
declared-complete branch) fails 4 cursor tests including the
swapped-stream killer — the tests bite on exactly the defect they
guard against.

## Shared ground truth (`synthetic.py`)

Scenarios: `clean`, `omission`, `wrong_suffix`, `repetition_loop`,
`repetition_then_complete`, `internal_pause`, `rate_fast`,
`rate_slow`. Per frame: attention `[T, L]` over prefix positions
`0..n` (index `n` = terminal sentinel), hidden `[T, 8]`, head feats
`[T, 6]`, and labels `C`, `A`, `END` with

- `C[t]` — linguistic completion (CONTENT-based): all target units
  acoustically evidenced by `t` (strict in-order credit on segment
  completion). Pause/omission/wrong-suffix: `C=0`.
- `A[t]` — acoustic ending evidence: `silence_age[t] >= 3`. Fires
  during long internal pauses too — by design; `A` alone never stops.
- `END[t] = C[t] and A[t]`.
- `declared_pos[t]` — attention-bump centre (the declared plan).
  May jump to terminal under omission, advance over wrong content,
  stall under repetition/pause. **Never** used to compute `C`.

Head feats are noisy stand-ins for z-encoded cues (f0 realised
fraction, f1 silence age, f2/f3 energy, f4 clock nuisance, f5 pure
noise). Declared position is deliberately **not** a head feature.
These features are generator-side stand-ins, not LAN-available
oracles: at LAN the heads must extract this information from `z`.

### Synthetic controls (all exercised in tests)

| control | construction | required behaviour |
|---|---|---|
| omission | final unit unrealised; declared jumps `n-2 → n` | declared complete, realised incomplete, **never verified** |
| repetition | unit repeats (loop) / stalls then completes | loop: stall flag, never verified; then-complete: verifies |
| wrong-suffix | suffix classes wrong, declared advances cleanly | `WRONG_SUFFIX_SUSPECTED`, never verified |
| internal pause | 8 silence frames mid-utterance, declared frozen | cursor frozen, `C=0`, `A` fires late in pause, `END=0`; completes only after suffix |
| rate variation | 0.5× / 2× frames-per-unit | both verify; cursor travel-per-frame scales with rate |

## (a) P0 attention cursor (`cursor.py`)

Mechanism: per-frame attention over the IPA prefix is summarised by
cursor features computed **only from attention** — expected position
`Σ k·α_t(k)` (raw + normalised), entropy, mass-on-terminal
`α_t(L-1)`, peak position/mass, per-frame advance `Δexpected`,
backward-jump total/count, stall fraction. `DeclaredCursor` is
complete iff final mass-on-terminal ≥ 0.25 **and** final expected
position ≥ 0.85·(L−1) (`CursorConfig`).

Realised content is read **only from hidden states**: a centroid
decoder fit on a separate calibration stream (majority-of-3 smoothed)
decodes per-frame classes; `realised_complete` iff the
duplicate-collapsed non-silence sequence equals the target exactly.

`CursorReport.verified_complete` requires declared **and** realised.
Verdicts: `COMPLETE_VERIFIED` > `OMISSION_SUSPECTED` /
`WRONG_SUFFIX_SUSPECTED` (declared complete, realised not; prefix
match distinguishes them) > `REPETITION_SUSPECTED` > `INCOMPLETE`.

Decodability readout (reported separately, never pooled): ridge
(interleaved even/odd split) cursor-features → true declared progress
R²; same probe form → true realised progress R²; content-decoder
frame accuracy. Observed: clean R²declared ≈ 0.94 (gap to realised
≈ 0.06); omission gap ≈ 0.18; wrong-suffix gap ≈ 0.44. The gap is
the declared≠realised signature P0 exists to measure.

Conflation-killer tests: `test_swapped_hidden_...` (fixed attention,
swapped hidden streams — verdict must follow content) and
`test_declared_alone_never_verifies_anywhere`. Both fail under the
`verified = declared` mutation (verified on a scratch copy: 4 cursor
tests fail).

Gradient path (P0 diagnostic): none — readout only. The P0 training
half (on-manifold flow feedback: `z̃_t = sg(Flow(h_{t-1}))` replacing
a scheduled fraction of context frames) is **not** prototyped here;
it needs trainer machinery (see NOT-verified). If a cursor
regulariser is added later, its gradient must be scoped to trunk
params under the same 5–10% grad-norm cap as P1, never into the
attention parameters on the basis of declared targets alone.

## (b) P1 factorised heads (`factorised_heads.py`)

Mechanism: `P(END) = P(C) · P(A|C)`, two in-model heads on a shared
trunk (prototype trunk: Linear→tanh; LAN: upper backbone under flow
co-training). Zero-init residual onto the parent EOS logit
(`a=b=0, c=1`, candidate D) is a LAN serving detail, not modelled in
this CPU prototype.

Exact losses (mean-reduced BCE; `factorised_heads.losses`):

- **joint**: `BCEWithLogits(logit_end, END)`
- **independent**: `BCE(C) + BCE(A) + BCE(pC·pA, END)`
- **conditional**: `BCE(C) + maskedBCE(A|C, A; mask=C=1) + BCE(pC·p(A|C), END)`,
  with `logit_C` **stop-gradient** into the `A|C` head
  (`[h, sg(logit_C)]` input).

Gradient paths (which params get which grads):

| loss term | head_C | head_A / head_A\|C | trunk |
|---|---|---|---|
| BCE(C) | ✓ | — | ✓ |
| BCE(A) (independent) | — | ✓ | ✓ |
| masked BCE(A\|C) (conditional) | — (sg) | ✓ (C=1 frames only) | ✓ |
| BCE(p_end, END) | ✓ (× other factor) | ✓ (× pC; vanishes as pC→0) | ✓ |

`detach_trunk=True` (the P2 stop-gradient twin switch) detaches trunk
input: **no** loss reaches trunk params; heads still train. Tested
both ways (`test_detach_trunk_twin_blocks_backbone_grads`,
`test_stopgrad_logitC_protects_C_head`,
`test_conditional_mask_blocks_agivenC_grad_without_C1`).

Parameter counts (prototype, hidden=16, measured):
joint **129**, independent **146**, conditional **147** — i.e. the
factorisation costs +17/+18 params over joint at this scale. LAN
estimate (candidate D, design-only, unmeasured): <0.5M total for two
small heads on `z`; two matmuls/frame at 12.5 fps.

Observed comparison (seed 0; seeds 1–3 cross-checked in development):

| regime | joint AUC / hardNegFire | independent | conditional |
|---|---|---|---|
| hard negatives in train | 0.999 / 0.054 | 1.000 / 0.045 | 1.000 / 0.045 |
| compositional holdout (unseen C×A combos) | 0.966 / **0.973** | 0.991 / 0.732 | 0.994 / **0.625** |

Finding: with hard negatives in training all families saturate and
the comparison is uninformative; only under held-out C×A combinations
does the product structure compose where the joint head fires on
~everything. **LAN implication: P1 must hold out combination cells
(pause/omission/wrong-suffix) from aux supervision, or it will
measure saturation.** Pause fire under holdout: joint 0.196,
conditional 0.100. Independent vs conditional ordering is not stable
across seeds — no claim is made between them; the claim is
factorised (either) vs joint under holdout.

## (c) Combined policy (`combined.py`)

`FusionConfig(cursor_enabled, heads_enabled, tau_end)`; fail-closed
on missing signals. Rules: heads-only `p_end ≥ τ`; cursor-only
declared ∧ realised (never declared alone); both: conjunction;
neither: parent-EOS pass-through. Every `Decision` records
`signals_used`, both completion booleans, and `p_end`, so an ablation
diff is attributable to exactly one named signal (tested:
`test_ablation_identifiability` — identical inputs, flipping
`cursor_enabled` flips the omission decision). An internal assertion
re-checks `verified == declared ∧ realised` at decision time so a
future conflation edit fails loudly instead of silently.

Inference policy at LAN (sketch, not implemented): heads evaluate
per CFG row; the stop decision uses the **conditional** row
(catching the trace convention), `p_end` from the conditional
factorisation; cursor gating, if kept at serving, is a reported
guarded-serving claim with its own gates — the supervision-only /
head-discarded arm remains the default reading (PLAN §0: no extra
inference-time modules).

## Falsification gates (LAN, pre-register before any GPU spend)

- **P0 diagnostic**: cursor→declared decodability must beat the
  prompt-aware clock on elapsed-matched free-run pairs, and must
  shift under `FREEZE50`/`RATE_SLOW`; zero error-slice lift on
  premature-EOS/`hit_max` episodes falsifies the readout's value.
  Omission cells must show declared-complete ∧ realised-incomplete
  (the gap signature) — if attention and content never diverge on
  real captures, P0's premise is empty.
- **P0 training (on-manifold feedback)**: matched control, retention
  guard; falsified if the TF→free gap (0.639) does not narrow toward
  ≥0.78 or free-run error rates do not improve.
- **P1**: paired Δ(late silent-tail + pooled caps8) with CI excluding
  0, without content-truncation/babble/retention/PER breaches;
  mechanism legs: held-out text-negative L-AUC ≥ 0.85 (elapsed-
  matched), A pause-specificity (no fire-rate rise on pause-stress
  cells), **combination cells held out of aux supervision** (per the
  saturation finding above). Any leg failing closes that form.
- **Combined**: the both-on arm must beat each single-signal arm on
  its targeted slice (cursor: omission/wrong-suffix non-stops;
  heads: tail/pause stops) with the other arm's slice unharmed;
  otherwise the added signal is dropped, not kept "just in case".

## Estimated LAN GPU cost (inherited estimates, ±50%, not measured here)

P0 diagnostic 0.1–0.2 GPU-h; P0 on-manifold training screen ~2 GPU-h;
P1 matched pair ~1.5–3 GPU-h (candidate D accounting: 2 seeds × 600
steps + battery-subset eval). Combined ablation reuses the same
trained artefacts (decision-level, no extra training). Total staged
envelope to first decisive reads ≈ 4–5.5 GPU-h. Re-read the budget
guard on the worker before any spend; the 380 GPU-h ceiling is
owner-set and untouched.

## NOT verified

- **No real captures inspected.** Attention matrices, hidden states,
  and head features are synthetic templates with oracle-grade
  structure (f0 is a stand-in for z-encoded content). Whether real
  Pocket-TTS attention tracks the IPA prefix monotonically, and
  whether real `z` carries separable C/A signals free-running
  (the RT→GENflow 0.446 / TF→free 0.639 burden), is entirely unproven
  by this prototype. P0 Stage-0 on existing captures is the test.
- **P0 training half not prototyped**: on-manifold single-step flow
  feedback needs trainer rollout machinery that does not exist yet;
  only its diagnostic half (cursor extraction/decodability) is here.
- **No trainer/backbone integration**: no partial-load manifest, no
  L12/L20 taps, no flow co-training, no replay anchors/census, no
  zero-init-residual bit-exactness check, no CFG branch semantics
  beyond a documented sketch. Gradient-path claims are verified only
  for the prototype trunk.
- **LAN label pipelines not addressed**: P1 targets need STIT
  `speech_bounds` on training/generated audio + text-negative rows
  with flow loss masked; P2 (stop-gradient twin) remains gated on
  `words[]` QA closure (C-3) — the `detach_trunk` switch here is the
  twin's control arm only, not a P2 design.
- **Param/latency/GPU-h figures at LAN scale are design estimates**
  inherited from `EOS_CANDIDATE_MECHANISMS.md` / Neon reconciliation,
  not measurements. Prototype param counts (129/146/147) are exact
  for this code only.
- **Independent review owed** (`docs/REVIEW_POLICY.md`): these
  prototypes are author-written and author-tested; results stay
  PROVISIONAL until reviewed. The mutation check above is a
  development sanity check on a scratch copy, not a review.
- No commits made; nothing deployed; workers untouched.

## Errata after Neon round-2 review (coordinator, 2026-12-28)

Independent review: `../neon/NEON_ANSWER.md`; disposition:
`../neon/RECONCILIATION.md`. The following prototype definitions are
superseded for any LAN use (code kept as synthetic logic tests):

- `mass_terminal = attn[:, -1]` assumes a terminal sentinel that does not
  exist in serving (training EOS slot is acoustic-side). LAN Stage-0 must
  use per-head row-0 prefix slices with explicit `[n_b, n_v, n_seg]`
  layout, raw + text-renormalised + `w·||v||` masses.
- `_ridge_r2` interleaved even/odd split measures temporal interpolation;
  LAN decodability requires utterance/speaker-disjoint splits and realised
  content from decoded audio, not hidden-state decoding.
- The joint-vs-factorised synthetic comparison confounds supervision
  density (joint = END-only) with factorisation; LAN requires a
  label-matched joint-aux control. The conditional `BCE(p_end, END)` term
  leaks C=0 gradients into A|C; LAN form is log-space without it.
- LAN `A` must be a causal local silence-age label; whole-file
  `speech_bounds` final-end definitions leak C into A.
- `cursor_only` in `combined.py` is not an independent serving arm
  (requires an internal realised-content signal that does not exist);
  combined attribution uses the staged S0/M0/M1/M2/M3 training-vs-readout
  matrix in the reconciliation, not single-checkpoint switches.
