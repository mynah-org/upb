# EOSFIX receipt — Neon round-2 corrections as pure-numpy modules (2026-12-28)

Status: **PROVISIONAL**. Pure-Python implementations + tests on the dev
Mac only. No checkpoint, GPU, worker or SSH work was done; no LAN result
is claimed. Independent review of these modules is still owed before
any result built on them is authoritative.

Environment observed: `torch 2.7.1`, `numpy 2.2.6`
(`python3 -c "import torch, numpy"`). Torch is present but deliberately
unused — every module is numpy-only, and the gradient property is
proven by finite differences instead of an autograd graph.

Test command (exact): `python3 -m pytest -q reviews/20261228_cont/eosfix/`
Result: **24 passed** (7 cursor + 7 causal-label + 6 factorised-loss +
4 splits).

## Serving layout verified in source (not from summaries)

- Training sequence is `[bos_before_voice, voice, text, bos, audio]`
  (`upbn/train.py:204-205`). Position 0 is `bos_before_voice[0]`
  (`upbn/train.py:217`); voice occupies `1..v_len`
  (`upbn/train.py:220-222`, lengths at `upbn/train.py:213-214`); text
  segment `j` sits at `1+v_len+j` (`upbn/train.py:224-225`);
  `prefix = 1 + v_len + t_len` (`upbn/train.py:215`).
- The first acoustic position carries the BOS embedding, not a latent:
  `audio_emb = input_linear(cat([bos, normalized[:, :-1]]))`
  (`upbn/train.py:209`), placed at `prefix + arange(T)`
  (`upbn/train.py:226-227`).
- The training terminal/EOS slot is on the acoustic-output side:
  `collate` allocates `T = max_n + 1` slots (`upbn/train.py:183`) with
  `mask=True` only for the `n` real frames (`upbn/train.py:195`, zero
  tensors at `upbn/train.py:187-188`), and `is_eos = ~mask` (first
  position forced False) feeds `out_eos(z)` loss
  (`upbn/train.py:250-253`). It is not a prefix position.
- Serving prefix has no EOS/sentinel token: `n_seg` is read from the
  encoder lengths (`scripts/eval_upb_native.py:343`) and
  `row_cond = [bos_before_voice[0], v_emb, t_emb]`
  (`scripts/eval_upb_native.py:346`). Under CFG the rows are
  `[row_cond, bos_before_voice]` (`scripts/eval_upb_native.py:347-348`),
  right-aligned into a zero prefix tensor
  (`scripts/eval_upb_native.py:352-354`).
- First serving step feeds `cat([prefix, input_linear(bos)])` of width
  `width+1` (`scripts/eval_upb_native.py:360-365`, transformer call at
  `scripts/eval_upb_native.py:367`), so at step 0 the KV already
  contains the acoustic BOS position after the text slice — the
  term10/kv0 off-by-one hazard. Later steps add one position
  (`increment_steps(..., increment=inp.shape[1])`,
  `scripts/eval_upb_native.py:370`).
- Serving EOS is a head on the blended newest-query `z`
  (`scripts/eval_upb_native.py:371-372`, blend; `out_eos(z)` at
  `scripts/eval_upb_native.py:375`, threshold+countdown at
  `scripts/eval_upb_native.py:377`), not a token in the sequence.

Defects in the prototypes these modules replace (verified in source):
head-mean `[T,L]` attention with `mass_terminal = attn[:, -1]`
(`reviews/20261228_eos2/proto/cursor.py:49,84`); interleaved even/odd
decodability split (`reviews/20261228_eos2/proto/cursor.py:228-234`);
joint END-only supervision vs dense C/A for the other arms
(`reviews/20261228_eos2/proto/factorised_heads.py:182-199`, leaky
`BCE(p_end, END)` at line 199).

## What each module guarantees

### `cursor_contract.py` — pinned per-head summaries, no sentinel

- `Layout(n_b, n_v, n_seg, n_layers=24, n_heads=16)`; text slice is
  `[n_b+n_v, n_b+n_v+n_seg)`. `summarize_step`/`summarize_frames`
  return `[T,24,16,n_seg]` text slices plus, per head: raw
  sink-inclusive bos/voice/text/history masses (full-softmax
  denominator; rows must sum to 1), text-renormalised COM,
  `w*||v||`-weighted text COM, absolute COM over all KV, and
  `mass_last_text_segment` — last-segment *content* mass. No field
  named terminal/sentinel exists (tested over dataclass fields).
- Fail-closed pin: `kv_len == n_b+n_v+n_seg+history` is asserted per
  step; `history` (acoustic KV count) or `step_index` (step 0 ->
  history 1, acoustic BOS included) must be supplied, ambiguous or
  missing pins raise `LayoutError`. `last_k_text_slice` slices back
  from the text end, never from `kv_len`, and refuses `k > n_seg`.
- Row-0-only under CFG: `[R,L,H,KV]` inputs select row 0; `row!=0`
  raises even if that row exists.
- Value-weighted COMs are NaN (not silently plain-COM) when value
  norms are not supplied.

### `causal_labels.py` — causal A, segment-boundary C

- `silence_age`/`causal_a_label(energy, *, energy_threshold, tail_k)`:
  speech <=> `energy > energy_threshold` (equality is silent; the
  threshold is a required keyword). A[t] = consecutive locally silent
  frames since the most recent local speech frame `>= tail_k`; the
  first silent frame has age 1; leading silence counts from frame 0.
- No whole-file statistic exists in any signature (tested by
  inspection; passing `final_speech_frame=` raises `TypeError`).
  Labels at t depend only on frames `<= t` (prefix-invariance tested).
- `c_label_from_segments(n_frames, segments, *, n_target)`: unit j is
  credited only on the last frame of a segment evidencing the next
  expected unit; repeats/wrong/None segments credit nothing; C is
  True from the completion frame onward. Overlapping, unsorted or
  out-of-range segments raise.
- `build_causal_end_labels` returns `is_speech, silence_age, A, C, END`.

### `factorised_loss.py` — log-space C x A|C, no C=0 leak; joint-aux control

- `log p_end = logsigmoid(logit_C) + logsigmoid(logit_A|C)` (stable
  forms; finite at |logit|=100 in tests).
- `factorised_loss = w_c*BCE(logit_C,C)` over all frames
  `+ w_a*BCE(logit_A|C,A)` over C==1 frames only (exactly 0.0 if no
  C==1 frame). There is **no** `BCE(p_end, END)` term, so
  `d loss / d logit_A|C[t] = 0` exactly when `C[t]==0`.
- `joint_aux_loss` is the label-matched control: joint END head with
  `END := C&A` computed inside the function, plus auxiliary
  `BCE(C)`/`BCE(A)` heads on the same dense labels at matched
  `w_c`/`w_a`. `joint_end_only_loss` retains the prototype's END-only
  arm for contrast.

### `splits.py` — utterance/speaker-disjoint by construction

- The split unit is the whole `UtteranceGroup`; no frame-level split
  function exists in the module (tested). `split_by_held_out` expands
  a held-out utterance to all utterances by its speaker;
  `deterministic_group_split` (sorted ids, seeded shuffle) does the
  same expansion and fails closed if expansion empties either side.
- `assert_disjoint` rejects utterance overlap, speaker overlap, and
  recorded `(utterance_id, frame_id)` overlap — a hand-built even/odd
  frame split of one utterance is rejected (tested). Unknown ids,
  duplicate utterances, and empty speaker ids raise (unknown speaker
  cannot be guaranteed disjoint).

## Negative controls actually run (all in the 24 tests)

1. **Elapsed-clock fake** (`test_elapsed_clock_negative_control`):
   parked sink(0.6)+recent-history attention with text mass fixed at
   1e-6 sharp on the last segment, histories 1..8. Absolute COM
   strictly increases every step although text attention never moves;
   renormalised COM stays exactly `n_seg-1` while raw text mass is
   1e-6 (low-text-mass flag set). With text mass exactly 0 the
   renormalised COM is NaN and the clock still grows.
2. **Off-by-one pin** (`test_kv_length_pinned_fails_closed_off_by_one`,
   `test_no_terminal_sentinel_last_segment_is_content`): history-1
   and history+1 both raise; unpinned KV raises; step-0 with
   `kv_len==prefix` (missing acoustic BOS) raises; last-10 slice ends
   at the text end and excludes the acoustic BOS position.
3. **Offline A leak** (`test_offline_final_end_a_leaks_c_and_differs`):
   a test-local whole-file final-speech-end A builder differs from
   causal A exactly on the internal-pause tail frames (4,5; C=0
   there), and offline-A implies C on this example while causal A
   has genuine C=0,A=1 frames. Prefix-truncation invariance and the
   `TypeError`/signature rejection of any global-end input also tested.
4. **C=0 gradient leak** (`test_c0_frames_zero_gradient_*`,
   `test_leaky_prototype_form_would_be_caught`): central finite
   differences on a tiny numpy two-head model give exactly 0 gradient
   to every A-parameter and to `logit_A|C[t]` on C=0 frames (and the
   analytic `(sigmoid-A)/n_C1` gradient on C=1 frames). A test-local
   replica of `factorised + BCE(p_end,END)` gives |grad| > 1e-3 on
   the same C=0 frame, so the check discriminates the defective form.

## LAN prerequisites that remain (exact gates/inputs)

From `reviews/20261228_eos2/neon/RECONCILIATION.md` (S0 gate:
lines 24-30; staged order M0/M1/M2: lines 75-79; battery: lines 83-88):

- **S0 SDPA-parity gate (not run here; needs a worker + frozen parent):**
  N>=20 utterances, fixed seeds. (i) Uninstalled-vs-disarmed proxy:
  bit-exact `max|z_diff|==0.0`, `max|eos_logit_diff|==0.0`, 100%
  stop-frame identity, median latency delta <1%. (ii)
  Armed-vs-uninstalled: bit-exact EOS-logit and stop-frame identity
  (closes the unresolved 97/100 capture-vs-nocapture non-identity).
  (iii) SDPA fidelity on >=1 prefill + decode step across all 24
  layers: `max |(recomputed_w @ v) - real_sdpa_out| < 1e-3`.
  Queue inputs: recorded `layout=[n_b,n_v,n_seg]` per row (pinned via
  `cursor_contract`, step-0 history=1), row-0 summaries + value norms
  + real SDPA outputs, realised content from decoded audio
  (alignment/phone recognition/human audit), not hidden states.
  Null cursor on S0 => cursor gating dropped permanently.
- **M0/M1 queue entries:** matched parent/recipe/data/steps, 2 seeds;
  M0 ordinary continuation control; M1 on-manifold flow-feedback
  (teacher context replaced by stop-gradient generated flow) with a
  reviewed rollout hook. Preregistered gate: TF->free shift (0.639)
  narrowing + late-tail/caps8 change, retention guard.
- **M2 queue entry (conditional on the above):** causal A labels from
  `causal_labels` with `energy_threshold`/`tail_k` calibrated on real
  frame energies (see NOT-verified); C labels from alignment-coverage
  segments via `c_label_from_segments`; text-negative C=0,A=1 rows;
  this log-space loss ported into the trainer (no `p_end` BCE term;
  stop-gradient on `logit_C` if the A|C head consumes it); readouts
  M2-drop (`out_eos` only) vs M2-fact (`pC*p(A|C)`) on the same
  checkpoint; dual gate = compositional-holdout pause safety +
  free-run (C=1,A=1) late-tail efficacy; label-matched joint-aux
  control (`joint_aux_loss`) run if M2 shows signal. All arms need
  the registered EOS battery (multiple languages, >=2 seeds,
  first-pause>0.8s, quiet terminal consonants, caps, excess terminal
  silence) and symmetric-deployment SHA/environment recording on both
  workers before queueing.

## NOT verified

- External `pocket_tts` internals: causal mask, RoPE/scale/GQA, pad
  masking, KV slicing (in particular whether the captured SDPA `k`
  includes the current query — the in-repo `width+1` prefill shape is
  verified above, but the worker capture must confirm `kv_len` per
  step; `cursor_contract` fails closed until the caller pins it).
- No S0 parity/fidelity numbers, no decodability against audio-aligned
  realised content, no GPU/checkpoint/worker execution of any kind.
- STIT `speech_bounds` itself was not read; the offline builder in
  the tests is reconstructed from the reconciliation's description
  (whole-file final speech end), so the leak proof is logic-level on
  synthetic energies, not a measurement of STIT output.
- `energy_threshold`/`tail_k` are uncalibrated placeholders in tests
  (0.5 / 3): quiet terminal consonants and corpus room-tone shortcuts
  are unexamined on real audio/latents.
- LAN C-segment source quality (alignment coverage; `words[]` QA)
  is untouched; `c_label_from_segments` only guarantees the crediting
  logic given correct segments.
- Torch/trainer port of the loss (autograd graph, grad-norm scope,
  flow co-training) does not exist; the finite-difference proof is a
  property of the loss form, not of a training run.
- Speaker/utterance id availability and group sizes in real LAN
  panels: on speaker-poor panels `deterministic_group_split` may
  fail closed (demonstrated in tests) rather than leak.
- Independent review of these four modules (author != reviewer) is
  still owed; until then treat all downstream use as PROVISIONAL.
