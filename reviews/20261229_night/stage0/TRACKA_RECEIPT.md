# Track A zero-training inference controller — receipts (2026-12-29)

Design: streaming state machine around the existing generation loop.
Signals (all causal): per-branch EOS logits, decoded-audio RMS activity
(Mimi streaming decode in 2-frame chunks, hysteresis vs running p90),
frame count. Stop authority: silence hangover (default 12 frames = 0.96 s
of inactive decoded audio after >= 8 active frames and >= 16 frames);
native EOS remains a parallel stop; frame cap bounds everything;
non-finite latent/EOS aborts as FAILED_NUMERICAL. Every item emits
{reason, completeness, stop_frame, silence_run, active_frames} — no
silent trimming: served audio is exactly the generated prefix and the
termination reason is part of the record. Implementation:
`controller_gen.py` (fork of the parity-checked factorial loop; disabled
path bit-identical, verified 6/6 wav sha vs factorial baseline).

## Offline replay on existing battery generations (188/arm, C0 shown)

| rule | served trail>2s | trail p95 | cut rate |
|------|----------------|-----------|----------|
| native | 17.0% | 7.2 s | — |
| hangover 6f | 0.0% | 0.48 s | 9.6% |
| hangover 12f (hyst.) | 0.0% | 0.96 s | 0.53% (1/188) |
| hangover 25f | 0.0% | 2.0 s | 1.6% |
| 12f + EOS gate (>−4) | 11.2% | 6.5 s | 0.5% |

EOS-gating hurts: the broken EOS logit stays < −4 through long terminal
silences. Internal-pause distribution in generated audio: p99 = 0.8 s,
so a 0.96 s hangover sits just above natural pauses. Causal-p90 activity
misclassifies quiet babble stretches as silence (yo__2150 in-loop smoke:
stopped at frame 38 while native activity continues — a real premature
risk on babble/quiet-speech items; prompt-anchored thresholds replayed
worse on cuts). Latent→activity linear probe unreliable across item
folds (AUC 0.54–0.98) → decoded RMS is the activity signal.

## In-loop smoke (6 factorial items, D3A3000-EMA, seed 11)

OFF parity: 6/6 wav sha identical to the factorial baseline.
ON: en__1819 native_eos at 125 (genuine long speech untouched);
cs__2073 native at 22; sw__1046 controller stop 48 (native 125, ~7 s
silence → ~1 s served trail); yo__1427 stop 50 (native 125);
yo__4875 stop 74 (native 96, reference 6.0 s — matches); yo__2150
controller stop 38 (native 343 babble frames; post-stop activity exists
— premature-cut risk item, see above). Prefix audio identical to OFF
(max abs diff ≤ 9.2e-5, decode-path numerics).

## Fixed-Tv content (XLSR floor, paired vs identity, 16 items)

Permuting the voice prefix degrades content, not only timing:
PER diff shuffle +7.6pp, swap2 +5.7pp, reverse +2.3pp (recall −4.4/−4.6/
−1.2pp). Duration compression from prefix disorder is therefore NOT
evidence of temporal control — it is realization damage. (Identity PER
0.284 absolute: recogniser floor; paired diffs are the signal.)

## CTRL94 in-loop validation (188 gens/arm, D3A3000-EMA, seeds 11/29)

Native baseline (OFF): trail>2s 12.77%, trail>5s 6.38%, trail p95 6.02 s.

| config | served >2s | served >5s | p95 | activity-cuts | adjudicated content cuts |
|---|---|---|---|---|---|
| v1 (winsorized causal-p90, hangover 12f) | 0.0% | 0.0% | 1.04 s | 8/188 (4.26%) | 2/188: it10446 (genuine long internal pause), it12428 (final word) |
| ONF (hangover 25f + EOS veto −8) | 6.91% | 0.0% | 2.08 s | 5/188 (2.66%) | 1/188 confirmed (it12428 final word, segment decodes “…amavaluː”); 1 ambiguous (sw29791174, garbled 8-phone segment); 3 babble tails (empty segments) |

Reasons v1: native_eos 111, controller_silence 76, FAILED_BOUNDED 1.
Reasons ONF: native_eos 159, controller_silence 27, FAILED_BOUNDED 2.
**Frontier verdict:** no RMS-activity config satisfies both boundedness
(trail>2s ≈ 0, p95 < 0.8 s) and content safety (cuts ≤ ~0.5%) — the
activity estimator is the binding constraint (quiet babble and quiet
speech are not separable by decoded RMS). v1 is the stronger
boundedness fail-safe (deterministic bound, explicit FAILED_BOUNDED
accounting) with a measured ~1% content-cut risk concentrated on
long-pause/quiet-final items; ONF trades most of the tail elimination
for fewer cuts but still cuts it12428. Neither is adopted into serving
on CTRL94 alone; the torture battery (below) is the adoption test.
Serving integration has NOT been done (fork-only) — nothing to roll back.

## S0 gate (iii): in-situ SDPA vs explicit-softmax fidelity

EAGER2 produced NaNs from decode step 1: pocket KV caches are
NaN-pre-filled, masked slots carry NaN k/v, and `0 * NaN` poisons a
naive eager `w @ v` (flash SDPA is immune). Fixed with `nan_to_num` on
k/v in the eager clone (s0gate3_gen.py sha256
`4680d23a…`, deployed hash-verified); EAGER3 PASS. Comparison vs SDPA2
(3 items): stop frames identical 3/3 (125/125/22), stop EOS agrees to
0.002. Per-frame divergence starts at bf16 quantum (~1e-3 by frame 10)
and amplifies autoregressively (en: eos 8.1e-2 by frame 40) — the
pre-registered strict "<1e-3 over the full trajectory" criterion FAILS
on en/yo-z as written; per-step kernel fidelity and decision-level
identity hold. Recorded as strict-fail/mechanism-pass; the in-situ
attention probe (explicit softmax on captured qk each step) is
validated for per-step readout use.

## Torture battery evaluation (running)

Panel v1 (308 items) prompt repair 2026-12-29: 102 rows (es/it/de/pt)
lacked resolvable `prompt_audio`; filled by existing conventions
(mls23split wav/prompt 40, ebtrim_prompts 2, mls23prompt/prompts 60;
remaining 206 rows already carried mls23clean/ar_donor paths). First
queueing (SA-N28-TORTURE*-S*) failed fast on `KeyError: prompt_audio`
(no generations burned); requeued as `-R2` OFF/ON x seeds 11/29,
clone-guard verified. Readout and gate adjudication pending completion.

## Status / next gate

Torture OFF/ON readout against `TORTURE_SPEC.md` gates decides the
interim fail-safe adoption. The permanent fix remains Track B/C
(cursor/event progress) or D (M1 on-manifold) per the Helium
reconciliation; a latent activity probe (v2) is only justified if the
torture readout shows cuts — not tails — dominating.
