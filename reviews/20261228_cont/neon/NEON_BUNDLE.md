# Independent review request — UPB continuation window 2026-12-28 (round 3)

You are the independent scientific reviewer. Read-only: do not edit, execute,
launch, access credentials, or grant GO. Confirm the END OF INPUT marker and
the file count in your first line.

Context: UPB is one universal phonetic backbone (Pocket-TTS-derived flow
matching over IPA segments). Round 2 (bundle in reviews/20261228_eos2/neon/)
gave REVISE x5 on EOS/temporal designs; this round implements those
corrections on CPU and adds two new diagnostic lines (Arabic pronunciation
fidelity, expressive/temporal fidelity) plus an acquisition-readiness audit.
All new code is PROVISIONAL, Mac-only, zero GPU-h spent.

Questions:
Q1 (eosfix): Do cursor_contract/causal_labels/factorised_loss/splits actually
   implement the round-2 corrections (no terminal sentinel, pinned layout,
   row-0-only under CFG, causal A, log-space loss with zero A-gradient on
   C=0 frames, label-matched joint control, utterance/speaker-disjoint
   splits)? Find any remaining leakage, sentinel, or supervision-density
   confound. Are the negative controls decisive?
Q2 (Arabic): Is the frontend-vs-realization separation sound given the pack
   manifest gaps (null frontend_id/ipa_route/expected_ipa on ar rows, stale
   prompt_ipa on alt rows)? Is the A/B/C/D matched experiment (with an
   evaluator independent of the pack recognizer) identifiable and falsifiable?
   What is missing?
Q3 (expressive/fixed-Tv): Is the fixed-Tv post-Mimi prefix permutation design
   identifiable (identity/shuffle/reverse at fixed Tv, multiset preserved)?
   Do the IT acoustic findings (span compression, rate increase, pause
   halving, pitch-range compression) support a shared temporal-encoding
   deficit hypothesis over per-language frontend errors? What would falsify?
Q4 (LAN order): Sanity-check the dependency order and GPU-h estimates in the
   final block (S0 -> M0/M1 -> T-1 -> M2 -> Arabic A/B/C -> fixed-Tv ->
   KA-VEL2 census -> Amharic census -> permanent battery). Flag any experiment
   that should be dropped, merged, or gated differently.

Tag every material claim [MEASURED FACT], [HYPOTHESIS], or [UNVERIFIED].
End with a clear verdict per question.


===== FILE 1: reviews/20261228_eos2/neon/RECONCILIATION.md =====
# Neon reconciliation — EOS/temporal round 2 (2026-12-28)

Bundle: NEON_BUNDLE.md (17 file blocks, 142,668 bytes, marker confirmed).
Answer: NEON_ANSWER.md. Every load-bearing factual claim in the answer was
re-verified by the coordinator in source before adoption (citations below).
Material findings Neon raised that the coordinator ACCEPTS as design
corrections (all verified):

1. **No terminal sentinel exists in serving** (Q1). `cursor.py:49,84` defines
   `mass_terminal = attn[:, -1]`; in the real layout ([ATTENTION_AUDIT](../attention/ATTENTION_AUDIT.md) §2) the training EOS slot is on the acoustic-output side
   (`prefix + n_real`), serving has no EOS token, and `attn[:, -1]` at decode
   is the previous generated frame, not text end.
2. **No sparse cursor head** (Q1): head-averaged prefix mass is a measured
   null; scan384 top-16 = 16.5%; ABL-TERM falsified for head steering. A real
   diagnostic must use per-head `[T, 24, 16, n_seg]` summaries, row 0 only
   under CFG, text-renormalised COM reported with raw sink-inclusive mass
   and `w·||v||` weighting, pinned to an explicit `[n_b, n_v, n_seg]` layout
   (term10/kv0 off-by-one hazard).
3. **Decodability split leakage** (Q1): `cursor.py:228` `_ridge_r2` uses an
   interleaved even/odd frame split inside one utterance — temporal
   interpolation, not decodability. LAN gates require utterance- and
   speaker-disjoint splits and realised content from decoded audio
   (alignment/phone recognition/human audit), not hidden-state decoding.
4. **Instrumentation overhead is not zero when installed** (Q1): disarmed
   proxy still dispatches 24 wrappers/frame; armed `.detach().cpu()` syncs
   per SDPA call. Required gate: uninstalled-vs-disarmed and
   armed-vs-uninstalled bit-exact `z`/EOS-logit/stop-frame identity
   (N≥20, fixed seeds) plus the `max |(recomputed_w @ v) − real_sdpa_out|
   < 1e-3` fidelity check across all 24 layers. This closes D4's unresolved
   97/100 capture-vs-nocapture non-identity before any capture is trusted.
5. **Wrong target slice** (Q1/Q2): premature-EOS headroom is zero
   (0/18 PT, 0/30 AR). Target slices are excess terminal silence (19.8%),
   `hit_max`/`caps8` (2.26%), babble/repetition, suspected omission.
6. **Supervision confound in the factorisation prototype** (Q2):
   `JointModel` is supervised only on END (`factorised_heads.py` `losses()`,
   joint branch) while independent/conditional receive dense C/A labels.
   The synthetic holdout result therefore compares supervision density +
   factorisation vs END-only, not factorisation alone. LAN requires a
   label-matched joint-aux/hard-negative control. Additionally the
   conditional `BCE(p_end, END)` term leaks C=0 gradients into the A|C head
   (proportional to pC); LAN form must use log-space product without that
   term on C=0 frames.
7. **Causal A label required** (Q2): A must be consecutive locally-silent
   frames since the most recent local speech frame. Defining A from the
   whole-file offline `speech_bounds` final speech end leaks C into A and
   collapses the factorisation (verified reading of
   `factorised_heads.py` docstring sketch vs FORENSICS2 §1).
8. **Single-checkpoint ablation non-identifiable** (Q3): decision-level
   switches on one trained checkpoint cannot separate P0-train from
   P0-diag or P1 serving gain. Replaced by the staged matrix below.
   `cursor_only` as prototyped requires an internal realised-content
   module that does not exist at serving — not an independent arm.
9. **Gate v2 operating point** (Q4): `v2_energy1` (no completion signal)
   recovers 46.14 s legit = v2_ideal, vs v2_proxy 19.58 s (FORENSICS2 §3,
   coordinator-verified). `proxy85` is reference-span-based and does not
   exist at serving. Serving use is DROPPED as specified pending: human
   listening/ASR audit of `4336` (babble hypothesis unresolved), a servable
   causal completion signal or pure-energy rule, tier-2 absolute dead-air
   ceiling (5–6 s) against stuck completion<0.5, and an external panel
   with first-long-pause utterances. The gate remains a diagnostic
   comparator only; backbone gates always score un-gated raw EOS.
10. **C-1 non-identifiability** (Q5): in TEMPORAL_DESIGN §3.2 the M1 and M2
    columns are identical on every cell (coordinator-verified). The
    preregistered decision rule is invalid until an early-step
    hidden-state probe (steps 0–5: C0 vs C1/C2 vs C3) + `cfg=1` check are
    added. T-1 stays as a diagnostic; the T-2 shared trunk is DEFERRED
    (remove trailing-acoustic side-input shortcut; words[] QA C-3 still
    blocks); standalone P2 is subsumed — the Stop-Gradient Twin becomes a
    control arm inside whichever shaping arm advances, not its own screen.

## Adopted LAN order (supersedes PLAN §13.41 P0/P1/P2 wording)

| Rank | Experiment | Est. GPU-h | Gate |
|---|---|---|---|
| S0 | Revised P0 Stage-0: SDPA fidelity + bit-exact parity + per-head row-0 prefix-attention diagnostic on frozen D3A3000, realised content from audio | 0.1–0.2 | Null cursor ⇒ cursor gating dropped permanently |
| M0/M1 | On-manifold flow-feedback training vs ordinary continuation control, 2 seeds, matched | ~2.0 | Primary: TF→free shift (0.639) narrowing + late-tail/caps8 change; retention guard |
| T-1 | Revised C-1 battery (+ early-step probe, cfg=1 check, prompt-speaker identity) | 0.5–1.0 | Identifiability fixed before run; unresolved speaker ID ⇒ INCONCLUSIVE cells |
| M2 | Factorised C×A\|C (causal A, log-space, no C=0 leak) with M2-drop vs M2-fact readouts; label-matched joint control conditional on signal | 1.5–3.0 | Dual: compositional-holdout pause safety + free-run (C=1,A=1) late-tail efficacy |
| KA-VEL2 | Measurement-only velar panel (≥150 paired primary tokens, ≥100 clusters), after enriched census on VE1/VE2 supply | 0 training | Census first; 120-sentence unenriched target refuted (ACQUISITION_PREP2 §2.2) |
| M3 | Combined P0-train + P1 — only if M1 and M2 each show distinct gains | conditional | Interaction test, not a default |
| T-2 / P2 standalone | Shared-trunk temporal aux / twin screen | deferred | Blocked on C-3 words[] QA + shortcut removal |

EOS acceptance battery requirement (all arms, registered before LAN):
multiple languages, ≥2 generation seeds (≥5 for T-1 cells), internal
pauses incl. first-pause >0.8 s, quiet terminal consonants/unvoiced
endings, short/long utterances, omission/repetition/wrong-suffix controls,
frame caps, excess terminal silence; robustness re-checked after the next
phonetic acquisition, not only on the parent checkpoint.

## What did NOT change

Frozen-state monitors remain closed (S74-05/08). Recurrent in-loop state
and NeuTTS-style interleaved FSM remain rejected-for-now. Coupled
boundary-into-acoustics remains deferred until an uncoupled arm succeeds.
The CPU prototypes stay SYNTHETIC diagnostics (proto/README errata): their
sentinel/split/supervision definitions are superseded by items 1–7 above
for any LAN use; the conflation-killer tests (cursor≠content) remain valid
as logic tests. Neon verdicts are scientific input, not gates; no gate was
weakened, no claim promoted.


===== FILE 2: reviews/20261228_cont/eosfix/cursor_contract.py =====
"""Pinned per-head attention-cursor summaries (Neon round-2 correction).

Pure numpy. This module replaces the prototype's ``[T, L]`` head/Layer-mean
matrix and its terminal-sentinel assumption with the serving contract
verified in ``upbn/train.py`` / ``scripts/eval_upb_native.py`` (see
EOSFIX.md for line citations):

- Layout is explicit ``[n_b bos_before_voice | n_v voice | n_seg text]``.
  Segment ``j`` sits at absolute position ``n_b + n_v + j``.
- There is NO terminal sentinel in the serving prefix. The last text
  segment is phonetic content, never an EOS token. The training EOS
  slot lives on the acoustic-output side; serving EOS is a head on z.
- Under CFG the cursor is defined on row 0 (conditional) only. Row 1
  (unconditional) carries left pads + bos and has no text keys.
- KV length is pinned: ``kv_len == n_b + n_v + n_seg + history`` where
  ``history`` is the number of acoustic positions present in KV for
  that step. At serving step 0 (prefill) history == 1 because the
  newest query is the acoustic BOS input. Any mismatch fails closed;
  this is the term10/kv0 off-by-one guard.

Every step reports, together: raw sink-inclusive region masses
(bos/voice/text/history, denominator = full softmax over KV),
text-renormalised COM (plain w over the text slice only), absolute
COM over all KV, and w*||v||-weighted COMs when value norms are given.
Raw mass and renormalised COM must be read together: the former can
collapse (parked off-text) while the latter still looks sharp, and
the absolute COM can grow purely because history grows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "LayoutError", "Layout", "StepSummary", "FramesSummary",
    "expected_kv_len", "expected_history_for_step", "last_k_text_slice",
    "summarize_step", "summarize_frames",
    "parked_clock_step", "elapsed_clock_negative_control",
]


class LayoutError(ValueError):
    """Pinned layout / history / row contract violated (fail closed)."""


def _check_int(name: str, value, lo: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise LayoutError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value < lo:
        raise LayoutError(f"{name} must be >= {lo}, got {value}")
    return value


@dataclass(frozen=True)
class Layout:
    n_b: int
    n_v: int
    n_seg: int
    n_layers: int = 24
    n_heads: int = 16

    def __post_init__(self):
        object.__setattr__(self, "n_b", _check_int("n_b", self.n_b, 0))
        object.__setattr__(self, "n_v", _check_int("n_v", self.n_v, 0))
        object.__setattr__(self, "n_seg", _check_int("n_seg", self.n_seg, 1))
        object.__setattr__(self, "n_layers", _check_int("n_layers", self.n_layers, 1))
        object.__setattr__(self, "n_heads", _check_int("n_heads", self.n_heads, 1))

    @property
    def text_start(self) -> int:
        return self.n_b + self.n_v

    @property
    def text_end(self) -> int:
        """Exclusive end of text slice == prefix length."""
        return self.n_b + self.n_v + self.n_seg

    @property
    def prefix_len(self) -> int:
        return self.text_end


def expected_kv_len(layout: Layout, history: int) -> int:
    history = _check_int("history", history, 0)
    return layout.n_b + layout.n_v + layout.n_seg + history


def expected_history_for_step(step_index: int) -> int:
    """Serving: step 0 newest query is the acoustic BOS -> history 1.

    Each later step adds exactly one acoustic position to KV.
    """
    step_index = _check_int("step_index", step_index, 0)
    return step_index + 1


def last_k_text_slice(layout: Layout, k: int) -> slice:
    """Slice of the last k TEXT segments: [text_end-k, text_end).

    Pinned to the text end, never to kv_len: slicing back from kv_len
    would include the acoustic BOS/history positions first (the
    term10/kv0 hazard). Fails closed if k exceeds the text length
    instead of silently spilling into voice/bos positions.
    """
    k = _check_int("k", k, 1)
    if k > layout.n_seg:
        raise LayoutError(f"k={k} exceeds n_seg={layout.n_seg}")
    return slice(layout.text_end - k, layout.text_end)


@dataclass(frozen=True)
class StepSummary:
    # all [n_layers, n_heads] unless noted
    text_slice_raw: np.ndarray        # [L,H,n_seg] sink-inclusive weights
    raw_text_mass: np.ndarray
    raw_bos_mass: np.ndarray
    raw_voice_mass: np.ndarray
    raw_history_mass: np.ndarray
    mass_position0: np.ndarray
    mass_last_text_segment: np.ndarray  # content segment, NOT a sentinel
    com_text_renorm: np.ndarray       # plain w, text slice renormalised
    com_text_value_weighted: np.ndarray  # w*||v||, text slice renormalised
    com_absolute: np.ndarray          # plain w over all KV positions 0..kv-1
    com_absolute_value_weighted: np.ndarray
    low_text_mass: np.ndarray         # raw_text_mass < threshold
    history: int
    kv_len: int


def _select_row0(a: np.ndarray, row: int) -> np.ndarray:
    if row != 0:
        raise LayoutError(
            "cursor is row-0-only under CFG (row 1 is unconditional: "
            "pads+bos, no voice/text keys); refusing row=%r" % (row,))
    if a.ndim == 3:
        return a
    if a.ndim == 4:
        if a.shape[0] < 1:
            raise LayoutError("attn batch dim must be >= 1")
        return a[0]
    raise LayoutError(f"attn must be [L,H,KV] or [R,L,H,KV], got shape {a.shape}")


def _resolve_history(layout: Layout, history, step_index, kv_len: int) -> int:
    if history is not None and step_index is not None:
        raise LayoutError("pass only one of history / step_index (ambiguous pin)")
    if step_index is not None:
        history = expected_history_for_step(step_index)
    if history is None:
        raise LayoutError(
            "unpinned KV length: pass history (acoustic KV count) or "
            "step_index=0,1,... so kv_len == n_b+n_v+n_seg+history can be "
            "checked; refusing to guess (term10/kv0 hazard)")
    history = _check_int("history", history, 0)
    expected = expected_kv_len(layout, history)
    if kv_len != expected:
        raise LayoutError(
            f"kv_len mismatch: got {kv_len}, expected n_b+n_v+n_seg+history "
            f"= {layout.n_b}+{layout.n_v}+{layout.n_seg}+{history} = {expected}")
    return history


def _com(weights: np.ndarray, positions: np.ndarray) -> np.ndarray:
    denom = weights.sum(axis=-1)
    numer = (weights * positions).sum(axis=-1)
    out = np.full(denom.shape, np.nan, dtype=np.float64)
    np.divide(numer, denom, out=out, where=denom > 0)
    return out


def summarize_step(attn, layout: Layout, *, history=None, step_index=None,
                   value_norms=None, row: int = 0, row_sum_tol: float = 1e-3,
                   low_text_mass_threshold: float = 1e-3) -> StepSummary:
    """Summarise one decode step's newest-query attention.

    attn: [L,H,KV] (already row 0) or [R,L,H,KV] (row 0 selected).
    value_norms: ||v_j|| per KV position, [L,H,KV] or [R,L,H,KV], optional.
    Rows must be finite, non-negative, and sum to 1 within row_sum_tol,
    otherwise raw sink-inclusive masses would be meaningless.
    """
    a = np.asarray(attn, dtype=np.float64)
    a = _select_row0(a, row)
    if a.shape[0] != layout.n_layers or a.shape[1] != layout.n_heads:
        raise LayoutError(
            f"attn [L,H,KV] must match layout L={layout.n_layers} "
            f"H={layout.n_heads}, got {a.shape[:2]}")
    kv_len = int(a.shape[2])
    hist = _resolve_history(layout, history, step_index, kv_len)
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise LayoutError("attn must be finite and non-negative")
    if not (np.isfinite(row_sum_tol) and row_sum_tol >= 0):
        raise LayoutError("row_sum_tol must be finite and >= 0")
    if not (np.isfinite(low_text_mass_threshold) and low_text_mass_threshold >= 0):
        raise LayoutError("low_text_mass_threshold must be finite and >= 0")
    row_sum = a.sum(axis=-1)
    if np.any(row_sum <= 0) or float(np.max(np.abs(row_sum - 1.0))) > row_sum_tol:
        raise LayoutError(
            f"attn rows must sum to 1 within {row_sum_tol}; max deviation "
            f"{float(np.max(np.abs(row_sum - 1.0))):.3g}")
    v = None
    if value_norms is not None:
        v = _select_row0(np.asarray(value_norms, dtype=np.float64), row)
        if v.shape != a.shape:
            raise LayoutError(f"value_norms shape {v.shape} != attn shape {a.shape}")
        if not np.all(np.isfinite(v)) or np.any(v < 0):
            raise LayoutError("value_norms must be finite and non-negative")
    ts, te = layout.text_start, layout.text_end
    text_w = a[:, :, ts:te]
    text_mass = text_w.sum(axis=-1)
    nan_lh = np.full(text_mass.shape, np.nan)
    com_text = _com(text_w, np.arange(layout.n_seg, dtype=np.float64))
    com_abs = _com(a, np.arange(kv_len, dtype=np.float64))
    if v is not None:
        com_text_v = _com(text_w * v[:, :, ts:te],
                          np.arange(layout.n_seg, dtype=np.float64))
        com_abs_v = _com(a * v, np.arange(kv_len, dtype=np.float64))
    else:
        com_text_v = nan_lh.copy()
        com_abs_v = nan_lh.copy()
    return StepSummary(
        text_slice_raw=text_w,
        raw_text_mass=text_mass,
        raw_bos_mass=a[:, :, :layout.n_b].sum(axis=-1) if layout.n_b else np.zeros_like(text_mass),
        raw_voice_mass=a[:, :, layout.n_b:ts].sum(axis=-1) if layout.n_v else np.zeros_like(text_mass),
        raw_history_mass=a[:, :, te:].sum(axis=-1),
        mass_position0=a[:, :, 0].copy() if kv_len else np.zeros_like(text_mass),
        mass_last_text_segment=text_w[:, :, -1].copy(),
        com_text_renorm=com_text,
        com_text_value_weighted=com_text_v,
        com_absolute=com_abs,
        com_absolute_value_weighted=com_abs_v,
        low_text_mass=text_mass < low_text_mass_threshold,
        history=hist, kv_len=kv_len)


@dataclass(frozen=True)
class FramesSummary:
    layout: Layout
    histories: tuple
    kv_lens: tuple
    text_slice_raw: np.ndarray        # [T,L,H,n_seg]
    raw_text_mass: np.ndarray         # [T,L,H]
    raw_bos_mass: np.ndarray
    raw_voice_mass: np.ndarray
    raw_history_mass: np.ndarray
    mass_position0: np.ndarray
    mass_last_text_segment: np.ndarray
    com_text_renorm: np.ndarray
    com_text_value_weighted: np.ndarray
    com_absolute: np.ndarray
    com_absolute_value_weighted: np.ndarray
    low_text_mass: np.ndarray


def summarize_frames(steps, layout: Layout, *, histories=None, step_indices=None,
                     value_norms_steps=None, row: int = 0,
                     row_sum_tol: float = 1e-3,
                     low_text_mass_threshold: float = 1e-3) -> FramesSummary:
    """Stack per-step summaries to [T, L, H, ...]. Fail closed if the
    per-step pin (histories xor step_indices) is missing or mismatched."""
    steps = list(steps)
    if not steps:
        raise LayoutError("steps must be non-empty")
    if histories is not None and step_indices is not None:
        raise LayoutError("pass only one of histories / step_indices")
    if histories is None and step_indices is None:
        raise LayoutError(
            "unpinned KV lengths: pass histories=... or step_indices=... "
            "with one entry per step")
    pins = list(histories) if histories is not None else list(step_indices)
    if len(pins) != len(steps):
        raise LayoutError(f"pins length {len(pins)} != n_steps {len(steps)}")
    if value_norms_steps is not None:
        value_norms_steps = list(value_norms_steps)
        if len(value_norms_steps) != len(steps):
            raise LayoutError("value_norms_steps length != n_steps")
    out = []
    for i, attn in enumerate(steps):
        kw = dict(history=pins[i]) if histories is not None else dict(step_index=pins[i])
        out.append(summarize_step(
            attn, layout, value_norms=None if value_norms_steps is None
            else value_norms_steps[i], row=row, row_sum_tol=row_sum_tol,
            low_text_mass_threshold=low_text_mass_threshold, **kw))
    stack = lambda name: np.stack([getattr(s, name) for s in out], axis=0)
    return FramesSummary(
        layout=layout,
        histories=tuple(s.history for s in out),
        kv_lens=tuple(s.kv_len for s in out),
        text_slice_raw=stack("text_slice_raw"),
        raw_text_mass=stack("raw_text_mass"), raw_bos_mass=stack("raw_bos_mass"),
        raw_voice_mass=stack("raw_voice_mass"),
        raw_history_mass=stack("raw_history_mass"),
        mass_position0=stack("mass_position0"),
        mass_last_text_segment=stack("mass_last_text_segment"),
        com_text_renorm=stack("com_text_renorm"),
        com_text_value_weighted=stack("com_text_value_weighted"),
        com_absolute=stack("com_absolute"),
        com_absolute_value_weighted=stack("com_absolute_value_weighted"),
        low_text_mass=stack("low_text_mass"))


def parked_clock_step(layout: Layout, history: int, *, sink_mass: float = 0.6,
                      text_mass: float = 1e-6) -> np.ndarray:
    """One parked/sink-only attention step: [1,L,H,KV] identical heads.

    Mass: sink_mass on position 0, text_mass sharp on the LAST text
    segment, the remainder on the most-recent KV position. Text
    attention never moves as history grows; only kv_len does.
    """
    if layout.n_b < 1:
        raise LayoutError("parked control needs n_b>=1 (position-0 sink)")
    if not (np.isfinite(sink_mass) and np.isfinite(text_mass)
            and sink_mass >= 0 and text_mass >= 0 and sink_mass + text_mass <= 1):
        raise LayoutError("sink_mass/text_mass must be >=0 and sum <= 1")
    history = _check_int("history", history, 1)
    kv_len = expected_kv_len(layout, history)
    w = np.zeros(kv_len, dtype=np.float64)
    w[0] += sink_mass
    w[layout.text_end - 1] += text_mass
    w[kv_len - 1] += 1.0 - sink_mass - text_mass
    return np.broadcast_to(w, (1, layout.n_layers, layout.n_heads, kv_len)).copy()


def elapsed_clock_negative_control(layout: Layout, *, n_steps: int = 8,
                                   sink_mass: float = 0.6,
                                   text_mass: float = 1e-6,
                                   low_text_mass_threshold: float = 1e-3
                                   ) -> FramesSummary:
    """Negative control: prove the two cursor fakes from Neon Q1.

    Parked sink+recent-history attention over growing KV:
    (a) absolute COM strictly grows with history (elapsed-clock fake)
        although text attention is fixed;
    (b) text-renormalised COM stays exactly sharp at the last text
        segment although raw text mass is ~0 (parked-off-text fake).
    """
    n_steps = _check_int("n_steps", n_steps, 2)
    histories = [expected_history_for_step(s) for s in range(n_steps)]
    steps = [parked_clock_step(layout, h, sink_mass=sink_mass, text_mass=text_mass)
             for h in histories]
    return summarize_frames(steps, layout, histories=histories,
                            low_text_mass_threshold=low_text_mass_threshold)


===== FILE 3: reviews/20261228_cont/eosfix/causal_labels.py =====
"""Causal A (acoustic ending) and C (completion) label builders.

Neon round-2 correction: A must be *causal* -- consecutive locally
silent frames since the most recent local speech frame. Defining A
from a whole-file offline ``speech_bounds`` final speech end leaks C
into A (A then fires only in terminal silence, never in a long
internal pause) and collapses the C x A|C factorisation.

This module therefore has, by construction, no global/final
end-of-speech input anywhere:

- ``silence_age`` / ``causal_a_label`` take only a per-frame energy
  (or per-frame speech boolean) array and an explicit energy
  threshold. Label at frame t depends only on frames <= t; truncating
  or altering the future cannot change earlier labels (tested).
- ``build_causal_end_labels`` combines causal A with C built from
  segment boundaries. No whole-file statistic is computed.

Conventions (matching the synthetic prototype's silence_age):
speech frame: energy > energy_threshold (energy == threshold is
silent -- the boundary belongs to silence by definition here);
silence_age[t] = silence_age[t-1]+1 if silent else 0, so the first
silent frame has age 1 and leading silence counts from frame 0.
A[t] = silence_age[t] >= tail_k. C[t] credits a target unit only on
the LAST frame of a segment that evidences the next expected unit;
C[t] is True from that completion frame onward.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "silence_age_from_speech", "silence_age", "causal_a_label",
    "c_label_from_segments", "build_causal_end_labels",
]


def _as_1d_float(name: str, x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D per-frame array, got shape {a.shape}")
    if len(a) == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _check_threshold(energy_threshold) -> float:
    t = float(energy_threshold)
    if not np.isfinite(t) or t < 0:
        raise ValueError("energy_threshold must be finite and >= 0 (pass it explicitly)")
    return t


def _check_tail_k(tail_k) -> int:
    if isinstance(tail_k, bool) or not isinstance(tail_k, (int, np.integer)):
        raise ValueError("tail_k must be an int")
    tail_k = int(tail_k)
    if tail_k < 1:
        raise ValueError(f"tail_k must be >= 1, got {tail_k}")
    return tail_k


def silence_age_from_speech(is_speech) -> np.ndarray:
    """Consecutive silent frames up to and including t (0 on speech).

    is_speech: 1-D bool (or 0/1) per frame. Purely causal/online.
    """
    a = np.asarray(is_speech)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("is_speech must be a non-empty 1-D array")
    if a.dtype == bool:
        speech = a
    else:
        af = _as_1d_float("is_speech", a)
        if not np.all(np.isin(af, [0.0, 1.0])):
            raise ValueError("is_speech numeric values must be in {0,1}")
        speech = af.astype(bool)
    age = np.zeros(len(speech), dtype=np.int64)
    run = 0
    for t, sp in enumerate(speech):
        run = 0 if sp else run + 1
        age[t] = run
    return age


def silence_age(energy, *, energy_threshold) -> np.ndarray:
    """silence_age from frame energy. Threshold is a required keyword:
    speech <=> energy > energy_threshold (equality is silent)."""
    thr = _check_threshold(energy_threshold)
    e = _as_1d_float("energy", energy)
    if np.any(e < 0):
        raise ValueError("energy must be >= 0")
    return silence_age_from_speech(e > thr)


def causal_a_label(energy, *, energy_threshold, tail_k) -> np.ndarray:
    """A[t]: at least tail_k consecutive locally silent frames ending
    at t, counted since the most recent local speech frame. Fires in
    long internal pauses as well as terminal silence -- by design."""
    tail_k = _check_tail_k(tail_k)
    age = silence_age(energy, energy_threshold=energy_threshold)
    return age >= tail_k


def c_label_from_segments(n_frames, segments, *, n_target) -> np.ndarray:
    """C[t] from segment boundaries.

    segments: sequence of (start, end_exclusive, unit) with unit the
    target-unit index the segment evidences, or None (silence / wrong
    class / repeat evidence). Segments must be sorted, non-overlapping,
    and inside [0, n_frames]. Unit j is credited only when a segment
    with unit == next_expected completes; credit lands on its last
    frame (end_exclusive-1), never earlier inside the segment.
    Segments evidencing any other unit credit nothing.
    """
    if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)):
        raise ValueError("n_frames must be an int")
    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if isinstance(n_target, bool) or not isinstance(n_target, (int, np.integer)):
        raise ValueError("n_target must be an int")
    n_target = int(n_target)
    if n_target < 1:
        raise ValueError("n_target must be >= 1")
    C = np.zeros(n_frames, dtype=bool)
    cursor = 0
    prev_end = 0
    for seg in segments:
        try:
            start, end, unit = seg
        except (TypeError, ValueError) as exc:
            raise ValueError(f"segment must be (start, end_exclusive, unit), got {seg!r}") from exc
        for nm, val in (("start", start), ("end", end)):
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"segment {nm} must be an int, got {val!r}")
        start, end = int(start), int(end)
        if not (0 <= start < end <= n_frames):
            raise ValueError(f"segment {(start, end)} outside [0,{n_frames}] or empty")
        if start < prev_end:
            raise ValueError("segments must be sorted and non-overlapping")
        prev_end = end
        if unit is not None:
            if isinstance(unit, bool) or not isinstance(unit, (int, np.integer)):
                raise ValueError(f"segment unit must be int or None, got {unit!r}")
            unit = int(unit)
            if not (0 <= unit < n_target):
                raise ValueError(f"segment unit {unit} outside [0,{n_target})")
        if unit is not None and cursor < n_target and unit == cursor:
            cursor += 1
            if cursor == n_target:
                C[end - 1:] = True
    return C


def build_causal_end_labels(energy, *, energy_threshold, tail_k,
                            segments, n_target) -> dict:
    """All labels in one call. Returns dict with is_speech,
    silence_age, A, C, END (= C and A) as numpy arrays.

    Deliberately no parameter for any whole-file speech bound, final
    speech end, or file-global statistic: passing one raises TypeError
    (unknown keyword), which is the structural rejection tested in
    test_causal_labels.py.
    """
    thr = _check_threshold(energy_threshold)
    tail_k = _check_tail_k(tail_k)
    e = _as_1d_float("energy", energy)
    if np.any(e < 0):
        raise ValueError("energy must be >= 0")
    is_speech = e > thr
    age = silence_age_from_speech(is_speech)
    A = age >= tail_k
    C = c_label_from_segments(len(e), segments, n_target=n_target)
    return {"is_speech": is_speech, "silence_age": age, "A": A, "C": C,
            "END": C & A}


===== FILE 4: reviews/20261228_cont/eosfix/factorised_loss.py =====
"""Log-space factorised C x A|C end loss + label-matched joint-aux control.

Pure numpy (torch 2.7.1 is present on the dev Mac but is deliberately
unused: finite-difference checks on a tiny numpy model prove the
gradient property without an autograd graph).

Factorised form (Neon round-2 correction):
    log p_end = log pC + log p(A|C)
              = logsigmoid(logit_C) + logsigmoid(logit_AgivenC)
    loss = w_c * BCE(logit_C, C)                    [all frames]
         + w_a * BCE(logit_AgivenC, A)              [C==1 frames only]
There is NO BCE(p_end, END) term. The prototype's BCE(p_end, END)
leaked gradients into the A|C head on C=0 frames (proportional to
pC); here d loss / d logit_AgivenC[t] is exactly 0 when C[t]==0,
by construction of the masked term and the absence of any end term.
If no C==1 frame exists the conditional term is exactly 0.0.

Joint-aux control (label-matched): a single joint END head trained
with the SAME dense C/A auxiliary labels on auxiliary heads:
    loss = w_end * BCE(logit_end, C&A) + w_c * BCE(logit_C_aux, C)
                                    + w_a * BCE(logit_A_aux, A)
Factorisation vs supervision-density are separable only by comparing
this control against the factorised form at matched w_c/w_a.

LAN/autograd note: if in a torch port the A|C head consumes logit_C
as an input feature it must be stop-gradient (detached), exactly as
in the prototype; in this numpy loss the A-parameters never enter
the C term and the C-parameters never enter the conditional term.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "FactorisedLoss", "JointAuxLoss",
    "sigmoid", "log_sigmoid", "bce_with_logits",
    "factorised_end_logprob", "factorised_loss",
    "joint_aux_loss", "joint_end_only_loss",
]


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def log_sigmoid(x):
    """Stable log(sigmoid(x)) = -softplus(-x). Finite for |x|<=~745."""
    x = np.asarray(x, dtype=np.float64)
    return -np.logaddexp(0.0, -x)


def bce_with_logits(logits, targets):
    """Per-element BCE, numerically stable form. Returns array."""
    x = np.asarray(logits, dtype=np.float64)
    z = np.asarray(targets, dtype=np.float64)
    if x.shape != z.shape:
        raise ValueError(f"logits/targets shape mismatch {x.shape} vs {z.shape}")
    return np.maximum(x, 0.0) - x * z + np.log1p(np.exp(-np.abs(x)))


def _check_logits(name, x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _check_labels(name, y, shape) -> np.ndarray:
    a = np.asarray(y, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"{name} shape {a.shape} != logits shape {shape}")
    if not np.all(np.isin(a, [0.0, 1.0])):
        raise ValueError(f"{name} must be binary in {{0,1}}")
    return a


def _check_weight(name, w) -> float:
    w = float(w)
    if not np.isfinite(w) or w < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return w


def factorised_end_logprob(logit_c, logit_agc) -> np.ndarray:
    """log p_end = logsigmoid(logit_C) + logsigmoid(logit_A|C) <= 0."""
    lc = _check_logits("logit_c", logit_c)
    la = _check_logits("logit_agc", logit_agc)
    if lc.shape != la.shape:
        raise ValueError(f"logit shapes differ {lc.shape} vs {la.shape}")
    return log_sigmoid(lc) + log_sigmoid(la)


@dataclass(frozen=True)
class FactorisedLoss:
    total: float
    loss_c: float
    loss_a_given_c: float   # masked mean over C==1; exactly 0.0 if none
    n_frames: int
    n_c1: int
    log_p_end: np.ndarray


def factorised_loss(logit_c, logit_agc, C, A, *, w_c=1.0, w_a=1.0) -> FactorisedLoss:
    """w_c*BCE(C) [all frames] + w_a*BCE(A|C) [C==1 frames only].

    No END term of any kind: nothing in this objective touches the
    A|C logits on C=0 frames.
    """
    w_c = _check_weight("w_c", w_c)
    w_a = _check_weight("w_a", w_a)
    lc = _check_logits("logit_c", logit_c)
    la = _check_logits("logit_agc", logit_agc)
    if lc.shape != la.shape:
        raise ValueError(f"logit shapes differ {lc.shape} vs {la.shape}")
    c = _check_labels("C", C, lc.shape)
    a = _check_labels("A", A, lc.shape)
    loss_c = float(np.mean(bce_with_logits(lc, c)))
    mask = c == 1.0
    n_c1 = int(mask.sum())
    if n_c1 > 0:
        loss_agc = float(np.mean(bce_with_logits(la[mask], a[mask])))
    else:
        loss_agc = 0.0
    return FactorisedLoss(total=w_c * loss_c + w_a * loss_agc,
                          loss_c=loss_c, loss_a_given_c=loss_agc,
                          n_frames=int(lc.size), n_c1=n_c1,
                          log_p_end=factorised_end_logprob(lc, la))


@dataclass(frozen=True)
class JointAuxLoss:
    total: float
    loss_end: float
    loss_c_aux: float
    loss_a_aux: float
    n_frames: int


def joint_aux_loss(logit_end, logit_c_aux, logit_a_aux, C, A, *,
                   w_end=1.0, w_c=1.0, w_a=1.0) -> JointAuxLoss:
    """Label-matched joint control: joint END head (END := C&A,
    computed here so the labels cannot drift apart) plus auxiliary
    C and A heads supervised on the same dense labels the factorised
    form receives. Set w_c/w_a equal to the factorised arm's weights
    for a matched comparison."""
    w_end = _check_weight("w_end", w_end)
    w_c = _check_weight("w_c", w_c)
    w_a = _check_weight("w_a", w_a)
    le = _check_logits("logit_end", logit_end)
    lc = _check_logits("logit_c_aux", logit_c_aux)
    la = _check_logits("logit_a_aux", logit_a_aux)
    if not (le.shape == lc.shape == la.shape):
        raise ValueError("all logit arrays must share one shape")
    c = _check_labels("C", C, le.shape)
    a = _check_labels("A", A, le.shape)
    end = c * a
    loss_end = float(np.mean(bce_with_logits(le, end)))
    loss_c = float(np.mean(bce_with_logits(lc, c)))
    loss_a = float(np.mean(bce_with_logits(la, a)))
    return JointAuxLoss(total=w_end * loss_end + w_c * loss_c + w_a * loss_a,
                        loss_end=loss_end, loss_c_aux=loss_c,
                        loss_a_aux=loss_a, n_frames=int(le.size))


def joint_end_only_loss(logit_end, C, A, *, w_end=1.0) -> float:
    """The original END-only joint supervision (prototype arm), kept
    only so tests can show what the aux terms add. END := C&A."""
    w_end = _check_weight("w_end", w_end)
    le = _check_logits("logit_end", logit_end)
    c = _check_labels("C", C, le.shape)
    a = _check_labels("A", A, le.shape)
    return w_end * float(np.mean(bce_with_logits(le, c * a)))


===== FILE 5: reviews/20261228_cont/eosfix/splits.py =====
"""Utterance- and speaker-disjoint split utility.

Neon round-2 correction: decodability must use utterance- and
speaker-disjoint splits. The prototype's interleaved even/odd frame
split inside one utterance measures temporal interpolation, not
decodability -- and is impossible here by construction: the unit of
splitting is the whole UtteranceGroup. This module exposes no
frame-level split function at all; frames of an utterance can only
travel together inside their group.

Guarantees (asserted on every returned split):
- no utterance_id appears on both sides;
- no speaker_id appears on both sides (selecting a test utterance
  expands the test side to ALL utterances by that speaker);
- no (utterance_id, frame_id) pair appears on both sides when
  frame_ids are recorded;
- both sides non-empty, duplicate group entries rejected.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "UtteranceGroup", "SplitResult", "SplitError",
    "split_by_held_out", "deterministic_group_split",
    "assert_disjoint",
]


class SplitError(ValueError):
    """Disjointness contract violated."""


@dataclass(frozen=True)
class UtteranceGroup:
    utterance_id: str
    speaker_id: str
    n_frames: int = 0
    frame_ids: tuple = ()

    def __post_init__(self):
        if not isinstance(self.utterance_id, str) or not self.utterance_id:
            raise SplitError("utterance_id must be a non-empty str")
        if not isinstance(self.speaker_id, str) or not self.speaker_id:
            raise SplitError(
                "speaker_id must be a non-empty str (unknown speaker "
                "cannot be guaranteed disjoint -- fail closed)")
        if isinstance(self.n_frames, bool) or not isinstance(self.n_frames, (int, np.integer)):
            raise SplitError("n_frames must be an int")
        object.__setattr__(self, "n_frames", int(self.n_frames))
        if self.n_frames < 0:
            raise SplitError("n_frames must be >= 0")
        object.__setattr__(self, "frame_ids", tuple(self.frame_ids))
        if self.frame_ids and len(self.frame_ids) != self.n_frames:
            raise SplitError("frame_ids length must equal n_frames when given")


@dataclass(frozen=True)
class SplitResult:
    train: tuple
    test: tuple

    @property
    def train_utterance_ids(self):
        return tuple(g.utterance_id for g in self.train)

    @property
    def test_utterance_ids(self):
        return tuple(g.utterance_id for g in self.test)

    @property
    def train_speaker_ids(self):
        return tuple(sorted({g.speaker_id for g in self.train}))

    @property
    def test_speaker_ids(self):
        return tuple(sorted({g.speaker_id for g in self.test}))


def _index_groups(groups) -> list:
    groups = list(groups)
    if not groups:
        raise SplitError("groups must be non-empty")
    for g in groups:
        if not isinstance(g, UtteranceGroup):
            raise SplitError(f"expected UtteranceGroup, got {type(g).__name__}")
    ids = [g.utterance_id for g in groups]
    if len(set(ids)) != len(ids):
        raise SplitError("duplicate utterance_id in groups")
    return groups


def assert_disjoint(train, test) -> None:
    """Raise SplitError if utterance, speaker, or recorded frame
    identity overlaps between sides. Catches hand-built interleaved
    frame splits (same utterance on both sides) as well."""
    train, test = list(train), list(test)
    if not train or not test:
        raise SplitError("both train and test must be non-empty")
    tu = {g.utterance_id for g in train}
    te = {g.utterance_id for g in test}
    if tu & te:
        raise SplitError(f"utterance overlap: {sorted(tu & te)}")
    ts = {g.speaker_id for g in train}
    tes = {g.speaker_id for g in test}
    if ts & tes:
        raise SplitError(f"speaker overlap: {sorted(ts & tes)}")
    tf = {(g.utterance_id, f) for g in train for f in g.frame_ids}
    tef = {(g.utterance_id, f) for g in test for f in g.frame_ids}
    if tf & tef:
        raise SplitError(f"frame overlap: {sorted(tf & tef, key=str)[:5]}")


def split_by_held_out(groups, *, test_utterance_ids=(), test_speaker_ids=()) -> SplitResult:
    """Hold out whole utterances/speakers. Holding out an utterance
    also holds out every utterance by its speaker (speaker-disjoint
    by construction). Unknown ids raise instead of silently no-op."""
    groups = _index_groups(groups)
    test_utterance_ids = tuple(test_utterance_ids)
    test_speaker_ids = tuple(test_speaker_ids)
    if not test_utterance_ids and not test_speaker_ids:
        raise SplitError("nothing held out: pass test_utterance_ids and/or test_speaker_ids")
    known_u = {g.utterance_id for g in groups}
    known_s = {g.speaker_id for g in groups}
    unknown_u = set(test_utterance_ids) - known_u
    unknown_s = set(test_speaker_ids) - known_s
    if unknown_u:
        raise SplitError(f"unknown test utterance ids: {sorted(unknown_u)}")
    if unknown_s:
        raise SplitError(f"unknown test speaker ids: {sorted(unknown_s)}")
    held_speakers = set(test_speaker_ids)
    held_speakers.update(g.speaker_id for g in groups
                         if g.utterance_id in set(test_utterance_ids))
    held_u = set(test_utterance_ids)
    test = tuple(g for g in groups
                 if g.utterance_id in held_u or g.speaker_id in held_speakers)
    train = tuple(g for g in groups if g not in test)
    # identity-based exclusion above uses dataclass equality; groups are
    # unique by utterance_id so equality cannot alias distinct groups.
    result = SplitResult(train=train, test=test)
    assert_disjoint(result.train, result.test)
    return result


def deterministic_group_split(groups, *, test_fraction: float, seed: int) -> SplitResult:
    """Seeded whole-utterance split, then speaker expansion.

    Utterance ids are sorted, shuffled with Random(seed), and the
    first ceil(test_fraction * n_utt) are nominated for test; every
    utterance by any nominated speaker moves to test too, so the
    realised fraction can exceed the nominal one (reported via the
    returned groups -- callers must not assume the nominal fraction).
    Same (groups, fraction, seed) always yields the same split.
    """
    groups = _index_groups(groups)
    frac = float(test_fraction)
    if not np.isfinite(frac) or not (0.0 < frac < 1.0):
        raise SplitError(f"test_fraction must be in (0,1), got {test_fraction!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise SplitError("seed must be an int")
    ids = sorted(g.utterance_id for g in groups)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(ids))
    n_test = int(np.ceil(frac * len(ids)))
    nominated = {ids[i] for i in order[:n_test].tolist()}
    return split_by_held_out(groups, test_utterance_ids=sorted(nominated))


===== FILE 6: reviews/20261228_cont/eosfix/EOSFIX.md =====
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


===== FILE 7: reviews/20261228_cont/eosfix/test_cursor_contract.py =====
"""Run: python3 -m pytest -q reviews/20261228_cont/eosfix/test_cursor_contract.py"""
import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cursor_contract as cc


def make_step(layout, w, n_rows=1):
    w = np.asarray(w, dtype=np.float64)
    return np.broadcast_to(w, (n_rows, layout.n_layers, layout.n_heads, len(w))).copy()


def small_layout():
    return cc.Layout(n_b=1, n_v=1, n_seg=4, n_layers=1, n_heads=1)


def test_default_24_16_shape_and_region_masses_sum_to_one():
    layout = cc.Layout(n_b=1, n_v=5, n_seg=7)  # defaults: 24 layers, 16 heads
    assert (layout.n_layers, layout.n_heads) == (24, 16)
    rng = np.random.default_rng(0)
    steps, histories = [], []
    for h in (1, 2, 3):
        kv = cc.expected_kv_len(layout, h)
        w = rng.random(kv) + 0.05
        steps.append(make_step(layout, w / w.sum()))
        histories.append(h)
    s = cc.summarize_frames(steps, layout, histories=histories)
    assert s.text_slice_raw.shape == (3, 24, 16, 7)
    assert s.raw_text_mass.shape == (3, 24, 16)
    total = (s.raw_bos_mass + s.raw_voice_mass + s.raw_text_mass
             + s.raw_history_mass)
    assert np.allclose(total, 1.0, atol=1e-9)
    assert np.all((s.com_text_renorm >= 0) & (s.com_text_renorm <= 6))


def test_kv_length_pinned_fails_closed_off_by_one():
    layout = small_layout()  # prefix 6
    step = make_step(layout, np.ones(7) / 7)  # kv=7 == prefix+1 (acoustic BOS)
    cc.summarize_step(step, layout, history=1)  # exact pin passes
    cc.summarize_step(step, layout, step_index=0)  # step0 -> history 1 passes
    for bad_history in (0, 2):
        with pytest.raises(cc.LayoutError):
            cc.summarize_step(step, layout, history=bad_history)
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(step, layout)  # unpinned: refuses to guess
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(make_step(layout, np.ones(6) / 6), layout, step_index=0)


def test_row0_only_under_cfg():
    layout = small_layout()
    w0 = np.array([0.0, 0.1, 0.0, 0.0, 0.9, 0.0, 0.0])      # sharp text seg 2
    w1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])      # unconditional: sink
    both = np.concatenate([make_step(layout, w0), make_step(layout, w1)], axis=0)
    s_both = cc.summarize_step(both, layout, history=1)
    s_row0 = cc.summarize_step(make_step(layout, w0), layout, history=1)
    assert np.allclose(s_both.raw_text_mass, s_row0.raw_text_mass)
    assert np.allclose(s_both.com_text_renorm, 2.0)
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(both, layout, history=1, row=1)


def test_raw_renorm_and_value_weighted_reported_together():
    layout = small_layout()
    # pos: bos .5 | voice .1 | text .1,.1,.1,.1 | history 0
    w = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0])
    v = np.array([0.01, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0])  # text seg0 huge ||v||
    s = cc.summarize_step(make_step(layout, w), layout, history=1,
                          value_norms=make_step(layout, v))
    assert float(s.raw_text_mass[0, 0]) == pytest.approx(0.4)
    assert float(s.raw_bos_mass[0, 0]) == pytest.approx(0.5)  # sink-inclusive
    assert float(s.com_text_renorm[0, 0]) == pytest.approx(1.5)
    # w*||v|| text weights [1,.1,.1,.1]: COM = .6/1.3
    assert float(s.com_text_value_weighted[0, 0]) == pytest.approx(0.6 / 1.3)
    s_nov = cc.summarize_step(make_step(layout, w), layout, history=1)
    assert np.isnan(s_nov.com_text_value_weighted[0, 0])  # not silently = plain


def test_no_terminal_sentinel_last_segment_is_content():
    field_names = [f.name for f in dataclasses.fields(cc.FramesSummary)]
    assert not any("terminal" in n or "sentinel" in n for n in field_names)
    layout = cc.Layout(n_b=1, n_v=2, n_seg=12, n_layers=1, n_heads=1)
    sl = cc.last_k_text_slice(layout, 10)
    assert (sl.start, sl.stop) == (5, 15)  # last 10 TEXT, stop at text_end
    assert cc.expected_kv_len(layout, 1) == 16  # pos15 = acoustic BOS excluded
    with pytest.raises(cc.LayoutError):
        cc.last_k_text_slice(layout, 13)  # would spill into voice: fail closed
    w = np.zeros(16); w[14] = 1.0  # last text segment (content)
    s = cc.summarize_step(make_step(layout, w), layout, history=1)
    assert float(s.mass_last_text_segment[0, 0]) == pytest.approx(1.0)
    assert float(s.text_slice_raw[0, 0, -1]) == pytest.approx(1.0)


def test_elapsed_clock_negative_control():
    layout = cc.Layout(n_b=1, n_v=3, n_seg=6, n_layers=2, n_heads=2)
    s = cc.elapsed_clock_negative_control(layout, n_steps=8)
    # (a) absolute COM strictly grows with history: elapsed-clock fake
    diffs = np.diff(s.com_absolute[:, 0, 0])
    assert np.all(diffs > 0)
    # (b) renormalised COM stays sharp at last segment while raw mass ~0
    assert np.allclose(s.com_text_renorm, layout.n_seg - 1)
    assert np.allclose(s.raw_text_mass, 1e-6)
    assert np.all(s.low_text_mass)
    assert np.allclose(s.raw_bos_mass, 0.6)
    # zero-text variant: renorm undefined (NaN), clock still grows
    s0 = cc.elapsed_clock_negative_control(layout, n_steps=4, text_mass=0.0)
    assert np.all(np.isnan(s0.com_text_renorm))
    assert np.all(np.diff(s0.com_absolute[:, 0, 0]) > 0)


def test_row_sum_validation():
    layout = small_layout()
    with pytest.raises(cc.LayoutError):
        cc.summarize_step(make_step(layout, np.ones(7) * 2 / 7), layout, history=1)


===== FILE 8: reviews/20261228_cont/eosfix/test_factorised_loss.py =====
"""Run: python3 -m pytest -q reviews/20261228_cont/eosfix/test_factorised_loss.py

Gradient-free (finite-difference) proof on a tiny numpy model that
C=0 frames give exactly zero gradient to A-parameters, plus a
test-local replica of the prototype's leaky BCE(p_end,END) form
showing the same check WOULD catch the leak.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import factorised_loss as fl

EPS = 1e-6


def central_diff(f, x0):
    return (f(x0 + EPS) - f(x0 - EPS)) / (2 * EPS)


class TinyHeads:
    """logit_C = X@wC+bC ; logit_A|C = X@wA+bA (numpy, finite-diff only)."""
    def __init__(self, d=3):
        rng = np.random.default_rng(3)
        self.wC, self.bC = rng.normal(size=d), 0.2
        self.wA, self.bA = rng.normal(size=d), -0.1

    def logits(self, X):
        return X @ self.wC + self.bC, X @ self.wA + self.bA


def dataset(n=12, d=3, all_c0=False):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n, d))
    C = np.zeros(n) if all_c0 else (np.arange(n) % 3 != 0).astype(float)
    A = (rng.random(n) < 0.5).astype(float)
    return X, C, A


def test_finite_and_monotone():
    for lc, la in [(-100., -100.), (100., 100.), (0., 0.), (-100., 100.)]:
        r = fl.factorised_loss([lc], [la], [1.], [1.])
        assert np.isfinite(r.total) and np.all(np.isfinite(r.log_p_end))
    # C=1,A=1 frame: raising either logit strictly lowers the loss
    losses = [fl.factorised_loss([x], [x], [1.], [1.]).total
              for x in (-2., 0., 2.)]
    assert losses[0] > losses[1] > losses[2]
    lp = [float(fl.factorised_end_logprob([x], [0.])[0]) for x in (-2., 0., 2.)]
    assert lp[0] < lp[1] < lp[2] < 0
    p_end = np.exp(fl.factorised_end_logprob([5., -5.], [5., 5.]))
    assert np.all((p_end >= 0) & (p_end <= 1))


def test_c0_frames_zero_gradient_to_agc_logits_finite_diff():
    X, C, A = dataset()
    m = TinyHeads()
    lc, la = m.logits(X)
    base = lambda v: fl.factorised_loss(lc, v, C, A).total
    grad = np.zeros(len(la))
    for t in range(len(la)):
        def f(delta, t=t):
            v = la.copy(); v[t] += delta; return base(v)
        grad[t] = (f(EPS) - f(-EPS)) / (2 * EPS)
    n_c1 = int(C.sum())
    for t in range(len(la)):
        if C[t] == 0:
            assert grad[t] == pytest.approx(0.0, abs=1e-9)
        else:
            analytic = (float(fl.sigmoid(np.array([la[t]]))[0]) - A[t]) / n_c1
            assert grad[t] == pytest.approx(analytic, abs=1e-5)


def test_c0_frames_zero_gradient_to_a_params_finite_diff():
    X, C, A = dataset(all_c0=True)
    m = TinyHeads()

    def total_with_wA(wA):
        lc, _ = m.logits(X)
        return fl.factorised_loss(lc, X @ wA + m.bA, C, A).total

    r = fl.factorised_loss(*m.logits(X), C, A)
    assert r.n_c1 == 0 and r.loss_a_given_c == 0.0
    for i in range(3):
        g = central_diff(lambda delta, i=i: total_with_wA(
            m.wA + np.eye(3)[i] * delta), 0.0)
        assert g == pytest.approx(0.0, abs=1e-9)
    g_b = central_diff(lambda delta: fl.factorised_loss(
        m.logits(X)[0], X @ m.wA + m.bA + delta, C, A).total, 0.0)
    assert g_b == pytest.approx(0.0, abs=1e-9)


def test_leaky_prototype_form_would_be_caught():
    # Replica of the defective form: factorised terms + BCE(p_end, END).
    _, C, A = dataset()
    lc = np.full(len(C), 0.5)          # pC > 0 on C=0 frames
    la = np.full(len(C), 0.3)
    END = C * A

    def leaky(v):
        p = np.clip(fl.sigmoid(lc) * fl.sigmoid(v), 1e-7, 1 - 1e-7)
        bce_p = -np.mean(END * np.log(p) + (1 - END) * np.log(1 - p))
        return fl.factorised_loss(lc, v, C, A).total + bce_p

    def clean(v):
        return fl.factorised_loss(lc, v, C, A).total

    t0 = int(np.where(C == 0)[0][0])
    g_leaky = central_diff(lambda d: leaky(np.where(np.arange(len(la)) == t0,
                                     la[t0] + d, la)), 0.0)
    g_clean = central_diff(lambda d: clean(np.where(np.arange(len(la)) == t0,
                                     la[t0] + d, la)), 0.0)
    assert abs(g_leaky) > 1e-3   # leak is real and detectable
    assert g_clean == pytest.approx(0.0, abs=1e-9)


def test_joint_aux_control_is_label_matched():
    rng = np.random.default_rng(1)
    le, lc, la = rng.normal(size=9), rng.normal(size=9), rng.normal(size=9)
    C = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1.])
    A = np.array([1, 0, 1, 0, 1, 0, 0, 1, 1.])
    r = fl.joint_aux_loss(le, lc, la, C, A, w_end=1.0, w_c=1.0, w_a=1.0)
    assert r.loss_end == pytest.approx(float(np.mean(
        fl.bce_with_logits(le, C * A))))
    assert r.loss_c_aux == pytest.approx(float(np.mean(
        fl.bce_with_logits(lc, C))))
    assert r.loss_a_aux == pytest.approx(float(np.mean(
        fl.bce_with_logits(la, A))))
    assert r.total == pytest.approx(r.loss_end + r.loss_c_aux + r.loss_a_aux)
    # END-only baseline differs from the aux-supervised control path:
    assert fl.joint_end_only_loss(le, C, A) == pytest.approx(r.loss_end)


def test_validation():
    with pytest.raises(ValueError):
        fl.factorised_loss([0.], [0.], [2.], [0.])  # non-binary C
    with pytest.raises(ValueError):
        fl.factorised_loss([0., 0.], [0.], [0., 0.], [0., 0.])  # shape
    with pytest.raises(ValueError):
        fl.factorised_loss([0.], [0.], [0.], [0.], w_c=-1.0)


===== FILE 9: reviews/20261228_cont/arabic/ARABIC_DIAG.md =====
# Arabic pronunciation fidelity — diagnosis on the 2026-12-27 diagnostics pack

Date: 2026-12-28. Mac-only CPU diagnosis. No audio was listened to by the
author: **every perceptual/pronunciation claim below is UNVERIFIED**. The
only listening evidence is the owner's qualitative report recorded in the
pack identity (which covers Italian tension, not Arabic segmental quality);
the pack subtitle calls the Arabic line "an experimental candidate". All
numbers below come from executed code (`analyze_arabic.py` →
`arabic_rows.json`, this directory) unless a source file is named.

Inputs: `~/Downloads/UPB_diagnostics_internal_20261227/manifest.json`
(12 rows: 10 `ar`, 2 `it`) and its `audio/` dir (64 files). The frozen
Dec-27 gallery under `reviews/20261227_gallery_lan/` holds **no ar
manifest** (checked: `entries_gen.json` generates only sw/xh/yo; ar rows are
reused Dec-24 generations evidenced in `evidence/diag_base78.jsonl`,
`evidence/scores_base78.jsonl`, `evidence/assemble_audit.json`). Nothing
frozen was regenerated.

Headline (measured, acoustic proxies only): generated speech spans are
shorter than reference in 9/10 ar rows (median gen/ref span ratio 0.662),
the crude articulation-rate proxy is higher in 10/10, internal energy-proxy
pauses ≥120 ms occur in 9/10 references but 1/10 generations, and the
manifest's own recognizer scores PER 0.40–0.63 on every row under a
`NOT_VALIDATED_NO_FLOOR` validity flag. Frontend provenance for ar is
unrecorded (below), so none of this yet separates a frontend defect from a
realization defect.

## 0. Checkpoint and row identity (verified)

- Per-row `checkpoint_label`, `frontend_id`, `ipa_route`,
  `ipa_route_status` are **null on all 10 ar rows** (executed check on the
  manifest). The D3b@3000-R1 identity therefore rests on the pack-level
  `identity` block, not per-row labels: `checkpoint_path`
  `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`, step 3000, sha256
  `ee831b2b…ed1`, weights ema, cfg 2.0 / temp 0.3 / seed 11 / max_frames 375
  / eos_threshold −1.0 / eos_countdown 1 / voice_sec 5.0. This matches the
  registry mapping D3b@3000-R1 = `SEQSTEP5D3BAR-S23R1`
  (`reviews/20261225_phonetic/ATLAS.md`,
  `reviews/20261227_gallery_lan/METADATA_BACKFILL.md`). **Verified.**
- All 10 ar rows carry `seed: 11`. The 10 rows are 6 unique texts × prompt
  variants (base, `_altA`, `_altB` for two texts), not 10 independent texts.
- Pack-level `frontend_id` is the descriptive string
  `"true IPA per row (results.json ipa; sent IPA on each card)"` — a pointer
  to the worker generation record, not a frontend identity (no name,
  revision, table hash, or route). `reviews/20261227_gallery_lan/METADATA_BACKFILL.md`
  §"Route/frontend — honestly unverified" and `docs/IPA_FRONTEND.md` agree:
  route is `route_not_recorded`, never to be back-filled with a guessed
  default.

## (a) Frontend table per row

`expected_ipa` is **null on all 10 ar rows** (and on the 2 it rows), so the
requested expected-vs-used character diff **cannot be computed from this
manifest**; no diff is fabricated. Per row: `expected_ipa = None`,
`used_ipa = <verbatim below>`, divergence = "unmeasurable — expected_ipa
missing". What *is* mechanically checkable locally is reported instead:
diacritic presence in the source text, token counts in `used_ipa`, stale
`prompt_ipa` copies (alt variants), and internally anomalous tokens.
Linguistic correctness of any `used_ipa` token is **UNVERIFIED** without a
native-speaker/expert correction (arm B in §e).

Token-count definitions (executed in `analyze_arabic.py`): long-vowel =
vowel+`ː`; geminate = consonant+`ː` (e.g. `dː`, `nː`, `sˤː`) or doubled
consonant letter; emphatic = contains `ˤ` or ṭ/ṣ/ḍ/ẓ; pharyngeal = `ħ`/`ʕ`;
uvular = `q`/`χ`/`ʁ`/`ɣ`. No ar `used_ipa` contains a stress mark (`ˈ`):
10/10 rows, executed check.

| row id (short) | text diacritics | used_ipa (verbatim) | ː total / longV / geminate | emphatic | pharyngeal | uvular |
|---|---|---|---|---|---|---|
| 25190608 | 1 (ِ in واستزِد) | `ħiː dːjaːr djaːr d͡ʒalaq waːsatazid` | 5 / 4 / `dː`×1 | 0 | `ħ`×1 | `q`×1 |
| 25190608_altA | 1 | same as base | 5 / 4 / `dː`×1 | 0 | `ħ`×1 | `q`×1 |
| 25190608_altB | 1 | same as base | 5 / 4 / `dː`×1 | 0 | `ħ`×1 | `q`×1 |
| 19532641 | 1 (ً in حقاً) | `ħaqan lamaːðaː` | 2 / 2 / — | 0 | `ħ`×1 | `q`×1 |
| 24052986 | 30 (full vocalisation + shadda ×3) | `fakaʔanːa dːiːna ʔaqwaː qaːʕidatin fiː sˤalaːħi dːunjaː waːstiqaːmatihaː` | 12 / 9 / `nː`,`dː`,`dː` | `sˤ`×1 | `ħ`×1, `ʕ`×1 | `q`×3 |
| 24052986_altA | 30 | same as base | 12 / 9 / `nː`,`dː`,`dː` | `sˤ`×1 | `ħ`×1, `ʕ`×1 | `q`×3 |
| 24052986_altB | 30 | same as base | 12 / 9 / `nː`,`dː`,`dː` | `sˤ`×1 | `ħ`×1, `ʕ`×1 | `q`×3 |
| 28272318 | 0 (undiacritised) | `tuːm kaːn ladiːh ʃaʔ maham laquːlah walakan maːriː kaːnat taqaːtˤaʕah baʔisatamaraːr` | 9 / 9 / — | `tˤ`×1 | `ʕ`×1 | `q`×2 |
| 32907365 | 0 (undiacritised) | `qaːran ʔad͡ʒaːbatak maʕ tuːm` | 3 / 3 / — | 0 | `ʕ`×1 | `q`×1 |
| 24039826 | 0 (undiacritised) | `liːsaʔal sˤːaːdaqiːn ʕan sˤadaqaham waʔaʕad lilkaːfariːn ʕaðaːbaː ʔaliːmaː` | 10 / 9 / `sˤː`×1 | `sˤ`×2 | `ʕ`×3 | `q`×2 |

Source texts (verbatim; prompt_text in `arabic_rows.json`):
25190608 family `حي الديار ديار جلق واستزِد`;
19532641 `حقاً ؟ لماذا ؟`;
24052986 family `فَكَأَنَّ الدِّينَ أَقْوَى قَاعِدَةٍ فِي صَلَاحِ الدُّنْيَا وَاسْتِقَامَتِهَا`;
28272318 `توم كان لديه شئ مهم لقوله، ولكن ماري كانت تقاطعه بإستمرار.`;
32907365 `قارن اجابتك مع توم`;
24039826 `ليسأل الصادقين عن صدقهم وأعد للكافرين عذابا أليما`.

Stale `prompt_ipa` (mechanical, executed): in the 4 alt variants the
recorded `prompt_ipa` is byte-identical to the base variant's while
`prompt_text` is a different utterance —

- 25190608_altA: prompt_text `تُصنع الجبنة من الحليب.` but prompt_ipa
  `ʔasaʔat faʔaħasan biː d͡ʒahadah` (= base prompt_text `أسأت فأحسن بي جهده`).
- 25190608_altB: prompt_text `محمد وعيسى رسولا الله.` but same stale prompt_ipa.
- 24052986_altA: prompt_text `بشكل عام ، من يزور أهله أكثر ، الأولاد أم البنات ؟`
  but prompt_ipa `huː rad͡ʒal naʃiːtˤ` (= base `هو رجل نشيط.`).
- 24052986_altB: prompt_text `أَنْتَ رَجُلٌ طَيِّبٌ.` but same stale prompt_ipa.

Whether `prompt_ipa` is consumed at serving time (vs voice audio only) is
**UNVERIFIED locally** — that decides whether these 4 rows are a serving
defect or a metadata-only defect (§d).

Internally anomalous token (mechanical): row 24039826 contains `sˤː` — a
length mark attached to an emphatic consonant, immediately followed by a
long vowel (`sˤːaː…`). Under the repo segmenter (default config, probed
locally) it segments as one segment `sˤː` carrying long+pharyngealised
flags, distinct from `sˤ`+`aː`. Whether it is a frontend error is
**UNVERIFIED linguistically**, but it is the only `ː`-on-emphatic token in
the 10 rows and is a prime arm-B correction candidate. Geminate notation
`dː`/`nː` in rows 25190608/24052986 is at least systematic (also present
where the diacritised text carries shadda); its correctness is likewise
UNVERIFIED here.

Frontend status for ar under repo rules: `docs/IPA_FRONTEND.md` documents
historical eSpeak routes only for `cs/en/hi/it` and candidate MIT tables
only for `sw/xh/yo`; **ar appears in neither list, and no Arabic G2P code
or table was found in `upbn/` or `experiments/`** (searched). Per
`AGENTS.md`, future authoritative rows need a reviewed candidate-MIT table
with hashes or an explicit declared historical route; this pack has
neither for ar, so its ar IPA is **non-authoritative** (`route_not_recorded`),
not a silent fallback that may be relabelled.

## (b) Acoustic REF-vs-GEN table (executed: `analyze_arabic.py`, raw audio @16 kHz)

Method: energy bounds = first/last 25 ms frame above max(peak−35 dB, −60 dBFS);
pauses = below-threshold runs ≥120 ms inside span (**energy proxy, not VAD**);
articulation = crude energy-envelope peak count / span (**proxy, not syllable
counting**); F0 = librosa.pyin 50–400 Hz, voiced frames only, <8 voiced ⇒
missing (never 0). Full per-row values (duration, lead, RMS mean, dynamic
range, F0 IQR/p10/p90, nuclei counts) are in `arabic_rows.json`; the table
below carries the decisive columns. REF spans here reproduce the pack's own
diagnostics spans exactly on checked rows (e.g. 2.845 s / 1.605 s row 0),
which validates the energy-bound implementation against the worker pass.

| row (short) | span REF→GEN (s), ratio | F0 median REF→GEN (Hz) | articulation proxy REF→GEN (/s) | pauses ≥120 ms REF→GEN (longest) | trail REF→GEN (s) |
|---|---|---|---|---|---|
| 25190608 | 2.845→1.605, 0.564 | 94.9→133.5 | 3.87→4.98 | 1→0 (0.16→0) | 0.301→0.155 |
| 25190608_altA | 2.845→1.525, 0.536 | 94.9→141.4 | 3.87→5.90 | 1→0 (0.16→0) | 0.301→0.215 |
| 25190608_altB | 2.845→1.745, 0.613 | 94.9→124.5 | 3.87→5.16 | 1→0 (0.16→0) | 0.301→0.265 |
| 19532641 | 1.985→0.815, 0.411 | 271.6→missing* | 4.03→6.14 | 2→0 (0.60→0) | 0.671→0.165 |
| 24052986 | 5.145→3.725, 0.724 | 101.7→127.5 | 3.11→3.76 | 1→0 (0.60→0) | 1.115→0.165 |
| 24052986_altA | 5.145→3.145, 0.611 | 101.7→158.7 | 3.11→4.77 | 1→1 (0.60→0.17) | 1.115→0.215 |
| 24052986_altB | 5.145→3.715, 0.722 | 101.7→239.2 | 3.11→5.38 | 1→0 (0.60→0) | 1.115→0.155 |
| 28272318 | 5.925→4.215, 0.711 | 146.4→138.2 | 3.71→4.03 | 2→0 (0.42→0) | 1.333→0.275 |
| 32907365 | 1.565→1.795, 1.147 | 211.3→215.6 | 3.83→4.46 | 0→0 (0→0) | 0.515→0.135 |
| 24039826 | 4.965→3.755, 0.756 | 114.9→120.3 | 3.83→5.06 | 2→0 (0.53→0) | 1.031→0.185 |

Counts quoted from the executed run (10 ar rows; 20 sides measured, 0 files
missing): gen span < ref span in **9/10** (median ratio **0.662**; only
32907365 longer, 1.147); articulation proxy higher in gen in **10/10**;
pauses ≥1 in ref **9/10** vs gen **1/10**; gen trailing silence 0.135–0.275 s
in all rows (ref file tails are recording tails and are not directly
comparable — file-format confound, stated not hidden). RMS-level shifts are
mixed (gen−ref within-span mean: −3.2…+10.8 dB; largest +10.8 dB on
24052986_altB, whose prompt is a different speaker — see F0 note).

Caveats, all measured in this run: (i) F0 p90 saturates at the 400 Hz pyin
ceiling on **6/10 generations** (0/10 references) and row 25190608-gen shows
an implausible IQR of 280 Hz — octave/ceiling artefacts; those p90/range
values are **unreliable and must not be read as pitch range**. Medians are
usable with caution. (ii) Row 19532641-gen yields only 7 pyin-voiced frames
⇒ F0 recorded as missing under the stated rule (the pack's autocorrelation
pass found 31 frames there; method difference, not silence). (iii) Alt-prompt
rows' GEN F0 tracks the alt prompt speaker (e.g. 24052986_altB gen median
239.2 Hz vs ref 101.7 Hz), so REF-vs-GEN F0 divergence on alt rows is
prompt-driven by design and is not evidence about the reference speaker.
(iv) Faster proxy rate + shorter spans + vanishing pauses are consistent
with the owner's qualitative "rushed" impression **in general terms only**;
segmental pronunciation fidelity cannot be read off these proxies
(**UNVERIFIED perceptually**).

Manifest recognizer values (for context, not as calibrated evidence):
`recognised_per` = 0.625, 0.458, 0.625, 0.545, 0.481, 0.519, 0.404, 0.444,
0.450, 0.491 across the 10 rows; source `zipa-small-crctc-500k (onnx,
ctc-greedy) via stit.phonetics`. The gallery scoring evidence marks these
`per_validity: NOT_VALIDATED_NO_FLOOR`, `per_valid: false`
(`reviews/20261227_gallery_lan/evidence/scores_base78.jsonl`), and the
worker diagnostics' own ar-axes pass already shows the recognizer dropping
length/emphasis tokens on these generations (e.g. row 25190608: long-vowel
tokens 4 ref / 4 errors) — with no reference-audio floor measured through
the same recognizer, recognizer incapacity and model error are confounded
(§e evaluator design).

## (c) Separation: frontend-error candidates vs realization-error candidates

The requested split on `expected_ipa != used_ipa` **cannot be populated**:
`expected_ipa` is null on 10/10 ar rows. Substituting only mechanically
checkable evidence:

**Frontend-error candidates (recorded inconsistency, correctness UNVERIFIED):**

1. Rows 25190608_altA, 25190608_altB, 24052986_altA, 24052986_altB — stale
   `prompt_ipa` (verbatim in §a). If serving consumes `prompt_ipa`, these 4
   rows condition on the wrong prompt text's phonetics; if it consumes only
   prompt audio, they are metadata defects with no acoustic effect. Either
   way they must be excluded or repaired before these rows are used as
   evidence about anything else (worker check, §d).
2. Row 24039826 — token `sˤː` (`sˤːaːdaqiːn`): the sole length-marked
   emphatic in the panel; segmentation differs from `sˤ`+`aː`. Prime
   correction candidate for arm B; linguistic verdict UNVERIFIED here.
3. Rows 28272318, 32907365, 24039826 — undiacritised source text (0
   diacritics): every short-vowel, gemination and homograph choice in
   `used_ipa` is an unaudited frontend decision. Specific tokens (e.g.
   28272318 `maham`, `baʔisatamaraːr`) are **flagged for expert review,
   not asserted wrong** — this diagnosis has no basis to correct Arabic
   phonology, and any such assertion would itself be UNVERIFIED.
4. All rows — no stress marks in `used_ipa` (10/10). Whether the training
   ar IPA carried stress is unknown locally (§d); absence at serving is a
   fact, its causal role is a hypothesis tested by arm C (§e).

**Realization-error candidates (acoustics diverge; frontend may be clean):**

- The cleanest case is **24052986 base**: fully diacritised text (30 marks),
  consistent prompt_ipa, no anomalous token — yet span ratio 0.724,
  articulation proxy 3.11→3.76, pauses 1 (0.60 s) → 0. Whatever the correct
  IPA is, the rendering does not match the reference timing under any IPA
  reading of that text. (Segmental correctness remains UNVERIFIED.)
- Rows 25190608 base, 19532641, 28272318, 32907365, 24039826 (base prompt,
  no stale copy) also diverge acoustically (ratios 0.41–1.15, proxy rate up
  in all). For the three undiacritised rows a frontend contribution cannot
  be excluded (item 3 above) — these are *joint* candidates, not pure
  realization evidence.
- Row 32907365 is the exception that disciplines the story: span ratio
  1.147 (generation *longer*) yet articulation proxy still higher
  (3.83→4.46) and manifest PER 0.45. Duration matching alone would not have
  certified this row either.

Net: **no row can be certified frontend-clean** (expected_ipa missing
everywhere), and **no row's segmental pronunciation can be certified wrong**
by listening (none done) or by the uncalibrated manifest recognizer. What
is established is (i) 4 rows carry a recorded prompt_ipa inconsistency,
(ii) 1 row carries a mechanically anomalous token, (iii) timing/rate/pause
structure diverges on 10/10 rows under stated proxies, most cleanly on the
fully-diacritised 24052986 base row.

## (d) Training/serving equivalence: what is checkable locally, what needs a worker

Locally checkable now (done above): pack identity ↔ D3b@3000-R1 registry;
per-row `used_ipa`/`prompt_ipa` internal consistency; segmenter behaviour
under the repo default `SegmenterConfig` (`upbn/phonetics_v2.py`: `dː`,
`sˤː` segment as single tokens with long flag); absence of any ar frontend
code/table/receipt in the repo; `docs/IPA_FRONTEND.md` route lists (ar in
neither historical-eSpeak `cs/en/hi/it` nor MIT `sw/xh/yo`).

**Not checkable locally — needs worker artifacts (exact list):**

1. The D3b training pool/manifest's ar donor rows: their `ipa` column for
   the same source ids (25190608, 19532641, 24052986, 28272318, 32907365,
   24039826 or their donor-pool equivalents), the pool's frontend receipt
   (implementations/table hashes, route per row), and whether training IPA
   used the same conventions as serving `used_ipa` (consonant+`ː` geminates,
   `sˤː`, stress absence, vowel choices on undiacritised text). The ar donor
   pool's split membership is explicitly unrecorded
   (`METADATA_BACKFILL.md`: held_out null for ar), so even train/test status
   of these texts is worker-side information.
2. The serving generation record on the worker
   (`exp/nc1/GALLERY20261224/gen/results.json` per `METADATA_BACKFILL.md`):
   char-equality of per-row sent IPA vs this manifest's `used_ipa`, and
   whether `prompt_ipa` enters `eval_upb_native.py` conditioning at all.
3. The pinned serving bundle's config (`eval_0e369e6/upbn_e58f996` per
   `reviews/20261227_gallery_lan/entries_gen.json`): its `SegmenterConfig`
   (stress handling, sequential modifiers, feature_version) vs the training
   config — a silent normalization difference here would make identical IPA
   strings reach the encoder as different segments.
4. Reference audio through the manifest recognizer (floor): run
   zipa-small-crctc-500k on the 6 unique REF wavs. If REF PER is also
   ~0.4–0.6 with length/emphasis tokens dropped, the manifest PERs measure
   the recognizer, not the model. This is the cheapest decisive worker CPU
   job and should precede any GPU arm.

Until 1–3 are produced, statements of the form "serving IPA = training IPA"
for ar are **UNVERIFIED**, and the pack's ar rows are non-authoritative
frontend-wise (§a) regardless of acoustic findings.

## (e) Controlled LAN experiment spec (preregistration draft — needs owner/Neon review before queueing)

**Matched controls (all inference arms A–C):** checkpoint
D3b@3000-R1 = `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` sha
`ee831b2b…ed1`, weights ema (verified §0; per-row `checkpoint_label` is null
in the pack, so the queue entry must pin path+sha itself); the 6 unique
texts / 10 prompt variants of this pack; identical prompt audio (first 5.0 s)
and, where the serving path uses it, identical prompt_ipa handling; seed 11;
cfg 2.0, temperature 0.3, max_frames 375, eos_threshold −1.0,
eos_countdown 1 (pack identity generation_config). Only the target IPA
string changes between arms. Precondition: §d items 2–3 answered and the
4 stale-prompt_ipa rows either repaired or excluded by a rule written
before generation — otherwise arm differences on those rows are
uninterpretable.

- **Arm A — current IPA:** `used_ipa` verbatim per row. This is the control
  the pack already embodies (regenerate only if the serving bundle/config
  differs from the pack's; else reuse pack audio as arm A).
- **Arm B — independently corrected IPA:** a native-Arabic phonetician who
  did not author the current frontend and is blind to all generated audio
  produces corrected IPA from text + reference transcript alone (diacritising
  undiacritised texts first); disagreements with current IPA are adjudicated
  against the text, never against model output. The corrected strings,
  adjudication log, and frontend receipt (author, date, method, hashes) are
  frozen before generation. Prompt_ipa is corrected to match prompt_text in
  the same pass (confound declared: if §d.2 shows prompt_ipa unused at
  serving, this sub-change is inert and B isolates target IPA).
- **Arm C — B + explicit stress/duration encoding:** arm B strings plus
  expert-marked stress (`ˈ`) and length/gemination made explicit under the
  *existing* serving convention (vowel+`ː` long; consonant+`ː` geminate —
  no new encoding convention, since an untrained convention would test
  encoding novelty, not pronunciation). Segment identities identical to B;
  only suprasegmental/length marks differ, enumerated per row in the frozen
  manifest.
- **Arm D — targeted intervention (conditional, second stage):** only if
  A≈B≈C under the independent evaluator (§f). A short Track-S continuation
  (§f), then inference with arm-B IPA. D is not IPA-matched to A–C by
  construction (checkpoint differs); its matched control is a replay-only
  continuation (§f), so D−control isolates the ar-data intervention.

**Evaluator — independent of the manifest recognizer (binding choice):**
the manifest `recognised_*` values come from `zipa-small-crctc-500k`
via `stit.phonetics`, flagged `NOT_VALIDATED_NO_FLOOR` /
`per_valid: false`, with no reference-audio floor and demonstrated
length/emphasis token dropping on these very generations. Scoring arm B
with it would be circular twice over: (i) same-tool — a frontend
correction that adds `ː`/`ˤ` distinctions the recognizer cannot output on
*real* Arabic would score worse while sounding better (or vice versa);
(ii) uncalibrated — without a REF floor, PER differences cannot be
attributed to the model. Concrete independent options, in order:

1. **Second recognizer family, calibrated on real ar first:** a different
   architecture/tokenizer (e.g. MMS/wav2vec2-IPA or Whisper-based phoneme
   decoding) run on the 6 REF wavs + a held-out real-ar calibration set;
   per-token-class floor (emphatic recall, long-vowel recall, geminate
   recall, and twin false-alarm rates) frozen before any arm is scored.
   Arms are judged floor-relative (arm − REF on the same sites), paired.
2. **Phone-level forced alignment with a different model** (e.g. MFA with
   an Arabic acoustic model + the frozen B dictionary): duration and
   identity evidence at the specific emphatic/long/geminate sites of each
   text, independent of a CTC recognizer's token inventory.
3. **Native-speaker ABX / minimal-pair identification:** blind listeners
   identify target contrasts (s~sˤ, t~tˤ, singleton~geminate, short~long)
   in REF and arm outputs; this is the only option that directly measures
   perceptual pronunciation, and the only listening evidence that would
   supersede UNVERIFIED status. (Owner qualitative listening alone is not
   a calibrated substitute.)

Options 1+2 are the minimum pair (agreement of two independent automatic
evaluators); 3 is the confirmatory endpoint for any promotion claim.

**Falsification criteria (proposal for preregistration; thresholds to be
frozen with Neon/owner before queueing):** primary endpoint = floor-relative
token-class recall minus twin false alarm on emphatic + long-vowel +
geminate sites, paired by row/prompt. (i) Frontend hypothesis falsified if
B−A recall−FA ≤ 0 with its interval covering 0 while span/rate proxies also
do not move toward REF → IPA correction is not the bottleneck; proceed to D
consideration. (ii) Stress-encoding hypothesis falsified if C−B ≈ 0 on the
same endpoint. (iii) Any arm claiming improvement must preserve the REF
floor comparison (its outputs scored against the same frozen evaluator
calibration) and must not degrade span ratio toward exaggeration past REF
(durations are reported, never used as the primary endpoint — row 32907365
shows why). Acoustic proxies from `analyze_arabic.py` are secondary,
report-only endpoints in all arms.

**GPU-h estimates (planning estimates, UNVERIFIED):** queue precedent in
`reviews/20261227_gallery_lan/entries_gen.json` prices a 6-generation entry
at 0.05 GPU-h. Arms A–C at 10 generations each: ≤0.1 GPU-h generation per
arm, ≤0.05 GPU-h-equivalent scoring allowance; total A–C ≈ **0.3–0.5 GPU-h**
(plus CPU evaluator calibration, no GPU). Arm D: 300–500-step continuation
(see §f) ≈ 0.4–1.2 GPU-h including its replay-only control and generation —
to be re-estimated from the actual launcher's step rate before queueing,
never by editing a ceiling.

## (f) Smallest informative training intervention IF backbone-limited

Decision rule first: **a frontend-only fix suffices to test first, and no
training is justified until arm B fails under the independent evaluator.**
A−C cost ~0.3–0.5 GPU-h and cleanly separate frontend from realization;
training before that risks teaching the backbone to reproduce a wrong
frontend's vowel choices on undiacritised text.

If B (and C) still fail on emphatic/long/geminate recall−FA while REF
floors are established, the smallest informative intervention is a
**300–500-step Track-S continuation** from D3b@3000-R1 (ema parent, plain
flow-matching objective, no new loss/module per `docs/SUPERVISED_TRACK.md`):

- **Donor data:** licence-clean real ar speech (CC0/CC-BY sources with
  receipts, e.g. Common Voice / FLEURS strata already used for this panel)
  *selected by contrast coverage* — rows carrying sˤ/tˤ/ðˤ, ħ/ʕ, q, long
  vowels and consonant-geminate `ː` sites — with IPA produced by the frozen
  arm-B frontend procedure so training and serving conventions match by
  construction (this closes §d.1 for the new pool only; it does not
  retroactively certify D3b's original training IPA).
- **Retention controls:** balanced replay of the parent's non-ar languages
  at matched step count, plus a **replay-only control continuation**
  (identical steps/seed/LR/schedule, no ar donor rows) — D−control is the
  causal estimate; parent-vs-control measures continued-training drift.
- **Retention panel:** pre-registered spot checks on parent capabilities
  (e.g. the gallery it/en rows and existing twin panels) scored with the
  same frozen independent evaluator before/after; a target-contrast gain
  bought by parent regression beyond the control arm is a failed
  intervention, however large the ar gain.
- **Acceptance:** D beats both B-on-D3b and the replay-only control on the
  §e primary endpoint with twin false alarm not degraded, retention panel
  within control drift, and span/pause proxies moving toward (not past)
  REF. Any gate failure is kept and published as-is; gates are not weakened.

If even D cannot move the endpoint, the remaining hypotheses are
representation/architecture-level (compositionality track), not data-volume
— per `AGENTS.md` the problem is not to be replaced by "more languages"
or per-language fine-tuning.

## Provenance, reproducibility, unverified items

- Script: `reviews/20261228_cont/arabic/analyze_arabic.py` (numpy + librosa
  0.11, checked present). Run: `python3 reviews/20261228_cont/arabic/analyze_arabic.py`
  → `arabic_rows.json` (10 ar rows; 0 missing audio files; 1 pyin-missing
  F0 side recorded as missing, never 0). No tests were added; the script was
  smoke-run with `--limit 1` then run in full.
- NOT verified: all perceptual pronunciation claims (no listening done);
  linguistic correctness of every IPA token (needs arm-B expert); training
  IPA and serving-bundle config equivalence (§d.1–3, worker-side); prompt_ipa
  consumption at serving; GPU-h figures (planning estimates); the frozen
  gallery PDF/manifests (not regenerated, by instruction).
- Evidence classes: span/rate/pause/F0/count numbers = MEASURED under the
  stated proxy definitions; frontend-error labels for stale prompt_ipa =
  MEASURED inconsistency (acoustic effect INCONCLUSIVE); realization-error
  attribution = HYPOTHESIS pending arms A–D; segmental pronunciation quality
  = UNVERIFIED.


===== FILE 10: reviews/20261228_cont/expressive/EXPRESSIVE2.md =====
## (c) Connection to the Arabic question — shared temporal deficit vs per-language frontend errors

Observations in hand: Arabic rows compress too (stored file-duration ratio
GEN/REF median 0.695, n=10 rows, range 0.55–1.11) — directionally the same
signature as IT (§a: span ratio ≈0.6, rate up, pause total down, range compressed),
and ar prompts waste much of their <5 s window on lead silence (stored lead
≈0.9 s on several ar prompts vs 0.27–0.38 s on the IT prompts) yet IT compresses
without that waste. Two hypotheses:

- **H-shared (temporal-encoding/generation-prior deficit):** the pooled-by-training
  voice prefix (EXPRESSIVE_PATH §2) plus an AR/EOS prior that owns rate/pauses
  imposes the same compression in every language; Arabic’s content problems are
  a separate, additional issue. Predicts: same REF→GEN signature (span↓, rate↑,
  pause-total↓, range↓) in ar/it/en/pt after controlling text length and reference
  rate; signature persists under oracle IPA; prompt-order permutation is inert
  in every language (§d); errors are omission/truncation-heavy.
- **H-frontend (per-language IPA/G2P errors, ar-specific):** undiacritised ar text
  → wrong used IPA → wrong segments and wrong timing scaffolding. Predicts:
  ar excess over other languages at matched length/rate; recognised-vs-used IPA
  errors are substitution-heavy and track specific IPA mismatches; fixing the IPA
  (oracle diacritisation) repairs content *and* timing together; timing
  signature vanishes under correct IPA.

Evidence that distinguishes them (none of which is a median-F0 or duration-ratio
alone — both are confounded by reference reading rate and speaker register):

1. **Matched cross-language signature panel.** Span/rate/pause-total/range REF→GEN
   ratios for ar, it, and an en/pt canary, matched on target length and reference
   rate. H-shared: all compress similarly. H-frontend: ar is an outlier.
2. **Arabic IPA-swap cell.** Same ar text/prompt/seed/checkpoint, used IPA from
   (i) current frontend vs (ii) oracle diacritised IPA. H-frontend: PER/content
   and timing both improve under (ii). H-shared: segmental PER improves, timing
   compression persists unchanged.
3. **Fixed-Tv permutation in both languages** (§d). H-shared: order-invariance in
   ar and it. Any language showing order-sensitivity rejects the universal form.
4. **Error decomposition.** Recognised-IPA vs used-IPA edit typology + ASR
   transcript per language: omission/truncation share (temporal/EOS) vs
   substitution share (frontend/encoder). H-shared predicts omission-heavy
   everywhere; H-frontend predicts ar substitution-heavy with timing secondary.
5. **Prompt-window waste control.** Recompute signatures on prompts with small
   lead silence (IT already qualifies) — compression without waste (IT, §a)
   already weakens a purely Stage-A explanation and points at the generation
   prior shared across languages, pending cells 1–4.

Until cells 1–4 run, the Arabic timing pattern is MEASURED (compression exists)
but its cause is INCONCLUSIVE between H-shared and H-frontend; the two are not
mutually exclusive (frontend errors can coexist with a shared rate prior).

## (d) Fixed-Tv post-Mimi prefix permutation — LAN-ready experiment design

Status: DESIGN ONLY (no generation run this window). Supersedes resample-based
prompt manipulations as the primary order-sensitivity test (EXPRESSIVE_PATH
coordinator amendment 2026-12-27; PLAN §13.39). Zero DSP confounders: no
resampling, no formant shift, no Tv/window change.

### Exact manipulation

```
lat = tts.voice_latents(raw_prompt_path)          # [Tv, C], Mimi encode of [0,5s) only
perm = rng(cell_seed).permutation(Tv)             # SHUF cells; REV: perm = reversed arange
lat_perm = lat[perm].clone()                       # copy — never mutate the cached tensor
tts.generate([(used_ipa, lat_perm)], seed=s)       # per-frame speaker_proj inside stream()
```

Permute **only the temporal order of the post-Mimi voice-latent frames** (dim 0 of
`[Tv, C]`), after Mimi encode and before the per-frame `speaker_proj`. Because the
projection is row-wise linear (`upbn/train.py:211`; `batch.py:258`), permuting
before vs after projection is mathematically identical — order destruction is
exact either way. Pre-generation assertions per cell (fail closed → cell
INCONCLUSIVE): `lat_perm.shape == lat.shape` (Tv unchanged); frame multiset
identical (sort dim 0 → byte-hash equality); permutation vector + Tv + cell_seed
recorded in the cell manifest. Since `voice_latents` caches by file
(`batch.py:218-235`), the permuted tensor must be passed explicitly per cell
(copy via indexing/`clone()`), never written back to the cache.

### Matched cells (everything else frozen)

Checkpoint pinned by SHA-256 (record at instantiation; gallery identity above is
the reference configuration); used IPA copied verbatim from the row (never
re-G2P’d); raw prompt file (never a loudness-normalised playback copy);
cfg 2.0, temperature 0.3, n_steps 1, max_frames 375, eos_threshold −1.0,
eos_countdown 1, voice_sec 5.0; paired generation seeds across cells
(seed 11 + ≥4 more, ≥5 total per EXPRESSIVE_PATH amendment — the identity-cell
seed spread *is* the noise floor). Cells per (text × prompt): **ID** (identity
permutation — the code path itself is the control), **SHUF-a**, **SHUF-b**
(two permutation seeds), **REV** (time reversal). Panel: ≥6 texts (start with
the IT pv target + matched ar targets for §c cell 3; expand to 6–8 verified
items). Permutation cells need **no prompt-speaker verification** (same file
within every cell) — this unblocks them despite `prompt_speaker = null` on IT
rows, unlike the same-content cells in the Dec-27 battery spec.

### Predicted outcomes

| readout (paired by seed) | (i) order-sensitive encoding | (ii) bag-of-frames conditioning | (iii) prompt-content leakage |
|---|---|---|---|
| span / rate / pause-total vs ID | move beyond seed-noise envelope, consistently across seeds/texts | within envelope (≈ ID rerun spread) | may move, but incoherently |
| F0 median vs ID | shifts (register read from sequence) | unchanged (multiset ⇒ pooled stats identical) | unchanged or drifts with content errors |
| F0 range / contour proxies | change | unchanged | unchanged expected |
| recognised IPA PER / ASR vs target | unchanged (words intact) | unchanged | **degrades / drifts toward prompt words** |
| REV vs SHUF | REV ≠ SHUF ≠ ID (local order partially readable) | REV ≈ SHUF ≈ ID | both degrade content |

### Readouts and guards

Primary (this script’s `analyze_audio`, reused verbatim): duration, speech span,
F0 median/range/IQR (pyin **and** a YIN/stored-style cross-check — flag
octave-suspect cells like §b ar prompts, never silently pick one estimator),
rate proxy, RMS-dynamics proxy, pause count/total/max + longest-pause placement,
trailing silence. Guards, all fail-closed: **EOS guard** — generated frames +
`hit_max_frames` recorded; a cell hitting max_frames or truncating is marked,
not averaged away. **Content/retention guard** — recognised-IPA PER vs used IPA
and ASR transcript vs target per cell (calibrated instrument only; uncalibrated
→ DESCRIPTIVE, verdict INCONCLUSIVE for leakage); a fixed canary text under ID
must reproduce its baseline PER/span within noise (harness determinism). Any
guard failure → affected comparison INCONCLUSIVE (permutation effect confounded
with content/EOS change), never PASS.

### Decision / falsification rules (pre-register before the LAN run)

Define the noise envelope per text from the ≥5 ID seeds (paired |Δ| distribution
across seed pairs). **(ii) bag-of-frames is supported** only if SHUF/REV paired
|Δ| medians sit inside that envelope for span, rate, pause-total and F0 range
across seeds×texts. **(i) order-sensitivity** is claimed only if ≥2 of
{span, rate, pause-total} exceed the envelope in a consistent direction across
≥5 paired seeds and ≥6 texts with content/EOS guards clean. **(iii) leakage**
is claimed if PER/ASR content Δ exceeds its envelope under SHUF/REV with ID
clean. Mixed outcomes are reported as mixed (e.g. register order-sensitive,
rhythm bag-like) — no single headline verdict. A null result at this panel size
bounds, but does not prove universal order-invariance (report achieved envelope
widths).

### Hook point and cost

**Generation-only; no model or serving code change.** LAN driver pattern already
in-repo: load `PhonemeBatchTTS`, call `voice_latents` once per prompt, then
`generate([(ipa, lat_perm)], seed=s)` (`experiments/r9/listening/gen_baseline.py:22-24`
import/load/generate pattern; `hybrid/tts/phonemes/batch.py:211` voice_latents,
`:229` truncation, `:258` projection, `:359` generate). Equivalent harness hook:
`scripts/eval_upb_native.py:326,345` (`voice_latents` argument → `F.linear`
projection). Monkeypatch precedent for wrapping `voice_latents`:
`experiments/prosody/cfg_tomography.py:585-591`. Training twin `upbn/train.py:211`
(`assemble`) is **not** hooked — this experiment is inference-only by design;
changing training is a separate, gated decision if H-pool is confirmed.
GPU-h estimate: 6 texts × 4 cells × 5 seeds = 120 generations of ≤375 frames
(observed IT target ≈95 frames / 6.6 s), latents encoded once per prompt and
reused — ≈0.2–0.5 GPU-h including scoring reruns (estimate from frame counts and
the Dec-28 temporal audit C-1 figure of ~0.2 GPU-h for a smaller battery;
not measured on a worker this window).

## Counts and reproducibility

- Script: `reviews/20261228_cont/expressive/analyze_expressive.py` (run command in
  its docstring; also `test_expressive.py`, 6 synthetic tests).
- Run: `python3 reviews/20261228_cont/expressive/analyze_expressive.py --manifest
  ~/Downloads/UPB_diagnostics_internal_20261227/manifest.json --out
  reviews/20261228_cont/expressive/expressive_rows.json --all-langs-scope`
  → 2 IT primary rows; 8/8 IT role measurements `ok` (REF/GEN/prompt-full/prompt-5s
  ×2); scope recomputation over all 12 manifest rows (1 pyin prompt null →
  explicit missing, §b); wall time 34.9 s Mac CPU.
- Tests: `python3 -m pytest -q reviews/20261228_cont/expressive/test_expressive.py`
  → **6 passed**.

## NOT verified


===== FILE 11: reviews/20261228_cont/acquisition2/ACQ2.md =====
  RETENTION_SCREEN_PROVISIONAL + n=500 escalation); EOS
  paired-delta STOP-harm form vs parent (D3A3000 caps8
  2.26% > 2.0% — co-primary, never threshold-fudged);
  replay-protected pool mandatory for any training arm
  (never the zero-AR KAEJ1 shape). Any leg INCONCLUSIVE
  blocks promotion like FAIL (fail-closed).

## 5. Alternative contrast-dense candidates, ranked by information per GPU-h

Licence/URL fields are quoted **only** from
`docs/datasets/REGISTRY.md` entries read in this window; where a
field was not read in-repo it is labelled LICENCE-GAP, never
asserted. GPU-h figures are the labelled estimates already in
prep2/SHORTLIST2 (charged-band, not metered).

| rank | candidate | source URL (in-repo) | licence field (in-repo) | info / GPU-h rationale |
|---|---|---|---|---|
| 1 | KA-VEL2 via VE1 FLEURS `ka_ge` dev+test remainder | https://huggingface.co/datasets/google/fleurs (`google_fleurs_upstream.source_url`, REGISTRY) | `cc-by-4.0`, rev `70bb2e84…` RECORDED, commercial compatible (REGISTRY) | Decisive velar verdict on existing checkpoints at ~0.5–1.2 GPU-h generation, 0 training; frozen probes transfer unchanged (same corpus/channel as calibration) — highest decisive info per GPU-h. Remainder count BLOCKED-absent locally |
| 2 | KA-VEL2 via VE2 Common Voice `ka` (Data Collective) | https://huggingface.co/datasets/fsicoli/common_voice_22_0 (`common_voice_22_mirror.source_url`, REGISTRY — mirror locator only, not the authority) | `licence_exact cc0-1.0` **mirror card tag**; commercial `conditional`; Data Collective terms pin owed at download (REGISTRY) → LICENCE-GAP-PIN-OWED (do not assert clean CC0) | Highest supply ceiling (ends velar scarcity permanently; enables conditional training donor under its own prereg) but channel tiers owed before confirmatory readout; prep2 supply priority is VE2 first for speaker-disjointness, VE1 first for info/GPU-h |
| 3 | AM-EJ1 snapwre coronal (±velar iff A1+census) | https://huggingface.co/datasets/snapwre/amharic-speech (`snapwre_amharic_speech.source_url`, REGISTRY) | `cc-by-4.0`, rev `4861d644…` RECORDED, commercial compatible; provenance audit still required at receipt (REGISTRY) | Cross-language/host trait-generality (untrained hosts/language) no ka panel can give; CPU unblock 0 GPU-h, screen ≈2–3 GPU-h **only if** freeze+probe pass (§6) — info is real but currently unpriceable |
| 4 | X3 tˤ\|t per-context joint + U6 (kab→ar) | LICENCE-GAP-URL-UNREAD (donor on workers per prep2; no source_url read in this window) | prep2 records donor CC0 with tarball-hash gap barring **new** training pools (CPU measurement on receipted real speech unaffected — confirm scope at prereg) → field-level LICENCE-GAP | ˤ is the sole rung-(f) causal axis yet its stop host is unmeasured (pooled REJECTED); CPU tranche 0 GPU-h prices the pair-coverage question before any extension training |
| 5 | X4 yo F0 tone instrument → ig tone+k͡p | FLEURS `ig_ng` via the VE1 REGISTRY entry above (languages list includes `ig_ng`, `yo_ng`); yo speech already held (prep2) | FLEURS `cc-by-4.0` rev `70bb2e84…` as VE1 (REGISTRY); CV22 `ig` conditional per prep2 summary | Only suprasegmental axis with hull mass; one 0-GPU-h instrument decides two languages — high axis novelty, but **no** tonal claim until the instrument passes, so acquisition info is deferred |

Deferred (prep2/SHORTLIST2, unchanged): X2 Tamil ɭ joint and X1
click-type (both measurer-blocked; CPU rebuilds slot after the
X3/X4 tranches), nasal-vowel joint extension, Gujarati breathy,
Finnish/Japanese quantity, VE4 FLEURS `am_et` (dominated by
snapwre), VE5 Hausa kʼ (2 speakers + ShareAlike + invalid
floor), VE6 other Georgian (licence/availability ruled out).
No URL or licence is asserted for any deferred candidate here.

## 6. Per-candidate verdicts (single blocking item named)

| candidate | verdict | single blocking item |
|---|---|---|
| KA-VEL2 / VE1 (FLEURS dev+test) | **CONDITIONAL** | Enriched velar census after used-id subtraction + qʼ exclusion (count BLOCKED-absent locally; §2.2 item 2) |
| KA-VEL2 / VE2 (Common Voice ka) | **CONDITIONAL** | Data Collective terms pin + archive hash (LICENCE-GAP-PIN-OWED; channel tiers and yield follow the pin) |
| AM-EJ1 (snapwre, Card 2) | **DESIGN-ONLY** | A1 freeze: Q/QW phonetic value (kʼ/kʷʼ vs q/qʷ) from a published inventory + Mixed23 provenance — census (§3) is executable now and does not unblock training alone |
| X3 tˤ\|t + U6 | **CONDITIONAL** (CPU tranche) | tˤ per-context joint rebuild (initial/medial/final separate) passing REAL+codec tiers |
| X4 tone (yo instrument → ig) | **BLOCKED** (measurer) | F0-contour instrument unbuilt (H\|L .78 PARTIAL / M\|L .59 unusable today); ig training stays blocked until it passes |
| X2 ɭ joint / X1 click-type | **BLOCKED** (measurer, deferred) | Joint measurer FAIL_REAL (ɭ) / type classifier unbuilt (clicks) — CPU rebuilds owed, no LAN slot proposed this window |

No candidate is READY outright: KA-VEL2 is measurement-only and
its Stage-0 census/pin/SHAs are exactly the §2.2 worker counts;
everything training-bearing is gated behind a freeze or a
measurer pass, per AGENTS.md.

## NOT verified (explicit)

- Snapwre Q/QW/CH/KW counts, speakers and rows (pool
  BLOCKED-absent locally; script verified only on the synthetic
  fixture, parquet branch unexecuted); A1–A8 freeze items;
  inherited TH/TS/TZ/PH granularity (A8).
- KA-VEL2: clusters=20 and paired n=34 derivations from raw
  per-token dumps (dumps absent from this checkout; bootstrap
  summaries reproduce prep2 exactly, §2.1); VE1 remainder and

END OF INPUT
