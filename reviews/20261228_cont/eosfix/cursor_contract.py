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
    vw_text_mass: np.ndarray        # (w*||v||) region shares; NaN if no value_norms
    vw_bos_mass: np.ndarray         # sinks have large w, tiny ||v||: raw
    vw_voice_mass: np.ndarray       # masses alone misclassify parked heads
    vw_history_mass: np.ndarray     # (Neon round-3)
    mass_position0: np.ndarray
    mass_last_text_segment: np.ndarray  # content segment, NOT a sentinel
    com_text_renorm: np.ndarray       # plain w, text slice renormalised
    com_text_value_weighted: np.ndarray  # w*||v||, text slice renormalised
    com_absolute: np.ndarray          # plain w over all KV positions 0..kv-1
    com_absolute_value_weighted: np.ndarray
    low_text_mass: np.ndarray         # raw_text_mass < threshold
    history: int
    kv_len: int


def _select_row0(a: np.ndarray, row: int, assume_row0: bool = False) -> np.ndarray:
    if row != 0:
        raise LayoutError(
            "cursor is row-0-only under CFG (row 1 is unconditional: "
            "pads+bos, no voice/text keys); refusing row=%r" % (row,))
    if a.ndim == 3:
        if not assume_row0:
            raise LayoutError(
                "3D [L,H,KV] input: pass assume_row0=True only if the "
                "caller sliced row 0 themselves (under CFG a sliced "
                "row 1 would otherwise pass silently)")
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
                   low_text_mass_threshold: float = 1e-3,
                   assume_row0: bool = False) -> StepSummary:
    """Summarise one decode step's newest-query attention.

    attn: [L,H,KV] (already row 0) or [R,L,H,KV] (row 0 selected).
    value_norms: ||v_j|| per KV position, [L,H,KV] or [R,L,H,KV], optional.
    Rows must be finite, non-negative, and sum to 1 within row_sum_tol,
    otherwise raw sink-inclusive masses would be meaningless.
    """
    a = np.asarray(attn, dtype=np.float64)
    a = _select_row0(a, row, assume_row0)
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
        v = _select_row0(np.asarray(value_norms, dtype=np.float64), row, assume_row0)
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
        wv = a * v
        com_text_v = _com(text_w * v[:, :, ts:te],
                          np.arange(layout.n_seg, dtype=np.float64))
        com_abs_v = _com(wv, np.arange(kv_len, dtype=np.float64))
        vw_tot = wv.sum(axis=-1)
        def _share(region):
            s = wv[:, :, region].sum(axis=-1) if region.start != region.stop else np.zeros_like(vw_tot)
            out = np.full(vw_tot.shape, np.nan, dtype=np.float64)
            np.divide(s, vw_tot, out=out, where=vw_tot > 0)
            return out
        vw_text = _share(slice(ts, te))
        vw_bos = _share(slice(0, layout.n_b))
        vw_voice = _share(slice(layout.n_b, ts))
        vw_hist = _share(slice(te, kv_len))
    else:
        com_text_v = nan_lh.copy()
        com_abs_v = nan_lh.copy()
        vw_text = vw_bos = vw_voice = vw_hist = nan_lh.copy()
    return StepSummary(
        text_slice_raw=text_w,
        raw_text_mass=text_mass,
        raw_bos_mass=a[:, :, :layout.n_b].sum(axis=-1) if layout.n_b else np.zeros_like(text_mass),
        raw_voice_mass=a[:, :, layout.n_b:ts].sum(axis=-1) if layout.n_v else np.zeros_like(text_mass),
        raw_history_mass=a[:, :, te:].sum(axis=-1),
        vw_text_mass=vw_text, vw_bos_mass=vw_bos,
        vw_voice_mass=vw_voice, vw_history_mass=vw_hist,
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
    vw_text_mass: np.ndarray
    vw_bos_mass: np.ndarray
    vw_voice_mass: np.ndarray
    vw_history_mass: np.ndarray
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
                     low_text_mass_threshold: float = 1e-3,
                     assume_row0: bool = False) -> FramesSummary:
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
            low_text_mass_threshold=low_text_mass_threshold,
            assume_row0=assume_row0, **kw))
    stack = lambda name: np.stack([getattr(s, name) for s in out], axis=0)
    return FramesSummary(
        layout=layout,
        histories=tuple(s.history for s in out),
        kv_lens=tuple(s.kv_len for s in out),
        text_slice_raw=stack("text_slice_raw"),
        raw_text_mass=stack("raw_text_mass"), raw_bos_mass=stack("raw_bos_mass"),
        raw_voice_mass=stack("raw_voice_mass"),
        raw_history_mass=stack("raw_history_mass"),
        vw_text_mass=stack("vw_text_mass"), vw_bos_mass=stack("vw_bos_mass"),
        vw_voice_mass=stack("vw_voice_mass"), vw_history_mass=stack("vw_history_mass"),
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
