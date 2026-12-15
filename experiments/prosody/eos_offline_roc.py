#!/usr/bin/env python3
"""Offline ROC evaluation of R=1-feasible EOS triggers on already-logged traces.

No model is run and nothing here imports torch: logged per-frame EOS traces are
replayed against a reference end frame and candidate stop triggers are scored.
Two input formats are supported, both normalised to a common per-item dict
(see ``normalize_item``):

* ``.npz`` files from ``cfg_tomography.py`` (one item/pass per file) with
  ``eos_cond`` / ``eos_eos`` / ``delta_eos`` / ``x_lat_step_norm`` /
  ``primary_stop_frame`` arrays (numpy is used only for this loader and is
  optional at import time);
* evaluator ``eos_traces.jsonl`` lines ``{"condition", "filename", "seed",
  "eos": [...]}`` where ``eos`` is the guided stop logit.  It is stored as
  ``eos_eos`` and aliased to ``eos_cond`` if no separate conditional trace is
  logged, because the guided trace is the only EOS signal such a line carries.

Triggers (pure, list-based; each returns the first trigger frame or ``None``):

* crossing: ``eos[t] > thr`` (strict, as in the pinned evaluator loop);
* running-median delta: ``eos[t] - median(eos[max(0, t-W):t]) > delta`` with
  window ``W`` (history strictly before ``t``; median is the usual average of
  the two middle values for an even-length history);
* energy/velocity-gated running-median delta: the median-delta condition AND
  ``x_lat_step_norm[t]`` strictly below an absolute threshold and/or below a
  quantile of the item's logged step norms, when step norms are available.
  The quantile is computed over the whole logged trace, which is legitimate
  for this offline analysis; an absolute threshold is the causal variant.
  When step norms are unavailable the gate falls back to the ungated trigger.

Scoring: an item's reference end frame is resolved from an explicit reference
mapping first, then ``speech_end_frame``, then ``primary_stop_frame`` (for
cfg=2 runs; a logged ``-1`` means "capped" and resolves to ``None``).  A
trigger is *detected* when ``|t - ref| <= tol`` (default 3 frames),
*premature* when it fires more than ``premature_frames`` (default 5) frames
early, a *miss* when it never fires; triggers after the window are *late* and
triggers 4-5 frames early are *early_off_window*.  Rates are over items with a
reference; items without one are counted, not silently dropped.
``mean_abs_timing_error`` is over detected (within-tolerance) items; the
all-triggered mean is reported alongside it.

usage:
  eos_offline_roc.py TRACE... --reference REFERENCE.json
      [--trigger all|crossing|running_median|energy_gated]
      [--thresholds=-1,-2,-3 | --threshold -1 --threshold -2]
      [--field eos_cond] [--window W] [--energy-thr X]
      [--energy-quantile Q] [--tol 3] [--premature-frames 5] [--include-items]

REFERENCE.json maps a filename (panel filename, trace-file basename, or the
item's ``filename``/``source``) to its reference end frame.  The JSON summary
is printed to stdout; the exit code is 2 when no loaded item has a reference.
"""
from __future__ import annotations

import argparse
import json
import math
import operator
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

try:
    import numpy as np
except Exception:  # numpy is optional: only the .npz loader needs it
    np = None

__all__ = [
    "DEFAULT_WINDOW",
    "DEFAULT_TOLERANCE_FRAMES",
    "DEFAULT_PREMATURE_FRAMES",
    "DEFAULT_CROSSING_THRESHOLDS",
    "DEFAULT_DELTA_THRESHOLDS",
    "TRIGGER_NAMES",
    "normalize_item",
    "parse_jsonl_lines",
    "load_jsonl",
    "load_jsonl_traces",
    "load_npz",
    "load_npz_trace",
    "load_npz_traces",
    "load_traces",
    "load_trace_file",
    "load_trace_files",
    "load_reference",
    "quantile_value",
    "trigger_crossing",
    "first_crossing",
    "trigger_running_median_delta",
    "trigger_running_median",
    "trigger_energy_gated",
    "trigger_velocity_gated",
    "make_trigger",
    "trigger_for_item",
    "reference_frame",
    "resolve_reference_frame",
    "classify_trigger",
    "evaluate_trigger",
    "sweep_evaluation",
    "roc_sweep",
    "main",
]

DEFAULT_WINDOW = 10
DEFAULT_TOLERANCE_FRAMES = 3
DEFAULT_PREMATURE_FRAMES = 5
DEFAULT_CROSSING_THRESHOLDS = (-1.0, -2.0, -3.0, -4.0, -5.0, -6.0)
DEFAULT_DELTA_THRESHOLDS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
TRIGGER_NAMES = ("crossing", "running_median", "energy_gated")

_TRIGGER_ALIASES = {
    "crossing": "crossing",
    "threshold": "crossing",
    "absolute": "crossing",
    "running_median": "running_median",
    "running_median_delta": "running_median",
    "median": "running_median",
    "median_delta": "running_median",
    "delta": "running_median",
    "energy_gated": "energy_gated",
    "energy": "energy_gated",
    "gated": "energy_gated",
    "velocity_gated": "energy_gated",
}

_DEFAULT_THRESHOLDS = {
    "crossing": DEFAULT_CROSSING_THRESHOLDS,
    "running_median": DEFAULT_DELTA_THRESHOLDS,
    "energy_gated": DEFAULT_DELTA_THRESHOLDS,
}

_TRACE_FALLBACK_KEYS = ("eos_cond", "eos_eos", "eos_guided", "eos", "eos_trace")


# ----------------------------------------------------------------------------- small pure helpers

def _as_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not float(value).is_integer():
            raise ValueError(f"{name} must be a finite integer, got {value!r}")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                raise ValueError(f"{name} must be an integer, got {value!r}") from None
            if not math.isfinite(number) or not number.is_integer():
                raise ValueError(f"{name} must be a finite integer, got {value!r}")
            return int(number)
    try:
        return int(operator.index(value))
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def _as_frame(value) -> int | None:
    """Frame index or None; negative values are the logged 'capped' sentinel."""
    if value is None:
        return None
    frame = _as_int(value, "end frame")
    return frame if frame >= 0 else None


def _validate_finite(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return number


def _as_str(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _as_float_list(values, *, what: str = "trace") -> list[float] | None:
    if values is None:
        return None
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{what} must be a sequence of numbers, got {type(values).__name__}")
    try:
        iterator = iter(values)
    except TypeError:
        raise ValueError(f"{what} must be a sequence of numbers, got {values!r}") from None
    out = []
    for i, value in enumerate(iterator):
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            raise ValueError(f"{what}[{i}] must be a number, got {value!r}") from None
    return out


def _first_present(raw: Mapping, keys: Sequence[str]):
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return None


def quantile_value(values, q: float = 0.5) -> float | None:
    """Linear-interpolation quantile of the finite values (pure); None if none are finite."""
    q = _validate_finite(q, "quantile")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must lie in [0, 1], got {q!r}")
    finite = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not finite:
        return None
    if len(finite) == 1:
        return finite[0]
    position = q * (len(finite) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return finite[low]
    fraction = position - low
    return finite[low] + fraction * (finite[high] - finite[low])


def _item_trace(item, field: str | None = "eos_cond") -> list[float]:
    """Trace list for an item dict (with fallbacks) or a plain sequence (pure)."""
    if isinstance(item, Mapping):
        candidates: list[str] = []
        for key in (field, *_TRACE_FALLBACK_KEYS):
            if key and key not in candidates:
                candidates.append(str(key))
        for key in candidates:
            if key in item and item[key] is not None:
                return _as_float_list(item[key], what=key) or []
        return []
    if isinstance(item, (str, bytes)):
        raise ValueError("a trace must be a sequence of numbers, not text")
    return _as_float_list(item, what="trace") or []


def _coerce_trace(trace, field: str | None = "eos_cond") -> list[float]:
    return _item_trace(trace, field)


# ----------------------------------------------------------------------------- normalisation / loading

def normalize_item(raw: Mapping, *, source=None) -> dict:
    """Normalise one raw trace record (jsonl row or npz dict) to the common schema (pure).

    Keys: ``eos_cond``, ``eos_uncond``, ``eos_eos``, ``eos_guided`` (alias of
    ``eos_eos``), ``delta_eos`` (None when not logged and not computable),
    ``x_lat_step_norm``, ``primary_stop_frame``, ``speech_end_frame``,
    ``filename``, ``source``, ``condition``, ``seed``, ``pass_name``.
    A lone guided ``eos`` list fills both ``eos_eos`` and ``eos_cond`` (alias).
    Length-mismatched cond/uncond/delta/step-norm arrays are rejected.
    """
    if not isinstance(raw, Mapping):
        raise TypeError(f"a trace record must be a mapping, got {type(raw).__name__}")

    cond = _as_float_list(_first_present(raw, ("eos_cond",)), what="eos_cond")
    eos_eos = _as_float_list(
        _first_present(raw, ("eos_eos", "eos_guided", "eos", "eos_trace")), what="eos_eos")
    uncond = _as_float_list(_first_present(raw, ("eos_uncond",)), what="eos_uncond")

    delta = _as_float_list(_first_present(raw, ("delta_eos",)), what="delta_eos")
    if delta is None and cond is not None and uncond is not None:
        if len(cond) != len(uncond):
            raise ValueError(f"eos_cond/eos_uncond length mismatch: {len(cond)} vs {len(uncond)}")
        delta = [c - u for c, u in zip(cond, uncond)]

    if cond is None and eos_eos is not None:
        cond = list(eos_eos)
    if eos_eos is None and cond is not None:
        eos_eos = list(cond)
    if cond is None:
        cond = []
    if eos_eos is None:
        eos_eos = []

    if delta is not None and cond and len(delta) != len(cond):
        raise ValueError(f"delta_eos length {len(delta)} does not match eos_cond length {len(cond)}")

    step_norm = _as_float_list(
        _first_present(raw, ("x_lat_step_norm", "x_lat_step", "step_norm", "velocity_norm")),
        what="x_lat_step_norm")
    if step_norm is not None and cond and len(step_norm) != len(cond):
        raise ValueError(
            f"x_lat_step_norm length {len(step_norm)} does not match trace length {len(cond)}")

    seed_raw = raw.get("seed")
    seed = None if seed_raw is None else _as_int(seed_raw, "seed")

    return {
        "eos_cond": cond,
        "eos_uncond": uncond,
        "eos_eos": eos_eos,
        "eos_guided": list(eos_eos),
        "delta_eos": delta,
        "x_lat_step_norm": step_norm,
        "primary_stop_frame": _as_frame(
            _first_present(raw, ("primary_stop_frame", "primary_stop"))),
        "speech_end_frame": _as_frame(_first_present(
            raw, ("speech_end_frame", "speech_end", "end_frame", "reference_end_frame",
                  "reference_frame"))),
        "filename": _as_str(_first_present(raw, ("filename", "item", "name", "file"))),
        "source": _as_str(source if source is not None else raw.get("source")),
        "condition": _as_str(raw.get("condition")),
        "seed": seed,
        "pass_name": _as_str(_first_present(raw, ("pass_name", "pass"))),
    }


def parse_jsonl_lines(lines: Iterable[str], *, source=None) -> list[dict]:
    """Parse evaluator-style jsonl lines into normalised items (pure, stdlib only)."""
    items = []
    for lineno, line in enumerate(lines, 1):
        if not str(line).strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source or '<jsonl>'}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(row, Mapping):
            raise ValueError(f"{source or '<jsonl>'}:{lineno}: expected a JSON object per line")
        items.append(normalize_item(row, source=source))
    return items


def load_jsonl(path) -> list[dict]:
    """Load an evaluator ``eos_traces.jsonl`` (or compatible jsonl) file."""
    path = Path(path)
    return parse_jsonl_lines(path.read_text(encoding="utf-8").splitlines(), source=str(path))


load_jsonl_traces = load_jsonl


_NPZ_KEYS = (
    "eos_cond", "eos_uncond", "eos_eos", "eos_guided", "delta_eos",
    "x_lat_step_norm", "primary_stop_frame", "speech_end_frame",
    "filename", "pass_name", "condition", "seed",
)


def load_npz(path) -> dict:
    """Load one cfg_tomography ``.npz`` item into the common schema (numpy required).

    Only the EOS trace / metadata keys are read; large arrays such as ``lat``
    are never materialised.
    """
    if np is None:
        raise ImportError("numpy is required to load .npz traces but is not available")
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as archive:
            raw = {}
            for key in _NPZ_KEYS:
                if key in archive.files:
                    array = archive[key]
                    raw[key] = array.item() if array.ndim == 0 else array.tolist()
    except Exception as exc:
        raise ValueError(f"cannot load npz trace {path}: {exc}") from exc
    if raw.get("filename") is None:
        raw["filename"] = path.name
    return normalize_item(raw, source=str(path))


load_npz_trace = load_npz


def load_npz_traces(path) -> list[dict]:
    return [load_npz(path)]


def _load_json(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if isinstance(data, list):
        rows = data
    elif isinstance(data, Mapping):
        rows = data.get("traces", data.get("items", [data]))
        if not isinstance(rows, list):
            raise ValueError(f"{path}: 'traces'/'items' must be a list")
    else:
        raise ValueError(f"{path}: expected a JSON object or list of trace records")
    return [normalize_item(row, source=str(path)) for row in rows]


def _directory_trace_files(directory: Path) -> list[Path]:
    files = sorted(
        [*directory.glob("*.npz"), *directory.glob("*.jsonl")],
        key=lambda p: (p.name, str(p)))
    if not files:
        raise ValueError(f"no .npz/.jsonl trace files in directory {directory}")
    return files


def load_traces(path) -> list[dict]:
    """Load traces from a ``.npz``, ``.jsonl`` or ``.json`` file, or a directory of them."""
    path = Path(path)
    if path.is_dir():
        items: list[dict] = []
        for file in _directory_trace_files(path):
            items.extend(load_traces(file))
        return items
    if not path.exists():
        raise FileNotFoundError(f"trace file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return load_npz_traces(path)
    if suffix == ".jsonl":
        return load_jsonl(path)
    if suffix == ".json":
        return _load_json(path)
    raise ValueError(f"unsupported trace file {path}: expected .npz, .jsonl or .json")


load_trace_file = load_traces


def load_trace_files(paths: Iterable) -> list[dict]:
    items: list[dict] = []
    for path in paths:
        items.extend(load_traces(path))
    return items


def load_reference(path) -> dict:
    """Load a reference JSON object mapping filename -> end frame."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: reference JSON must map filename -> end frame")
    return {str(key): value for key, value in data.items()}


# ----------------------------------------------------------------------------- triggers

def trigger_crossing(trace, thr: float = -1.0) -> int | None:
    """First frame with ``eos[t] > thr`` (Appendix: strict >, as pinned), or None (pure)."""
    threshold = _validate_finite(thr, "thr")
    for i, value in enumerate(_coerce_trace(trace)):
        if math.isfinite(value) and value > threshold:
            return i
    return None


first_crossing = trigger_crossing
crossing_trigger = trigger_crossing


def _validate_window(window, min_history) -> tuple[int, int]:
    width = _as_int(window, "window")
    if width < 1:
        raise ValueError(f"window must be >= 1, got {width}")
    history = _as_int(min_history, "min_history")
    if history < 1:
        raise ValueError(f"min_history must be >= 1, got {history}")
    return width, history


def _running_median_scan(seq, delta, window, min_history, gate_values=None, gate_thresholds=()):
    for t, value in enumerate(seq):
        if not math.isfinite(value):
            continue
        history = [v for v in seq[max(0, t - window):t] if math.isfinite(v)]
        if len(history) < min_history:
            continue
        if value - statistics.median(history) <= delta:
            continue
        if gate_values is not None and gate_thresholds:
            gate_value = gate_values[t]
            if not math.isfinite(gate_value) or any(
                    gate_value >= limit for limit in gate_thresholds):
                continue
        return t
    return None


def trigger_running_median_delta(trace, delta: float = 3.0, window: int = DEFAULT_WINDOW,
                                 *, min_history: int = 1, field: str | None = "eos_cond") -> int | None:
    """First t with ``eos[t] - median(eos[max(0,t-W):t]) > delta``, or None (pure).

    Non-finite history values are excluded from the median; a non-finite
    ``eos[t]`` never triggers.  ``field`` is used only when ``trace`` is an
    item dict instead of a plain sequence.
    """
    delta_value = _validate_finite(delta, "delta")
    width, history_min = _validate_window(window, min_history)
    seq = _coerce_trace(trace, field)
    return _running_median_scan(seq, delta_value, width, history_min)


trigger_running_median = trigger_running_median_delta
running_median_trigger = trigger_running_median_delta


def trigger_energy_gated(trace, x_lat_step_norm=None, delta: float = 3.0,
                         window: int = DEFAULT_WINDOW, *, energy_thr: float | None = None,
                         energy_quantile: float | None = None, min_history: int = 1,
                         field: str | None = "eos_cond") -> int | None:
    """Running-median trigger additionally gated on latent step velocity (pure).

    A frame can fire only when ``x_lat_step_norm[t]`` is strictly below
    ``energy_thr`` (if given) AND strictly below the ``energy_quantile``
    quantile of the item's finite step norms (if given).  If neither gate
    parameter is given, the median-step-norm (quantile 0.5) gate is used.
    When step norms are unavailable (None) the gate is inactive and the
    ungated running-median trigger applies; a length mismatch is an error.
    """
    delta_value = _validate_finite(delta, "delta")
    width, history_min = _validate_window(window, min_history)
    seq = _coerce_trace(trace, field)

    norms_source = x_lat_step_norm
    if norms_source is None and isinstance(trace, Mapping):
        norms_source = _first_present(
            trace, ("x_lat_step_norm", "x_lat_step", "step_norm", "velocity_norm"))
    norms = _as_float_list(norms_source, what="x_lat_step_norm") if norms_source is not None else None

    gate_thresholds: list[float] = []
    if norms is not None:
        if len(norms) != len(seq):
            raise ValueError(
                f"x_lat_step_norm length {len(norms)} does not match trace length {len(seq)}")
        if energy_thr is not None:
            gate_thresholds.append(_validate_finite(energy_thr, "energy_thr"))
        if energy_quantile is not None:
            limit = quantile_value(norms, _validate_finite(energy_quantile, "energy_quantile"))
            if limit is not None:
                gate_thresholds.append(limit)
        if not gate_thresholds:
            limit = quantile_value(norms, 0.5)
            if limit is not None:
                gate_thresholds.append(limit)
    return _running_median_scan(seq, delta_value, width, history_min,
                                gate_values=norms, gate_thresholds=tuple(gate_thresholds))


trigger_velocity_gated = trigger_energy_gated
energy_gated_trigger = trigger_energy_gated


# ----------------------------------------------------------------------------- trigger factory

def normalize_trigger_name(name) -> str:
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _TRIGGER_ALIASES:
        raise ValueError(
            f"unknown trigger {name!r}; known: {sorted(set(_TRIGGER_ALIASES.values()))}")
    return _TRIGGER_ALIASES[key]


def make_trigger(trigger: str, threshold=None, *, field: str = "eos_cond",
                 window: int = DEFAULT_WINDOW, energy_thr: float | None = None,
                 energy_quantile: float | None = None) -> Callable[[dict], int | None]:
    """Build an item->frame callable for a named trigger (threshold = thr or delta)."""
    name = normalize_trigger_name(trigger)
    if threshold is None:
        threshold = _DEFAULT_THRESHOLDS[name][0]
    value = _validate_finite(threshold, "threshold")
    width = _as_int(window, "window")
    if width < 1:
        raise ValueError(f"window must be >= 1, got {width}")

    def _trigger(item) -> int | None:
        seq = _item_trace(item, field)
        if name == "crossing":
            return trigger_crossing(seq, value)
        norms = item.get("x_lat_step_norm") if isinstance(item, Mapping) else None
        if name == "running_median":
            return trigger_running_median_delta(seq, value, width)
        return trigger_energy_gated(seq, norms, value, width,
                                    energy_thr=energy_thr, energy_quantile=energy_quantile)

    _trigger.trigger_name = name  # type: ignore[attr-defined]
    _trigger.threshold = value  # type: ignore[attr-defined]
    _trigger.field = field  # type: ignore[attr-defined]
    _trigger.__name__ = f"trigger_{name}"
    return _trigger


def trigger_for_item(item, trigger: str = "crossing", threshold=None, **kwargs) -> int | None:
    """Convenience: build the named trigger and apply it to one item."""
    return make_trigger(trigger, threshold, **kwargs)(item)


# ----------------------------------------------------------------------------- reference / scoring

def _frame_from_reference_value(value) -> int | None:
    if isinstance(value, Mapping):
        for key in ("speech_end_frame", "primary_stop_frame", "end_frame",
                    "reference_end_frame", "reference_frame", "frame", "value"):
            if key in value and value[key] is not None:
                return _frame_from_reference_value(value[key])
        return None
    return _as_frame(value)


def _reference_override(item, references: Mapping) -> tuple[bool, object]:
    if not isinstance(item, Mapping):
        return False, None
    candidates: list[str] = []
    for key in ("filename", "name", "item", "source"):
        text = _as_str(item.get(key))
        if not text:
            continue
        for candidate in (text, Path(text).name):
            if candidate and candidate not in candidates:
                candidates.append(candidate)
    for candidate in candidates:
        if candidate in references:
            return True, references[candidate]
    return False, None


def reference_frame(item, references: Mapping | None = None, *, field: str | None = None) -> int | None:
    """Reference end frame for an item (pure).

    Priority: explicit ``references`` mapping (exact then basename of the
    item's filename/source), then ``field`` if given, then
    ``speech_end_frame``, then ``primary_stop_frame``.  Negative logged
    values (the -1 capped sentinel) resolve to None.
    """
    if references is not None:
        found, value = _reference_override(item, references)
        if found:
            return _frame_from_reference_value(value)
    if not isinstance(item, Mapping):
        return None
    if field is not None:
        return _as_frame(item.get(field))
    for key in ("speech_end_frame", "primary_stop_frame"):
        frame = _as_frame(item.get(key))
        if frame is not None:
            return frame
    return None


resolve_reference_frame = reference_frame
get_reference_frame = reference_frame


def classify_trigger(trigger_frame, reference, *, tol: int = DEFAULT_TOLERANCE_FRAMES,
                     premature_frames: int = DEFAULT_PREMATURE_FRAMES) -> str:
    """Category of one trigger: detected|premature|miss|late|early_off_window (pure)."""
    tolerance = _as_int(tol, "tol")
    premature = _as_int(premature_frames, "premature_frames")
    if tolerance < 0:
        raise ValueError(f"tol must be >= 0, got {tolerance}")
    if premature < tolerance:
        raise ValueError(f"premature_frames ({premature}) must be >= tol ({tolerance})")
    ref = _as_frame(reference)
    if ref is None:
        raise ValueError(f"reference end frame must be a non-negative integer, got {reference!r}")
    if trigger_frame is None:
        return "miss"
    frame = _as_int(trigger_frame, "trigger frame")
    if frame < 0:
        raise ValueError(f"trigger frame must be >= 0, got {frame}")
    if frame < ref - premature:
        return "premature"
    if abs(frame - ref) <= tolerance:
        return "detected"
    if frame > ref + tolerance:
        return "late"
    return "early_off_window"


def _validate_trigger_frame(value) -> int | None:
    if value is None:
        return None
    frame = _as_int(value, "trigger frame")
    if frame < 0:
        raise ValueError(f"trigger frame must be >= 0, got {frame}")
    return frame


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def evaluate_trigger(items, trigger_fn, *, threshold=None, field: str = "eos_cond",
                     window: int = DEFAULT_WINDOW, energy_thr: float | None = None,
                     energy_quantile: float | None = None, references: Mapping | None = None,
                     reference_field: str | None = None,
                     tol: int = DEFAULT_TOLERANCE_FRAMES,
                     premature_frames: int = DEFAULT_PREMATURE_FRAMES,
                     include_items: bool = True) -> dict:
    """Score one trigger over items with a resolvable reference (deterministic, pure).

    ``trigger_fn`` is an item->frame callable, or a trigger name (then
    ``threshold``/``field``/``window``/energy parameters build it).  Items
    without a reference are excluded from the rates and counted in
    ``n_without_reference``.  Rates are None when no item has a reference.
    """
    tolerance = _as_int(tol, "tol")
    premature = _as_int(premature_frames, "premature_frames")
    if tolerance < 0:
        raise ValueError(f"tol must be >= 0, got {tolerance}")
    if premature < tolerance:
        raise ValueError(f"premature_frames ({premature}) must be >= tol ({tolerance})")

    if isinstance(items, Mapping):
        item_list = [items]
    elif isinstance(items, (str, bytes, Path)):
        raise TypeError("items must be an iterable of trace item dicts, not a path/text")
    else:
        try:
            item_list = list(items)
        except TypeError:
            raise TypeError("items must be an iterable of trace item dicts") from None

    trigger_name = None
    reported_threshold = threshold
    reported_field = field
    if isinstance(trigger_fn, str):
        fn = make_trigger(trigger_fn, threshold, field=field, window=window,
                          energy_thr=energy_thr, energy_quantile=energy_quantile)
        trigger_name = fn.trigger_name  # type: ignore[attr-defined]
        reported_threshold = fn.threshold  # type: ignore[attr-defined]
        reported_field = fn.field  # type: ignore[attr-defined]
    elif callable(trigger_fn):
        fn = trigger_fn
        trigger_name = getattr(trigger_fn, "trigger_name", None) or getattr(
            trigger_fn, "__name__", "callable")
        if reported_threshold is None:
            reported_threshold = getattr(trigger_fn, "threshold", None)
        reported_field = getattr(trigger_fn, "field", field)
    else:
        raise TypeError("trigger_fn must be a callable or a trigger name")

    counts = {"detected": 0, "premature": 0, "miss": 0, "late": 0, "early_off_window": 0}
    detected_errors: list[int] = []
    detected_signed: list[int] = []
    triggered_errors: list[int] = []
    per_item: list[dict] = []
    n_with_reference = 0
    n_without_reference = 0

    for index, item in enumerate(item_list):
        ref = reference_frame(item, references, field=reference_field)
        filename = _as_str(item.get("filename")) if isinstance(item, Mapping) else None
        source = _as_str(item.get("source")) if isinstance(item, Mapping) else None
        identifier = filename or source or f"item_{index}"
        if ref is None:
            n_without_reference += 1
            if include_items:
                per_item.append({
                    "index": index, "item": identifier, "filename": filename,
                    "source": source, "reference_frame": None, "trigger_frame": None,
                    "timing_error": None, "category": "no_reference",
                })
            continue
        n_with_reference += 1
        frame = _validate_trigger_frame(fn(item))
        category = classify_trigger(frame, ref, tol=tolerance, premature_frames=premature)
        counts[category] += 1
        error = None if frame is None else frame - ref
        if error is not None:
            triggered_errors.append(abs(error))
        if category == "detected" and error is not None:
            detected_errors.append(abs(error))
            detected_signed.append(error)
        if include_items:
            per_item.append({
                "index": index, "item": identifier, "filename": filename,
                "source": source, "reference_frame": ref, "trigger_frame": frame,
                "timing_error": error, "category": category,
            })

    summary = {
        "trigger": trigger_name,
        "threshold": reported_threshold,
        "field": reported_field,
        "n": n_with_reference,
        "n_items": len(item_list),
        "n_without_reference": n_without_reference,
        "n_detected": counts["detected"],
        "detection_rate": _rate(counts["detected"], n_with_reference),
        "n_premature": counts["premature"],
        "premature_stop_rate": _rate(counts["premature"], n_with_reference),
        "n_miss": counts["miss"],
        "miss_rate": _rate(counts["miss"], n_with_reference),
        "n_late": counts["late"],
        "late_rate": _rate(counts["late"], n_with_reference),
        "n_early_off_window": counts["early_off_window"],
        "early_off_window_rate": _rate(counts["early_off_window"], n_with_reference),
        "mean_abs_timing_error": (
            sum(detected_errors) / len(detected_errors) if detected_errors else None),
        "mean_abs_timing_error_all_triggered": (
            sum(triggered_errors) / len(triggered_errors) if triggered_errors else None),
        "mean_signed_error_detected": (
            sum(detected_signed) / len(detected_signed) if detected_signed else None),
        "tolerance_frames": tolerance,
        "premature_frames": premature,
    }
    if include_items:
        summary["per_item"] = per_item
    return summary


def _threshold_tuple_for(name: str, thresholds) -> tuple[float, ...]:
    if isinstance(thresholds, Mapping):
        if name in thresholds:
            value = thresholds[name]
        elif "default" in thresholds:
            value = thresholds["default"]
        else:
            return _DEFAULT_THRESHOLDS[name]
    else:
        value = thresholds
    if value is None:
        return _DEFAULT_THRESHOLDS[name]
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        numbers = tuple(_validate_finite(part, "threshold") for part in parts)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numbers = (_validate_finite(value, "threshold"),)
    else:
        try:
            numbers = tuple(_validate_finite(v, "threshold") for v in value)
        except TypeError:
            raise ValueError(f"thresholds for {name} must be a number or iterable of numbers") from None
    if not numbers:
        raise ValueError(f"no thresholds given for trigger {name}")
    return numbers


def sweep_evaluation(items, *, triggers=None, thresholds=None, field: str = "eos_cond",
                     window: int = DEFAULT_WINDOW, energy_thr: float | None = None,
                     energy_quantile: float | None = None,
                     references: Mapping | None = None, reference_field: str | None = None,
                     tol: int = DEFAULT_TOLERANCE_FRAMES,
                     premature_frames: int = DEFAULT_PREMATURE_FRAMES,
                     include_items: bool = False) -> list[dict]:
    """Sweep thresholds per trigger and return one summary row per (trigger, threshold).

    ``thresholds`` is None (per-trigger defaults), a number, an iterable of
    numbers, or a mapping trigger-name -> number/iterable (``"default"``
    applies to all).  Input order is preserved; there is no randomness.
    """
    if triggers is None:
        names = list(TRIGGER_NAMES)
    elif isinstance(triggers, str):
        names = [normalize_trigger_name(triggers)]
    else:
        names = []
        for trigger in triggers:
            name = normalize_trigger_name(trigger)
            if name not in names:
                names.append(name)
    if not names:
        raise ValueError("no triggers given")
    width = _as_int(window, "window")
    if width < 1:
        raise ValueError(f"window must be >= 1, got {width}")

    rows: list[dict] = []
    for name in names:
        for threshold in _threshold_tuple_for(name, thresholds):
            row = evaluate_trigger(
                items, name, threshold=threshold, field=field, window=width,
                energy_thr=energy_thr, energy_quantile=energy_quantile,
                references=references, reference_field=reference_field,
                tol=tol, premature_frames=premature_frames, include_items=include_items)
            row["window"] = width if name != "crossing" else None
            if name == "energy_gated":
                row["energy_thr"] = energy_thr
                row["energy_quantile"] = (
                    energy_quantile if (energy_thr is not None or energy_quantile is not None)
                    else 0.5)
            rows.append(row)
    return rows


roc_sweep = sweep_evaluation
evaluate_sweep = sweep_evaluation


# ----------------------------------------------------------------------------- CLI

def _parse_thresholds_arg(text: str) -> list[float]:
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("thresholds must be a comma-separated list of numbers")
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid threshold list {text!r}") from None
    if not all(math.isfinite(v) for v in values):
        raise argparse.ArgumentTypeError("thresholds must be finite numbers")
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline ROC evaluation of EOS triggers on logged traces (no model run).")
    parser.add_argument("traces", nargs="+", metavar="TRACE",
                        help=".npz / eos_traces.jsonl / .json trace files, or directories of them")
    parser.add_argument("--reference", type=Path, default=None,
                        help="JSON object mapping filename -> reference end frame")
    parser.add_argument("--trigger", default="all",
                        choices=("all", *TRIGGER_NAMES),
                        help="trigger to sweep (default: all three)")
    parser.add_argument("--thresholds", type=_parse_thresholds_arg, default=None,
                        metavar="LIST",
                        help="comma-separated thresholds (use --thresholds=-1,-2 for negatives)")
    parser.add_argument("--threshold", type=float, action="append", dest="threshold_list",
                        default=None, metavar="X", help="single threshold; repeatable")
    parser.add_argument("--field", default="eos_cond",
                        help="trace field the triggers read (default: eos_cond, with fallbacks)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help=f"running-median history window in frames (default: {DEFAULT_WINDOW})")
    parser.add_argument("--energy-thr", type=float, default=None,
                        help="absolute x_lat_step_norm ceiling for the energy-gated trigger")
    parser.add_argument("--energy-quantile", type=float, default=None,
                        help="step-norm quantile gate for the energy-gated trigger (default gate: 0.5)")
    parser.add_argument("--tol", type=int, default=DEFAULT_TOLERANCE_FRAMES,
                        help=f"detection tolerance in frames (default: {DEFAULT_TOLERANCE_FRAMES})")
    parser.add_argument("--premature-frames", type=int, default=DEFAULT_PREMATURE_FRAMES,
                        help=f"frames early beyond which a stop is premature (default: {DEFAULT_PREMATURE_FRAMES})")
    parser.add_argument("--include-items", action="store_true",
                        help="embed per-item trigger/category rows in the JSON output")
    args = parser.parse_args(argv)

    if args.window < 1:
        parser.error("--window must be >= 1")
    if args.tol < 0:
        parser.error("--tol must be >= 0")
    if args.premature_frames < args.tol:
        parser.error("--premature-frames must be >= --tol")
    if args.energy_quantile is not None and not 0.0 <= args.energy_quantile <= 1.0:
        parser.error("--energy-quantile must lie in [0, 1]")
    extra = args.threshold_list or []
    if not all(math.isfinite(v) for v in extra):
        parser.error("--threshold values must be finite")

    thresholds = None
    if args.thresholds is not None or extra:
        thresholds = list(args.thresholds or []) + list(extra)

    try:
        items = load_trace_files(args.traces)
        references = load_reference(args.reference) if args.reference is not None else None
        triggers = TRIGGER_NAMES if args.trigger == "all" else (args.trigger,)
        rows = sweep_evaluation(
            items, triggers=triggers, thresholds=thresholds, field=args.field,
            window=args.window, energy_thr=args.energy_thr,
            energy_quantile=args.energy_quantile, references=references,
            tol=args.tol, premature_frames=args.premature_frames,
            include_items=args.include_items)
    except (OSError, ValueError, TypeError, ImportError) as exc:
        raise SystemExit(f"eos_offline_roc: {exc}") from exc

    n_with_reference = rows[0]["n"] if rows else 0
    summary = {
        "schema": "upb-eos-offline-roc/1",
        "n_items": len(items),
        "n_with_reference": n_with_reference,
        "n_without_reference": len(items) - n_with_reference,
        "traces": [str(p) for p in args.traces],
        "reference": str(args.reference) if args.reference is not None else None,
        "field": args.field,
        "window": args.window,
        "tolerance_frames": args.tol,
        "premature_frames": args.premature_frames,
        "results": rows,
    }
    print(json.dumps(summary, indent=2))
    if n_with_reference == 0:
        print("eos_offline_roc: warning: no loaded item has a reference end frame; "
              "all rates are null", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
