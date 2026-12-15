#!/usr/bin/env python3
"""Weight-space diagnostics for checkpoints (Neon Q3/Q5; zero training).

Purpose
-------
Compare checkpoints in weight space to localise where acquisition
(0 -> 500 steps) and degradation (500 -> 4k steps) live, and whether the
task vectors of two capabilities (checkpoint - parent) are mergeable.
This module only reports numbers. It makes no capability verdict: any
interpretation / acceptance criterion lives in the calling experiment's
pre-registration, not here.

Pure core (numpy only, importable without torch)
-------------------------------------------------
All core functions take plain ``dict[str, numpy.ndarray]`` state dicts.

* ``group_deltas(base, other)``: per-tensor and per-group statistics.
  A tensor's *group* is the prefix before the first ``'.'`` (a key with
  no dot is its own group). Per compared tensor: L2 norm of the delta,
  relative norm ``||delta|| / ||base||``, and ``cosine(base, other)``.
  Group aggregates are the same quantities over the concatenation of
  the group's *compared* tensors (sqrt of summed squares / summed dots).

  Structural differences are reported, never silently dropped:
  ``only_in_base`` / ``only_in_other`` (key present on one side only) and
  ``shape_mismatch`` (key present on both, different shapes -- e.g. a
  vocabulary that grew when a language was added). Those tensors are
  excluded from every compared aggregate, and the per-group /
  overall aggregates use the compared subset for *both* sides, so a
  relative norm never mixes subsets. If nothing is comparable the
  function fails closed (``ValueError``) instead of returning zeros.

  A relative norm or cosine whose denominator is zero is ``None``
  (JSON ``null``): undefined, not zero. A zero base tensor that moved
  has relative norm ``None`` and appears in no top-by-relative list.

* ``make_task_vector(parent, other)`` / alias ``task_vector``: the
  delta dict ``other - parent`` over compared tensors only (same
  exclusion rules as above; audit the exclusions with
  ``group_deltas(parent, other)``).

* ``task_vector_cosines(vectors)``: caller-prepared task vectors in,
  pairwise cosine similarity per group (and overall) out. Cosine is
  ``None`` when either side has norm 0 on the compared subset.

* ``merge(base, deltas_with_weights)``: pure merged-candidate builder,
  ``base + sum(weight * delta)``, for later worker-side generation
  tests. Accepted forms: a mapping ``name -> (weight, delta)`` (or
  ``name -> delta``, weight 1.0), an iterable of ``(weight, delta)``
  pairs, or an iterable of ``(name, weight, delta)`` triples.
  Deltas may be sparse (a missing tensor contributes zero); a delta
  key absent from ``base``, or with a mismatched shape, fails closed --
  ``merge`` never invents rows for a grown vocabulary. Inputs are not
  mutated. Floating results are cast back to the base dtype; a
  non-floating base tensor that receives a contribution comes back
  float64 (convert back before a strict ``load_state_dict``).

* ``norm_ratio_report(state, conditioning_substrings=("cpe", "encoder"))``:
  per-tensor norms sorted descending (plus RMS and ratio-to-max), a
  per-group norm table with ratio-to-total, and a conditioning
  summary: the combined norm and ratio-to-total of tensors whose key
  contains any of the substrings (case-insensitive). No architecture
  is assumed beyond key prefixes / substrings; pass other substrings
  for other naming schemes. No match -> norm and ratio are ``None``.

* ``split_by_group(state)`` / ``flatten_grouped_state(grouped)``:
  ``{"model.w": a}`` <-> ``{"model": {"w": a}}`` (views, no copies).
  This is the bridge back to the per-module dicts a trainer saves.

Torch loader (torch imported inside the function only)
-------------------------------------------------------
``load_checkpoint(path, weights="ema"|"raw")`` returns one flat dict
with keys prefixed ``model.`` / ``cpe.`` (so the group of a key is its
module), every tensor an owned numpy float32 copy.

Semantics copied from ``weights_of`` in ``upbn/acquire3.py:424-433``
(the closure inside ``acquire3.main``; it cannot be imported): raw is
``ck["model"]`` / ``ck["cpe"]``; with ``weights="ema"`` each
``ck["ema"]`` entry ``"<group>.<name>"`` overlays the matching raw
state dict, cast to the raw tensor's dtype first. Same pattern for
the cpe side in ``experiments/r9/next/encoder_context_probe.py:216-221``.
Payload keys ``model`` / ``cpe`` / ``ema`` are as saved at
``upbn/acquire3.py:683-684``. Two stricter rules (fail closed where
``weights_of`` would silently misroute or ``KeyError``): an EMA group
other than ``model``/``cpe``, a malformed EMA key, an EMA name absent
from the raw dict, or an EMA/raw shape mismatch raises ``ValueError``.
No checkpoint ``schema`` string is enforced; the ``model``/``cpe``
structure above is the contract.

Memory: ``torch.load(..., map_location="cpu", mmap=True)`` maps the
storages lazily; only ``model``/``cpe`` (and ``ema`` when requested)
tensors are touched and copied out as float32, one at a time.
``optimizer`` / rng / sampler / config entries are never accessed, so
their storages are never materialised -- the returned dict holds
roughly the raw weight bytes (x2 when upcasting fp16/bf16 to float32).
The CLI streams arms one at a time (base + current arm + one retained
task vector per arm processed so far, which the pairwise stage needs).
``weights_only=False`` is required by the checkpoint format (config
and RNG objects); only load checkpoints you trust. Note the float32
conversion also converts integer/bool buffer tensors to 0.0/1.0
floats -- values are preserved, dtypes are not.

The core accumulates sums of squares and dots in float64, one tensor
at a time (float64 base/other/delta copies of a single tensor are
transient). Task vectors keep float32 for fp16/fp32 inputs (no
precision loss) and float64 otherwise.

NPZ fixture path (tests / synthetic states only)
-------------------------------------------------
If a CLI checkpoint path ends in ``.npz`` it is read by
``load_npz_state`` (flat keys, ``allow_pickle=False``, float32 copies)
and the ``--weights`` flag is ignored for it (recorded as
``weights_applied: null`` in the JSON). This path exists so the CLI
is testable on a machine without torch checkpoints; it is not a
production checkpoint format.

CLI
---
    weight_delta.py --base CKPT --arms NAME=CKPT [--arms NAME=CKPT ...]
                    [--weights ema|raw] [--top-n 10] --out OUT.json

``--arms`` is repeatable; one value may also carry a comma-separated
list ``a=CKPT1,b=CKPT2`` (checkpoint paths containing commas are
therefore unsupported). Arm names must be non-empty, whitespace-free
and unique; violations fail before any checkpoint is loaded.

JSON output (deterministic, sorted keys, written atomically, and only
after every computation succeeded -- a failed run leaves no output):

    {"schema": "upb-weight-delta/1", "weights": "ema",
     "base": "<path>", "base_loader": "torch|npz|injected",
     "base_weights_applied": "ema|null",
     "arms": {"<name>": {"checkpoint": ..., "loader": ...,
                        "weights_applied": ...,
                        "overall": {...}, "groups": {...},
                        "top10_tensors_by_relative_delta": [...],
                        "only_in_base": [...], "only_in_other": [...],
                        "shape_mismatch": [...], "tensors_compared": N}},
     "task_vector_cosines": {"vectors": [...], "pairs": {a: {b: {...}}}}}

Per-tensor detail beyond the top list is available from
``group_deltas`` in Python; the CLI keeps the JSON compact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

SCHEMA = "upb-weight-delta/1"
__all__ = [
    "SCHEMA",
    "group_of",
    "group_deltas",
    "top_tensors_by_relative_delta",
    "make_task_vector",
    "task_vector",
    "task_vector_cosines",
    "merge",
    "norm_ratio_report",
    "split_by_group",
    "flatten_grouped_state",
    "load_npz_state",
    "load_checkpoint",
    "parse_arm_specs",
    "build_report",
    "main",
]

_REAL_KINDS = "fibu"  # float, int, bool, unsigned -- real numeric weights only
_WEIGHT_CHOICES = ("ema", "raw")


# --------------------------------------------------------------------------
# validation / small helpers
# --------------------------------------------------------------------------

def group_of(name: str) -> str:
    """Group of a tensor key: the prefix before the first ``'.'``."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"tensor name must be a non-empty string, got {name!r}")
    return name.split(".", 1)[0]


def _validate_state(state, label: str, *, allow_empty: bool = False) -> dict:
    """Normalise a state dict to ``{str: ndarray}`` or fail closed.

    Array-like values are converted with ``np.asarray``; the result
    holds views of the caller's arrays where possible (no copies).
    """
    if isinstance(state, (str, bytes)) or not isinstance(state, Mapping):
        raise TypeError(f"{label} must be a mapping of tensor name -> array, got {type(state).__name__}")
    if not state and not allow_empty:
        raise ValueError(f"{label} is empty")
    out = {}
    for name, value in state.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label}: tensor names must be non-empty strings, got {name!r}")
        try:
            arr = np.asarray(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{label}[{name!r}]: not a regular array ({exc})") from exc
        if arr.dtype.kind not in _REAL_KINDS:
            raise ValueError(f"{label}[{name!r}]: dtype {arr.dtype} is not a real numeric dtype")
        out[name] = arr
    return out


def _float64_flat(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64).ravel()


def _dot_f64(a: np.ndarray, b: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.dot(a, b))


def _norm_sq_from_dot(value: float, ctx: str) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"non-finite squared norm for {ctx} (inf/NaN in weights, or overflow)")
    return value


def _cosine(dot: float, norm_a_sq: float, norm_b_sq: float, ctx: str) -> float | None:
    """Cosine from accumulated sums; ``None`` (undefined) on a zero norm."""
    if not (math.isfinite(dot) and math.isfinite(norm_a_sq) and math.isfinite(norm_b_sq)):
        raise ValueError(f"non-finite dot product for {ctx} (inf/NaN in weights, or overflow)")
    if norm_a_sq <= 0.0 or norm_b_sq <= 0.0:
        return None
    value = dot / math.sqrt(norm_a_sq * norm_b_sq)
    return max(-1.0, min(1.0, value))  # clamp float64 round-off


def _rel(delta_norm: float | None, base_norm: float | None) -> float | None:
    if delta_norm is None or base_norm is None or base_norm <= 0.0:
        return None
    return delta_norm / base_norm


def _check_weight(weight, ctx: str) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float, np.integer, np.floating)):
        raise TypeError(f"{ctx}: weight must be a real number, got {type(weight).__name__}")
    value = float(weight)
    if not math.isfinite(value):
        raise ValueError(f"{ctx}: weight must be finite, got {value!r}")
    return value


# --------------------------------------------------------------------------
# core comparison: group_deltas
# --------------------------------------------------------------------------

class _Acc:
    """Accumulated sums of squares / dots over a compared subset."""

    __slots__ = ("base_sq", "other_sq", "delta_sq", "dot", "n")

    def __init__(self):
        self.base_sq = self.other_sq = self.delta_sq = self.dot = 0.0
        self.n = 0

    def summary(self, ctx: str) -> dict:
        if self.n == 0:
            return {"base_norm": None, "other_norm": None, "delta_norm": None,
                    "relative_delta_norm": None, "cosine_base_other": None,
                    "tensors_compared": 0}
        base_norm = math.sqrt(_norm_sq_from_dot(self.base_sq, ctx))
        other_norm = math.sqrt(_norm_sq_from_dot(self.other_sq, ctx))
        delta_norm = math.sqrt(_norm_sq_from_dot(self.delta_sq, ctx))
        return {"base_norm": base_norm, "other_norm": other_norm, "delta_norm": delta_norm,
                "relative_delta_norm": _rel(delta_norm, base_norm),
                "cosine_base_other": _cosine(self.dot, self.base_sq, self.other_sq, ctx),
                "tensors_compared": self.n}


def _compare_states(base, other, *, top_n: int = 10, build_vector: bool = False):
    """Single pass over the sorted union of keys. Returns (report, vector|None)."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise ValueError(f"top_n must be a non-negative int, got {top_n!r}")
    base = _validate_state(base, "base")
    other = _validate_state(other, "other")

    tensors: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    overall = _Acc()
    vector: dict[str, np.ndarray] | None = {} if build_vector else None
    only_in_base: list[str] = []
    only_in_other: list[str] = []
    shape_mismatch: list[str] = []

    def group_acc(g: str) -> dict:
        return groups.setdefault(g, {"acc": _Acc(), "tensors": 0, "only_in_base": [],
                                      "only_in_other": [], "shape_mismatch": []})

    for name in sorted(set(base) | set(other)):
        g = group_of(name)
        ga = group_acc(g)
        ga["tensors"] += 1
        if name not in other:
            arr = _float64_flat(base[name])
            norm = math.sqrt(_norm_sq_from_dot(_dot_f64(arr, arr), f"base[{name!r}]"))
            only_in_base.append(name)
            ga["only_in_base"].append(name)
            tensors[name] = {"group": g, "status": "only_in_base", "shape": list(base[name].shape),
                             "numel": int(base[name].size), "base_norm": norm, "other_norm": None,
                             "delta_norm": None, "relative_delta_norm": None, "cosine_base_other": None}
            continue
        if name not in base:
            arr = _float64_flat(other[name])
            norm = math.sqrt(_norm_sq_from_dot(_dot_f64(arr, arr), f"other[{name!r}]"))
            only_in_other.append(name)
            ga["only_in_other"].append(name)
            tensors[name] = {"group": g, "status": "only_in_other", "shape": list(other[name].shape),
                             "numel": int(other[name].size), "base_norm": None, "other_norm": norm,
                             "delta_norm": None, "relative_delta_norm": None, "cosine_base_other": None}
            continue
        b_arr, o_arr = base[name], other[name]
        b = _float64_flat(b_arr)
        o = _float64_flat(o_arr)
        b_sq = _norm_sq_from_dot(_dot_f64(b, b), f"base[{name!r}]")
        o_sq = _norm_sq_from_dot(_dot_f64(o, o), f"other[{name!r}]")
        if b_arr.shape != o_arr.shape:
            shape_mismatch.append(name)
            ga["shape_mismatch"].append(name)
            tensors[name] = {"group": g, "status": "shape_mismatch", "shape": list(b_arr.shape),
                             "other_shape": list(o_arr.shape), "numel": int(b_arr.size),
                             "other_numel": int(o_arr.size), "base_norm": math.sqrt(b_sq),
                             "other_norm": math.sqrt(o_sq), "delta_norm": None,
                             "relative_delta_norm": None, "cosine_base_other": None}
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            delta = o - b
        d_sq = _norm_sq_from_dot(_dot_f64(delta, delta), f"delta[{name!r}]")
        dot = _dot_f64(b, o)
        if not math.isfinite(dot):
            raise ValueError(f"non-finite dot product for tensor {name!r} (inf/NaN in weights, or overflow)")
        for acc in (ga["acc"], overall):
            acc.base_sq += b_sq
            acc.other_sq += o_sq
            acc.delta_sq += d_sq
            acc.dot += dot
            acc.n += 1
        base_norm, other_norm, delta_norm = math.sqrt(b_sq), math.sqrt(o_sq), math.sqrt(d_sq)
        tensors[name] = {"group": g, "status": "compared", "shape": list(b_arr.shape),
                         "numel": int(b_arr.size), "base_norm": base_norm, "other_norm": other_norm,
                         "delta_norm": delta_norm, "relative_delta_norm": _rel(delta_norm, base_norm),
                         "cosine_base_other": _cosine(dot, b_sq, o_sq, f"tensor {name!r}")}
        if vector is not None:
            if b_arr.dtype.kind == "f" or o_arr.dtype.kind == "f":
                promoted = np.result_type(b_arr.dtype, o_arr.dtype)
                # fp16/bf16 -> float32 (lossless for the delta), fp64 stays fp64
                vdtype = np.float64 if promoted.itemsize >= 8 else np.float32
            else:
                vdtype = np.float64
            vector[name] = delta.reshape(b_arr.shape).astype(vdtype, copy=False)

    if overall.n == 0:
        raise ValueError("no comparable tensors: no tensor with the same key and shape on both sides "
                         f"(only_in_base={len(only_in_base)}, only_in_other={len(only_in_other)}, "
                         f"shape_mismatch={len(shape_mismatch)})")

    group_report: dict[str, dict] = {}
    for g in sorted(groups):
        ga = groups[g]
        entry = ga["acc"].summary(f"group {g!r}")
        entry.update({"tensors": ga["tensors"], "only_in_base": sorted(ga["only_in_base"]),
                      "only_in_other": sorted(ga["only_in_other"]),
                      "shape_mismatch": sorted(ga["shape_mismatch"])})
        group_report[g] = entry
    overall_report = overall.summary("overall")
    overall_report.update({"tensors": len(tensors), "only_in_base": only_in_base,
                           "only_in_other": only_in_other, "shape_mismatch": shape_mismatch})

    report = {"tensors": tensors,
              "groups": group_report,
              "overall": overall_report,
              "only_in_base": only_in_base,
              "only_in_other": only_in_other,
              "shape_mismatch": shape_mismatch,
              "top_tensors_by_relative_delta": top_tensors_by_relative_delta(tensors, top_n)}
    report["per_tensor"] = tensors   # aliases: same objects, discoverable keys
    report["per_group"] = group_report
    return report, vector


def group_deltas(base, other, *, top_n: int = 10) -> dict:
    """Per-tensor and per-group delta statistics of ``other`` vs ``base``.

    Returns a JSON-serialisable dict with ``tensors`` (alias
    ``per_tensor``), ``groups`` (alias ``per_group``), ``overall``,
    ``only_in_base`` / ``only_in_other`` / ``shape_mismatch`` name
    lists, and ``top_tensors_by_relative_delta`` (at most ``top_n``).
    See the module docstring for the compared-subset rules.
    """
    report, _ = _compare_states(base, other, top_n=top_n)
    return report


def top_tensors_by_relative_delta(tensors_report, n: int = 10) -> list[dict]:
    """Top ``n`` compared tensors by relative delta norm.

    Accepts either a ``group_deltas`` report or its ``tensors`` dict.
    Ties break by delta norm, then name -- fully deterministic.
    Tensors with an undefined (``None``) relative norm are excluded.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    tensors = tensors_report
    if isinstance(tensors, Mapping) and "tensors" in tensors and isinstance(tensors["tensors"], Mapping):
        tensors = tensors["tensors"]
    if not isinstance(tensors, Mapping):
        raise TypeError("tensors_report must be a group_deltas report or a tensors mapping")
    rows = []
    for name, entry in tensors.items():
        if not isinstance(entry, Mapping):
            continue
        rel = entry.get("relative_delta_norm")
        if rel is None:
            continue
        rows.append({"tensor": name, "group": entry.get("group", group_of(name)),
                     "relative_delta_norm": float(rel), "delta_norm": entry.get("delta_norm"),
                     "base_norm": entry.get("base_norm")})
    rows.sort(key=lambda r: (-r["relative_delta_norm"], -(r["delta_norm"] or 0.0), r["tensor"]))
    return rows[:n]


# --------------------------------------------------------------------------
# task vectors
# --------------------------------------------------------------------------

def make_task_vector(parent, other) -> dict:
    """Task vector ``other - parent`` over compared tensors only.

    ``group_deltas(parent, other)`` audits what was excluded
    (only-on-one-side keys and shape mismatches).
    """
    _, vector = _compare_states(parent, other, build_vector=True)
    return vector if vector is not None else {}  # pragma: no cover - build_vector=True


task_vector = make_task_vector


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------

def _parse_weighted_deltas(spec) -> list[tuple[str | None, float, dict]]:
    """Normalise the accepted ``merge`` inputs to [(name|None, weight, delta)]."""
    if isinstance(spec, Mapping):
        out = []
        for name in spec:
            if not isinstance(name, str) or not name:
                raise ValueError(f"deltas_with_weights: names must be non-empty strings, got {name!r}")
        for name in sorted(spec):
            value = spec[name]
            if isinstance(value, Mapping):
                out.append((name, 1.0, _validate_state(value, f"delta {name!r}", allow_empty=True)))
            elif isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[1], Mapping):
                out.append((name, _check_weight(value[0], f"delta {name!r}"),
                            _validate_state(value[1], f"delta {name!r}", allow_empty=True)))
            else:
                raise TypeError(f"deltas_with_weights[{name!r}] must be a delta dict or a "
                                f"(weight, delta) pair, got {type(value).__name__}")
        return out
    if isinstance(spec, (str, bytes)) or not isinstance(spec, Iterable):
        raise TypeError("deltas_with_weights must be a mapping name -> (weight, delta) "
                        "or an iterable of (weight, delta) / (name, weight, delta)")
    out = []
    seen: set[str] = set()
    for item in spec:
        if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[1], Mapping):
            _name, weight, delta = None, item[0], item[1]
        elif isinstance(item, (tuple, list)) and len(item) == 3 and isinstance(item[2], Mapping):
            _name, weight, delta = item
            if not isinstance(_name, str) or not _name:
                raise ValueError(f"deltas_with_weights: names must be non-empty strings, got {_name!r}")
            if _name in seen:
                raise ValueError(f"deltas_with_weights: duplicate delta name {_name!r}")
            seen.add(_name)
        else:
            raise TypeError("each entry must be a (weight, delta) pair or a (name, weight, delta) triple")
        out.append((_name, _check_weight(weight, "deltas_with_weights"),
                    _validate_state(delta, "delta", allow_empty=True)))
    return out


def merge(base, deltas_with_weights) -> dict:
    """Merged candidate: ``base + sum(weight * delta)`` (pure, no mutation).

    ``deltas_with_weights``: mapping ``name -> (weight, delta)`` (or
    ``name -> delta`` for weight 1.0; iterated in sorted-name order),
    or an iterable of ``(weight, delta)`` pairs / ``(name, weight,
    delta)`` triples (iterated in the given order). Deltas may be
    sparse. An empty specification returns a copy of ``base``.
    A delta key absent from ``base`` or with a different shape raises
    ``ValueError``. Floating results keep the base dtype; a
    non-floating base tensor receiving a contribution becomes float64.
    """
    base = _validate_state(base, "base")
    parsed = _parse_weighted_deltas(deltas_with_weights)
    for label, _weight, delta in parsed:
        ctx = f"delta {label!r}" if label else "delta"
        for name, arr in delta.items():
            if name not in base:
                raise ValueError(f"{ctx}: tensor {name!r} is not in base "
                                 "(merge does not invent new tensors, e.g. grown vocabulary rows)")
            if arr.shape != base[name].shape:
                raise ValueError(f"{ctx}: tensor {name!r} shape {list(arr.shape)} != base shape "
                                 f"{list(base[name].shape)}")
    out: dict[str, np.ndarray] = {}
    for name in sorted(base):
        b_arr = base[name]
        contribs = [(w, d[name]) for _n, w, d in parsed if name in d]
        if not contribs:
            out[name] = np.array(b_arr, copy=True)
            continue
        acc = np.array(b_arr, dtype=np.float64, copy=True)
        for weight, d_arr in contribs:
            acc += weight * np.asarray(d_arr, dtype=np.float64)
        if not np.all(np.isfinite(acc)):
            raise ValueError(f"merge: non-finite result for tensor {name!r} (inf/NaN in inputs, or overflow)")
        if b_arr.dtype.kind == "f":
            casted = acc.astype(b_arr.dtype, copy=False)
            if not np.all(np.isfinite(casted)):
                raise ValueError(f"merge: result for tensor {name!r} overflows base dtype {b_arr.dtype}")
            out[name] = casted
        else:
            out[name] = acc
    return out


# --------------------------------------------------------------------------
# pairwise task-vector cosines
# --------------------------------------------------------------------------

def task_vector_cosines(vectors) -> dict:
    """Pairwise cosine similarity between caller-prepared task vectors.

    ``vectors``: ``{name: {tensor: delta}}``. Returns
    ``{"vectors": [sorted names], "pairs": {a: {b: {"overall": ...,
    "groups": {...}, "only_in_a": [...], "only_in_b": [...],
    "shape_mismatch": [...]}}}}`` with ``a`` before ``b`` in sorted
    order and no self-pairs. Cosines are over tensors present with the
    same shape in both vectors; a pair with no comparable tensor, or a
    zero norm on the compared subset, has cosine ``None``.
    """
    if isinstance(vectors, (str, bytes)) or not isinstance(vectors, Mapping):
        raise TypeError("vectors must be a mapping name -> task vector dict")
    if not vectors:
        raise ValueError("vectors is empty")
    clean: dict[str, dict] = {}
    for name, vec in vectors.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"vectors: names must be non-empty strings, got {name!r}")
        clean[name] = _validate_state(vec, f"vector {name!r}")
    names = sorted(clean)

    pairs: dict[str, dict] = {}
    for i, a_name in enumerate(names):
        pairs[a_name] = {}
        a_vec = clean[a_name]
        for b_name in names[i + 1:]:
            b_vec = clean[b_name]
            ctx = f"cosine({a_name!r}, {b_name!r})"
            group_acc: dict[str, dict] = {}
            overall = {"dot": 0.0, "a_sq": 0.0, "b_sq": 0.0, "n": 0}
            only_a: list[str] = []
            only_b: list[str] = []
            mismatch: list[str] = []

            def acc_for(g: str) -> dict:
                return group_acc.setdefault(g, {"dot": 0.0, "a_sq": 0.0, "b_sq": 0.0, "n": 0})

            for tensor in sorted(set(a_vec) | set(b_vec)):
                g = group_of(tensor)
                acc_for(g)
                if tensor not in b_vec:
                    only_a.append(tensor)
                    continue
                if tensor not in a_vec:
                    only_b.append(tensor)
                    continue
                if a_vec[tensor].shape != b_vec[tensor].shape:
                    mismatch.append(tensor)
                    continue
                a64 = _float64_flat(a_vec[tensor])
                b64 = _float64_flat(b_vec[tensor])
                dot = _dot_f64(a64, b64)
                a_sq = _dot_f64(a64, a64)
                b_sq_sq = _dot_f64(b64, b64)
                for acc in (group_acc[g], overall):
                    acc["dot"] += dot
                    acc["a_sq"] += _norm_sq_from_dot(a_sq, f"{ctx} tensor {tensor!r}")
                    acc["b_sq"] += _norm_sq_from_dot(b_sq_sq, f"{ctx} tensor {tensor!r}")
                    acc["n"] += 1

            def summarise(acc: dict) -> dict:
                if acc["n"] == 0:
                    return {"cosine": None, "norm_a": None, "norm_b": None, "tensors_compared": 0}
                return {"cosine": _cosine(acc["dot"], acc["a_sq"], acc["b_sq"], ctx),
                        "norm_a": math.sqrt(_norm_sq_from_dot(acc["a_sq"], ctx)),
                        "norm_b": math.sqrt(_norm_sq_from_dot(acc["b_sq"], ctx)),
                        "tensors_compared": acc["n"]}

            groups_out = {}
            for g in sorted(group_acc):
                entry = summarise(group_acc[g])
                entry["tensors_union"] = sum(1 for t in set(a_vec) | set(b_vec) if group_of(t) == g)
                groups_out[g] = entry
            overall_out = summarise(overall)
            overall_out["tensors_union"] = len(set(a_vec) | set(b_vec))
            pairs[a_name][b_name] = {"overall": overall_out, "groups": groups_out,
                                     "only_in_a": only_a, "only_in_b": only_b,
                                     "shape_mismatch": mismatch}
    return {"vectors": names, "pairs": pairs}


# --------------------------------------------------------------------------
# norm ratio report
# --------------------------------------------------------------------------

def norm_ratio_report(state, conditioning_substrings=("cpe", "encoder")) -> dict:
    """Per-tensor norms (sorted), per-group table, conditioning summary.

    ``tensors`` is sorted by norm descending, then name. Each entry
    carries ``norm``, ``numel``, ``rms`` (``None`` for a 0-element
    tensor) and ``ratio_to_max_norm`` (``None`` when every norm is 0).
    Group entries carry ``ratio_to_total_norm`` (``None`` when the
    total norm is 0). ``conditioning`` summarises tensors whose key
    contains any substring (case-insensitive): ``norm`` is the combined
    norm over the matched tensors and ``ratio_to_total_norm`` its ratio
    to the total; with no match both are ``None``.
    """
    state = _validate_state(state, "state")
    if isinstance(conditioning_substrings, str):
        conditioning_substrings = (conditioning_substrings,)
    subs: list[str] = []
    for s in conditioning_substrings:
        if not isinstance(s, str) or not s:
            raise ValueError(f"conditioning_substrings must be non-empty strings, got {s!r}")
        subs.append(s)
    lowered = tuple(s.lower() for s in subs)

    entries = []
    group_sq: dict[str, float] = {}
    group_numel: dict[str, int] = {}
    group_count: dict[str, int] = {}
    total_sq = 0.0
    for name in state:
        arr = state[name]
        flat = _float64_flat(arr)
        sq = _norm_sq_from_dot(_dot_f64(flat, flat), f"tensor {name!r}")
        norm = math.sqrt(sq)
        g = group_of(name)
        entries.append({"tensor": name, "group": g, "norm": norm, "numel": int(arr.size),
                        "rms": (norm / math.sqrt(arr.size)) if arr.size else None})
        group_sq[g] = group_sq.get(g, 0.0) + sq
        group_numel[g] = group_numel.get(g, 0) + int(arr.size)
        group_count[g] = group_count.get(g, 0) + 1
        total_sq += sq
    total_norm = math.sqrt(_norm_sq_from_dot(total_sq, "overall"))
    max_norm = max((e["norm"] for e in entries), default=0.0)
    for e in entries:
        e["ratio_to_max_norm"] = (e["norm"] / max_norm) if max_norm > 0.0 else None
    entries.sort(key=lambda e: (-e["norm"], e["tensor"]))

    groups: dict[str, dict] = {}
    for g in sorted(group_sq):
        g_norm = math.sqrt(_norm_sq_from_dot(group_sq[g], f"group {g!r}"))
        groups[g] = {"norm": g_norm, "numel": group_numel[g], "tensors": group_count[g],
                     "ratio_to_total_norm": (g_norm / total_norm) if total_norm > 0.0 else None}

    matched = [e for e in entries if any(s in e["tensor"].lower() for s in lowered)]
    if matched:
        cond_sq = sum(e["norm"] ** 2 for e in matched)
        cond_norm = math.sqrt(_norm_sq_from_dot(cond_sq, "conditioning"))
        conditioning = {"substrings": subs, "tensors": [e["tensor"] for e in matched],
                        "tensor_details": [dict(e) for e in matched],
                        "numel": sum(e["numel"] for e in matched), "norm": cond_norm,
                        "ratio_to_total_norm": (cond_norm / total_norm) if total_norm > 0.0 else None}
    else:
        conditioning = {"substrings": subs, "tensors": [], "tensor_details": [],
                        "numel": 0, "norm": None, "ratio_to_total_norm": None}

    return {"total_norm": total_norm, "total_numel": sum(group_numel.values()),
            "tensors_count": len(entries), "tensors": entries, "groups": groups,
            "norm_ratio_by_group": {g: groups[g]["ratio_to_total_norm"] for g in groups},
            "conditioning": conditioning}


# --------------------------------------------------------------------------
# grouping helpers (flat <-> per-group dicts)
# --------------------------------------------------------------------------

def split_by_group(state) -> dict:
    """``{"model.w": a}`` -> ``{"model": {"w": a}}`` (views, no copies).

    A key without a dot becomes ``{key: {"": a}}``; see
    ``flatten_grouped_state`` for the inverse and its one collision
    caveat (``"model"`` as a bare key vs ``"model."``).
    """
    state = _validate_state(state, "state", allow_empty=True)
    out: dict[str, dict] = {}
    for name in sorted(state):
        g = group_of(name)
        rest = name[len(g) + 1:] if "." in name else ""
        out.setdefault(g, {})[rest] = state[name]
    return out


def flatten_grouped_state(grouped) -> dict:
    """Inverse of ``split_by_group``: ``{group: {rest: a}}`` -> flat dict."""
    if isinstance(grouped, (str, bytes)) or not isinstance(grouped, Mapping):
        raise TypeError("grouped must be a mapping group -> {rest: array}")
    out: dict[str, np.ndarray] = {}
    for g in sorted(grouped):
        if not isinstance(g, str) or not g or "." in g:
            raise ValueError(f"group names must be non-empty and dot-free, got {g!r}")
        inner = grouped[g]
        if isinstance(inner, (str, bytes)) or not isinstance(inner, Mapping):
            raise TypeError(f"group {g!r} must map to a mapping rest -> array")
        for rest, value in inner.items():
            if not isinstance(rest, str):
                raise ValueError(f"group {g!r}: rests must be strings, got {rest!r}")
            key = f"{g}.{rest}" if rest else g
            if key in out:
                raise ValueError(f"flattened key collision: {key!r}")
            out[key] = np.asarray(value)
            if out[key].dtype.kind not in _REAL_KINDS:
                raise ValueError(f"tensor {key!r}: dtype {out[key].dtype} is not a real numeric dtype")
    return out


# --------------------------------------------------------------------------
# loaders (torch imported inside load_checkpoint only)
# --------------------------------------------------------------------------

def _to_f32(arr: np.ndarray, ctx: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype.kind not in _REAL_KINDS:
        raise ValueError(f"{ctx}: dtype {arr.dtype} is not a real numeric dtype")
    return np.array(arr, dtype=np.float32, copy=True)


def load_npz_state(path) -> dict:
    """Read a flat ``.npz`` state dict (synthetic fixtures; see docstring)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"npz state not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        out = {k: _to_f32(z[k], f"{p}[{k!r}]") for k in sorted(z.files)}
    if not out:
        raise ValueError(f"{p}: empty npz state")
    return out


def _torch_to_f32(tensor, torch, ctx: str) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        return _to_f32(tensor, ctx)
    if not torch.is_tensor(tensor):
        raise TypeError(f"{ctx}: expected a torch tensor or numpy array, got {type(tensor).__name__}")
    # .to(torch.float32) handles bf16/int; np.array(..., copy=True) makes an
    # owned RAM copy, detached from any mmap-backed storage.
    cpu32 = tensor.detach().cpu().to(torch.float32)
    return np.array(cpu32.numpy(), dtype=np.float32, copy=True)


def load_checkpoint(path, weights: str = "ema") -> dict:
    """Load an acquire3 checkpoint as a flat float32 numpy state dict.

    Keys are ``"model.<name>"`` / ``"cpe.<name>"``. ``weights="raw"``
    returns the saved ``model``/``cpe`` tensors; ``weights="ema"``
    overlays ``ck["ema"]`` exactly as ``weights_of`` does
    (``upbn/acquire3.py:424-433``; cpe pattern also at
    ``experiments/r9/next/encoder_context_probe.py:216-221``), casting
    each EMA tensor to its raw tensor's dtype first, then converting
    everything to owned float32 numpy copies. Optimizer/RNG state is
    never touched (see the module docstring's memory note).
    """
    if weights not in _WEIGHT_CHOICES:
        raise ValueError(f"weights must be one of {_WEIGHT_CHOICES}, got {weights!r}")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    import torch  # local by design: the module imports without torch

    ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    try:
        if not isinstance(ck, Mapping):
            raise ValueError(f"{p}: checkpoint payload is {type(ck).__name__}, expected a mapping")
        missing = [k for k in ("model", "cpe") if k not in ck]
        if missing:
            raise ValueError(f"{p}: checkpoint is missing {missing}; expected an acquire3-style "
                             "payload with 'model' and 'cpe' state dicts")
        targets: dict[str, dict] = {}
        for group in ("model", "cpe"):
            if not isinstance(ck[group], Mapping):
                raise ValueError(f"{p}: ck[{group!r}] is {type(ck[group]).__name__}, expected a mapping")
            targets[group] = dict(ck[group])
        if weights == "ema":
            ema = ck.get("ema")
            if not ema:
                raise ValueError(f"{p}: --weights ema but the checkpoint has no EMA")
            if not isinstance(ema, Mapping):
                raise ValueError(f"{p}: ck['ema'] is {type(ema).__name__}, expected a mapping")
            for key in sorted(ema):
                if not isinstance(key, str) or "." not in key:
                    raise ValueError(f"{p}: malformed EMA key {key!r}; expected '<group>.<name>'")
                grp, name = key.split(".", 1)
                if grp not in targets:
                    raise ValueError(f"{p}: EMA key {key!r} targets unknown group {grp!r}; "
                                     f"expected one of {sorted(targets)}")
                tgt = targets[grp]
                if name not in tgt:
                    raise ValueError(f"{p}: EMA key {key!r} has no raw tensor {grp}[{name!r}] to overlay")
                raw, ema_t = tgt[name], ema[key]
                if getattr(ema_t, "shape", None) is not None and tuple(ema_t.shape) != tuple(raw.shape):
                    raise ValueError(f"{p}: EMA key {key!r} shape {list(ema_t.shape)} != "
                                     f"raw shape {list(raw.shape)}")
                if torch.is_tensor(ema_t):
                    tgt[name] = ema_t.detach().cpu().to(raw.dtype)
                elif isinstance(ema_t, np.ndarray):
                    tgt[name] = ema_t  # converted (with dtype check) below
                else:
                    raise TypeError(f"{p}: EMA key {key!r} is {type(ema_t).__name__}, expected a tensor")
        out: dict[str, np.ndarray] = {}
        for group in ("model", "cpe"):
            for name in sorted(targets[group]):
                out[f"{group}.{name}"] = _torch_to_f32(targets[group][name], torch, f"{p} {group}.{name}")
        if not out:
            raise ValueError(f"{p}: checkpoint holds no model/cpe tensors")
        return out
    finally:
        del ck


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_arm_specs(values) -> list[tuple[str, Path]]:
    """Parse repeatable ``--arms NAME=PATH`` values (comma lists allowed)."""
    if isinstance(values, (str, bytes)):
        values = [values]
    out: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"--arms entries must be strings, got {type(value).__name__}")
        for segment in value.split(","):
            segment = segment.strip()
            if not segment:
                raise ValueError(f"--arms: empty entry in {value!r}")
            name, sep, rest = segment.partition("=")
            if not sep or not name or not rest:
                raise ValueError(f"--arms: expected NAME=PATH, got {segment!r}")
            if any(ch.isspace() for ch in name):
                raise ValueError(f"--arms: arm name {name!r} contains whitespace")
            if name in seen:
                raise ValueError(f"--arms: duplicate arm name {name!r}")
            seen.add(name)
            out.append((name, Path(rest)))
    if not out:
        raise ValueError("--arms: no arms given")
    return out


def _arm_entry(label: str, report: dict) -> dict:
    """Slim per-arm CLI entry from a full ``group_deltas`` report."""
    return {"checkpoint": str(label), "overall": report["overall"], "groups": report["groups"],
            "top10_tensors_by_relative_delta": report["top_tensors_by_relative_delta"],
            "only_in_base": report["only_in_base"], "only_in_other": report["only_in_other"],
            "shape_mismatch": report["shape_mismatch"],
            "tensors_compared": report["overall"]["tensors_compared"]}


def _assemble_report(base_label: str, weights: str, arms: dict, vectors: dict) -> dict:
    return {"schema": SCHEMA, "weights": weights, "base": str(base_label),
            "arms": {name: arms[name] for name in sorted(arms)},
            "task_vector_cosines": task_vector_cosines(vectors)}


def build_report(base_state, arm_states, *, weights: str = "ema", base_label: str = "",
                 arm_labels: dict | None = None, top_n: int = 10) -> dict:
    """Pure report builder: base state + ``{arm_name: state}`` -> report dict.

    This is the JSON payload ``main`` writes, minus the loader
    metadata ``main`` adds (``loader`` / ``weights_applied`` per
    checkpoint). Arms are processed in sorted-name order; each arm
    state is released (from this function's copy of the mapping) as
    soon as its task vector is built. ``main`` does not use this
    function -- it streams checkpoints in one at a time instead.
    """
    if weights not in _WEIGHT_CHOICES:
        raise ValueError(f"weights must be one of {_WEIGHT_CHOICES}, got {weights!r}")
    if isinstance(arm_states, (str, bytes)) or not isinstance(arm_states, Mapping) or not arm_states:
        raise ValueError("arm_states must be a non-empty mapping name -> state dict")
    arm_labels = arm_labels or {}
    pending = dict(arm_states)
    arms: dict[str, dict] = {}
    vectors: dict[str, dict] = {}
    while pending:
        name = min(pending)
        state = pending.pop(name)
        report, vector = _compare_states(base_state, state, top_n=top_n, build_vector=True)
        arms[name] = _arm_entry(arm_labels.get(name, ""), report)
        vectors[name] = vector if vector is not None else {}
    return _assemble_report(base_label, weights, arms, vectors)


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_args(argv, parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("--base", required=True, help="base (parent) checkpoint; .npz = synthetic fixture")
    parser.add_argument("--arms", action="append", required=True, metavar="NAME=CKPT",
                        help="arm checkpoint; repeatable, or comma-separated NAME=CKPT,...")
    parser.add_argument("--weights", choices=_WEIGHT_CHOICES, default="ema",
                        help="raw saved tensors or EMA overlay (torch checkpoints; ignored for .npz)")
    parser.add_argument("--top-n", type=int, default=10, help="tensors kept in the top-by-relative-delta list")
    parser.add_argument("--out", required=True, type=Path, help="output JSON path (written atomically)")
    return parser.parse_args(argv)


def main(argv=None, loader=None) -> int:
    """CLI entry point. ``loader(path, weights) -> dict`` may be injected
    (tests / alternative checkpoint formats); without it, ``.npz`` paths
    go to ``load_npz_state`` and everything else to ``load_checkpoint``.
    Returns 0 on success, 1 on a handled load/computation error (no
    output file is written); argparse errors exit with code 2.
    """
    parser = argparse.ArgumentParser(prog="weight_delta", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     description="weight-space delta diagnostic between checkpoints (see module docstring)")
    args = _parse_args(argv, parser)
    try:
        arms_spec = parse_arm_specs(args.arms)
    except ValueError as exc:
        parser.error(str(exc))  # exits 2, before any checkpoint is loaded
    if args.top_n < 0:
        parser.error("--top-n must be >= 0")
    if args.out.exists() and args.out.is_dir():
        parser.error(f"--out {args.out} is a directory")

    def kind_and_applied(p: Path) -> tuple[str, str | None]:
        if loader is not None:
            return "injected", args.weights
        if p.suffix == ".npz":
            return "npz", None
        return "torch", args.weights

    def load(p: Path) -> dict:
        if loader is not None:
            return loader(p, args.weights)
        if p.suffix == ".npz":
            return load_npz_state(p)
        return load_checkpoint(p, weights=args.weights)

    try:
        base_path = Path(args.base)
        base_state = load(base_path)
        arms: dict[str, dict] = {}
        vectors: dict[str, dict] = {}
        for name, p in sorted(arms_spec):
            arm_state = load(p)  # one arm at a time; freed after its vector is built
            arm_report, vector = _compare_states(base_state, arm_state, top_n=args.top_n, build_vector=True)
            del arm_state
            arms[name] = _arm_entry(str(p), arm_report)
            vectors[name] = vector if vector is not None else {}
        report = _assemble_report(str(base_path), args.weights, arms, vectors)
        base_kind, base_applied = kind_and_applied(base_path)
        report["base_loader"] = base_kind
        report["base_weights_applied"] = base_applied
        for name, p in arms_spec:
            kind, applied = kind_and_applied(p)
            report["arms"][name]["loader"] = kind
            report["arms"][name]["weights_applied"] = applied
        _write_json_atomic(args.out, report)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
