#!/usr/bin/env python3
"""Diagnostic-only pure analysis of *saved* activation captures.

Status: DIAGNOSTIC-ONLY. The global token-mean statistics here (centred
linear CKA, orthogonal Procrustes residual, per-token cosine over full
activations) are dominated by high-variance non-phonetic principal
components and, for CKA, are scale-invariant: a generic token-mean CKA
library alone does not discriminate downstream modifier collapse. The
P2-relevant measurement in this module is *contrast-delta alignment*
(``contrast_alignment``): tokenwise ``Δ = modified - host`` within each
capture, compared across captures -- it isolates the direction the
contrast actually moves activations. Even that is geometry, not
localisation: causal localisation requires the preregistered GPU
diagnostic (backbone layer x flow-timestep probes, a cross-attention
routing audit, and backbone patching extending the ``intervene.py``
pattern), which is OUT of scope and not implemented here.

Purpose
-------
Compare two saved activation captures -- ``.npz`` files with named 2-D
``(tokens, dim)`` arrays, e.g. ``layer12 -> (tokens, dim)`` -- with
representational-similarity statistics: centred linear CKA, orthogonal
Procrustes residual, per-token cosine summaries, per matched array name,
and (when requested) contrast-delta alignment for a named host/modified
key quadruple. This module only *reads* captures and reports numbers. It
runs no model, captures nothing and patches nothing.

Boundary (what this is not)
---------------------------
* Causal interventions on a live encoder already exist:
  ``experiments/r9/next/intervene.py`` (declared encoder interventions
  through the pinned evaluator). Weight-space comparison already exists:
  ``weight_delta.py`` in this directory. This tool is the third leg --
  ANALYSIS of activations that a (future) capture runner saved.
* The GPU capture/patching runner is explicitly OUT of scope here: it is a
  preregistered P2 follow-up (capture named layers for matched
  conditions, then patch). Until that exists, captures come from wherever
  the caller produced them -- including ``cfg_tomography.py``-style
  ``.npz`` traces, whose per-frame 1-D arrays are reported here as
  ``skipped_non_matrix`` and whose ``lat`` ``(frames, ldim)`` array is a
  comparable matrix.

Honest limits
-------------
* CKA / Procrustes / per-token cosine -- and contrast-delta alignment --
  measure representational *geometry* of already-saved activations. A
  high CKA (or a well-aligned Δ) does NOT imply a causal
  patching effect, identifiability of the patched information, or that
  substituting one capture for another leaves behaviour unchanged -- only
  an actual intervention run (``intervene.py`` or the P2 patching runner)
  can show that.
* Linear CKA is invariant to orthogonal feature transforms and to
  isotropic scaling, so CKA = 1 does not mean the activations are equal;
  read it alongside ``procrustes_residual`` (which penalises scale unless
  ``scale=True``) and ``layer_cosine``.
* Alignment is the caller's responsibility. All token-aligned metrics
  require the two matrices to have the SAME token count (fail closed
  otherwise) *and* the same token order/tokenisation. Token order cannot
  be verified from the matrices alone, so ``compare`` records how it was
  established: a ``tokens_hash``/``tokens_sha256``/``tokens_digest`` string
  array stored in both captures and equal (``hash_match``), the caller's
  ``--tokens-equal`` assertion (``caller_asserted``), a hash on one side
  only (``one_sided_hash``), or nothing (``unverified`` -- metrics are
  still computed but flagged; the CLI warns on stderr). A hash *mismatch*
  refuses all metrics (``alignment_mismatch``, CLI exit 1). Permuting one
  side's tokens changes the numbers (CKA included); permuting both sides
  identically leaves them unchanged.
* The token bootstrap resamples TOKENS with replacement. Tokens inside one
  utterance are correlated, so these intervals are descriptive and
  optimistic relative to a bootstrap over utterances/speakers -- do not
  read them as population intervals over texts.
* Matrices are computed in float64. Non-finite values, non-numeric dtypes
  and non-2-D inputs fail closed (``ValueError``) in the core functions;
  ``compare`` turns a per-layer failure into a reported layer status
  instead of aborting the whole table.

Core functions (numpy; imported lazily in the ``eos_offline_roc`` style --
module import succeeds without numpy, every public function then raises
``ImportError`` when numpy is absent):

* ``linear_cka(X, Y, *, boot=0, seed=0)``: centred linear CKA,
  ``||Xc^T Yc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)`` with ``Xc``/``Yc``
  column-centred (per-feature mean over tokens removed). Returns a float,
  or ``None`` when either centred matrix is identically zero (undefined,
  not 0 -- the ``weight_delta`` convention). With ``boot > 0`` it returns
  the ``cka_bootstrap`` dict instead.
* ``cka_bootstrap(X, Y, n_boot, seed=0, *, alpha=0.05)``: point CKA plus a
  percentile CI over ``n_boot`` token resamples (with replacement, seeded
  ``numpy.random.default_rng``; deterministic for a given seed on a given
  numpy version). Resamples whose CKA is undefined are dropped and counted
  in ``n_boot_used``; if all are dropped the CI ends are ``None``.
* ``procrustes_residual(X, Y, *, scale=False)``: after centring, the
  orthogonal-Procrustes residual ``||Xc - Yc Q||_F / ||Xc||_F`` minimised
  over orthogonal ``Q`` (SVD solution; rectangular ``Q`` when the dims
  differ). Default ``scale=False`` fits rotation/translation only, so a
  pure rescaling of ``Y`` is penalised in full; ``scale=True`` additionally
  fits one isotropic scalar ``s >= 0`` minimising ``||Xc - s * Yc Q||``
  (documented choice -- pick deliberately). ``None`` when ``Xc`` is zero;
  a zero ``Yc`` with ``scale=True`` gives residual 1.0 (no ``s`` helps).
* ``layer_cosine(X, Y)``: per-token cosine between the RAW (uncentred --
  documented choice) rows ``X[i]`` and ``Y[i]``; returns ``n_tokens``,
  ``n_compared``, ``n_excluded_zero_norm`` (excluded, counted, never
  silently dropped) and ``mean``/``median``/``q1``/``q3``/``iqr`` over the
  compared tokens (numpy linear-interpolation percentiles); all ``None``
  when no token is comparable.
* ``contrast_alignment(A_host, A_mod, B_host, B_mod, *, scale=False)``: the
  P2-relevant core. Tokenwise deltas ``ΔA = A_mod - A_host`` and
  ``ΔB = B_mod - B_host`` (all four matrices must share the token count,
  and host/mod must share shape within a capture -- fail closed).
  Returns ``procrustes_residual(ΔA, ΔB)`` (reused; note it centres the
  deltas, so it judges the token-varying part of Δ around its mean),
  ``mean_delta_cosine`` (RAW cosine between the token-mean deltas --
  gauge caveat: only interpretable when both captures share a feature
  basis; under an orthogonal re-basing of one side it changes even when
  Δ structure is perfectly preserved, which is exactly why the residual
  exists alongside it), ``mean_delta_norm_a/b`` and the Frobenius norm
  ratio ``delta_norm_ratio = ||ΔB||_F / ||ΔA||_F`` (``None`` when
  ``||ΔA|| = 0``). Undefined pieces are ``None``, named shapes are always
  reported.
* ``load_capture(path)``: read a capture ``.npz`` (``allow_pickle=False`` --
  object arrays are refused, never unpickled) into ``{name: ndarray}``
  copies; empty/non-``.npz`` files fail closed.
* ``compare_captures(a, b, ...)`` / ``compare(a, b, ...)``: per-layer
  table over *matched* names (present in both, after ``--keys`` fnmatch
  filtering). Names only in A/B are reported (``only_in_a``/``only_in_b``),
  names filtered out by the pattern are reported
  (``excluded_by_pattern``), and matched non-2-D arrays are reported as
  ``skipped_non_matrix`` layers -- nothing is silently dropped. A matched
  pair with different token counts is a ``shape_mismatch`` layer; other
  layers are still compared. ``compare`` additionally accepts filesystem
  paths (loaded via ``load_capture``). Both compare functions accept
  ``contrast=(A_HOST_KEY, A_MOD_KEY, B_HOST_KEY, B_MOD_KEY)``: the report
  then carries a ``contrast`` block (``computed`` with the
  ``contrast_alignment`` metrics, or ``missing_key`` / ``invalid_array`` /
  ``alignment_mismatch`` with the reason -- reported, never silently
  dropped; ``None`` when not requested).

CLI
---
    activation_analysis.py CAPTURE_A.npz CAPTURE_B.npz
        [--keys PATTERN ...] [--boot N] [--seed S] [--scale]
        [--tokens-equal]
        [--contrast A_HOST_KEY A_MOD_KEY B_HOST_KEY B_MOD_KEY]
        [--out REPORT.json]

``--keys`` is repeatable; a name is selected when it matches ANY pattern
(fnmatch, case-sensitive). ``--contrast`` names the host/modified arrays
in capture A then capture B for the contrast-delta block. JSON report
(schema ``upb-activation-analysis/1``) goes to ``--out`` (atomically) or
stdout. Exit 0 normally (unmatched/skipped names are reported, not
errors); exit 1 when a capture cannot be loaded/compared, the stored
tokens hashes mismatch, or a requested contrast could not be computed
(a report is still written in the mismatch/uncomputed cases);
exit 2 on argument errors.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import sys
from collections.abc import Mapping
from pathlib import Path

try:
    import numpy as np
except Exception:  # numpy is optional at import time (eos_offline_roc style)
    np = None

SCHEMA = "upb-activation-analysis/1"
TOKENS_HASH_KEYS = ("tokens_hash", "tokens_sha256", "tokens_digest")
_REAL_KINDS = "fibu"

__all__ = [
    "SCHEMA",
    "TOKENS_HASH_KEYS",
    "linear_cka",
    "cka_bootstrap",
    "procrustes_residual",
    "layer_cosine",
    "contrast_alignment",
    "load_capture",
    "tokens_hash_of",
    "compare_captures",
    "compare",
    "main",
]


# --------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------

def _require_np() -> None:
    if np is None:
        raise ImportError("activation_analysis requires numpy (pip install numpy); "
                          "the module imports without it but no computation is possible")


def _validate_matrix(mat, label: str):
    """Normalise to a float64 2-D ``(tokens, dim)`` array or fail closed."""
    _require_np()
    if isinstance(mat, (str, bytes)):
        raise TypeError(f"{label} must be a 2-D (tokens, dim) numeric array, got {type(mat).__name__}")
    try:
        arr = np.asarray(mat)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label}: not a regular array ({exc})") from exc
    if arr.dtype.kind not in _REAL_KINDS:
        raise ValueError(f"{label}: dtype {arr.dtype} is not a real numeric dtype")
    if arr.ndim != 2:
        raise ValueError(f"{label} must be 2-D (tokens, dim), got shape {list(arr.shape)}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{label} must have >= 1 token and >= 1 dim, got shape {list(arr.shape)}")
    out = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{label}: non-finite values (inf/NaN) are refused")
    return out


def _validate_pair(X, Y):
    xv = _validate_matrix(X, "X")
    yv = _validate_matrix(Y, "Y")
    if xv.shape[0] != yv.shape[0]:
        raise ValueError(f"token count mismatch: X has {xv.shape[0]} tokens, Y has {yv.shape[0]}; "
                         "token-aligned metrics require identical token order/count on both sides")
    return xv, yv


def _check_int(value, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an int >= {minimum}, got {value!r}")
    return int(value)


def _centre(a):
    return a - a.mean(axis=0, keepdims=True)


def _frob_sq(a) -> float:
    value = float(np.sum(a * a))
    if not np.isfinite(value):
        raise ValueError("overflow/non-finite Frobenius norm (values too large for float64)")
    return value


# --------------------------------------------------------------------------
# core metrics
# --------------------------------------------------------------------------

def _cka_centred(xc, yc):
    """Linear CKA of already-centred float64 matrices; None if undefined."""
    hsic_x = _frob_sq(xc.T @ xc)
    hsic_y = _frob_sq(yc.T @ yc)
    if hsic_x <= 0.0 or hsic_y <= 0.0:
        return None
    numerator = _frob_sq(yc.T @ xc)
    value = numerator / math.sqrt(hsic_x * hsic_y)
    return max(0.0, min(1.0, value))  # clamp float64 round-off


def linear_cka(X, Y, *, boot: int = 0, seed: int = 0):
    """Centred linear CKA between token-aligned ``X`` and ``Y``.

    Same token count required (fail closed). Returns a float in [0, 1],
    ``None`` when either centred matrix is zero, or -- with ``boot > 0`` --
    the ``cka_bootstrap`` dict. See the module docstring for the formula,
    invariances and the alignment requirement.
    """
    _check_int(boot, "boot", minimum=0)
    _check_int(seed, "seed", minimum=0)
    xv, yv = _validate_pair(X, Y)
    if boot:
        return cka_bootstrap(xv, yv, boot, seed=seed)
    return _cka_centred(_centre(xv), _centre(yv))


def cka_bootstrap(X, Y, n_boot, seed: int = 0, *, alpha: float = 0.05) -> dict:
    """Point CKA plus a seeded token-bootstrap percentile CI.

    Resamples token *rows* with replacement (both matrices with the same
    index set, preserving alignment), recomputes centred CKA, and reports
    the ``alpha``/``1-alpha`` percentiles. Tokens within a sequence are
    correlated, so the interval is descriptive, not a population interval
    (see module docstring).
    """
    _require_np()
    _check_int(n_boot, "n_boot", minimum=1)
    _check_int(seed, "seed", minimum=0)
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    xv, yv = _validate_pair(X, Y)
    n = xv.shape[0]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        v = _cka_centred(_centre(xv[idx]), _centre(yv[idx]))
        if v is not None:
            values.append(v)
    point = _cka_centred(_centre(xv), _centre(yv))
    if values:
        lo = float(np.percentile(values, 100.0 * float(alpha) / 2.0))
        hi = float(np.percentile(values, 100.0 * (1.0 - float(alpha) / 2.0)))
    else:
        lo = hi = None
    return {"cka": point, "ci_low": lo, "ci_high": hi, "alpha": float(alpha),
            "n_boot": int(n_boot), "n_boot_used": len(values), "seed": int(seed),
            "n_tokens": int(n)}


def procrustes_residual(X, Y, *, scale: bool = False):
    """Orthogonal Procrustes residual ``||Xc - Yc Q||_F / ||Xc||_F``.

    Both sides centred first; ``Q`` minimises the residual over orthogonal
    matrices (rectangular when dims differ). ``scale=True`` additionally
    fits one isotropic scalar ``s >= 0`` (see module docstring for the
    documented choice). ``None`` when centred ``X`` is zero.
    """
    xv, yv = _validate_pair(X, Y)
    xc = _centre(xv)
    yc = _centre(yv)
    norm_x = math.sqrt(_frob_sq(xc))
    if norm_x <= 0.0:
        return None
    m = yc.T @ xc
    try:
        u, _s, vt = np.linalg.svd(m, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Procrustes SVD failed: {exc}") from exc
    yq = yc @ (u @ vt)
    if scale:
        denom = _frob_sq(yq)
        if denom <= 0.0:
            return 1.0  # Yc is zero: no isotropic scaling can help approximate Xc
        s = max(0.0, float(np.sum(yq * xc)) / denom)
        resid = xc - s * yq
    else:
        resid = xc - yq
    value = math.sqrt(_frob_sq(resid)) / norm_x
    if not (value >= 0.0) or value != value:  # NaN guard (inf already refused in _frob_sq)
        raise ValueError("non-finite Procrustes residual")
    return float(value)


def layer_cosine(X, Y) -> dict:
    """Per-token cosine summary between RAW rows (uncentred; see docstring).

    Zero-norm rows on either side are excluded and counted in
    ``n_excluded_zero_norm``; if no token is comparable every statistic is
    ``None``.
    """
    xv, yv = _validate_pair(X, Y)
    xn = np.sqrt(np.sum(xv * xv, axis=1))
    yn = np.sqrt(np.sum(yv * yv, axis=1))
    ok = (xn > 0.0) & (yn > 0.0)
    stats = {"n_tokens": int(xv.shape[0]), "n_compared": int(ok.sum()),
             "n_excluded_zero_norm": int((~ok).sum()),
             "mean": None, "median": None, "q1": None, "q3": None, "iqr": None}
    if ok.any():
        cos = np.sum(xv[ok] * yv[ok], axis=1) / (xn[ok] * yn[ok])
        cos = np.clip(cos, -1.0, 1.0)
        q1, median, q3 = (float(v) for v in np.percentile(cos, [25.0, 50.0, 75.0]))
        stats.update({"mean": float(np.mean(cos)), "median": median,
                      "q1": q1, "q3": q3, "iqr": q3 - q1})
    return stats


def contrast_alignment(A_host, A_mod, B_host, B_mod, *, scale: bool = False) -> dict:
    """Contrast-delta alignment between two captures (the P2 core; see docstring).

    ``ΔA = A_mod - A_host`` and ``ΔB = B_mod - B_host`` tokenwise. All four
    matrices must share the token count and host/mod must have identical
    shape within a capture -- otherwise ``ValueError`` (fail closed).
    Returns the Procrustes residual of the deltas (centred internally by
    ``procrustes_residual``), the RAW mean-delta cosine (gauge caveat in
    the module docstring), the mean-delta norms and the Frobenius norm
    ratio ``||ΔB|| / ||ΔA||`` (``None`` when ``||ΔA|| = 0``).
    """
    ah = _validate_matrix(A_host, "A_host")
    am = _validate_matrix(A_mod, "A_mod")
    bh = _validate_matrix(B_host, "B_host")
    bm = _validate_matrix(B_mod, "B_mod")
    counts = (ah.shape[0], am.shape[0], bh.shape[0], bm.shape[0])
    if len(set(counts)) != 1:
        raise ValueError(f"contrast token count mismatch: A_host/A_mod/B_host/B_mod have "
                         f"{counts} tokens; all four must share one token count/order")
    if ah.shape != am.shape:
        raise ValueError(f"A_host/A_mod shape mismatch {list(ah.shape)} vs {list(am.shape)}: "
                         "the contrast delta needs identical host/mod shapes within capture A")
    if bh.shape != bm.shape:
        raise ValueError(f"B_host/B_mod shape mismatch {list(bh.shape)} vs {list(bm.shape)}: "
                         "the contrast delta needs identical host/mod shapes within capture B")
    delta_a = am - ah
    delta_b = bm - bh
    norm_a = math.sqrt(_frob_sq(delta_a))
    norm_b = math.sqrt(_frob_sq(delta_b))
    mean_a = delta_a.mean(axis=0)
    mean_b = delta_b.mean(axis=0)
    mean_norm_a = math.sqrt(_frob_sq(mean_a))
    mean_norm_b = math.sqrt(_frob_sq(mean_b))
    if mean_norm_a > 0.0 and mean_norm_b > 0.0:
        mean_cos = float(np.dot(mean_a, mean_b)) / (mean_norm_a * mean_norm_b)
        mean_cos = max(-1.0, min(1.0, mean_cos))
    else:
        mean_cos = None
    def _vs_host(delta_mean, host):
        host_mean = host.mean(axis=0)
        hn = math.sqrt(_frob_sq(host_mean))
        dn = math.sqrt(_frob_sq(delta_mean))
        if hn > 0.0 and dn > 0.0:
            return max(-1.0, min(1.0, float(np.dot(delta_mean, host_mean)) / (dn * hn)))
        return None

    return {"procrustes_residual": procrustes_residual(delta_a, delta_b, scale=scale),
            "procrustes_scale": bool(scale),
            "mean_delta_vs_host_cosine_a": _vs_host(mean_a, ah),
            "mean_delta_vs_host_cosine_b": _vs_host(mean_b, bh),
            "mean_delta_cosine": mean_cos,
            "mean_delta_norm_a": float(mean_norm_a),
            "mean_delta_norm_b": float(mean_norm_b),
            "delta_norm_a": float(norm_a),
            "delta_norm_b": float(norm_b),
            "delta_norm_ratio": (float(norm_b / norm_a) if norm_a > 0.0 else None),
            "n_tokens": int(counts[0]),
            "shape_delta_a": list(delta_a.shape),
            "shape_delta_b": list(delta_b.shape)}


# --------------------------------------------------------------------------
# capture loading / comparison
# --------------------------------------------------------------------------

def load_capture(path) -> dict:
    """Read a capture ``.npz`` into ``{name: ndarray}`` copies (no pickle)."""
    _require_np()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"capture not found: {p}")
    try:
        with np.load(p, allow_pickle=False) as z:
            if not hasattr(z, "files"):  # a .npy, not an archive
                raise ValueError(f"{p}: not an .npz archive of named arrays")
            out = {k: np.array(z[k], copy=True) for k in z.files}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{p}: cannot read as .npz without pickle ({exc})") from exc
    if not out:
        raise ValueError(f"{p}: empty capture (no arrays)")
    return out


def tokens_hash_of(capture) -> str | None:
    """Stored tokens-identity string of a capture mapping, or ``None``.

    Looks for the first of ``TOKENS_HASH_KEYS`` holding a scalar (0-d or
    single-element) string/bytes array.
    """
    _require_np()
    if not isinstance(capture, Mapping):
        raise TypeError("capture must be a mapping name -> array")
    for key in TOKENS_HASH_KEYS:
        if key not in capture:
            continue
        arr = np.asarray(capture[key])
        if arr.ndim == 0:
            value = arr.item()
        elif arr.size == 1:
            value = arr.reshape(-1)[0]
        else:
            continue
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, str):
            return value
        return str(value)
    return None


def _normalise_patterns(patterns):
    if patterns is None:
        return None
    if isinstance(patterns, (str, bytes)):
        patterns = [patterns]
    pats = list(patterns)
    if not pats or any(not isinstance(p, str) or not p for p in pats):
        raise ValueError("patterns must be non-empty fnmatch strings")
    return pats


def _normalise_contrast(contrast):
    if contrast is None:
        return None
    if isinstance(contrast, (str, bytes)):
        raise ValueError("contrast must be a 4-tuple (A_HOST_KEY, A_MOD_KEY, B_HOST_KEY, B_MOD_KEY)")
    keys = tuple(contrast)
    if len(keys) != 4 or any(not isinstance(k, str) or not k for k in keys):
        raise ValueError("contrast must be (A_HOST_KEY, A_MOD_KEY, B_HOST_KEY, B_MOD_KEY) "
                         "of non-empty strings")
    return keys


def _contrast_block(cap_a, cap_b, contrast, align_status, hash_a, hash_b, scale) -> dict:
    a_host, a_mod, b_host, b_mod = contrast
    block: dict = {"keys": {"a_host": a_host, "a_mod": a_mod, "b_host": b_host, "b_mod": b_mod},
                   "status": None, "error": None, "missing_keys": [],
                   "procrustes_residual": None, "procrustes_scale": bool(scale),
                   "mean_delta_cosine": None, "mean_delta_norm_a": None, "mean_delta_norm_b": None,
                   "delta_norm_a": None, "delta_norm_b": None, "delta_norm_ratio": None,
                   "n_tokens": None, "shape_delta_a": None, "shape_delta_b": None}
    if align_status == "hash_mismatch":
        block["status"] = "alignment_mismatch"
        block["error"] = (f"tokens hash mismatch (a={hash_a!r}, b={hash_b!r}): "
                          "refusing token-aligned contrast metrics")
        return block
    missing = ([f"a:{a_host}"] if a_host not in cap_a else []) + \
              ([f"a:{a_mod}"] if a_mod not in cap_a else []) + \
              ([f"b:{b_host}"] if b_host not in cap_b else []) + \
              ([f"b:{b_mod}"] if b_mod not in cap_b else [])
    if missing:
        block["status"] = "missing_key"
        block["missing_keys"] = missing
        block["error"] = f"contrast keys absent: {missing}"
        return block
    try:
        block.update(contrast_alignment(cap_a[a_host], cap_a[a_mod],
                                        cap_b[b_host], cap_b[b_mod], scale=scale))
        block["status"] = "computed"
    except (ValueError, TypeError) as exc:
        block["status"] = "invalid_array"
        block["error"] = str(exc)
    return block


def compare_captures(cap_a, cap_b, *, patterns=None, boot: int = 0, seed: int = 0,
                     scale: bool = False, tokens_equal: bool = False, contrast=None,
                     label_a: str = "", label_b: str = "") -> dict:
    """Per-layer comparison report for two capture mappings (see docstring)."""
    _require_np()
    _check_int(boot, "boot", minimum=0)
    _check_int(seed, "seed", minimum=0)
    if not isinstance(cap_a, Mapping) or not isinstance(cap_b, Mapping):
        raise TypeError("captures must be mappings name -> array (use compare() for paths)")
    if not cap_a and not cap_b:
        raise ValueError("both captures are empty")
    pats = _normalise_patterns(patterns)

    def selected(name: str) -> bool:
        return pats is None or any(fnmatch.fnmatchcase(name, p) for p in pats)

    names_a = {n for n in cap_a if selected(str(n))}
    names_b = {n for n in cap_b if selected(str(n))}
    hash_a = tokens_hash_of(cap_a)
    hash_b = tokens_hash_of(cap_b)
    if hash_a is not None and hash_b is not None:
        align_status = "hash_match" if hash_a == hash_b else "hash_mismatch"
    elif tokens_equal:
        align_status = "caller_asserted"
    elif hash_a is not None or hash_b is not None:
        align_status = "one_sided_hash"
    else:
        align_status = "unverified"
    verified = align_status in ("hash_match", "caller_asserted")

    layers: list[dict] = []
    for name in sorted(names_a & names_b):
        a_arr = np.asarray(cap_a[name])
        b_arr = np.asarray(cap_b[name])
        entry: dict = {"name": name, "shape_a": list(a_arr.shape), "shape_b": list(b_arr.shape),
                       "dim_a": int(a_arr.shape[1]) if a_arr.ndim == 2 else None,
                       "dim_b": int(b_arr.shape[1]) if b_arr.ndim == 2 else None,
                       "n_tokens": None, "status": None, "cka": None,
                       "cka_ci_low": None, "cka_ci_high": None,
                       "procrustes_residual": None, "procrustes_scale": bool(scale),
                       "layer_cosine": None, "error": None}
        if align_status == "hash_mismatch":
            entry["status"] = "alignment_mismatch"
            entry["error"] = (f"tokens hash mismatch (a={hash_a!r}, b={hash_b!r}): "
                              "refusing token-aligned metrics")
            layers.append(entry)
            continue
        if a_arr.ndim != 2 or b_arr.ndim != 2:
            entry["status"] = "skipped_non_matrix"
            layers.append(entry)
            continue
        if a_arr.shape[0] != b_arr.shape[0]:
            entry["status"] = "shape_mismatch"
            entry["error"] = (f"token count mismatch: {a_arr.shape[0]} vs {b_arr.shape[0]}")
            layers.append(entry)
            continue
        entry["n_tokens"] = int(a_arr.shape[0])
        try:
            cka_res = linear_cka(a_arr, b_arr, boot=boot, seed=seed)
            if isinstance(cka_res, dict):
                entry["cka"] = cka_res["cka"]
                entry["cka_ci_low"] = cka_res["ci_low"]
                entry["cka_ci_high"] = cka_res["ci_high"]
            else:
                entry["cka"] = cka_res
            entry["procrustes_residual"] = procrustes_residual(a_arr, b_arr, scale=scale)
            entry["layer_cosine"] = layer_cosine(a_arr, b_arr)
            entry["status"] = "compared"
        except (ValueError, TypeError) as exc:
            entry["status"] = "invalid_array"
            entry["error"] = str(exc)
        layers.append(entry)

    return {"schema": SCHEMA, "capture_a": label_a, "capture_b": label_b,
            "alignment": {"status": align_status, "verified": verified,
                          "tokens_hash_a": hash_a, "tokens_hash_b": hash_b,
                          "tokens_equal_asserted": bool(tokens_equal)},
            "patterns": pats, "boot": int(boot), "seed": int(seed), "scale": bool(scale),
            "contrast": (_contrast_block(cap_a, cap_b, _normalise_contrast(contrast),
                                         align_status, hash_a, hash_b, scale)
                         if contrast is not None else None),
            "layers": layers,
            "only_in_a": sorted(names_a - set(cap_b)),
            "only_in_b": sorted(names_b - set(cap_a)),
            "excluded_by_pattern": sorted((set(cap_a) | set(cap_b)) - names_a - names_b),
            "n_matched": len(layers)}


def _as_capture(value, label: str):
    if isinstance(value, (str, Path)):
        return load_capture(value), str(value)
    if isinstance(value, Mapping):
        return dict(value), label
    raise TypeError(f"{label} must be a capture path or a mapping name -> array")


def compare(capture_a, capture_b, **kwargs) -> dict:
    """Compare two captures given as paths (loaded) or mappings.

    Keyword arguments are those of ``compare_captures``; path labels are
    recorded in the report unless overridden.
    """
    cap_a, label_a = _as_capture(capture_a, "capture_a")
    cap_b, label_b = _as_capture(capture_b, "capture_b")
    kwargs.setdefault("label_a", label_a)
    kwargs.setdefault("label_b", label_b)
    return compare_captures(cap_a, cap_b, **kwargs)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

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
    parser.add_argument("capture_a", type=Path, help="first capture .npz")
    parser.add_argument("capture_b", type=Path, help="second capture .npz")
    parser.add_argument("--keys", action="append", default=None, metavar="PATTERN",
                        help="fnmatch pattern(s) selecting array names (repeatable; "
                             "default: all). Non-matching names are reported, not dropped")
    parser.add_argument("--boot", type=int, default=0,
                        help="token-bootstrap resamples per layer for the CKA CI (0 = point estimate)")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--scale", action="store_true",
                        help="fit an isotropic scale in the Procrustes residual")
    parser.add_argument("--tokens-equal", action="store_true",
                        help="assert both captures share identical tokenisation/order "
                             "(or rely on a stored tokens hash, when present)")
    parser.add_argument("--contrast", nargs=4, default=None,
                        metavar=("A_HOST", "A_MOD", "B_HOST", "B_MOD"),
                        help="host/modified array keys in capture A then B for the "
                             "contrast-delta alignment block")
    parser.add_argument("--out", type=Path, default=None,
                        help="report JSON path (default: stdout; written atomically)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """CLI entry point. Returns 0 on success, 1 on a load/computation error
    or a tokens-hash mismatch (report still written), 2 on argument errors
    (argparse)."""
    parser = argparse.ArgumentParser(prog="activation_analysis",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     description="compare two saved activation captures (see module docstring)")
    args = _parse_args(argv, parser)
    if args.boot < 0:
        parser.error("--boot must be >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    try:
        report = compare(args.capture_a, args.capture_b, patterns=args.keys,
                         boot=args.boot, seed=args.seed, scale=args.scale,
                         tokens_equal=args.tokens_equal, contrast=args.contrast)
    except (OSError, ValueError, TypeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.out is not None:
            _write_json_atomic(args.out, report)
        else:
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    status = report["alignment"]["status"]
    if status == "hash_mismatch":
        print("error: stored tokens hashes differ; token-aligned metrics refused "
              "(see alignment_mismatch layers in the report)", file=sys.stderr)
        return 1
    if status in ("unverified", "one_sided_hash"):
        print(f"WARNING: token alignment is {status} -- pass --tokens-equal only if you "
              "have verified identical tokenisation/order, or store a tokens hash "
              "in both captures", file=sys.stderr)
    contrast = report.get("contrast")
    if contrast is not None and contrast["status"] != "computed":
        print(f"error: contrast requested but not computed ({contrast['status']}): "
              f"{contrast.get('error')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
