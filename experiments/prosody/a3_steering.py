"""Track C A3 steering directions: strict leave-one-pair-out (LOPO) Delta builder.

Pure numpy (no torch import). Implements DESIGN_A3 section 3/5 arithmetic
(reviews/20261222_a3design/DESIGN_A3.md) under the coordinator decisions
LOCKED 2026-12-22:

- Minimal Neon-faithful instantiation: LOPO steering-direction primary
  cells C1-C12. Cell C13 (two-span composition) is BLOCKED and is NOT
  implemented here.
- Symbol (CPE segment) coordinates locked (``coordinate_system="symbol"``).
- Steering semantics mirror Gate-0b A1 anchored blend semantics (see
  ``activation_patching``): the live row at the anchored target position
  is replaced by ``target_row + alpha * Delta`` at the site layer, i.e.
  identical to the A1 blend ``(1-alpha)*target + alpha*donor`` with
  ``donor = target + Delta``.
- Raw-mean Delta (no renormalisation). Per-vector norms are recorded in
  the provenance as covariates; nothing is rescaled post-hoc.

For held-out pair ``i`` (Delta never sees pair ``i``), over estimator
pairs ``j != i`` with capture rows ``host_j / mod_j / wrong_j`` at the
anchored suffix positions (``k`` rows each) at the site layer::

    delta_tgt   = mean_j (mod_j  - host_j)
    delta_wrong = mean_j (wrong_j - host_j)
    delta_zs    = mean_j (mod_j  - wrong_j)      (zero-shift contrast)

``rows_by_pair`` maps ``pair_id -> {"host": (k, dim), "mod": (k, dim),
"wrong": (k, dim) | None}``. ``wrong`` is the same-host synthetic
wrong-modifier capture row (Gate-0b lineage). If ``wrong is None`` for
every estimator pair (e.g. layer 0, where only ``delta_tgt`` exists),
``delta_wrong``/``delta_zs`` are ``None`` and excluded from
``provenance["vector_names"]``; a mixed presence among estimators
refuses fail-closed rather than averaging over different estimator sets.

``capture_hashes`` maps ``pair_id -> sha256 hex of that pair's capture
file``. When supplied it must cover every estimator pair (fail-closed);
the emitted provenance then carries exactly the estimator subset. When
omitted (``None``) the provenance carries ``{}`` and the runner in
``activation_patching`` refuses the file at preflight -- offline callers
building runner Delta files must supply the Gate-0b capture hashes.

KNOWN LIMITATION (coordinator decision 6): Neon #18 F6 *local* integrity
gates (base-segment identity + immediate-suffix intelligibility) are NOT
implemented in this machinery. Any A3 claim must carry that limitation
explicitly (DESIGN_A3 section 6). STIT audio/EOS/duration gates are the
existing Gate-0b readout's responsibility, not this module's.

Usage (offline, from existing Gate-0b captures; rows/dim extraction is
the caller's job -- this module does only the LOO arithmetic)::

    from experiments.prosody import a3_steering as a3
    result = a3.compute_loo_delta(rows_by_pair, held_out, layer=12,
                                  capture_hashes=hashes_by_pair)
    a3.write_delta_file("delta_<held_out>.npz", result)

Delta file format (``.npz``, no pickle): ``delta_tgt`` / ``delta_wrong``
/ ``delta_zs`` float32 ``(k, dim)`` arrays (absent when unavailable) plus
``provenance_json`` (0-d unicode scalar holding the JSON provenance
dict). ``activation_patching.validate_delta_capture`` is the fail-closed
verifier for this format.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

COORDINATE_SYSTEM = "symbol"
VECTOR_NAMES = ("tgt", "wrong", "zs")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class A3SteeringError(ValueError):
    """A steering Delta computation input is refused (fail closed)."""


def layer_name(layer) -> str:
    """Int ``12`` -> ``"transformer.layers.12"``; exact names pass through."""
    if isinstance(layer, bool):
        raise A3SteeringError(f"layer must be an int or exact block name, got {layer!r}")
    if isinstance(layer, int):
        if layer < 0:
            raise A3SteeringError(f"layer index must be >= 0, got {layer}")
        return f"transformer.layers.{layer}"
    if isinstance(layer, str) and layer and "@" not in layer and "__" not in layer \
            and not any(ch in layer for ch in "*?[]"):
        return layer
    raise A3SteeringError(f"layer must be an int >= 0 or an exact block name, got {layer!r}")


def _row_matrix(value, pair_id, cond) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise A3SteeringError(f"pair {pair_id!r} {cond}: not a regular array ({exc})") from exc
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise A3SteeringError(
            f"pair {pair_id!r} {cond}: must be 2-D (k, dim) with k, dim >= 1, got {list(a.shape)}")
    if not np.all(np.isfinite(a)):
        raise A3SteeringError(f"pair {pair_id!r} {cond}: non-finite values are refused")
    return a


def _check_capture_hashes(capture_hashes, estimator_ids):
    """-> provenance capture_hashes dict ({} when the caller supplied none)."""
    if capture_hashes is None:
        return {}
    if not isinstance(capture_hashes, dict):
        raise A3SteeringError("capture_hashes must be a mapping {pair_id: sha256 hex}")
    out = {}
    for pid in estimator_ids:
        if pid not in capture_hashes:
            raise A3SteeringError(
                f"capture_hashes missing estimator pair {pid!r}; refusing an "
                "incomplete capture-hash lineage (supply every estimator hash)")
        h = capture_hashes[pid]
        if not isinstance(h, str) or not _SHA256_RE.match(h):
            raise A3SteeringError(
                f"capture_hashes[{pid!r}] must be a 64-char lowercase sha256 hex, got {h!r}")
        out[pid] = h
    return out


def compute_loo_delta(rows_by_pair, held_out_pair_id, *, layer,
                      capture_hashes=None, coordinate_system=COORDINATE_SYSTEM,
                      k=None) -> dict:
    """LOPO Delta for one held-out pair over all other pairs (pure numpy).

    Strictly out-of-sample: the held-out pair's host/mod/wrong values are
    never read (only its presence as a key is checked), so mutating them
    changes nothing -- the LOO exclusion invariance the tests assert.
    Estimator ids are sorted for determinism. ``k`` (rows per condition)
    and ``dim`` are inferred from estimator rows; an explicit ``k`` must
    match. Returns ``{delta_tgt, delta_wrong, delta_zs, norms,
    estimator_pair_ids, held_out_pair_id, layer, coordinate_system, k,
    dim, provenance}`` with float64 deltas (``write_delta_file`` casts to
    float32 for storage, matching capture dtype).
    """
    if coordinate_system != COORDINATE_SYSTEM:
        raise A3SteeringError(
            f"coordinate_system is locked to {COORDINATE_SYSTEM!r} (symbol/CPE "
            f"segment coordinates), got {coordinate_system!r}")
    if not isinstance(rows_by_pair, dict) or not rows_by_pair:
        raise A3SteeringError("rows_by_pair must be a non-empty {pair_id: {host, mod, wrong}} mapping")
    if not isinstance(held_out_pair_id, str) or not held_out_pair_id:
        raise A3SteeringError(f"held_out_pair_id must be a non-empty string, got {held_out_pair_id!r}")
    if held_out_pair_id not in rows_by_pair:
        raise A3SteeringError(f"held-out pair {held_out_pair_id!r} is not in rows_by_pair")
    estimator_ids = sorted(pid for pid in rows_by_pair if pid != held_out_pair_id)
    if not estimator_ids:
        raise A3SteeringError(
            f"held-out pair {held_out_pair_id!r}: no estimator pairs remain; "
            "a LOO Delta needs at least one estimator pair")
    hashes = _check_capture_hashes(capture_hashes, estimator_ids)

    def _cond(pid, cond):
        entry = rows_by_pair[pid]
        if not isinstance(entry, dict) or cond not in entry:
            raise A3SteeringError(f"pair {pid!r}: rows must provide {cond!r} (host/mod/wrong keys)")
        return entry[cond]

    hosts, mods = [], []
    shape = None
    for pid in estimator_ids:
        h = _row_matrix(_cond(pid, "host"), pid, "host")
        m = _row_matrix(_cond(pid, "mod"), pid, "mod")
        for a in (h, m):
            if shape is None:
                shape = a.shape
            elif a.shape != shape:
                raise A3SteeringError(
                    f"pair {pid!r}: shape {list(a.shape)} != estimator shape {list(shape)}; "
                    "all estimator rows must share (k, dim)")
        hosts.append(h)
        mods.append(m)
    kk, dim = int(shape[0]), int(shape[1])
    if k is not None:
        if isinstance(k, bool) or not isinstance(k, int) or k != kk:
            raise A3SteeringError(f"k={k!r} does not match estimator row count {kk}")
    wrong_present = []
    wrongs = []
    for pid in estimator_ids:
        w = _cond(pid, "wrong")
        wrong_present.append(w is not None)
        if w is not None:
            wa = _row_matrix(w, pid, "wrong")
            if wa.shape != shape:
                raise A3SteeringError(
                    f"pair {pid!r} wrong: shape {list(wa.shape)} != estimator shape {list(shape)}")
            wrongs.append(wa)
    if any(wrong_present) and not all(wrong_present):
        raise A3SteeringError(
            "wrong-modifier rows are present for some estimator pairs but missing "
            "for others; refusing to average delta_wrong/delta_zs over a subset")

    host_mean = np.mean(np.stack(hosts), axis=0)
    mod_mean = np.mean(np.stack(mods), axis=0)
    delta_tgt = mod_mean - host_mean
    delta_wrong = delta_zs = None
    if wrongs:
        wrong_mean = np.mean(np.stack(wrongs), axis=0)
        delta_wrong = wrong_mean - host_mean
        delta_zs = mod_mean - wrong_mean
    deltas = {"tgt": delta_tgt, "wrong": delta_wrong, "zs": delta_zs}
    norms, vector_names = {}, []
    for name in VECTOR_NAMES:
        if deltas[name] is not None:
            vector_names.append(name)
            norms[name] = float(np.linalg.norm(deltas[name]))
    provenance = {
        "held_out_pair_id": held_out_pair_id,
        "estimator_pair_ids": list(estimator_ids),
        "layer": layer_name(layer),
        "coordinate_system": coordinate_system,
        "k": kk,
        "dim": dim,
        "capture_hashes": hashes,
        "capture_hashes_complete": bool(hashes),
        "vector_names": vector_names,
        "norms": norms,
        "kind": "loo_mean_difference_raw_no_renormalisation",
        "estimation_anchor": f"target_suffix_k{kk}",
    }
    return {"delta_tgt": delta_tgt, "delta_wrong": delta_wrong, "delta_zs": delta_zs,
            "norms": norms, "estimator_pair_ids": list(estimator_ids),
            "held_out_pair_id": held_out_pair_id, "layer": provenance["layer"],
            "coordinate_system": coordinate_system, "k": kk, "dim": dim,
            "provenance": provenance}


def compute_all_loo_deltas(rows_by_pair, *, layer, capture_hashes=None,
                           coordinate_system=COORDINATE_SYSTEM) -> dict:
    """``{held_out_pair_id: compute_loo_delta(...)}`` for every pair in the pool."""
    if not isinstance(rows_by_pair, dict) or len(rows_by_pair) < 2:
        raise A3SteeringError("compute_all_loo_deltas needs at least two pairs (one held out, >= 1 estimator)")
    return {pid: compute_loo_delta(rows_by_pair, pid, layer=layer,
                                    capture_hashes=capture_hashes,
                                    coordinate_system=coordinate_system)
            for pid in rows_by_pair}


def write_delta_file(path, result) -> Path:
    """Write one held-out pair's Delta result as a runner ``.npz`` (see module docstring)."""
    if not isinstance(result, dict) or not isinstance(result.get("provenance"), dict):
        raise A3SteeringError("write_delta_file needs a compute_loo_delta result with a provenance dict")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"provenance_json": np.asarray(
        json.dumps(result["provenance"], ensure_ascii=False, sort_keys=True))}
    for name, key in (("tgt", "delta_tgt"), ("wrong", "delta_wrong"), ("zs", "delta_zs")):
        if result.get(key) is not None:
            payload[f"delta_{name}"] = np.asarray(result[key], dtype=np.float32)
    np.savez(p, **payload)
    return p


def read_delta_file(path):
    """Parse a Delta ``.npz`` -> ``(vectors, provenance)`` (no provenance verification).

    Verification against a spec (held-out exclusion, layer, coordinate,
    capture hashes) is ``activation_patching.validate_delta_capture``'s
    job; this reader only refuses unreadable/non-finite/misshapen files.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"delta file not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        if not hasattr(z, "files"):
            raise A3SteeringError(f"{p}: not an .npz archive of named arrays")
        data = {k: np.array(z[k], copy=True) for k in z.files}
    if "provenance_json" not in data:
        raise A3SteeringError(f"{p}: delta file stores no provenance_json; refusing")
    raw = data.pop("provenance_json")
    if raw.size != 1:
        raise A3SteeringError(f"{p}: provenance_json must hold exactly one value, got shape {list(raw.shape)}")
    text = raw.reshape(-1)[0]
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    try:
        provenance = json.loads(str(text))
    except ValueError as exc:
        raise A3SteeringError(f"{p}: provenance_json is not valid JSON ({exc})") from exc
    if not isinstance(provenance, dict):
        raise A3SteeringError(f"{p}: provenance_json must decode to a JSON object")
    vectors, shape = {}, None
    for name in VECTOR_NAMES:
        key = f"delta_{name}"
        if key not in data:
            continue
        a = _row_matrix(data[key], str(p), key)
        if shape is None:
            shape = a.shape
        elif a.shape != shape:
            raise A3SteeringError(f"{p}: {key} shape {list(a.shape)} != {list(shape)}")
        vectors[name] = a
    if not vectors:
        raise A3SteeringError(f"{p}: delta file stores no delta_tgt/delta_wrong/delta_zs arrays")
    return vectors, provenance

