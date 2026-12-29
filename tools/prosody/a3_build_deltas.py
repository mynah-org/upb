#!/usr/bin/env python3
"""Offline Delta builder for Track C A3 (DESIGN_A3 sections 2-3).

Extracts anchored prefill rows from EXISTING Gate-0b ``activation_capture``
npz files (host/mod pair captures + synthetic wrong-modifier captures) and
writes one strict leave-one-pair-out Delta file per held-out pair per layer
via ``a3_steering`` (``compute_all_loo_deltas`` / ``write_delta_file``).
Pure numpy: no torch, no GPU, no capture generation. This script is the
caller-side extraction step whose absence the A3 review flagged (F1,
reviews/20261222_a3review/a3review.md): row extraction, position resolution
and capture hashing are done here, fail-closed, with a build receipt.

Position parity with the patching runner (``activation_patching`` anchored
mode, A1): segment positions come from ``anchored_span`` resolution over the
capture-stored ``segments__<cond>`` lists (the runner recomputes the same
lists from panel IPA under the live encoder and asserts equality with the
stored ones; offline there is no encoder, so the stored lists are the
authority here). Absolute prefill rows are ``prefill_offset__<cond> + pos``
per condition -- the runner's donor convention
(``abs_d = donor_offset + donor_positions``). Capture keys are the runner's
``<layer>_prefill@t0.00__<cond>``. Where importable, this module imports
``resolve_anchored_span`` / ``offset_from_extra`` /
``prefill_donor_key_for_layer`` / ``validate_donor_matrix`` from
``activation_patching`` so parity is by construction, not by copy; the
fallback dispatches ``anchored_span`` directly (the runner delegates there).

Qualification (DESIGN_A3 section 2, locked symbol coordinates): a pair
enters the estimator universe iff (1) single-diff substitution geometry
(``SUBSTITUTION_SPAN`` width 1 over CPE segments), (2) suffix >= k so the
A1 suffix span exists, (3) polarity: host/mod differing symbols share the
same base after stripping combining marks, (4) complete captures: host/mod
capture file present, ``tokens_hash`` matches the panel pair, prefill
extras + keys present at every requested layer, row counts consistent
(``offset + n_segments + 1``), matrices finite. Failures are a counted
missing-sample stratum with reasons (never silently dropped) AND recorded
refusals with a nonzero exit; qualifying pairs still complete. Cap-frame
accounting (section 2.7) is generation-side and is NOT checked offline.

Per layer: if wrong-modifier rows exist for ALL universe pairs the Delta
files carry tgt+wrong+zs; if for NONE, tgt-only (the L0 form, mirroring
``a3_steering`` builder semantics); mixed presence refuses that layer
(no subset averaging). Provenance ``capture_hashes`` carries the sha256 of
each estimator's host/mod pair-capture file (the file the runner declares
in ``donor_captures``); wrong-modifier file sha256s are recorded in
``build_receipt.json``. Below the design floor of 12 qualifying pairs the
files are still written and the receipt flags ``BELOW_FLOOR``.

usage: a3_build_deltas.py --panel PANEL.jsonl --captures-root DIR
       --wrongmod-captures DIR_OR_MANIFEST --out-dir DIR
       [--k 1] [--layers 12] [--layers 0,12]
Exit: 0 iff no refusals; 1 if any refusal (deltas for the qualifying
universe are still written); 2 on CLI/panel-level failure.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

SCHEMA = "upb-a3-delta-build/1"
COORDINATE_SYSTEM = "symbol"
FLOOR = 12
CAPTURE_SUFFIX = "__capture.npz"
WRONGMOD_SUFFIX = "__wrongmod"
TOKENS_HASH_KEYS = ("tokens_hash", "tokens_sha256", "tokens_digest")


class BuildError(ValueError):
    """A builder input is refused (fail closed, recorded in the receipt)."""


def _load_sibling_by_path(name: str):
    path = Path(__file__).resolve().with_name(f"{name}.py")
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"_upb_a3build_{name}", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_upb_a3build_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sibling(name: str):
    """Package import first (repo layout), by-path fallback (standalone copy)."""
    try:
        mod = importlib.import_module(f"experiments.prosody.{name}")
        return mod
    except Exception:
        return _load_sibling_by_path(name)


_a3 = _sibling("a3_steering")
_asp = _sibling("anchored_span")
_ap = _sibling("activation_patching")  # helpers only; may be None -> anchored_span fallback
if _a3 is None or _asp is None:
    raise BuildError("a3_steering/anchored_span siblings unavailable next to this file")


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _safe_name(base) -> str:
    """Mirror activation_capture._safe_name (capture filenames are sanitised bases)."""
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in Path(str(base)).name)
    return safe.strip(".") or "pair"


def _pair_tokens_hash(host_row: dict, mod_row: dict) -> str:
    """activation_capture.tokens_hash payload over ipa.split() word lists."""
    def _words(row, label):
        ipa = row.get("ipa") if isinstance(row, dict) else None
        if not isinstance(ipa, str) or not ipa.split():
            raise BuildError(f"{label} panel row needs a non-empty ipa")
        return ipa.split()
    h, m = _words(host_row, "host"), _words(mod_row, "mod")
    return hashlib.sha256(("\n".join(h) + "\n--mod--\n" + "\n".join(m)).encode("utf-8")).hexdigest()


def _stored_tokens(capture) -> str | None:
    for key in TOKENS_HASH_KEYS:
        if key not in capture:
            continue
        v = capture[key]
        if hasattr(v, "item") and not isinstance(v, (str, bytes)):
            try:
                v = v.item()
            except Exception:
                continue
        if isinstance(v, bytes):
            return v.decode("utf-8", errors="replace")
        return str(v)
    return None


def _segments(capture, cond: str) -> list:
    key = f"segments__{cond}"
    if key not in capture:
        raise BuildError(f"capture lacks {key!r}")
    segs = [str(x) for x in np.asarray(capture[key]).reshape(-1).tolist()]
    if not segs or any(not s for s in segs):
        raise BuildError(f"capture {key!r} must be a non-empty list of symbols")
    return segs


def _offset(capture, cond: str) -> int:
    key = f"prefill_offset__{cond}"
    if key not in capture:
        raise BuildError(f"capture lacks {key!r}")
    if _ap is not None:
        return int(_ap.offset_from_extra(capture[key], label=key))
    a = np.asarray(capture[key])
    if a.size != 1 or a.dtype.kind == "b":
        raise BuildError(f"{key}: must hold exactly one integral value")
    v = float(a.reshape(-1)[0])
    if not float(v).is_integer() or v < 0:
        raise BuildError(f"{key}: must be integral >= 0, got {v!r}")
    return int(v)


def _prefill_key(layer_int: int, cond: str) -> str:
    layer = _a3.layer_name(int(layer_int))
    if _ap is not None:
        return _ap.prefill_donor_key_for_layer(layer, cond)
    return f"{layer}_prefill@t0.00__{cond}"


def _validate_matrix(arr, label: str):
    if _ap is not None:
        return _ap.validate_donor_matrix(arr, label=label)
    a = np.asarray(arr)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1 or not np.all(np.isfinite(a)):
        raise BuildError(f"{label}: must be a finite 2-D (rows, dim) matrix")
    return tuple(int(x) for x in a.shape)


def _parse_layers(values) -> list:
    out = []
    for value in (values or []):
        for tok in str(value).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdigit():
                n = int(tok)
            elif tok.startswith("transformer.layers.") and tok.rsplit(".", 1)[-1].isdigit():
                n = int(tok.rsplit(".", 1)[-1])
            else:
                raise BuildError(f"--layers token {tok!r} is not a layer index or transformer.layers.<n>")
            if n not in out:
                out.append(n)
    return out or [12]


def _discover_pairs(rows):
    """Panel rows -> (pairs, problems), mirroring activation_capture.select_pairs
    precedence (pair_id, then __base/__replace suffixes) and base derivation.
    Per-group problems are collected (stratum/refusal), never raised away."""
    problems = []
    seen = set()
    for row in rows:
        fn = row.get("filename") if isinstance(row, dict) else None
        if not isinstance(fn, str) or not fn:
            problems.append("panel row without a non-empty filename")
            continue
        if fn in seen:
            problems.append(f"duplicate panel filename {fn!r}")
        seen.add(fn)
    available = {}
    for row in rows:
        fn = row.get("filename") if isinstance(row, dict) else None
        if isinstance(fn, str) and fn and fn not in available:
            available[fn] = row
    pairs = []

    def _emit(base, source, host, mod):
        probs = []
        for label, r in (("host", host), ("mod", mod)):
            if not isinstance(r.get("ipa"), str) or not str(r["ipa"]).strip():
                probs.append(f"{label} {r.get('filename')!r} has no non-empty ipa")
        if host.get("language") and mod.get("language") and str(host["language"]) != str(mod["language"]):
            probs.append(f"language mismatch: {host.get('language')!r} vs {mod.get('language')!r}")
        if probs:
            problems.append(f"pair {base!r} ({source}) not matched: {probs}")
            return
        pairs.append({"base": str(base), "source": source, "host": host, "mod": mod})
        for r in (host, mod):
            available.pop(r["filename"], None)

    groups = {}
    for fn, row in list(available.items()):
        if row.get("pair_id"):
            groups.setdefault(str(row["pair_id"]), []).append(row)
    for pid, members in sorted(groups.items()):
        if len(members) == 1:
            problems.append(f"pair_id {pid!r} has a single unpaired row {members[0].get('filename')!r}")
            continue
        if len(members) != 2:
            problems.append(f"pair_id {pid!r} has {len(members)} rows, expected exactly 2")
            continue
        host, mod = sorted(members, key=lambda r: r["filename"])
        _emit(pid, "pair_id", host, mod)
    suffix_groups = {}
    for fn, row in list(available.items()):
        if fn.endswith("__base"):
            suffix_groups.setdefault(fn[:-len("__base")], []).append(("host", row))
        elif "__replace" in fn:
            suffix_groups.setdefault(fn.split("__replace", 1)[0], []).append(("mod", row))
    for base, members in sorted(suffix_groups.items()):
        hosts = [r for k, r in members if k == "host"]
        mods = [r for k, r in members if k == "mod"]
        if len(members) == 1:
            problems.append(f"suffix group {base!r} has a single unpaired row {members[0][1].get('filename')!r}")
            continue
        if len(hosts) != 1 or len(mods) != 1 or len(members) != 2:
            problems.append(f"suffix group {base!r} has {len(hosts)} __base / {len(mods)} __replace "
                            f"rows out of {len(members)}, expected exactly 1 + 1")
            continue
        _emit(base, "filename_suffix", hosts[0], mods[0])
    for fn in sorted(available):
        problems.append(f"unpaired panel row {fn!r} (no host/mod partner)")
    pairs.sort(key=lambda p: p["base"])
    return pairs, problems


def _wrongmod_mapping(arg: Path):
    """--wrongmod-captures DIR_OR_MANIFEST -> (mapping, captures_dir, info).

    DIR: derive base->synth_base from ``<base>__wrongmod__capture.npz`` names
    (build_wrongmod layout). Manifest (.json, or wrongmod_manifest.json in a
    DIR): use its ``built`` entries {base, synth_base}; captures are then
    expected in the manifest's directory unless an entry names an explicit
    capture path (``capture``/``path``/``file``)."""
    arg = Path(arg)
    if arg.is_file():
        info = {"form": "manifest", "arg": str(arg), "manifest": str(arg),
                "manifest_sha256": _sha256_file(arg), "dir": str(arg.parent)}
        built = json.loads(arg.read_text(encoding="utf-8")).get("built")
        if not isinstance(built, list):
            raise BuildError(f"wrongmod manifest {arg} has no 'built' list")
        mapping, explicit = {}, {}
        for e in built:
            if isinstance(e, dict) and e.get("base") and e.get("synth_base"):
                mapping[str(e["base"])] = str(e["synth_base"])
                for kk in ("capture", "path", "file"):
                    if e.get(kk):
                        explicit[str(e["base"])] = str(e[kk])
        info["explicit_paths"] = explicit
        return mapping, arg.parent, info
    if arg.is_dir():
        manifest = arg / "wrongmod_manifest.json"
        if manifest.is_file() and not list(arg.glob("*__capture.npz")):
            mapping, _, sub = _wrongmod_mapping(manifest)
            sub["form"] = "dir_manifest"
            sub["arg"] = str(arg)
            return mapping, arg, sub
        mapping = {}
        for p in sorted(arg.glob("*__capture.npz")):
            synth = p.name[:-len(CAPTURE_SUFFIX)]
            if synth.endswith(WRONGMOD_SUFFIX):
                mapping[synth[:-len(WRONGMOD_SUFFIX)]] = synth
        return mapping, arg, {"form": "dir_scan", "arg": str(arg), "dir": str(arg),
                              "manifest": None, "manifest_sha256": None}
    raise BuildError(f"--wrongmod-captures {arg} is neither a file nor a directory")


def _resolve_span(host_segs, mod_segs, k: int, mode: str = "A1"):
    """(host_positions, mod_positions) segment indices, runner anchored
    semantics for mode A1 (suffix, k rows after the diff) or A2 (the
    differing segment itself; k ignored, runner parity)."""
    if mode not in ("A1", "A2"):
        raise BuildError(f"unknown anchored mode {mode!r}")
    if _ap is not None:
        spec = {"mode": mode}
        if mode == "A1":
            spec["k"] = int(k)
        return _ap.resolve_anchored_span(list(host_segs), list(mod_segs), spec)
    al = _asp.classify_pair(list(host_segs), list(mod_segs))
    if al.verdict == "INSERTION_2TOK":
        return _asp.a1_span(al, int(k)) if mode == "A1" else _asp.a2_span(al)
    if al.verdict == "SUBSTITUTION_SPAN":
        if mode == "A1":
            return _asp.segment_suffix_span(al, int(k))
        (d,) = _asp.substitution_span(al)
        return (d,), (d,)
    raise BuildError(f"anchored spans require INSERTION_2TOK or SUBSTITUTION_SPAN, got {al.verdict}")


def _resolve_a1(host_segs, mod_segs, k: int):
    """(host_positions, mod_positions) segment indices, runner A1 semantics."""
    return _resolve_span(host_segs, mod_segs, k, "A1")


def _polarity_ok(host_sym: str, mod_sym: str) -> bool:
    """Same base symbol after stripping combining marks (e.g. a vs a+tilde)."""
    def _base(s):
        return "".join(ch for ch in str(s) if not unicodedata.category(ch).startswith("M"))
    hb, mb = _base(host_sym), _base(mod_sym)
    return bool(hb) and hb == mb


def _load_npz(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: np.array(z[k], copy=True) for k in z.files}
    except Exception as exc:
        raise BuildError(f"cannot load capture {path}: {exc}") from exc


def _capture_path(root: Path, base: str) -> Path:
    exact = Path(root) / f"{base}{CAPTURE_SUFFIX}"
    if exact.is_file():
        return exact
    safe = Path(root) / f"{_safe_name(base)}{CAPTURE_SUFFIX}"
    return safe if safe.is_file() else exact


def _extract(capture, cond: str, layer_int: int, seg_positions, label: str):
    """Rows at offset+pos for one condition/layer (runner donor convention).

    Returns (rows (k, dim) float64 copy, info dict). Validates the prefill
    key, finite matrix, extras, and rows == offset + n_segments + 1."""
    key = _prefill_key(layer_int, cond)
    if key not in capture:
        raise BuildError(f"{label}: capture lacks prefill key {key!r}")
    arr = np.asarray(capture[key])
    try:
        shape = _validate_matrix(arr, label=f"{label} {key}")
    except BuildError:
        raise
    except Exception as exc:
        raise BuildError(f"{label} {key}: {exc}") from exc
    offset = _offset(capture, cond)
    segs = _segments(capture, cond)
    if int(shape[0]) != offset + len(segs) + 1:
        raise BuildError(f"{label} {key}: {shape[0]} rows != offset {offset} + segments "
                         f"{len(segs)} + 1; refusing a misaligned prefill sequence")
    abs_rows = [int(offset) + int(p) for p in seg_positions]
    if any(p < 0 or int(p) >= len(segs) for p in seg_positions):
        raise BuildError(f"{label} {key}: segment positions {list(seg_positions)} outside "
                         f"the {len(segs)} stored segments; refusing")
    rows = np.array(arr[abs_rows], dtype=np.float64, copy=True)
    if not np.all(np.isfinite(rows)):
        raise BuildError(f"{label} {key}: non-finite values at anchored rows {abs_rows}")
    return rows, {"key": key, "offset": int(offset), "abs_rows": [int(x) for x in abs_rows],
                  "shape": [int(shape[0]), int(shape[1])]}


def _process_pair(pair, captures_root, wrong_dir, wrong_mapping, wrong_info,
                  layers, k, refusals, mode="A1"):
    """-> (record, host_rows_by_layer, wrong_rows_by_layer) for one pair."""
    base = pair["base"]
    rec = {"pair_id": base, "base": base, "source": pair["source"],
           "host_filename": pair["host"]["filename"], "mod_filename": pair["mod"]["filename"],
           "verdict": None, "diff_index": None, "segment_counts": {},
           "positions": {"host_seg": None, "mod_seg": None, "wrong_seg": None},
           "polarity": None, "captures": {"hostmod": None, "wrongmod": None},
           "layers": {}, "qualification": {"qualified": False, "reasons": []}}
    reasons = rec["qualification"]["reasons"]

    def _refuse(kind, reason, layer=None):
        reasons.append(reason)
        refusals.append({"pair_id": base, "layer": layer, "kind": kind, "reason": reason})

    path = _capture_path(captures_root, base)
    if not path.is_file():
        _refuse("missing_capture", f"host/mod capture not found: {path}")
        return rec, {}, {}
    sha = _sha256_file(path)
    rec["captures"]["hostmod"] = {"file": str(path), "sha256": sha}
    try:
        capture = _load_npz(path)
    except BuildError as exc:
        _refuse("schema_mismatch", str(exc))
        return rec, {}, {}
    stored = _stored_tokens(capture)
    try:
        expected = _pair_tokens_hash(pair["host"], pair["mod"])
    except BuildError as exc:
        _refuse("schema_mismatch", str(exc))
        return rec, {}, {}
    rec["captures"]["hostmod"]["tokens_hash"] = stored
    rec["captures"]["hostmod"]["tokens_hash_expected"] = expected
    if stored is None or stored != expected:
        _refuse("tokens_mismatch", f"tokens_hash mismatch (stored={stored!r}, expected={expected!r})")
        return rec, {}, {}
    try:
        host_segs = _segments(capture, "host")
        mod_segs = _segments(capture, "mod")
    except BuildError as exc:
        _refuse("schema_mismatch", str(exc))
        return rec, {}, {}
    rec["segment_counts"] = {"host": len(host_segs), "mod": len(mod_segs)}
    al = _asp.classify_pair(host_segs, mod_segs)
    rec["verdict"] = al.verdict
    rec["common_prefix"] = int(al.common_prefix)
    rec["common_suffix"] = int(al.common_suffix)
    if al.verdict != "SUBSTITUTION_SPAN":
        _refuse("qualification_geometry",
                f"verdict {al.verdict} is outside the locked symbol-coordinate stratum "
                "(single-diff substitution required)")
        return rec, {}, {}
    try:
        (d,) = _asp.substitution_span(al)
    except Exception as exc:
        _refuse("qualification_geometry", f"single-diff assert failed: {exc}")
        return rec, {}, {}
    rec["diff_index"] = int(d)
    pol_ok = _polarity_ok(host_segs[d], mod_segs[d])
    rec["polarity"] = {"host_symbol": host_segs[d], "mod_symbol": mod_segs[d], "ok": bool(pol_ok)}
    if not pol_ok:
        _refuse("qualification_polarity",
                f"polarity assert failed at diff {d}: host {host_segs[d]!r} vs mod {mod_segs[d]!r} "
                "do not share a base symbol after stripping combining marks")
        return rec, {}, {}
    try:
        h_pos, m_pos = _resolve_span(host_segs, mod_segs, k, mode)
    except Exception as exc:
        if mode == "A1":
            _refuse("qualification_suffix",
                    f"A1 suffix span refused (suffix < k={k}?): {exc}")
        else:
            _refuse("qualification_suffix",
                    f"A2 anchored span refused (mode={mode}, k={k}): {exc}")
        return rec, {}, {}
    rec["positions"]["host_seg"] = [int(x) for x in h_pos]
    rec["positions"]["mod_seg"] = [int(x) for x in m_pos]

    host_rows, wrong_rows = {}, {}
    layer_ok = True
    for layer_int in layers:
        lrec = {"host": None, "mod": None, "wrong_abs_rows": None,
                "wrong_status": "absent_key"}
        try:
            h_rows, h_info = _extract(capture, "host", layer_int, h_pos, f"pair {base!r}")
            m_rows, m_info = _extract(capture, "mod", layer_int, m_pos, f"pair {base!r}")
        except Exception as exc:
            layer_ok = False
            _refuse("schema_mismatch", str(exc), layer=int(layer_int))
            rec["layers"][str(layer_int)] = lrec
            continue
        lrec["host"] = h_info
        lrec["mod"] = m_info
        host_rows[int(layer_int)] = {"host": h_rows, "mod": m_rows}
        rec["layers"][str(layer_int)] = lrec

    wrong_capture, wrong_sha = None, None
    synth = wrong_mapping.get(base)
    if synth:
        explicit = (wrong_info.get("explicit_paths") or {}).get(base)
        wpath = Path(explicit) if explicit else _capture_path(wrong_dir, synth)
        if wpath.is_file():
            wrong_sha = _sha256_file(wpath)
            rec["captures"]["wrongmod"] = {"file": str(wpath), "sha256": wrong_sha,
                                           "synth_base": synth}
            try:
                wrong_capture = _load_npz(wpath)
            except BuildError as exc:
                for layer_int in layers:
                    rec["layers"].setdefault(str(layer_int), {"wrong_status": "absent_key"})
                    rec["layers"][str(layer_int)]["wrong_status"] = "geometry_refusal"
                    _refuse("wrong_schema", str(exc), layer=int(layer_int))
                layer_ok = False
        else:
            rec["captures"]["wrongmod"] = {"file": str(wpath), "sha256": None,
                                           "synth_base": synth, "missing": True}
    if wrong_capture is not None:
        try:
            w_host_segs = _segments(wrong_capture, "host")
            wrong_segs = _segments(wrong_capture, "mod")
            if w_host_segs != list(host_segs):
                raise BuildError("wrongmod capture segments__host != host/mod capture segments__host")
            if _stored_tokens(wrong_capture) is None:
                raise BuildError("wrongmod capture stores no tokens_hash")
            _wh, w_pos = _resolve_span(host_segs, wrong_segs, k, mode)
            if [int(x) for x in _wh] != rec["positions"]["host_seg"]:
                raise BuildError(f"wrongmod host anchor {list(_wh)} != host/mod anchor "
                                 f"{rec['positions']['host_seg']}")
            rec["positions"]["wrong_seg"] = [int(x) for x in w_pos]
            rec["segment_counts"]["wrong"] = len(wrong_segs)
        except Exception as exc:
            for layer_int in layers:
                rec["layers"].setdefault(str(layer_int), {"wrong_status": "absent_key"})
                rec["layers"][str(layer_int)]["wrong_status"] = "geometry_refusal"
                _refuse("wrong_geometry", str(exc), layer=int(layer_int))
            layer_ok = False
            wrong_capture = None
    if wrong_capture is not None:
        for layer_int in layers:
            lrec = rec["layers"].setdefault(str(layer_int), {"wrong_status": "absent_key"})
            key = _prefill_key(layer_int, "mod")
            if key not in wrong_capture:
                lrec["wrong_status"] = "absent_key"
                continue
            try:
                w_rows, w_info = _extract(wrong_capture, "mod", layer_int, w_pos, f"pair {base!r} wrongmod")
            except Exception as exc:
                lrec["wrong_status"] = "geometry_refusal"
                _refuse("wrong_schema", str(exc), layer=int(layer_int))
                layer_ok = False
                continue
            lrec["wrong_status"] = "ok"
            lrec["wrong_abs_rows"] = w_info["abs_rows"]
            lrec["wrong_key"] = w_info["key"]
            lrec["wrong_offset"] = w_info["offset"]
            wrong_rows[int(layer_int)] = w_rows
    else:
        for layer_int in layers:
            lrec = rec["layers"].setdefault(str(layer_int), {"wrong_status": "absent_key"})
            if lrec.get("wrong_status") != "geometry_refusal":
                lrec["wrong_status"] = ("absent_file" if synth and (rec["captures"]["wrongmod"] or {}).get("missing")
                                        else "absent_manifest" if not synth else "absent_key")
    rec["qualification"]["qualified"] = bool(layer_ok and len(host_rows) == len(layers))
    return rec, host_rows, wrong_rows


def _listing(root):
    if root is None or not Path(root).is_dir():
        return []
    return [{"name": p.name, "sha256": _sha256_file(p)}
            for p in sorted(Path(root).glob("*.npz"))]


def _write_receipt(out_dir: Path, receipt: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "build_receipt.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=Path, required=True, help="panel .jsonl (host/mod rows)")
    ap.add_argument("--captures-root", type=Path, required=True,
                    help="dir holding <base>__capture.npz pair captures (--prefill-capture)")
    ap.add_argument("--wrongmod-captures", type=Path, required=True,
                    help="wrong-modifier captures dir, or wrongmod_manifest.json "
                         "(build_wrongmod layout; manifest form assumes captures beside it)")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="delta_<pair>_L<layer>.npz + build_receipt.json go here")
    ap.add_argument("--k", type=int, default=1, help="anchored suffix rows (default 1; runner allows 1|2)")
    ap.add_argument("--mode", choices=["A1", "A2"], default="A1",
                    help="anchored mode: A1 suffix (default, frozen A3 behaviour) "
                         "or A2 segment-final (sec.68 follow-up)")
    ap.add_argument("--layers", action="append", default=None, metavar="N[,N...]",
                    help="layer index/indices, repeatable or comma-list (default 12)")
    args = ap.parse_args(argv)
    if isinstance(args.k, bool) or args.k < 1:
        ap.error("--k must be an int >= 1")
    try:
        layers = _parse_layers(args.layers)
    except BuildError as exc:
        ap.error(str(exc))
    out_dir = Path(args.out_dir)
    refusals: list = []
    receipt = {"schema": SCHEMA, "tool": "a3_build_deltas",
               "params": {"k": int(args.k), "mode": args.mode,
                          "layers": [int(x) for x in layers],
                          "coordinate_system": COORDINATE_SYSTEM, "floor": FLOOR},
               "panel": None, "captures_root": {"path": str(args.captures_root), "listing": []},
               "wrongmod": None, "estimator_universe": [], "below_floor": False,
               "counts": {"panel_pairs": 0, "qualified": 0, "excluded": 0, "refusals": 0},
               "pairs": [], "layers": {}, "refusals": refusals}
    try:
        panel_text = Path(args.panel).read_text(encoding="utf-8")
        rows = [json.loads(l) for l in panel_text.splitlines() if l.strip()]
        panel_sha = hashlib.sha256(Path(args.panel).read_bytes()).hexdigest()
    except Exception as exc:
        refusals.append({"pair_id": None, "layer": None, "kind": "panel_error",
                         "reason": f"cannot read panel {args.panel}: {exc}"})
        receipt["counts"]["refusals"] = len(refusals)
        _write_receipt(out_dir, receipt)
        print(f"a3_build_deltas: panel refusal: {exc}", file=sys.stderr)
        return 2
    receipt["panel"] = {"path": str(args.panel), "sha256": panel_sha, "n_rows": len(rows)}
    receipt["captures_root"]["listing"] = _listing(args.captures_root)
    pairs, problems = _discover_pairs(rows)
    for prob in problems:
        refusals.append({"pair_id": None, "layer": None, "kind": "panel_discovery", "reason": prob})
    receipt["counts"]["panel_pairs"] = len(pairs)
    if not Path(args.captures_root).is_dir():
        refusals.append({"pair_id": None, "layer": None, "kind": "missing_capture",
                         "reason": f"captures root is not a directory: {args.captures_root}"})
    try:
        wrong_mapping, wrong_dir, wrong_info = _wrongmod_mapping(args.wrongmod_captures)
    except Exception as exc:
        wrong_mapping, wrong_dir, wrong_info = {}, None, {"form": "error", "arg": str(args.wrongmod_captures)}
        refusals.append({"pair_id": None, "layer": None, "kind": "wrongmod_discovery",
                         "reason": str(exc)})
    receipt["wrongmod"] = {"info": wrong_info, "mapping": dict(sorted(wrong_mapping.items())),
                           "listing": _listing(wrong_dir) if wrong_dir else []}
    records, rows_store = [], {}
    for pair in pairs:
        rec, host_rows, wrong_rows = _process_pair(
            pair, Path(args.captures_root), wrong_dir, wrong_mapping,
            wrong_info if isinstance(wrong_info, dict) else {}, layers, int(args.k), refusals,
            mode=args.mode)
        records.append(rec)
        if rec["qualification"]["qualified"]:
            rows_store[pair["base"]] = (host_rows, wrong_rows)
    receipt["pairs"] = records
    universe = sorted(rows_store)
    receipt["estimator_universe"] = universe
    receipt["below_floor"] = len(universe) < FLOOR
    receipt["counts"]["qualified"] = len(universe)
    receipt["counts"]["excluded"] = len(pairs) - len(universe) + len(problems)
    if len(universe) < 2:
        refusals.append({"pair_id": None, "layer": None, "kind": "insufficient_universe",
                         "reason": f"qualifying pairs = {len(universe)} (< 2); no LOO Delta can be estimated"})
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {pid: records_by_id(records)[pid]["captures"]["hostmod"]["sha256"] for pid in universe}
    for layer_int in layers:
        lkey = str(int(layer_int))
        lrec = {"form": None, "files": [], "wrong_status_by_pair": {}}
        receipt["layers"][lkey] = lrec
        if len(universe) < 2:
            lrec["form"] = "refused_insufficient_universe"
            continue
        statuses = {}
        for pid in universe:
            statuses[pid] = records_by_id(records)[pid]["layers"][lkey].get("wrong_status", "absent_key")
        lrec["wrong_status_by_pair"] = statuses
        vals = set(statuses.values())
        if vals == {"ok"}:
            form = "full"
        elif all(v.startswith("absent") for v in vals):
            form = "tgt_only"
        else:
            form = "refused_mixed_wrong"
            lrec["form"] = form
            refusals.append({"pair_id": None, "layer": int(layer_int), "kind": "mixed_wrong",
                             "reason": f"wrong-modifier rows present for some estimators only at "
                                       f"L{layer_int}: {statuses}; refusing subset averaging (a3_steering semantics)"})
            continue
        lrec["form"] = form
        rows_by_pair = {}
        for pid in universe:
            host_rows, wrong_rows = rows_store[pid]
            rows_by_pair[pid] = {"host": host_rows[int(layer_int)]["host"],
                                 "mod": host_rows[int(layer_int)]["mod"],
                                 "wrong": wrong_rows.get(int(layer_int)) if form == "full" else None}
        try:
            all_deltas = _a3.compute_all_loo_deltas(rows_by_pair, layer=int(layer_int),
                                                    capture_hashes=hashes,
                                                    coordinate_system=COORDINATE_SYSTEM)
        except Exception as exc:
            lrec["form"] = "refused_builder"
            refusals.append({"pair_id": None, "layer": int(layer_int), "kind": "builder_refusal",
                             "reason": str(exc)})
            continue
        for pid in universe:
            fname = f"delta_{pid}_L{int(layer_int)}.npz"
            fpath = out_dir / fname
            _a3.write_delta_file(fpath, all_deltas[pid])
            lrec["files"].append({"held_out_pair_id": pid, "file": fname,
                                  "sha256": _sha256_file(fpath),
                                  "norms": all_deltas[pid]["norms"],
                                  "vector_names": all_deltas[pid]["provenance"]["vector_names"],
                                  "estimator_pair_ids": all_deltas[pid]["estimator_pair_ids"]})
    receipt["counts"]["refusals"] = len(refusals)
    _write_receipt(out_dir, receipt)
    n_files = sum(len(v["files"]) for v in receipt["layers"].values())
    print(f"a3_build_deltas: pairs={len(pairs)} qualified={len(universe)} "
          f"below_floor={receipt['below_floor']} delta_files={n_files} refusals={len(refusals)} "
          f"receipt={out_dir / 'build_receipt.json'}")
    return 1 if refusals else 0


def records_by_id(records):
    return {r["pair_id"]: r for r in records}


if __name__ == "__main__":
    sys.exit(main())
