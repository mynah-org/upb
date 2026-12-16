#!/usr/bin/env python3
"""Checkpoint transplant builder: tensor-subset swaps between two checkpoints.

Problem (§26.1 EOS causal localisation, ``docs/SUPERVISED_TRACK.md:1638-1685``)
------------------------------------------------------------------------------
Two derived checkpoints are needed, each a *seam-controlled* graft of one
module from a donor checkpoint into a base checkpoint, everything else
byte-for-byte the base's:

* **S1** -- CTRL@2000 (PV-clean) + the W2 ``out_eos`` head: degradation
  there measures the seam penalty directly (``SUPERVISED_TRACK.md:1663-1665``).
* **S2** -- W2 + the child (B3@500) ``out_eos`` head (reverse transplant):
  must reproduce the child failure polarity (``:1666-1667``).

Later encoder/backbone swaps use the same tool with wider patterns.
Parents and donors are only read; the output is a new file plus a receipt.
A rescue failure without the S1/S2 seam controls (and S3) is
uninterpretable and must not be read as H3 (``:1673-1674``); this tool
builds the controlled objects, it makes no capability claim.

Why a new tool (existing derived-checkpoint builders cannot do this)
---------------------------------------------------------------------
* ``experiments/r9/next/derive_eos_ckpt.py:19,30-49`` replaces the EOS head
  *in one weight set only*, from a separate head file -- the opposite of
  the S1/S2 requirement that raw and EMA stay consistent.
* ``experiments/r9/next/derive_chimera.py:38-41`` swaps the *whole* ``cpe``
  dict between two arms of the same parent (refusals at ``:29-34``) and
  nulls the optimizer; no tensor-subset selection.
* ``experiments/r9/next/derive_merge.py:2-6,82-83,120`` builds an
  arithmetic merge ``P + lam*((A-P)+(B-P))`` over whole equal tensor sets
  of one parent; it never transplants a subset verbatim.
* ``experiments/r9/next/derive_weights_mix.py:45-64,132-133`` moves one
  checkpoint's *own* raw tensors toward its *own* EMA for given prefixes;
  there is only one source checkpoint, so a cross-checkpoint graft is
  inexpressible, and it nulls optimizer and EMA.

Checkpoint format (verified in code)
-------------------------------------
``upbn/acquire3.py:683-689`` saves::

    {"schema", "step", "model": model.state_dict(), "cpe": enc.state_dict(),
     "cpe_config", "ema": ema.shadow | None, "optimizer", "acq_sampler",
     "sampler_order", "sampler_pos", "completed_passes", "rng_python",
     "rng_cpu", "rng_cuda", "rng_flow", "config", "clip_stats", "parent",
     "exposure_rows"}

by ``torch.save`` to a ``.tmp`` file, fsync, ``os.replace``
(``acquire3.py:690-695``; directory sync at ``:218-224``) -- the atomicity
convention this tool follows. Reading with ``--weights ema`` overlays
``ck["ema"]["<group>.<name>"]`` onto the raw state dicts, each EMA tensor
cast to the raw tensor's dtype (``acquire3.py:424-433``, the ``weights_of``
closure; same overlay in generation/eval at
``scripts/eval_upb_native.py:477-487``). The EMA shadow holds *trainable*
parameters only -- ``model.<k>`` for ``requires_grad`` model parameters
plus ``cpe.<k>`` for all encoder parameters (``acquire3.py:603-606``),
stored as float clones (``upbn/train.py:300-303``) -- so a tensor absent
from ``ck["ema"]`` (e.g. a frozen ``out_eos``) is read from the raw dict
even under ``--weights ema``. ``experiments/prosody/weight_delta.py:795``
loads with ``torch.load(..., mmap=True, weights_only=False)`` and applies
the same overlay strictly at ``:808-833``; ``weights_only=False`` means:
only load checkpoints you trust.

Tensor-name conventions (flat names, verified)
----------------------------------------------
Patterns match the *flat* qualified names used by the loaders
(``model.<state-dict key>`` / ``cpe.<state-dict key>``; raw state-dict keys
themselves are unqualified, e.g. ``ck["model"]["flow_lm.out_eos.weight"]``
at ``derive_eos_ckpt.py:19``):

* EOS head: ``model.flow_lm.out_eos.{weight,bias}``
* encoder: ``cpe.*`` (``upbn/objective3.py:375-376``)
* backbone: ``model.flow_lm.transformer.*`` (``objective3.py:378-379``;
  192 tensors, ``SUPERVISED_TRACK.md:1670-1671``)
* flow head: ``model.flow_lm.flow_net.*`` (``objective3.py:380-383``;
  66 tensors, ``SUPERVISED_TRACK.md:1671``)

Matching is ``fnmatch.fnmatchcase`` on the full flat name, so ``*`` also
crosses ``.``: ``model.flow_lm.out_eos.*`` selects exactly the head.

Semantics and limits
--------------------
* The swap is applied **per container**: raw ``model``, raw ``cpe`` and
  the EMA dict (keyed by flat names). A tensor present in the base
  container and matched by a pattern takes the donor container's tensor
  (same flat name); in the torch IO path it is cast to the *target*
  container's dtype, detached to CPU and cloned, mirroring the
  cast-to-raw-dtype overlay above. Tensors absent from a base container
  are never invented, and donor-only tensors are never inserted: swaps
  iterate over base names, so a donor tensor with no base counterpart
  keeps the base's (absence of a) tensor. If the head is not in the EMA
  shadow, the EMA container simply has nothing to swap and an
  ``--weights ema`` reading falls back to the transplanted raw tensor.
* A shape mismatch on any matched tensor (in any container) refuses the
  whole transplant (``ValueError``, no output). A pattern matching no
  base tensor, and a matched base tensor absent from the donor container,
  leave the base tensor unchanged and are reported (receipt
  ``missing.patterns`` / ``missing.donor_tensors_by_container``); a clean
  transplant reading requires both to be empty -- read the receipt.
* All other payload fields are preserved verbatim from the base
  checkpoint (same objects), **including its optimizer state, which is
  therefore stale for every swapped tensor**. Derived checkpoints are
  inference/generation objects only: never resume them, never use them
  as a training parent. No provenance key is inserted into the payload
  (unlike the ``chimera`` builders) so that a whole-checkpoint diff
  against the base shows exactly the swapped tensors and nothing else;
  provenance lives in the receipt.
* Refuse-to-overwrite: the output checkpoint, the receipt and their
  ``.tmp`` siblings must not exist; the output must differ from both
  sources. Base and donor must be distinct files unless
  ``--allow-identity`` is given (the identity control: swapping a
  checkpoint with itself must yield a tensor-equal derived file).

Pure core (no torch)
--------------------
``swap_tensors(base_sd, donor_sd, patterns)`` over plain dicts whose
values are tensor-like (a ``.shape`` attribute, as torch/numpy/fakes have)
or nested lists/tuples/scalars: returns ``(new_sd, swapped_names,
missing)`` where ``missing`` is the sorted union of unmatched patterns
and matched base tensor names absent from the donor. Inputs are not
mutated; values are shared, not copied (the IO layer clones via its
adapter). ``swap_checkpoint_payloads`` lifts the same core to whole
checkpoint payloads (raw + EMA containers). ``validate_patterns`` /
``validate_paths`` are the spec checks (non-empty, duplicate-free
patterns; distinct sources; output distinct from sources and receipt).

CLI
---
    derive_transplant.py --base CKPT --donor CKPT --swap PATTERN
                         [--swap PATTERN ...] --out DERIVED.pt
                         [--receipt PATH] [--allow-identity]

The receipt defaults to ``<out>.transplant.json`` beside the output and
records source paths + streamed sha256, patterns, swapped tensor
names/shapes/dtypes per container, counts, missing reports and this
script's sha256. Pattern/path spec errors exit 2 before any checkpoint
is loaded; runtime failures (overwrite refusal, shape mismatch, missing
source) return 1 and leave no output. On success a one-line JSON summary
goes to stdout and any missing report is echoed as a warning on stderr.

Examples (S1/S2 of §26.1)::

    derive_transplant.py --base CTRL2000.pt --donor W2.pt \
        --swap 'model.flow_lm.out_eos.*' --out S1_CTRL2k_plus_W2head.pt
    derive_transplant.py --base W2.pt --donor B3_500.pt \
        --swap 'model.flow_lm.out_eos.*' --out S2_W2_plus_B3head.pt
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

SCHEMA = "upb-transplant/1"
TOOL = "experiments/prosody/derive_transplant.py"
__all__ = [
    "SCHEMA",
    "validate_patterns",
    "validate_paths",
    "swap_tensors",
    "swap_checkpoint_payloads",
    "sha256_streamed",
    "write_transplant",
    "main",
]

_CONTAINERS = ("raw:model", "raw:cpe", "ema")
_GROUPS = ("model", "cpe")


# --------------------------------------------------------------------------
# spec validation
# --------------------------------------------------------------------------

def validate_patterns(patterns) -> tuple:
    """Normalise swap patterns or fail closed.

    Patterns must be a non-empty iterable (not a bare string) of
    non-empty, whitespace-free, duplicate-free strings. Order is kept.
    """
    if isinstance(patterns, (str, bytes)) or patterns is None:
        raise ValueError(f"patterns must be an iterable of pattern strings, got {patterns!r}")
    try:
        items = list(patterns)
    except TypeError as exc:
        raise ValueError(f"patterns must be an iterable of pattern strings, got {type(patterns).__name__}") from exc
    if not items:
        raise ValueError("no swap pattern given: the derived file would be a plain copy of the base")
    seen = set()
    for pat in items:
        if not isinstance(pat, str) or not pat:
            raise ValueError(f"swap patterns must be non-empty strings, got {pat!r}")
        if any(ch.isspace() for ch in pat):
            raise ValueError(f"swap pattern {pat!r} contains whitespace")
        if pat in seen:
            raise ValueError(f"duplicate swap pattern {pat!r}")
        seen.add(pat)
    return tuple(items)


def _same_file(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    return a.exists() and b.exists() and os.path.samefile(a, b)


def validate_paths(base, donor, out, *, receipt=None, allow_identity: bool = False):
    """Check the path spec; return ``(base, donor, out, receipt)`` Paths.

    Sources must be distinct files unless ``allow_identity`` (the
    identity-control case); ``out`` (and ``receipt`` when given) must
    differ from both sources, and ``receipt`` must differ from ``out``.
    Existence/overwrite is *not* checked here -- that is the IO layer's
    refusal, so this function is usable before any file exists.
    """
    base_p, donor_p, out_p = Path(base), Path(donor), Path(out)
    receipt_p = Path(receipt) if receipt is not None else None
    for label, p in (("--base", base_p), ("--donor", donor_p), ("--out", out_p)):
        if str(p) in ("", "."):
            raise ValueError(f"{label}: empty path")
    if _same_file(base_p, donor_p) and not allow_identity:
        raise ValueError(
            f"--base and --donor are the same file ({base_p}); sources must be distinct "
            "(pass --allow-identity for the identity control)")
    if _same_file(out_p, base_p) or _same_file(out_p, donor_p):
        raise ValueError(f"--out {out_p} would overwrite a source checkpoint; refusing")
    if receipt_p is not None and str(receipt_p) in ("", "."):
        raise ValueError("--receipt: empty path")
    if receipt_p is not None:
        if _same_file(receipt_p, out_p):
            raise ValueError(f"--receipt {receipt_p} is the output checkpoint path; refusing")
        if _same_file(receipt_p, base_p) or _same_file(receipt_p, donor_p):
            raise ValueError(f"--receipt {receipt_p} would overwrite a source checkpoint; refusing")
    return base_p, donor_p, out_p, receipt_p


# --------------------------------------------------------------------------
# pure core over plain dicts
# --------------------------------------------------------------------------

def _shape_of(value, ctx: str) -> tuple:
    """Shape of a tensor-like value (``.shape``, nested list/tuple, scalar)."""
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            dims = tuple(shape)
        except TypeError as exc:
            raise ValueError(f"{ctx}: .shape {shape!r} is not a sequence of dimensions") from exc
        for d in dims:
            if isinstance(d, bool) or not isinstance(d, int) or d < 0:
                raise ValueError(f"{ctx}: .shape {dims!r} holds a non-dimension {d!r}")
        return dims
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        child = _shape_of(value[0], ctx)
        for item in value[1:]:
            if _shape_of(item, ctx) != child:
                raise ValueError(f"{ctx}: ragged nested sequence has no single shape")
        return (len(value),) + child
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return ()
    raise TypeError(f"{ctx}: expected a tensor-like value (.shape) or nested list/tuple/scalar, "
                    f"got {type(value).__name__}")


def _dtype_str(value):
    dtype = getattr(value, "dtype", None)
    return str(dtype) if dtype is not None else None


def _validate_sd(sd, label: str) -> dict:
    if isinstance(sd, (str, bytes)) or not isinstance(sd, Mapping):
        raise TypeError(f"{label} must be a mapping tensor name -> value, got {type(sd).__name__}")
    for name in sd:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label}: tensor names must be non-empty strings, got {name!r}")
    return dict(sd)


def _swap_impl(base_sd, donor_sd, patterns, *, adapt=None) -> tuple[dict, dict]:
    """Swap on one flat dict; return (new_sd, info). Shapes refuse, absence reports."""
    base = _validate_sd(base_sd, "base_sd")
    donor = _validate_sd(donor_sd, "donor_sd")
    new = dict(base)
    matched: set = set()
    swapped: list = []
    tensors: list = []
    missing_donor: list = []
    for name in base:
        hits = [p for p in patterns if fnmatch.fnmatchcase(name, p)]
        if not hits:
            continue
        matched.update(hits)
        if name not in donor:
            missing_donor.append(name)
            continue
        b_shape = _shape_of(base[name], f"base_sd[{name!r}]")
        d_shape = _shape_of(donor[name], f"donor_sd[{name!r}]")
        if b_shape != d_shape:
            raise ValueError(f"shape mismatch for tensor {name!r}: base {list(b_shape)} != donor {list(d_shape)}")
        new[name] = adapt(donor[name], base[name]) if adapt is not None else donor[name]
        swapped.append(name)
        tensors.append({"tensor": name, "shape": list(b_shape), "dtype": _dtype_str(base[name])})
    info = {
        "swapped": sorted(swapped),
        "missing_patterns": [p for p in patterns if p not in matched],
        "missing_donor_tensors": sorted(missing_donor),
        "tensors": sorted(tensors, key=lambda t: t["tensor"]),
    }
    return new, info


def swap_tensors(base_sd, donor_sd, patterns) -> tuple[dict, list, list]:
    """Transplant pattern-matched tensors from ``donor_sd`` into ``base_sd``.

    Returns ``(new_sd, swapped_names, missing)``: a new dict (inputs not
    mutated, values shared) with every base tensor whose name matches any
    ``fnmatchcase`` pattern replaced by the donor's same-named tensor;
    ``swapped_names`` sorted; ``missing`` the sorted union of patterns
    that matched no base tensor and matched base tensor names absent
    from the donor (those stay at their base value). A shape mismatch on
    a matched tensor present on both sides raises ``ValueError``.
    """
    pats = validate_patterns(patterns)
    new, info = _swap_impl(base_sd, donor_sd, pats)
    missing = sorted(set(info["missing_patterns"]) | set(info["missing_donor_tensors"]))
    return new, info["swapped"], missing


def _flat_raw(container, group: str, label: str) -> dict:
    name = _validate_sd(container, label)
    return {f"{group}.{k}": v for k, v in name.items()}


def _validated_ema_flat(ck, label: str):
    """ck['ema'] as a flat dict, or None when the base carries no EMA.

    Keys must be ``<model|cpe>.<name>`` with a raw counterpart -- the
    strictness of ``weight_delta.load_checkpoint``
    (``experiments/prosody/weight_delta.py:808-833``): a checkpoint whose
    EMA cannot overlay its raw dict is refused, not half-transplanted.
    """
    ema = ck.get("ema")
    if ema is None:
        return None
    flat = _validate_sd(ema, f"{label}['ema']")
    raw_names = {f"{g}.{k}" for g in _GROUPS for k in ck[g]}
    for key in flat:
        if "." not in key:
            raise ValueError(f"{label}['ema']: malformed EMA key {key!r}; expected '<group>.<name>'")
        group, rest = key.split(".", 1)
        if group not in _GROUPS or not rest:
            raise ValueError(f"{label}['ema']: EMA key {key!r} targets unknown group {group!r}; "
                             f"expected one of {list(_GROUPS)}")
        if key not in raw_names:
            raise ValueError(f"{label}['ema']: EMA key {key!r} has no raw counterpart to overlay")
    return flat


def swap_checkpoint_payloads(base_ck, donor_ck, patterns, *, adapt=None) -> tuple[dict, dict]:
    """Transplant into a whole checkpoint payload (raw ``model``/``cpe`` + EMA).

    ``base_ck``/``donor_ck`` are acquire3-style payload dicts (see the
    module docstring). Returns ``(new_ck, info)`` where ``new_ck`` is a
    shallow copy of ``base_ck`` with the three tensor containers replaced
    by swapped copies and every other field the *same object* as the
    base's (optimizer included -- carried unswapped, inference-only).
    Neither input payload nor its containers are mutated. ``adapt``,
    when given, maps ``(donor_value, base_value)`` to the stored value
    (the torch IO layer uses it to cast/clone); the pure core stores the
    donor's value itself. ``info`` is JSON-serialisable receipt material
    (per-container swapped names+shapes, missing patterns/donor tensors).
    """
    pats = validate_patterns(patterns)
    for label, ck in (("base_ck", base_ck), ("donor_ck", donor_ck)):
        if isinstance(ck, (str, bytes)) or not isinstance(ck, Mapping):
            raise TypeError(f"{label} must be a checkpoint payload mapping, got {type(ck).__name__}")
        for group in _GROUPS:
            if group not in ck:
                raise ValueError(f"{label}: checkpoint is missing {group!r}; expected an acquire3-style "
                                 "payload with 'model' and 'cpe' state dicts")

    base_ema = _validated_ema_flat(base_ck, "base_ck")
    donor_ema = _validated_ema_flat(donor_ck, "donor_ck")

    new_ck = dict(base_ck)
    containers: dict = {}
    present = []
    for group in _GROUPS:
        label = f"raw:{group}"
        base_flat = _flat_raw(base_ck[group], group, f"base_ck[{group!r}]")
        donor_flat = _flat_raw(donor_ck[group], group, f"donor_ck[{group!r}]")
        new_flat, info = _swap_impl(base_flat, donor_flat, pats, adapt=adapt)
        new_ck[group] = {k: new_flat[f"{group}.{k}"] for k in base_ck[group]}
        containers[label] = {"present": True, **info}
        present.append(label)
    if base_ema is None:
        containers["ema"] = {"present": False, "swapped": [], "missing_patterns": [],
                             "missing_donor_tensors": [], "tensors": []}
    else:
        new_ema, info = _swap_impl(base_ema, donor_ema or {}, pats, adapt=adapt)
        new_ck["ema"] = {k: new_ema[k] for k in base_ema}
        containers["ema"] = {"present": True, **info}
        present.append("ema")

    union = sorted({n for c in present for n in containers[c]["swapped"]})
    global_missing = [p for p in pats if all(p in containers[c]["missing_patterns"] for c in present)]
    info = {
        "patterns": list(pats),
        "containers": containers,
        "swapped_tensor_names": union,
        "missing_patterns": global_missing,
        "tensors": [
            {"container": c, **t} for c in _CONTAINERS if c in containers for t in containers[c]["tensors"]
        ],
        "counts": {
            **{c: len(containers[c]["swapped"]) for c in _CONTAINERS},
            "total_container_swaps": sum(len(containers[c]["swapped"]) for c in present),
            "unique_tensors_swapped": len(union),
        },
    }
    return new_ck, info


# --------------------------------------------------------------------------
# IO (torch imported lazily, inside the functions only)
# --------------------------------------------------------------------------

def sha256_streamed(path) -> str:
    """sha256 of a file, streamed in chunks (never loads it whole)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _load_torch_checkpoint(path):
    """mmap-load a checkpoint payload (trusted files only: pickle payload)."""
    import torch  # local by design: the module imports without torch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    return torch.load(p, map_location="cpu", mmap=True, weights_only=False)


def _save_torch_checkpoint(payload, tmp_path) -> None:
    import torch  # local by design

    torch.save(payload, tmp_path)


def _make_torch_adapt(torch):
    """Donor value -> owned CPU copy cast to the base container's dtype."""

    def adapt(donor_value, base_value):
        if torch.is_tensor(donor_value):
            target = base_value.dtype if torch.is_tensor(base_value) else donor_value.dtype
            return donor_value.detach().cpu().to(target).clone()
        if hasattr(donor_value, "astype") and getattr(base_value, "dtype", None) is not None:
            return donor_value.astype(base_value.dtype, copy=True)
        return donor_value

    return adapt


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_and_replace(tmp: Path, final: Path) -> None:
    with tmp.open("r+b") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    _sync_dir(final.parent)


def _write_receipt_atomic(path: Path, obj) -> None:
    if path.exists():
        raise FileExistsError(f"receipt {path} already exists; refusing to overwrite")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        raise FileExistsError(f"temporary receipt {tmp} already exists; refusing to overwrite")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_transplant(base, donor, out, patterns, *, receipt=None, allow_identity: bool = False,
                     loader=None, saver=None) -> dict:
    """Build the derived checkpoint + receipt; return the receipt dict.

    ``loader(path) -> payload`` and ``saver(payload, tmp_path)`` may be
    injected (tests); without them checkpoints are mmap-loaded and
    ``torch.save``d, and swapped tensors are cast/cloned to the target
    container. Refuses (``FileExistsError``) when the output, receipt or
    either ``.tmp`` sibling already exists; saves via tmp + fsync +
    ``os.replace`` so a failure leaves no derived file. Sources are only
    ever read.
    """
    pats = validate_patterns(patterns)
    receipt_path_in = Path(receipt) if receipt is not None else None
    base_p, donor_p, out_p, _ = validate_paths(base, donor, out, receipt=receipt_path_in,
                                               allow_identity=allow_identity)
    receipt_p = receipt_path_in or Path(str(out_p) + ".transplant.json")
    validate_paths(base_p, donor_p, out_p, receipt=receipt_p, allow_identity=allow_identity)

    for label, src in (("base", base_p), ("donor", donor_p)):
        if not src.is_file():
            raise FileNotFoundError(f"{label} checkpoint not found: {src}")
    tmp_out = out_p.with_name(out_p.name + ".tmp")
    for label, p in (("output", out_p), ("receipt", receipt_p), ("temporary output", tmp_out),
                     ("temporary receipt", receipt_p.with_name(receipt_p.name + ".tmp"))):
        if p.exists():
            raise FileExistsError(f"{label} {p} already exists; refusing to overwrite")

    base_sha = sha256_streamed(base_p)
    donor_sha = sha256_streamed(donor_p)
    script_sha = sha256_streamed(Path(__file__).resolve())

    out_p.parent.mkdir(parents=True, exist_ok=True)
    receipt_p.parent.mkdir(parents=True, exist_ok=True)

    if loader is None:
        import torch  # local by design

        adapt = _make_torch_adapt(torch)
        load = _load_torch_checkpoint
    else:
        adapt = None
        load = loader
    save = saver or _save_torch_checkpoint

    base_ck = load(base_p)
    donor_ck = load(donor_p)
    try:
        new_ck, info = swap_checkpoint_payloads(base_ck, donor_ck, pats, adapt=adapt)
        try:
            save(new_ck, tmp_out)
        except BaseException:
            try:
                tmp_out.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        _fsync_and_replace(tmp_out, out_p)
    finally:
        del base_ck, donor_ck

    containers = info["containers"]
    receipt_obj = {
        "schema": SCHEMA,
        "tool": TOOL,
        "script_sha256": script_sha,
        "base": {"path": str(base_p), "sha256": base_sha},
        "donor": {"path": str(donor_p), "sha256": donor_sha},
        "out": {"path": str(out_p), "sha256": sha256_streamed(out_p)},
        "patterns": list(pats),
        "identity_control": _same_file(base_p, donor_p),
        "inference_only": True,
        "optimizer": "carried verbatim from the base checkpoint and NOT swapped or updated; "
                     "stale for every swapped tensor -- never resume or train from a derived checkpoint",
        "base_top_level_keys": sorted(str(k) for k in new_ck),
        "ema_present_in_base": containers["ema"]["present"],
        "swapped_tensor_names": info["swapped_tensor_names"],
        "swapped_by_container": {c: containers[c]["swapped"] for c in _CONTAINERS},
        "swapped_tensors": info["tensors"],
        "counts": info["counts"],
        "missing": {
            "patterns": info["missing_patterns"],
            "patterns_by_container": {c: containers[c]["missing_patterns"] for c in _CONTAINERS},
            "donor_tensors_by_container": {c: containers[c]["missing_donor_tensors"] for c in _CONTAINERS},
        },
    }
    _write_receipt_atomic(receipt_p, receipt_obj)
    return receipt_obj


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_args(argv, parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("--base", required=True, help="base checkpoint; the derived file keeps its "
                        "tensors and every other field (read-only)")
    parser.add_argument("--donor", required=True, help="donor checkpoint; matched tensors are taken from it (read-only)")
    parser.add_argument("--swap", action="append", required=True, metavar="PATTERN",
                        help="fnmatchcase pattern on flat tensor names (model.flow_lm.out_eos.*, "
                             "cpe.*, model.flow_lm.transformer.*, model.flow_lm.flow_net.*); repeatable")
    parser.add_argument("--out", required=True, type=Path, help="derived checkpoint path (must not exist)")
    parser.add_argument("--receipt", type=Path, default=None,
                        help="receipt JSON path (default: <out>.transplant.json; must not exist)")
    parser.add_argument("--allow-identity", action="store_true",
                        help="allow --base == --donor (identity control); default refuses identical sources")
    return parser.parse_args(argv)


def main(argv=None, *, loader=None, saver=None) -> int:
    """CLI entry point. ``loader``/``saver`` may be injected (tests).

    Returns 0 on success, 1 on a handled runtime failure (no output is
    written); pattern/path spec errors exit 2 via argparse before any
    checkpoint is loaded.
    """
    parser = argparse.ArgumentParser(
        prog="derive_transplant", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="tensor-subset transplant between two checkpoints (see module docstring)")
    args = _parse_args(argv, parser)
    receipt_path = args.receipt or Path(str(args.out) + ".transplant.json")
    try:
        validate_patterns(args.swap)
        validate_paths(args.base, args.donor, args.out, receipt=receipt_path,
                       allow_identity=args.allow_identity)
    except ValueError as exc:
        parser.error(str(exc))  # exits 2, before any checkpoint is loaded
    try:
        receipt_obj = write_transplant(args.base, args.donor, args.out, args.swap,
                                       receipt=receipt_path, allow_identity=args.allow_identity,
                                       loader=loader, saver=saver)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    missing = receipt_obj["missing"]
    if missing["patterns"] or any(missing["donor_tensors_by_container"].values()):
        print(f"warning: incomplete transplant -- missing patterns {missing['patterns']}, "
              f"missing donor tensors {missing['donor_tensors_by_container']}; "
              "residual base tensors unchanged (see receipt)", file=sys.stderr)
    print(json.dumps({"out": str(args.out), "receipt": str(receipt_path),
                      "unique_tensors_swapped": receipt_obj["counts"]["unique_tensors_swapped"],
                      "container_swaps": receipt_obj["counts"]["total_container_swaps"],
                      "missing_patterns": missing["patterns"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
