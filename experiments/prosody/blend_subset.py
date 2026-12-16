#!/usr/bin/env python3
"""Subset-blend derived-checkpoint builder: linear interpolation on a tensor subset.

Problem (BB-INTERP, overnight EOS/backbone thread; design in
``reviews/20261216_night_eos/REPORT.md`` §2.2, Neon consultation #3 Q1 Rank I1)
------------------------------------------------------------------------------
Backbone grafts proved the transformer block is the causal locus for both
PV500 caps and the PV4000 macro failure (receipt §§6,19,20): transplanting
the *parent* backbone into the child rescues, the child's backbone into the
parent breaks. What is unknown is the dose shape: does a partial
parent<->child backbone (interior alpha) rescue retention while keeping
the child's acquisition, or is the tradeoff linear (no Pareto knee)?

``experiments/prosody/derive_transplant.py`` only swaps (alpha in {0,1}).
``experiments/r9/acq/interp_ckpt.py`` blends whole checkpoints and refuses
parent<->child (``cpe_config``/key mismatch: the child has an added ``fr``
row in ``cpe.lang_film.w``). This tool is the missing middle: blend ONLY
the pattern-matched tensors (``model.flow_lm.transformer.*``), everything
else child-verbatim -- including ``cpe.lang_film.*``, which keeps the
child's shape and values and is never touched.

Semantics
---------
``alpha`` is the weight on the DONOR (parent): ``out = (1-alpha)*base +
alpha*donor`` per matched tensor, per container (raw ``model``, raw
``cpe``, EMA), mirroring ``derive_transplant.swap_checkpoint_payloads``
with an ``adapt`` lerp instead of a verbatim copy. Endpoint identities:
alpha=0 is tensor-equal to the base on the subset (and everywhere);
alpha=1 is tensor-equal to a ``derive_transplant`` swap of the same subset.
A shape mismatch on any matched tensor refuses the whole blend. Patterns
matching nothing / matched tensors absent from the donor are reported in
the receipt (a clean reading requires both empty), exactly as in the
transplant tool. All other payload fields (optimizer included) are carried
verbatim from the base and are STALE for blended tensors: derived files
are inference/generation objects only, never training parents.

Refuse-to-overwrite, atomic tmp+fsync+replace, streamed-sha receipt --
same conventions as ``derive_transplant.py`` (reused, not reimplemented).

Pure core (no torch)
--------------------
``lerp_values(base, donor, alpha)`` over scalars, nested lists/tuples and
tensor-like values supporting arithmetic; ``blend_tensors`` /
``blend_checkpoint_payloads`` lift it to dicts/payloads. The torch IO layer
casts the blend to the base container's dtype and clones.

CLI
---
    blend_subset.py --base CHILD.pt --donor PARENT.pt --alpha 0.5 \
        --blend 'model.flow_lm.transformer.*' --out DERIVED.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.prosody.derive_transplant import (  # noqa: E402
    _CONTAINERS,
    _fsync_and_replace,
    _load_torch_checkpoint,
    _save_torch_checkpoint,
    _sync_dir,
    _validate_sd,
    _write_receipt_atomic,
    sha256_streamed,
    swap_checkpoint_payloads,
    validate_paths,
    validate_patterns,
)

SCHEMA = "upb-blend-subset/1"
TOOL = "experiments/prosody/blend_subset.py"
__all__ = [
    "SCHEMA",
    "validate_alpha",
    "lerp_values",
    "blend_tensors",
    "blend_checkpoint_payloads",
    "write_blend",
    "main",
]


def validate_alpha(alpha) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a number in [0, 1], got {alpha!r}")
    a = float(alpha)
    if not (0.0 <= a <= 1.0) or a != a:  # NaN fails the comparison too
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    return a


def lerp_values(base_value, donor_value, alpha):
    """(1-alpha)*base + alpha*donor over scalars / nested sequences / tensors."""
    a = validate_alpha(alpha)
    if isinstance(base_value, bool) or isinstance(donor_value, bool):
        raise TypeError("cannot blend boolean values")
    if isinstance(base_value, (int, float)) and isinstance(donor_value, (int, float)):
        return (1.0 - a) * float(base_value) + a * float(donor_value)
    if isinstance(base_value, (list, tuple)) and isinstance(donor_value, (list, tuple)):
        if len(base_value) != len(donor_value):
            raise ValueError(f"sequence length mismatch: base {len(base_value)} != donor {len(donor_value)}")
        blended = [lerp_values(b, d, a) for b, d in zip(base_value, donor_value)]
        return type(base_value)(blended) if isinstance(base_value, tuple) else blended
    # tensor-like (torch/numpy): scalar arithmetic elementwise
    try:
        return (1.0 - a) * base_value + a * donor_value
    except TypeError as exc:
        raise TypeError(
            f"cannot blend values of types {type(base_value).__name__} and {type(donor_value).__name__}"
        ) from exc


def blend_tensors(base_sd, donor_sd, patterns, alpha):
    """Blend pattern-matched tensors of ``base_sd`` toward ``donor_sd``.

    Returns ``(new_sd, blended_names, missing)`` with the same contract as
    ``derive_transplant.swap_tensors`` (inputs not mutated).
    """
    a = validate_alpha(alpha)

    def adapt(donor_value, base_value):
        return lerp_values(base_value, donor_value, a)

    return _blend_via_swap(base_sd, donor_sd, patterns, adapt)


def _blend_via_swap(base_sd, donor_sd, patterns, adapt):
    # swap_tensors has no adapt hook; reuse the payload-level core on a
    # one-container fake payload is overkill -- call the impl directly.
    from experiments.prosody.derive_transplant import _swap_impl

    pats = validate_patterns(patterns)
    new, info = _swap_impl(_validate_sd(base_sd, "base_sd"), _validate_sd(donor_sd, "donor_sd"), pats, adapt=adapt)
    missing = sorted(set(info["missing_patterns"]) | set(info["missing_donor_tensors"]))
    return new, info["swapped"], missing


def blend_checkpoint_payloads(base_ck, donor_ck, patterns, alpha, *, adapt=None):
    """Blend a whole checkpoint payload (raw model/cpe + EMA) on a subset.

    Same return contract as ``derive_transplant.swap_checkpoint_payloads``;
    ``adapt`` (donor_value, base_value) -> stored value is the IO layer's
    hook (torch cast/clone around the lerp); the pure default is lerp_values.
    """
    a = validate_alpha(alpha)
    if adapt is None:
        def adapt(donor_value, base_value, _a=a):
            return lerp_values(base_value, donor_value, _a)

    return swap_checkpoint_payloads(base_ck, donor_ck, patterns, adapt=adapt)


def _make_torch_blend_adapt(torch, alpha):
    a = validate_alpha(alpha)

    def adapt(donor_value, base_value):
        if torch.is_tensor(donor_value) and torch.is_tensor(base_value):
            blended = (1.0 - a) * base_value.detach().cpu().float() + a * donor_value.detach().cpu().float()
            return blended.to(base_value.dtype).clone()
        if hasattr(donor_value, "astype") and hasattr(base_value, "astype"):
            blended = (1.0 - a) * base_value.astype("float64") + a * donor_value.astype("float64")
            return blended.astype(base_value.dtype, copy=True)
        return lerp_values(base_value, donor_value, a)

    return adapt


def write_blend(base, donor, out, patterns, alpha, *, receipt=None, loader=None, saver=None) -> dict:
    """Build the blended derived checkpoint + receipt; return the receipt dict."""
    a = validate_alpha(alpha)
    pats = validate_patterns(patterns)
    receipt_path_in = Path(receipt) if receipt is not None else None
    validate_paths(base, donor, out, receipt=receipt_path_in)
    base_p, donor_p, out_p = Path(base), Path(donor), Path(out)
    receipt_p = receipt_path_in or Path(str(out_p) + ".blend.json")
    validate_paths(base_p, donor_p, out_p, receipt=receipt_p)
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

        adapt = _make_torch_blend_adapt(torch, a)
        load = _load_torch_checkpoint
    else:
        adapt = None
        load = loader
    save = saver or _save_torch_checkpoint

    base_ck = load(base_p)
    donor_ck = load(donor_p)
    try:
        new_ck, info = blend_checkpoint_payloads(base_ck, donor_ck, pats, a, adapt=adapt)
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
        "alpha": a,
        "alpha_meaning": "weight on the donor (parent): out = (1-alpha)*base + alpha*donor on matched tensors",
        "inference_only": True,
        "optimizer": "carried verbatim from the base checkpoint and NOT blended or updated; "
                     "stale for every blended tensor -- never resume or train from a derived checkpoint",
        "base_top_level_keys": sorted(str(k) for k in new_ck),
        "ema_present_in_base": containers["ema"]["present"],
        "blended_tensor_names": info["swapped_tensor_names"],
        "blended_by_container": {c: containers[c]["swapped"] for c in _CONTAINERS},
        "blended_tensors": info["tensors"],
        "counts": info["counts"],
        "missing": {
            "patterns": info["missing_patterns"],
            "patterns_by_container": {c: containers[c]["missing_patterns"] for c in _CONTAINERS},
            "donor_tensors_by_container": {c: containers[c]["missing_donor_tensors"] for c in _CONTAINERS},
        },
    }
    _write_receipt_atomic(receipt_p, receipt_obj)
    return receipt_obj


def _parse_args(argv, parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("--base", required=True, help="base (child) checkpoint; kept verbatim off-subset (read-only)")
    parser.add_argument("--donor", required=True, help="donor (parent) checkpoint blended toward (read-only)")
    parser.add_argument("--alpha", required=True, type=float,
                        help="donor weight in [0,1]: out=(1-alpha)*base+alpha*donor on matched tensors")
    parser.add_argument("--blend", action="append", required=True, metavar="PATTERN",
                        help="fnmatchcase pattern on flat tensor names (e.g. model.flow_lm.transformer.*); repeatable")
    parser.add_argument("--out", required=True, type=Path, help="derived checkpoint path (must not exist)")
    parser.add_argument("--receipt", type=Path, default=None,
                        help="receipt JSON path (default: <out>.blend.json; must not exist)")
    return parser.parse_args(argv)


def main(argv=None, *, loader=None, saver=None) -> int:
    """CLI entry point. ``loader``/``saver`` may be injected (tests)."""
    parser = argparse.ArgumentParser(
        prog="blend_subset", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="subset linear blend between two checkpoints (see module docstring)")
    args = _parse_args(argv, parser)
    receipt_path = args.receipt or Path(str(args.out) + ".blend.json")
    try:
        validate_alpha(args.alpha)
        validate_patterns(args.blend)
        validate_paths(args.base, args.donor, args.out, receipt=receipt_path)
    except ValueError as exc:
        parser.error(str(exc))  # exits 2, before any checkpoint is loaded
    try:
        receipt_obj = write_blend(args.base, args.donor, args.out, args.blend, args.alpha,
                                  receipt=receipt_path, loader=loader, saver=saver)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    missing = receipt_obj["missing"]
    if missing["patterns"] or any(missing["donor_tensors_by_container"].values()):
        print(f"warning: incomplete blend -- missing patterns {missing['patterns']}, "
              f"missing donor tensors {missing['donor_tensors_by_container']}; "
              "residual base tensors unchanged (see receipt)", file=sys.stderr)
    print(json.dumps({"out": str(args.out), "receipt": str(receipt_path), "alpha": args.alpha,
                      "unique_tensors_blended": receipt_obj["counts"]["unique_tensors_swapped"],
                      "container_blends": receipt_obj["counts"]["total_container_swaps"],
                      "missing_patterns": missing["patterns"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
