#!/usr/bin/env python3
"""Activation PATCHING runner (smoke-labelled): counterfactual donor-activation substitution.

Problem (section 27 D3, second stage): ``activation_capture.py`` is validated and records, per
matched host/mod pair and checkpoint, backbone-internal activations in per-pair ``.npz`` files
(``<layer>@t<tt>__host|mod``, ``tokens_hash``). Capture is observational: ``activation_analysis.py``
measures geometry over those matrices, but geometry cannot say whether the information at a site is
causally used downstream. This runner is the causal second stage, following the safety pattern of
``experiments/r9/next/intervene.py``: a declared spec, a marker written BEFORE generation, the
pinned evaluator executed unchanged, and its output renamed to a non-standard schema so no standard
consumer can mistake a patched run for a standard readout.

Design decision -- donor-npz-first (single-purpose tool)
--------------------------------------------------------
Patching consumes EXISTING capture ``.npz`` files produced by ``activation_capture.py`` runs. It
never captures on the fly: capturing a donor panel inside the patching runner would fuse two tools
(one observational, one interventional) into a single unverifiable path and would blur which
checkpoint/seed produced the donor. The spec therefore declares ``donor_captures``: one existing
pair-capture ``.npz`` per selected pair. Capture first (one checkpoint, or parent and child in two
runs), then patch. A donor file that is missing, unreadable, token-misaligned or lacks a required
site is refused before anything is written.

What patching does (first use: SAME checkpoint)
-----------------------------------------------
The live generation is the TARGET condition row (``direction.target``, host or mod). At each
declared site the donor activation from the DONOR condition of the same pair (``direction.donor``,
the other side) is blended into the live activation::

    output = (1 - alpha) * original + alpha * donor        alpha in [0, 1]

So ``{"target": "mod", "donor": "host"}`` patches host activations into the mod run ("is the host
activation at this site sufficient to restore host-like downstream behaviour on the mod text?") and
the reverse direction asks the complementary necessity question. Sites sit at the same transformer
layer outputs the capture runner hooks (``flow_lm.transformer.layers.<N>``, pre-flow ``@t0.00``):
forward hooks on the resolved block modules blend the donor row into the conditional row's newest
position (``[0, -1]``) -- exactly the row capture stacking extracts per AR step (``out[0, -1]``).
The donor frame index is the AR step index: frame ``f`` of the donor matrix (row ``f`` of the
captured ``(frames, dim)`` matrix) patches step ``f`` of the live run. ``frame_range`` selects the
steps to patch (``[start, end)``; ``end = null`` or a null/absent range means open-ended).

Length discipline (never silent truncation)
-------------------------------------------
* An explicit ``frame_range`` end beyond the donor frame count refuses the item BEFORE its
  generation steps (recorded in ``patch_failures.jsonl``, then the run fails closed).
* An open-ended range patches every live step; a live step that reaches past the last donor frame
  (donor exhausted mid-generation) is a recorded per-item refusal and fails the run closed --
  patching never quietly stops applying the declared intervention.
* Steps outside a declared range are unpatched by design (that is the declaration, not truncation).
  If EOS ends the live run before a declared range ends, the steps that occurred were all patched
  as declared and the realised counts are recorded per item in ``patch_run.json``.
* A donor/live dimension mismatch at a site refuses the item the same way (recorded, fail closed).

Cross-checkpoint patching and the seam caveat (section 26.1)
------------------------------------------------------------
``donor_checkpoint`` may differ from ``checkpoint`` (parent activations patched into a child, or
vice versa) purely as a data-provenance declaration: the donor captures must then come from a
capture run of that other checkpoint. EXPECTED READING: a cross-checkpoint patch failure is
uninterpretable on its own. Two checkpoints need not share a feature basis/gauge, so a donor row
can be meaningless in the target's coordinates (a "seam" between models) even when both models
encode the same information. Per section 26.1, a cross-checkpoint result needs S1-style seam
controls before any causal reading: the same-checkpoint patch of the same site/direction (the
seam-free control), the ``alpha = 0`` null patch (must reproduce the unpatched run), and ideally a
self-patch (donor = target condition, same checkpoint) which must be a no-op. Without those
controls, "the patch did not transfer" cannot distinguish "the site does not carry it causally"
from "the two bases do not align at the seam".

Reading rules for same-checkpoint-first use
-------------------------------------------
1. Run the null spec (every ``alpha = 0``) and confirm bit-parity against a clean unpatched run
   before reading any ``alpha > 0`` result (the ``intervene.py`` null-parity discipline; the
   evaluator's internal parity probe here only proves the hooks are inert when inactive).
2. Patch both directions (host->mod and mod->host) at the same site: sufficiency in one direction
   and necessity in the other are different claims.
3. Sweep ``alpha`` (0, partial, 1) rather than reading a single blend as on/off.
4. A patched effect at one site localises information TO THAT SITE for this checkpoint/panel; it
   does not prove the backbone "uses" a named linguistic feature, and a null patch does not prove
   the site carries nothing (the donor row is one recorded trajectory, not the site's full code).

Safety pattern (mirrors ``intervene.py``)
-----------------------------------------
* Declared spec JSON, schema ``upb-activation-patch/1``, validated before any write (unknown keys
  refused; nothing ignored silently). See "Specification" below.
* The output directory must not already exist; once created, the marker ``PATCHED.json`` (spec +
  spec sha256 + donor capture paths/hashes) is written BEFORE the evaluator starts, so a run killed
  half-way is still recognisable.
* The pinned evaluator (``scripts/eval_upb_native.py``) is loaded as a module and only its
  ``generate`` is replaced, exactly as in ``cfg_tomography.make_generate_diag`` /
  ``activation_capture.make_generate_capture``. The evaluator's own contract checks still run; the
  parity probe (``cfg=2.0``, ``max_frames<=60``) always runs coupled with hooks inert and no
  recording. Real rows arrive with the sentinel ``cfg`` ``PATCH_CFG_SENTINEL`` (9201).
* When the evaluator finishes (or crashes), its ``results.json`` is quarantined to
  ``evaluator_output.unlabelled.json`` (wrapped under another schema, as in ``intervene.py``) and
  the result is re-emitted as ``results.patched.json`` with schema ``upb-activation-patched/1``
  embedding the spec. No plain ``results.json`` remains in the evaluator output directory (asserted).
  ``standard_readout_guard(dir)`` in this module raises on patched (and intervened) directories,
  mirroring/augmenting ``intervene.standard_readout_guard``. Residual window, stated as in
  ``intervene.py``: a process KILLED between the evaluator's ``results.json`` write and the rename
  leaves a standard-looking file next to the marker -- patched runs therefore live outside trees
  that standard consumers read, and ``patch_run.json`` (status COMPLETE) is what a queue checks.
* Only target-condition rows are generated live (the filtered panel holds target rows only);
  donor activations come from the declared captures, never from a live donor generation in this run.

Specification (JSON, schema ``upb-activation-patch/1``)
--------------------------------------------------------
  name              free label
  checkpoint        target checkpoint path the live run uses (declared; the CLI ``--checkpoint``,
                    if given, must AGREE with it -- the spec is the authority, CLI does not override).
                    Relative spec paths (checkpoint, donor_checkpoint, donor_captures) resolve
                    against the spec file's directory; absolute paths are recommended
  donor_checkpoint  checkpoint the donor captures were made with (optional; defaults to
                    ``checkpoint`` -- the same-checkpoint case). Recorded, never silently assumed.
  donor_captures    {pair_base: path-to-existing-pair-capture-.npz} -- exactly the required donor
                    bases (the selected pairs, or the ``donor_pairing``-resolved donor bases when
                    ``donor_pairing`` is declared; coverage is validated fail-closed). Paths are
                    resolved relative to the spec file's directory when relative. Pair captures
                    only: single-row ``__single`` captures have no host/mod donor condition and
                    are refused by the key check.
  donor_pairing     optional {selected_pair_base: donor_pair_base} -- explicit opt-in
                    mismatched-donor pairing (the Track C specificity falsifier). Absent
                    (default): behaviour is unchanged -- ``donor_captures`` must cover exactly
                    the selected pairs and each pair's donor is its own capture. Present: a
                    selected pair B mapped to D != B loads its donor capture from
                    ``donor_captures[D]`` (B's own capture is then not required); the required
                    donor keys are ``{donor_pairing.get(b, b) for b in selected}`` and
                    ``donor_captures`` must cover exactly those (any extra key refuses). Mapping
                    keys must be selected pairs (a stale key refuses); mapping values must be
                    pair bases in the full panel (a donor outside the panel refuses); mapping to
                    self (D == B) is allowed and recorded as identity. The donor ``tokens_hash``
                    must match the DONOR pair, not the host pair. The resolved pairing and the
                    donor base actually used per item are recorded in the marker, instrument and
                    run record -- mismatched items are marked, never silent.
  direction         {"target": "host"|"mod", "donor": "host"|"mod"} with target != donor, or the
                    shorthand string "<donor>-><target>" (e.g. "host->mod" patches host into mod)
  sites             non-empty list of {"layer": <fnmatch pattern over discovered
                    transformer.layers.<N> block modules>, "frame_range": [start, end|null] | null
                    (optional, default null = every frame), "alpha": number in [0, 1]}.
                    One site per layer pattern; alpha 0 everywhere is the null spec (``is_null``).
  steering          optional A3 (Track C) steering-vector donor mode:
                    {"delta_files": {pair_base: path-to-LOPO-delta-.npz},
                     "vectors": ["tgt"] | ["wrong"] | ["zs"] | ["tgt", "wrong"] | ...,
                     "coordinate_system": "symbol", "sign": 1 | -1 (optional, default 1)}.
                    Requires ``anchored`` (any mode: A1 target / A1D distant / A2
                    segment-final spans resolve exactly as in donor mode; A2 under
                    SUPERVISED_TRACK sec.68, k=1), exactly one site, and that site's layer must
                    be an exact block name (no wildcards). At the resolved anchored target
                    positions the live row becomes ``target + alpha * sign * Delta`` --
                    identical to the anchored A1 blend at the site alpha with
                    ``donor = target + sign * Delta`` (Gate-0b semantics: forward hook on
                    the block output, conditional row only; see ``_blend_prefill``).
                    ``vectors`` with >1 entry (C6) sums the named Delta vectors before
                    scaling: ``target + alpha * sign * (Delta_a + Delta_b + ...)``.
                    Delta files are fail-closed verified at preflight (and per item):
                    provenance must record held-out pair, estimator pair list EXCLUDING
                    the held-out pair, exact layer, locked ``symbol`` coordinates, ``k``,
                    estimator capture sha256 hashes (exactly the estimator set), vector
                    names and norms; any mismatch/missing field refuses before generation.
                    ``donor_captures`` remain required and validated exactly as before
                    (the Gate-0b pool captures; estimator hashes declared there are
                    cross-checked when the estimator pair is a spec donor).
  note              optional free text

Donor npz schema consumed (``activation_capture.py`` output): ``{<layer>@t0.00__host |
<layer>@t0.00__mod: float32 (frames, dim), tokens_hash}``. For each selected pair the donor
``tokens_hash`` must equal ``pair_tokens_hash(host_row, mod_row)`` over the DONOR panel pair
-- the pair itself, or its ``donor_pairing`` donor pair when the donor is mismatched (fail
closed) -- and for each site (after runtime resolution of the pattern to block modules) the
exact key ``<resolved.layer>@t0.00__<donor>`` must exist with a finite 2-D matrix.

Limits / unverified until the worker smoke
------------------------------------------
* GPU PATH IS SMOKE-VALIDATED ONLY. This file was developed and pure-tested on the development
  machine; no GPU/worker execution has run it. The coordinator runs ONE smoke entry first and
  reads its output files (exit code 0 is not a pass).
* Unverified in the deployed ``pocket_tts``: that blocks are named ``transformer.layers.<N>`` and
  reachable via ``flow_lm.named_modules()``; that a block's forward output is a tensor (or a
  tuple/list headed by one) of shape ``(rows, positions, dim)`` with the newest position last;
  that blending ``[0, -1]`` at block ``k`` is actually consumed by blocks ``> k`` in the deployed
  stateful (cached KV) implementation rather than bypassed by cached state; that the transformer is
  called exactly once per AR step (the frame-index alignment rests on this and on the capture
  runner's identical assumption).
* Frame alignment when host/mod lengths differ: donor captures only contain layers whose host/mod
  captured frame counts aligned in the CAPTURE run (``activation_capture`` skips misaligned layers),
  but the live PATCHED run may generate a different number of frames than either capture because
  patching changes EOS behaviour. The open-ended-range donor-exhaustion refusal above is the guard;
  whether EOS usually stops inside the donor length is a smoke finding, recorded per item.
* Only transformer-block sites are patchable here. Pseudo-layers (``encoder_output``, ``z_pre_eos``)
  and ``flow_net`` internals (flow-time dependent, ``@t<tt>`` grids) are capture-only in this design;
  a site pattern matching no discovered transformer block refuses at runtime resolution.
* A3 steering mode (``steering`` key) is NEW and smoke-unvalidated like the rest of the GPU
  path; its pure arithmetic/provenance layer is unit-tested, the worker path is not.
  Neon #18 F6 *local* integrity gates (base-segment identity + immediate-suffix
  intelligibility) are NOT implemented (coordinator decision, 2026-12-22); A3 claims must
  carry that limitation explicitly. Estimator capture hashes are verified against spec
  donor files only for estimator pairs declared in ``donor_captures``; other estimators'
  hashes are format/coverage-checked, not re-derived from files the spec does not declare.

usage: activation_patching.py --spec SPEC.json --panel PANEL.jsonl --out-dir DIR
       --model-dir DIR --pocket-root DIR --phoneme-root DIR
       [--items ITEMS.json|inline] [--checkpoint CKPT] [--cfg 2.0] [--seed 11]
       [--evaluator ...] [--cpe-root DIR] [--temp 0.3] [--eos-threshold -1.0]
       [--eos-countdown 1] [--max-frames 240] [--voice-sec 5.0] [--lang-mode true|null]
       [--weights raw|ema] [--unknown-language error|null] [--device cuda]

All validation (spec, panel/pair selection, donor coverage, donor file load + tokens_hash +
site-key preflight, checkpoint/evaluator existence, fresh out-dir) happens BEFORE any write; a
validation failure exits nonzero with the output directory untouched.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import numpy as np
except Exception:  # numpy is optional at import time (activation_capture style)
    np = None


def _load_sibling_by_path(name: str):
    """Load ``experiments/prosody/<name>.py`` by file path (standalone deployed copy fallback)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"_upb_patching_{name}", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_upb_patching_{name}"] = mod  # dataclasses resolve __module__ via sys.modules
    spec.loader.exec_module(mod)
    return mod


try:
    from experiments.prosody import activation_analysis as _aa
    from experiments.prosody import activation_capture as _ac
except Exception:  # standalone deployed copy without the repo package layout: load by path
    _ac = _load_sibling_by_path("activation_capture")
    _aa = _load_sibling_by_path("activation_analysis")

_INTERVENE = None
_INTERVENE_TRIED = False


def _intervene_module():
    """``experiments/r9/next/intervene.py`` loaded by path, lazily (for its quarantine helper)."""
    global _INTERVENE, _INTERVENE_TRIED
    if _INTERVENE_TRIED:
        return _INTERVENE
    _INTERVENE_TRIED = True
    path = Path(__file__).resolve().parents[2] / "experiments" / "r9" / "next" / "intervene.py"
    try:
        spec = importlib.util.spec_from_file_location("_upb_patching_intervene", path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _INTERVENE = mod
    except Exception:
        _INTERVENE = None
    return _INTERVENE


SCHEMA = "upb-activation-patch/1"
RESULT_SCHEMA = "upb-activation-patched/1"
MARKER_SCHEMA = "upb-activation-patch-marker/1"
RUN_SCHEMA = "upb-activation-patch-run/1"
INSTRUMENT_SCHEMA = "upb-activation-patch-instrument/1"
CONDITIONS = ("host", "mod")
PATCH_CFG_SENTINEL = 9201.0
PRE_FLOW_T = 0.0
MARKER = "PATCHED.json"
RESULT_NAME = "results.patched.json"
STANDARD_RESULT_NAME = "results.json"
RUN_RECORD_NAME = "patch_run.json"
FAILURES_NAME = "patch_failures.jsonl"
QUARANTINE = "evaluator_output.unlabelled.json"
# intervene.py guard names, mirrored so one guard recognises both run kinds (never weaker).
PATCHED_GUARD_NAMES = (MARKER, RESULT_NAME, QUARANTINE, "INTERVENED.json",
                       "results.intervened.json", "EOS_DUMP.json", "eos_dump.json")
SPEC_KEYS = {"schema", "name", "checkpoint", "donor_checkpoint", "donor_captures",
             "donor_pairing", "anchored", "steering", "sites", "direction", "note"}
SITE_KEYS = {"layer", "frame_range", "alpha"}
TOKENS_HASH_KEYS = ("tokens_hash", "tokens_sha256", "tokens_digest")
# A3 steering (Track C, DESIGN_A3 sections 3/5; coordinator decisions LOCKED 2026-12-22):
# symbol (CPE segment) coordinates locked; raw-mean LOO deltas, no renormalisation.
STEERING_VECTOR_NAMES = ("tgt", "wrong", "zs")
STEERING_COORDINATE_SYSTEM = "symbol"
# F5 (a3review): the steering spec locks to the DESIGN_A3 cell matrix -- the only
# vector forms are the three singles (C1-C5) and the C6 pair sum, in this order;
# and the exact site layer must use the Gate-0b spec shape
# "transformer.layers.<N>" (reviews/20261221_gate0a/build_gate0b.py:69), so an
# arbitrary non-block string refuses at spec time instead of at runtime resolution.
STEERING_VECTOR_SETS = (("tgt",), ("wrong",), ("zs",), ("tgt", "wrong"))
STEERING_LAYER_RE = re.compile(r"transformer\.layers\.\d+")
DELTA_PROVENANCE_FIELDS = ("held_out_pair_id", "estimator_pair_ids", "layer",
                           "coordinate_system", "k", "dim", "capture_hashes",
                           "vector_names", "norms")

FIELD_DESCRIPTIONS = {
    "specification": "normalised declared patch spec (schema upb-activation-patch/1)",
    "specification_sha256": "sha256 of the normalised spec JSON (sorted keys)",
    "direction": "{target, donor} conditions: donor activations patched into the target run",
    "sites": "declared sites: layer pattern, frame_range [start, end|null]|null, alpha in [0,1]",
    "donor_captures": "pair base -> existing activation_capture .npz (path + sha256 in marker/run record)",
    "donor_pairing": "opt-in {selected base: donor base} mismatched-donor map; the resolved map and the per-item donor base actually used are recorded in the marker/run record (mismatched items marked, never silent)",
    "anchored": "opt-in {mode: A1|A2|A1D, k: 1|2} anchored-span (Track C v2) prefill-position patching for insertion-type pairs; span positions resolved per item from host/mod token lists (fail-closed on COMPLEX_DIFF); sites must declare frame_range null",
    "steering": "opt-in A3 LOPO steering-vector donor mode {delta_files: {pair_base: .npz}, vectors: exactly [tgt], [wrong], [zs] or [tgt, wrong] (locked C1-C6 cell forms), coordinate_system: symbol (locked), sign: 1|-1}; requires anchored A1/A1D/A2 (A2 segment-final under SUPERVISED_TRACK sec.68) + exactly one site on an exact transformer.layers.<N> layer; live anchored row becomes target + alpha*sign*Delta (identical to A1 blend with donor=target+sign*Delta); Delta provenance (held-out excluded from estimators, layer/coordinate/k/capture hashes, every stored vector's shape/norm) verified fail-closed at preflight and again at factory construction for loaded records, and recorded per item in patch_run.json. F6 local integrity gates NOT implemented (locked limitation)",
    "tokens_hash": "pair tokens hash the donor capture must match (activation_capture convention)",
    "patch": "embedded in results.patched.json: spec + sha + null flag + per-item run record",
    "patch_failures.jsonl": "per-item recorded refusals (tokens/shape/length/site), never silent",
    "patch_run.json": "launcher verdict (status COMPLETE|FAILED) a queue entry checks",
}


class SpecError(ValueError):
    """A patch specification or donor declaration is refused (fail closed)."""


class PatchRefusalError(RuntimeError):
    """A live per-item patch refusal (recorded in patch_failures.jsonl, then re-raised)."""

    def __init__(self, message, *, layer=None, pattern=None, step=None):
        super().__init__(message)
        self.layer = layer
        self.pattern = pattern
        self.step = step


def _require_np() -> None:
    if np is None:
        raise ImportError("activation_patching requires numpy for donor capture I/O; "
                          "the module imports without it but no donor capture can be loaded")


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_json_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ----------------------------------------------------------------------------- spec layer (pure)

def _nonempty_str(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecError(f"{label} must be a non-empty string, got {value!r}")
    return value


def _validate_alpha(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SpecError(f"alpha must be a finite number in [0, 1], got {value!r}")
    a = float(value)
    if not 0.0 <= a <= 1.0:
        raise SpecError(f"alpha must be in [0, 1], got {value!r}")
    return a


def _validate_layer_pattern(value, label: str = "site.layer") -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise SpecError(f"{label} must be a non-empty fnmatch pattern string, got {value!r}")
    if "@" in value or "__" in value:
        raise SpecError(f"{label} {value!r} must not contain '@' or '__' (capture-key delimiters)")
    return value


def _validate_frame_range(value):
    """Normalise ``frame_range``: None, or ``[start, end]`` with end None or int > start (pure)."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SpecError(f"frame_range must be null or [start, end] with end null or an int > start, got {value!r}")
    start, end = value
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise SpecError(f"frame_range start must be an int >= 0, got {start!r}")
    if end is not None and (isinstance(end, bool) or not isinstance(end, int)):
        raise SpecError(f"frame_range end must be null or an int, got {end!r}")
    if end is not None and end <= start:
        raise SpecError(f"frame_range end must be > start (empty ranges patch nothing), got {list(value)}")
    return [int(start), None if end is None else int(end)]


def _normalise_direction(value) -> dict:
    """``{"target":..., "donor":...}`` or ``"<donor>-><target>"`` -> normalised dict (pure)."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.split("->")]
        if len(parts) != 2:
            raise SpecError(f"direction string must be '<donor>-><target>', got {value!r}")
        donor, target = parts
    elif isinstance(value, dict):
        unknown = sorted(set(value) - {"target", "donor"})
        if unknown or set(value) != {"target", "donor"}:
            raise SpecError(f"direction must have exactly the keys 'target' and 'donor', got {sorted(value)}")
        donor, target = value.get("donor"), value.get("target")
    else:
        raise SpecError(f"direction must be a dict or '<donor>-><target>' string, got {value!r}")
    if donor not in CONDITIONS or target not in CONDITIONS:
        raise SpecError(f"direction donor/target must each be one of {CONDITIONS}, got donor={donor!r} target={target!r}")
    if donor == target:
        raise SpecError(f"direction donor and target must differ (patching a condition into itself "
                        f"is a self-patch control at most, not a declared direction), got {donor!r}")
    return {"target": target, "donor": donor}


def _normalise_steering(value, sites, anchored) -> dict:
    """Syntax of the opt-in A3 ``steering`` block (pure; file/provenance checks live in
    ``preflight_deltas``). Fail closed: anchored required with mode A1/A1D/A2
    (A2 segment-final admitted by SUPERVISED_TRACK sec.68, k=1 enforced by the
    anchored normaliser), exactly one site on an exact Gate-0b-shaped
    ``transformer.layers.<N>`` layer, locked symbol coordinates, and ``vectors``
    exactly one locked cell form (``tgt`` / ``wrong`` / ``zs`` single, or the C6
    ``tgt+wrong`` sum in that order)."""
    if not isinstance(value, dict):
        raise SpecError("steering must be a mapping {delta_files, vectors, coordinate_system, sign?}")
    unknown_s = sorted(set(value) - {"delta_files", "vectors", "coordinate_system", "sign"})
    if unknown_s:
        raise SpecError(f"steering unknown keys {unknown_s}")
    if anchored is None:
        raise SpecError("steering mode requires the anchored block (steering applies at the "
                        "resolved anchored position; declare anchored {mode, k} alongside)")
    if anchored.get("mode") == "A2" and anchored.get("k", 1) != 1:
        # A2 segment-final steering admitted under SUPERVISED_TRACK sec.68
        # (the A3 DESIGN sec.4 exclusion lifted for that preregistered
        # follow-up); the anchored normaliser already enforces k==1 for
        # A2, this is defence in depth for direct _normalise_steering calls.
        raise SpecError("steering mode A2 (segment-final) requires anchored k=1")
    if len(sites) != 1:
        raise SpecError(f"steering mode requires exactly one site, got {len(sites)} "
                        "(one Delta per held-out pair at one exact layer)")
    layer_pat = sites[0]["layer"]
    if STEERING_LAYER_RE.fullmatch(layer_pat) is None:
        raise SpecError(f"steering mode requires an exact site layer in the Gate-0b shape "
                        f"'transformer.layers.<N>' (no wildcards, no arbitrary strings), "
                        f"got {layer_pat!r}: the Delta provenance layer must match the site exactly")
    coord = value.get("coordinate_system")
    if coord != STEERING_COORDINATE_SYSTEM:
        raise SpecError(f"steering.coordinate_system is locked to {STEERING_COORDINATE_SYSTEM!r} "
                        f"(symbol/CPE segment coordinates), got {coord!r}")
    vectors = value.get("vectors")
    if not isinstance(vectors, (list, tuple)) or not vectors:
        raise SpecError("steering.vectors must be a non-empty list drawn from "
                        f"{list(STEERING_VECTOR_NAMES)} (e.g. ['tgt'], or ['tgt', 'wrong'] for C6)")
    norm_vectors = []
    for v in vectors:
        if v not in STEERING_VECTOR_NAMES:
            raise SpecError(f"steering.vectors entries must be among {list(STEERING_VECTOR_NAMES)}, got {v!r}")
        if v in norm_vectors:
            raise SpecError(f"steering.vectors repeats {v!r}; each vector is summed at most once (C6 sums tgt+wrong)")
        norm_vectors.append(str(v))
    if tuple(norm_vectors) not in STEERING_VECTOR_SETS:
        raise SpecError(f"steering.vectors must be exactly one locked cell form "
                        f"{[list(s) for s in STEERING_VECTOR_SETS]} (C1-C5 singles, C6 "
                        f"tgt+wrong sum in that order), got {norm_vectors}; refusing an "
                        f"unlocked vector combination")
    sign = value.get("sign", 1)
    if isinstance(sign, bool) or sign not in (1, -1):
        raise SpecError(f"steering.sign must be 1 or -1, got {sign!r}")
    deltas = value.get("delta_files")
    if not isinstance(deltas, dict) or not deltas:
        raise SpecError("steering.delta_files must be a non-empty mapping {pair_base: delta .npz path} "
                        "(one LOO Delta file per selected pair, held-out = that pair)")
    norm_deltas = {}
    for base in sorted(deltas, key=lambda k: str(k)):
        _nonempty_str(base, "steering.delta_files key (held-out pair base)")
        path = _nonempty_str(deltas[base], f"steering.delta_files[{base!r}]")
        if not path.endswith(".npz"):
            raise SpecError(f"steering.delta_files[{base!r}] must be a .npz Delta path, got {path!r}")
        norm_deltas[base] = path
    return {"delta_files": norm_deltas, "vectors": norm_vectors,
            "coordinate_system": STEERING_COORDINATE_SYSTEM, "sign": int(sign)}


def validate_spec(spec: dict) -> dict:
    """-> the normalised specification; SpecError on anything not understood (nothing ignored).

    ``donor_checkpoint`` defaults to ``checkpoint`` (same-checkpoint patching). Site order is
    preserved (overlapping patterns apply in spec order); ``donor_captures`` keys are sorted."""
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise SpecError(f"not a {SCHEMA} specification")
    unknown = sorted(set(spec) - SPEC_KEYS)
    if unknown:
        raise SpecError(f"unknown keys {unknown}")
    name = _nonempty_str(spec.get("name"), "name")
    checkpoint = _nonempty_str(spec.get("checkpoint"), "checkpoint")
    donor_checkpoint = spec.get("donor_checkpoint")
    if donor_checkpoint is None:
        donor_checkpoint = checkpoint
    else:
        donor_checkpoint = _nonempty_str(donor_checkpoint, "donor_checkpoint")
    donors = spec.get("donor_captures")
    if not isinstance(donors, dict) or not donors:
        raise SpecError("donor_captures must be a non-empty mapping {pair_base: capture.npz path}")
    norm_donors = {}
    for base in sorted(donors):
        _nonempty_str(base, "donor_captures key (pair base)")
        path = _nonempty_str(donors[base], f"donor_captures[{base!r}]")
        if not path.endswith(".npz"):
            raise SpecError(f"donor_captures[{base!r}] must be a .npz capture path, got {path!r}")
        norm_donors[base] = path
    direction = _normalise_direction(spec.get("direction"))
    sites_raw = spec.get("sites")
    if not isinstance(sites_raw, list) or not sites_raw:
        raise SpecError("sites must be a non-empty list (an empty site list patches nothing and is refused)")
    norm_sites, seen_patterns = [], set()
    for i, site in enumerate(sites_raw):
        if not isinstance(site, dict):
            raise SpecError(f"sites[{i}] must be a dict, got {type(site).__name__}")
        unknown_site = sorted(set(site) - SITE_KEYS)
        if unknown_site:
            raise SpecError(f"sites[{i}] unknown keys {unknown_site}")
        if "layer" not in site:
            raise SpecError(f"sites[{i}].layer is required")
        layer = _validate_layer_pattern(site["layer"], label=f"sites[{i}].layer")
        if layer in seen_patterns:
            raise SpecError(f"duplicate site layer pattern {layer!r}: one site per pattern per spec")
        seen_patterns.add(layer)
        if "alpha" not in site:
            raise SpecError(f"sites[{i}].alpha is required")
        alpha = _validate_alpha(site["alpha"])
        frame_range = _validate_frame_range(site.get("frame_range"))
        norm_sites.append({"layer": layer, "frame_range": frame_range, "alpha": alpha})
    out = {"schema": SCHEMA, "name": name, "checkpoint": checkpoint,
           "donor_checkpoint": donor_checkpoint, "donor_captures": norm_donors,
           "direction": direction, "sites": norm_sites}
    if "donor_pairing" in spec:
        # Opt-in mismatched-donor pairing: syntax only here (panel membership is checked
        # against the selected/full pair lists in restrict_pairs/preflight). Absent keeps the
        # normalised spec byte-identical to the pre-pairing shape (no key is added).
        pairing_raw = spec["donor_pairing"]
        if not isinstance(pairing_raw, dict):
            raise SpecError("donor_pairing must be a mapping "
                            "{selected_pair_base: donor_pair_base}")
        norm_pairing = {}
        for base in sorted(pairing_raw, key=lambda k: str(k)):
            _nonempty_str(base, "donor_pairing key (selected pair base)")
            norm_pairing[base] = _nonempty_str(pairing_raw[base],
                                               f"donor_pairing[{base!r}] (donor pair base)")
        out["donor_pairing"] = norm_pairing
    if "anchored" in spec:
        # Opt-in anchored-span mode (Track C v2, Neon #18): syntax only here;
        # per-item span resolution is resolve_anchored_span (fail-closed).
        # Absent keeps the normalised legacy shape byte-identical.
        anch_raw = spec["anchored"]
        if not isinstance(anch_raw, dict):
            raise SpecError("anchored must be a mapping {mode: A1|A2|A1D, k?: 1|2}")
        unknown_a = sorted(set(anch_raw) - {"mode", "k", "wrong_modifier"})
        if unknown_a:
            raise SpecError(f"anchored unknown keys {unknown_a}")
        wrong_modifier = anch_raw.get("wrong_modifier", False)
        if not isinstance(wrong_modifier, bool):
            raise SpecError("anchored.wrong_modifier must be a bool")
        mode = anch_raw.get("mode")
        if mode not in ("A1", "A2", "A1D"):
            raise SpecError(f"anchored.mode must be A1, A2 or A1D, got {mode!r}")
        k = anch_raw.get("k", 1)
        if k not in (1, 2) or isinstance(k, bool):
            raise SpecError(f"anchored.k must be 1 or 2, got {k!r}")
        if mode == "A2" and k != 1:
            raise SpecError("anchored A2 has no k parameter (segment-final single position)")
        if any(s["frame_range"] is not None for s in norm_sites):
            raise SpecError("anchored mode requires frame_range null on every site "
                            "(the span is resolved per item from token alignment)")
        out["anchored"] = {"mode": mode, "k": k}
        if wrong_modifier:
            out["anchored"]["wrong_modifier"] = True
    if "steering" in spec:
        # Opt-in A3 steering-vector donor mode: syntax here; Delta file coverage and
        # provenance are preflight_deltas (fail closed). Absent keeps the normalised
        # legacy shape byte-identical.
        if "donor_pairing" in spec:
            raise SpecError("steering mode refuses donor_pairing: each selected pair's Delta file "
                            "is keyed by its own held-out pair base (no mismatched donor)")
        if isinstance(out.get("anchored"), dict) and out["anchored"].get("wrong_modifier"):
            raise SpecError("steering mode refuses anchored.wrong_modifier: the wrong-modifier "
                            "contrast enters as the Delta_wrong/delta_zs vectors in the Delta "
                            "file, not as a synthetic donor capture transplant")
        out["steering"] = _normalise_steering(spec["steering"], norm_sites, out.get("anchored"))
    if "note" in spec:
        if not isinstance(spec["note"], str):
            raise SpecError("note must be a string")
        out["note"] = spec["note"]
    return out


def require_integral_offset(value, label: str = "prefill offset") -> int:
    """Fail closed unless ``value`` is an integral number (F7: no silent int()
    truncation of a fractional donor offset). Returns the int."""
    if isinstance(value, bool):
        raise SpecError(f"{label} must be integral, got bool {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(v) or v != int(v):
        raise SpecError(f"{label} must be integral, got {value!r}; refusing truncation")
    return int(v)


def offset_from_extra(arr, label: str = "prefill offset") -> int:
    """Extract a donor prefill offset from a stored extra array (F7 residuals):
    exactly one element, non-bool, integral, and >= 0 -- else SpecError."""
    try:
        a = np.asarray(arr)
    except Exception as exc:
        raise SpecError(f"{label} is not a readable array: {exc}") from exc
    if a.size != 1:
        raise SpecError(f"{label} must hold exactly one value, got shape {list(a.shape)}")
    if a.dtype.kind == "b":
        raise SpecError(f"{label} must be integral, got bool array")
    v = require_integral_offset(a.reshape(-1)[0], label=label)
    if v < 0:
        raise SpecError(f"{label} must be >= 0, got {v}")
    return v


def donor_tokens_for_resolution(pair_donor_tokens, capture_segments, wrong_modifier):
    """Donor symbol list for anchored span resolution (pure).

    Normal mode: the selected pair's donor-side symbols (recomputed from the
    panel IPA under the live encoder config). Wrong-modifier falsifier mode:
    the donor CAPTURE's stored segments (the synthetic wrong-modifier
    sequence actually generated), so resolution/alignment run in the donor
    sequence's own coordinates. Fail-closed SpecError when the capture
    carries no segments in wrong-modifier mode."""
    if wrong_modifier:
        if capture_segments is None:
            raise SpecError("wrong_modifier mode needs donor capture segments "
                            "(segments__<donor>) to resolve the donor span")
        return [str(x) for x in capture_segments]
    return list(pair_donor_tokens)


def anchored_unapplied(entries_by_layer) -> list:
    """(layer, pattern) pairs whose anchored entry never applied at prefill (F5)."""
    out = []
    for layer, entries in (entries_by_layer or {}).items():
        for e in entries:
            if e.get("anchored") and not e.get("applied_prefill_positions"):
                out.append((layer, e.get("pattern")))
    return out


def cpe_symbols(cpe, ipa) -> list:
    """CPE symbol list under the live encoder config (delegates to the capture
    sibling when available). Anchored spans resolve in symbol coordinates:
    ``ipa.split()`` word indices do not address prefill positions."""
    if _ac is not None and hasattr(_ac, "cpe_symbols"):
        return _ac.cpe_symbols(cpe, ipa)
    try:
        from upbn import encoder as _enc
        from upbn import phonetics_v2 as _v2
    except Exception as exc:
        raise SpecError(f"upbn encoder unavailable for CPE segmentation: {exc}") from exc
    cfg_obj = getattr(cpe, "cfg", None)
    seg_cfg = getattr(cfg_obj, "segmenter", None)
    if seg_cfg is None:
        raise SpecError("encoder config has no segmenter; cannot segment CPE symbols")
    pb = bool(getattr(cfg_obj, "phonetic_word_boundaries", False))
    toks = _enc._segment_tokens(_v2.normalize_ipa(str(ipa), seg_cfg), seg_cfg, pb)
    return [str(t.text) for t in toks]


def resolve_anchored_span(host_tokens, mod_tokens, anchored: dict):
    """-> (target_positions, donor_positions) for one pair under the anchored spec.

    Pure resolution over token lists via anchored_span (sibling module).
    Modes: A1 suffix-anchored transplant (primary), A2 segment-final,
    A1D distant-suffix off-target control (falsifier). Refuses (SpecError)
    COMPLEX_DIFF and IDENTICAL pairs: excluded strata, never aligned by
    guesswork. Operative geometry on the UPB-native evaluator is CPE
    symbols (equal-length single-symbol substitutions); the INSERTION_2TOK
    branch serves the pocket serving tokenization.
    Direction (which side is target) is applied by the caller: A1 creation
    reads (host_positions <- mod donor positions); abolition reverses.
    """
    if not isinstance(anchored, dict) or anchored.get("mode") not in ("A1", "A2", "A1D"):
        raise SpecError(f"anchored mode required, got {anchored!r}")
    mod = _load_sibling_by_path("anchored_span")
    if mod is None:
        raise SpecError("anchored_span sibling module unavailable next to this file "
                        "(deploy experiments/prosody/anchored_span.py alongside)")
    al = mod.classify_pair(host_tokens, mod_tokens)
    try:
        if al.verdict == "INSERTION_2TOK":
            # SP-token path (pocket serving tokenization; retained for completeness)
            if anchored["mode"] == "A1":
                return mod.a1_span(al, int(anchored.get("k", 1)))
            if anchored["mode"] == "A1D":
                span = mod.distant_suffix_span(al, int(anchored.get("k", 1)))
                if span is None:
                    raise SpecError("distant-suffix control unavailable: suffix too short")
                return span
            return mod.a2_span(al)
        if al.verdict == "SUBSTITUTION_SPAN":
            # CPE segment path (UPB-native evaluator): single differing segment.
            # A1 = suffix-anchored (first k segments after diff, equal indices);
            # A2 = the differing segment itself; A1D = distant off-target control.
            if anchored["mode"] == "A1":
                return mod.segment_suffix_span(al, int(anchored.get("k", 1)))
            if anchored["mode"] == "A1D":
                return mod.segment_distant_span(al, int(anchored.get("k", 1)))
            (d,) = mod.substitution_span(al)
            return (d,), (d,)
    except mod.AnchoredSpanError as e:
        raise SpecError(str(e)) from e
    raise SpecError(
        f"anchored spans require INSERTION_2TOK or single-segment substitution pairs, got {al.verdict}")


def spec_sha(spec: dict) -> str:
    """sha256 of the normalised spec JSON (sorted keys) -- validated specs hash stably."""
    return hashlib.sha256(json.dumps(validate_spec(spec), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def is_null(spec: dict) -> bool:
    """True when every site alpha is 0 (the blend is then the identity everywhere)."""
    return all(site["alpha"] == 0.0 for site in validate_spec(spec)["sites"])


# ----------------------------------------------------------------------------- blending (pure)

def blend_row(orig, donor, alpha):
    """``(1-alpha)*orig + alpha*donor`` for one row (pure; lists/tuples, or tensor-like rows).

    Exact identities: alpha 0 returns ``orig`` itself, alpha 1 returns the donor row's values.
    Length mismatch between sequence rows refuses even at alpha 0/1 (never silently dropped)."""
    a = _validate_alpha(alpha)
    if isinstance(orig, (list, tuple)) and isinstance(donor, (list, tuple)):
        if len(orig) != len(donor):
            raise ValueError(f"row length mismatch: orig {len(orig)} vs donor {len(donor)}")
        if a == 0.0:
            return orig
        if a == 1.0:
            return type(orig)([float(x) for x in donor]) if isinstance(orig, tuple) else [float(x) for x in donor]
        out = [(1.0 - a) * float(o) + a * float(d) for o, d in zip(orig, donor)]
        return tuple(out) if isinstance(orig, tuple) else out
    if a == 0.0:
        return orig
    if a == 1.0:
        return donor
    return (1.0 - a) * orig + a * donor


def blend_rows(orig_rows, donor_rows, alpha) -> list:
    """Row-wise ``blend_row`` over two equal-length row sequences (pure)."""
    a = _validate_alpha(alpha)
    if isinstance(orig_rows, (str, bytes)) or isinstance(donor_rows, (str, bytes)):
        raise ValueError("rows must be sequences of rows, not strings")
    orig_rows, donor_rows = list(orig_rows), list(donor_rows)
    if len(orig_rows) != len(donor_rows):
        raise ValueError(f"row count mismatch: orig {len(orig_rows)} vs donor {len(donor_rows)}")
    return [blend_row(o, d, a) for o, d in zip(orig_rows, donor_rows)]


def resolve_frame_range(frame_range, n_frames) -> tuple:
    """Resolve a normalised/raw frame_range against ``n_frames`` -> ``(start, end)`` (pure).

    Fail closed: ``end`` beyond ``n_frames`` refuses (truncation would be silent patch loss);
    an empty resolution (start at/past the end) refuses."""
    fr = _validate_frame_range(frame_range)
    if isinstance(n_frames, bool) or not isinstance(n_frames, int) or n_frames < 0:
        raise ValueError(f"n_frames must be an int >= 0, got {n_frames!r}")
    if n_frames == 0:
        raise ValueError("cannot resolve a frame_range against 0 frames")
    start = 0 if fr is None else fr[0]
    end = n_frames if fr is None or fr[1] is None else fr[1]
    if start >= n_frames:
        raise ValueError(f"frame_range start {start} is at/past the {n_frames} available frames")
    if end > n_frames:
        raise ValueError(f"frame_range end {end} exceeds the {n_frames} available frames; "
                         "refusing silent truncation")
    if end <= start:
        raise ValueError(f"frame_range resolves to an empty range [{start}, {end})")
    return start, end


def slice_frames(rows, frame_range):
    """``rows[start:end]`` with the range resolved fail-closed against ``len(rows)`` (pure)."""
    if isinstance(rows, (str, bytes)):
        raise ValueError("rows must be a sequence of rows, not a string")
    rows = list(rows)
    start, end = resolve_frame_range(frame_range, len(rows))
    return rows[start:end]


def frame_wants_patch(step, frame_range) -> bool:
    """Does the declared range cover AR ``step``? (pure; end null/absent range = open-ended)."""
    fr = _validate_frame_range(frame_range)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be an int >= 0, got {step!r}")
    if fr is None:
        return True
    return step >= fr[0] and (fr[1] is None or step < fr[1])


def donor_row_index(step, frame_range, donor_len):
    """Donor row to patch at AR ``step``: the step itself, None outside the range (pure).

    A step inside an (open-ended) range at/past ``donor_len`` raises ValueError -- the donor is
    exhausted mid-generation and patching must refuse, never quietly stop being applied."""
    if isinstance(donor_len, bool) or not isinstance(donor_len, int) or donor_len < 1:
        raise ValueError(f"donor_len must be an int >= 1, got {donor_len!r}")
    if not frame_wants_patch(step, frame_range):
        return None
    if step >= donor_len:
        raise ValueError(f"step {step} is inside the declared frame_range but the donor capture has "
                         f"only {donor_len} frames; refusing silent truncation of the intervention")
    return int(step)


def blend_frame_range(orig_rows, donor_rows, frame_range, alpha) -> list:
    """Slice both row sets by the (fail-closed) resolved range and blend the slices (pure)."""
    a = _validate_alpha(alpha)
    orig_rows, donor_rows = list(orig_rows), list(donor_rows)
    if len(orig_rows) != len(donor_rows):
        raise ValueError(f"row count mismatch: orig {len(orig_rows)} vs donor {len(donor_rows)}")
    start, end = resolve_frame_range(frame_range, len(donor_rows))
    return blend_rows(orig_rows[start:end], donor_rows[start:end], a)


# ----------------------------------------------------------------------------- A3 steering (pure)

def _validate_steering_sign(sign) -> int:
    if isinstance(sign, bool) or sign not in (1, -1):
        raise ValueError(f"steering sign must be 1 or -1, got {sign!r}")
    return int(sign)


def steering_row(orig, delta, alpha, sign=1):
    """``orig + alpha * sign * delta`` for one row (pure; A3 steering arithmetic).

    Mirrors ``blend_row`` identities: ``steering_row(t, d, a)`` equals
    ``blend_row(t, t + sign*d, a)`` -- at site alpha ``a`` the Gate-0b anchored
    blend toward donor ``target + sign*Delta``. Exact identity at alpha 0
    returns ``orig`` itself. Length mismatch refuses even at alpha 0."""
    a = _validate_alpha(alpha)
    s = _validate_steering_sign(sign)
    if isinstance(orig, (list, tuple)) and isinstance(delta, (list, tuple)):
        if len(orig) != len(delta):
            raise ValueError(f"row length mismatch: orig {len(orig)} vs delta {len(delta)}")
        if a == 0.0:
            return orig
        out = [float(o) + a * s * float(d) for o, d in zip(orig, delta)]
        return tuple(out) if isinstance(orig, tuple) else out
    if a == 0.0:
        return orig
    return orig + (a * s) * delta


def steering_rows(orig_rows, delta_rows, alpha, sign=1) -> list:
    """Row-wise ``steering_row`` over two equal-length row sequences (pure)."""
    a = _validate_alpha(alpha)
    s = _validate_steering_sign(sign)
    if isinstance(orig_rows, (str, bytes)) or isinstance(delta_rows, (str, bytes)):
        raise ValueError("rows must be sequences of rows, not strings")
    orig_rows, delta_rows = list(orig_rows), list(delta_rows)
    if len(orig_rows) != len(delta_rows):
        raise ValueError(f"row count mismatch: orig {len(orig_rows)} vs delta {len(delta_rows)}")
    return [steering_row(o, d, a, sign=s) for o, d in zip(orig_rows, delta_rows)]


def steering_row_multi(orig, deltas, alpha, sign=1):
    """``orig + alpha * sign * (d_1 + ... + d_n)`` -- the C6 two-vector sum semantics."""
    a = _validate_alpha(alpha)
    s = _validate_steering_sign(sign)
    if isinstance(deltas, (str, bytes)) or not isinstance(deltas, (list, tuple)) or not deltas:
        raise ValueError("deltas must be a non-empty sequence of delta vectors")
    if isinstance(orig, (list, tuple)):
        summed = None
        for d in deltas:
            if not isinstance(d, (list, tuple)) or len(d) != len(orig):
                raise ValueError(f"delta length mismatch vs orig {len(orig)}: {d!r}")
            summed = [float(x) for x in d] if summed is None \
                else [x + float(y) for x, y in zip(summed, d)]
        return steering_row(orig, summed, a, sign=s)
    summed = deltas[0]
    for d in deltas[1:]:
        summed = summed + d
    return steering_row(orig, summed, a, sign=s)


def combine_delta_vectors(vectors, names, sign=1):
    """Sum named Delta matrices ``(k, dim)`` from a parsed Delta file -> float64 array.

    ``vectors`` maps name -> matrix (``delta_tgt`` etc. parsed); ``names`` is the spec's
    ``steering.vectors`` list (C6: ``["tgt", "wrong"]`` sums both). Fail closed on
    missing/unknown/shape-mismatched vectors. The runtime applies
    ``target + alpha * combine(...)`` (sign already folded in here)."""
    _require_np()
    s = _validate_steering_sign(sign)
    if not isinstance(names, (list, tuple)) or not names:
        raise SpecError("combine_delta_vectors needs a non-empty vector name list")
    total, shape = None, None
    seen = set()
    for name in names:
        if name not in STEERING_VECTOR_NAMES:
            raise SpecError(f"unknown steering vector {name!r}; expected among {list(STEERING_VECTOR_NAMES)}")
        if name in seen:
            raise SpecError(f"steering vector {name!r} listed twice; each vector sums at most once")
        seen.add(name)
        if name not in vectors:
            raise SpecError(f"Delta file stores no delta_{name} array; refusing a missing steering vector")
        shp = validate_donor_matrix(vectors[name], label=f"delta_{name}")
        if shape is None:
            shape = shp
        elif shp != shape:
            raise SpecError(f"delta_{name} shape {list(shp)} != {list(shape)}; refusing a mismatched sum")
        a = np.asarray(vectors[name], dtype=np.float64)
        total = a.copy() if total is None else total + a
    return total * float(s)


def _is_sha256_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 64 \
        and all(c in "0123456789abcdef" for c in value)


def verify_delta_provenance(provenance, *, held_out_pair_id, layer,
                            coordinate_system=STEERING_COORDINATE_SYSTEM,
                            vectors=None, k=None) -> dict:
    """Fail closed unless a Delta provenance dict proves strict LOO estimation (pure).

    Required: ``held_out_pair_id`` (must equal the expected held-out pair),
    ``estimator_pair_ids`` (non-empty unique list EXCLUDING the held-out pair --
    inclusion is the LOO leak refusal), exact ``layer``, locked symbol
    ``coordinate_system``, ``k``/``dim``, ``capture_hashes`` covering exactly the
    estimator set with sha256 hex values, ``vector_names``, and ``norms`` for every
    requested vector. Returns the provenance unchanged on success."""
    where = f"held-out pair {held_out_pair_id!r}"
    if not isinstance(provenance, dict):
        raise SpecError(f"{where}: Delta provenance must be a dict, got {type(provenance).__name__}")
    missing = [f for f in DELTA_PROVENANCE_FIELDS if f not in provenance]
    if missing:
        raise SpecError(f"{where}: Delta provenance missing required field(s) {missing}; refusing")
    if provenance["held_out_pair_id"] != held_out_pair_id:
        raise SpecError(f"Delta provenance held_out_pair_id {provenance['held_out_pair_id']!r} "
                        f"!= selected pair {held_out_pair_id!r}; refusing a Delta estimated for another pair")
    estimators = provenance["estimator_pair_ids"]
    if not isinstance(estimators, (list, tuple)) or not estimators \
            or any(not isinstance(x, str) or not x for x in estimators):
        raise SpecError(f"{where}: estimator_pair_ids must be a non-empty list of pair ids")
    if len(set(estimators)) != len(estimators):
        raise SpecError(f"{where}: estimator_pair_ids contains duplicates: {list(estimators)}")
    if held_out_pair_id in estimators:
        raise SpecError(f"{where}: Delta estimator_pair_ids INCLUDES the held-out pair "
                        f"{held_out_pair_id!r} (LOO leak: the Delta was estimated in-sample); refusing")
    if provenance["layer"] != layer:
        raise SpecError(f"{where}: Delta provenance layer {provenance['layer']!r} != spec site "
                        f"layer {layer!r}; refusing a mismatched Delta")
    if provenance["coordinate_system"] != coordinate_system:
        raise SpecError(f"{where}: Delta provenance coordinate_system "
                        f"{provenance['coordinate_system']!r} != locked {coordinate_system!r}; refusing")
    kk = provenance["k"]
    if isinstance(kk, bool) or not isinstance(kk, int) or kk < 1:
        raise SpecError(f"{where}: Delta provenance k must be an int >= 1, got {kk!r}")
    if k is not None and kk != int(k):
        raise SpecError(f"{where}: Delta provenance k={kk} != anchored spec k={int(k)}; refusing")
    dim = provenance["dim"]
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise SpecError(f"{where}: Delta provenance dim must be an int >= 1, got {dim!r}")
    hashes = provenance["capture_hashes"]
    if not isinstance(hashes, dict):
        raise SpecError(f"{where}: Delta provenance capture_hashes must be a dict "
                        "{estimator_pair_id: sha256 hex}; refusing (field required)")
    if set(hashes) != set(estimators):
        raise SpecError(f"{where}: Delta provenance capture_hashes must cover exactly the "
                        f"estimator pair set {sorted(estimators)}, got {sorted(hashes)}; refusing")
    for pid, h in hashes.items():
        if not _is_sha256_hex(h):
            raise SpecError(f"{where}: capture_hashes[{pid!r}] must be a 64-char lowercase "
                            f"sha256 hex, got {h!r}; refusing")
    names = provenance["vector_names"]
    if not isinstance(names, (list, tuple)) or not names \
            or any(n not in STEERING_VECTOR_NAMES for n in names) \
            or len(set(names)) != len(names):
        raise SpecError(f"{where}: Delta provenance vector_names must be a unique subset of "
                        f"{list(STEERING_VECTOR_NAMES)}, got {names!r}")
    norms = provenance["norms"]
    if not isinstance(norms, dict) or any(n not in STEERING_VECTOR_NAMES for n in norms):
        raise SpecError(f"{where}: Delta provenance norms must be a dict over "
                        f"{list(STEERING_VECTOR_NAMES)}, got {norms!r}")
    for n, v in norms.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0:
            raise SpecError(f"{where}: Delta provenance norms[{n!r}] must be finite >= 0, got {v!r}")
    # F4 (a3review): every vector the provenance lists must carry a recorded norm,
    # requested or not -- an unrequested stored vector is still recomputed against
    # its norm in validate_delta_capture, so a missing norm must refuse here.
    for name in names:
        if name not in norms:
            raise SpecError(f"{where}: Delta provenance records no norm for vector {name!r} "
                            f"listed in vector_names {list(names)}; refusing (norms are "
                            f"required recorded covariates for every stored vector)")
    for name in (vectors or []):
        if name not in names:
            raise SpecError(f"{where}: Delta provenance vector_names {list(names)} lacks requested "
                            f"vector {name!r}; refusing (refusing an unavailable-vector steering cell)")
        if name not in norms:
            raise SpecError(f"{where}: Delta provenance records no norm for requested vector "
                            f"{name!r}; refusing (norms are required recorded covariates)")
    return provenance


def parse_delta_capture(data):
    """Delta file mapping -> ``(vectors, provenance)``; shape/finiteness fail closed (pure+numpy).

    ``data`` is ``{delta_<name>: (k, dim) matrix, provenance_json: <json string>}``
    as written by ``a3_steering.write_delta_file``. Unknown ``delta_*`` keys refuse,
    and the stored ``delta_*`` arrays must be exactly the provenance ``vector_names``
    (F4: a listed-but-absent or present-but-unlisted vector refuses fail-closed)."""
    if not hasattr(data, "keys") or not hasattr(data, "__getitem__"):
        raise SpecError("Delta capture must be a mapping name -> array")
    unknown = sorted(k for k in data if isinstance(k, str) and k.startswith("delta_")
                     and k[len("delta_"):] not in STEERING_VECTOR_NAMES)
    if unknown:
        raise SpecError(f"Delta capture holds unknown delta arrays {unknown}; refusing")
    if "provenance_json" not in data:
        raise SpecError("Delta capture stores no provenance_json; refusing unverified Delta provenance")
    raw = data["provenance_json"]
    if isinstance(raw, bytes):
        text = raw.decode("utf-8")
    elif isinstance(raw, str):
        text = raw
    else:
        _require_np()
        arr = np.asarray(raw)
        if arr.size != 1:
            raise SpecError(f"provenance_json must hold exactly one value, got shape {list(arr.shape)}")
        text = arr.reshape(-1)[0]
        if isinstance(text, bytes):
            text = text.decode("utf-8")
    try:
        provenance = json.loads(str(text))
    except ValueError as exc:
        raise SpecError(f"Delta provenance_json is not valid JSON ({exc})") from exc
    if not isinstance(provenance, dict):
        raise SpecError("Delta provenance_json must decode to a JSON object")
    vectors, shape = {}, None
    for name in STEERING_VECTOR_NAMES:
        key = f"delta_{name}"
        if key not in data:
            continue
        shp = validate_donor_matrix(data[key], label=key)
        if shape is None:
            shape = shp
        elif shp != shape:
            raise SpecError(f"{key} shape {list(shp)} != {list(shape)}; refusing a mismatched Delta file")
        vectors[name] = np.asarray(data[key]) if np is not None else data[key]
    if not vectors:
        raise SpecError("Delta capture stores no delta_tgt/delta_wrong/delta_zs arrays; refusing")
    # F4 (a3review): the file's stored arrays must be exactly the vectors the
    # provenance claims -- a listed-but-absent or present-but-unlisted vector is a
    # provenance/file mismatch and refuses fail-closed (requested or not).
    prov_names = provenance.get("vector_names")
    if not isinstance(prov_names, (list, tuple)) \
            or any(not isinstance(n, str) for n in prov_names):
        raise SpecError(f"Delta provenance vector_names must be a list of vector names, "
                        f"got {prov_names!r}; refusing a provenance/file mismatch")
    if set(prov_names) != set(vectors) or len(set(prov_names)) != len(prov_names):
        raise SpecError(f"Delta provenance vector_names {sorted(set(prov_names))} != delta "
                        f"arrays stored in the file {sorted(vectors)}; refusing a "
                        f"provenance/file mismatch (listed vectors must be exactly the "
                        f"stored delta_* arrays)")
    return vectors, provenance


def validate_delta_capture(data, *, held_out_pair_id, layer,
                           coordinate_system=STEERING_COORDINATE_SYSTEM,
                           vectors, k=None, capture_hashes=None) -> dict:
    """Parse + provenance-verify one Delta file mapping (pure+numpy; fail closed).

    Beyond ``verify_delta_provenance``: every requested vector array must exist, and
    EVERY vector array present in the file (requested or not, F4) must have shape
    ``(k, dim)`` matching the provenance with its recomputed Frobenius norm matching
    the provenance norm (raw-mean covariate, never renormalised here); the returned
    ``norms`` therefore covers all stored vectors. When
    ``capture_hashes`` ({pair_id: sha256}, e.g. the spec's donor file hashes) is given,
    any estimator present in it must match the provenance hash exactly; estimators not
    declared there are reported as hash-unverified rather than silently trusted."""
    parsed_vectors, provenance = parse_delta_capture(data)
    verify_delta_provenance(provenance, held_out_pair_id=held_out_pair_id, layer=layer,
                            coordinate_system=coordinate_system, vectors=vectors, k=k)
    shapes, norms = {}, {}
    for name in STEERING_VECTOR_NAMES:
        if name in parsed_vectors:
            shapes[name] = [int(x) for x in parsed_vectors[name].shape]
    for name in vectors:
        if name not in parsed_vectors:
            raise SpecError(f"held-out pair {held_out_pair_id!r}: Delta file stores no "
                            f"delta_{name} array; refusing a missing steering vector")
    # F4 (a3review): shape + norm recomputation covers ALL vectors present in the
    # file, not only the requested ones -- a tampered unrequested vector refuses a
    # run that does not even apply it (record integrity / future-spec safety).
    for name in STEERING_VECTOR_NAMES:
        if name not in parsed_vectors:
            continue
        shp = shapes[name]
        if shp[0] != int(provenance["k"]) or shp[1] != int(provenance["dim"]):
            raise SpecError(f"held-out pair {held_out_pair_id!r}: delta_{name} shape {shp} != "
                            f"provenance (k={provenance['k']}, dim={provenance['dim']}); refusing")
        want = provenance["norms"].get(name)
        if want is None:
            raise SpecError(f"held-out pair {held_out_pair_id!r}: Delta provenance records "
                            f"no norm for stored vector delta_{name}; refusing")
        got = float(np.linalg.norm(np.asarray(parsed_vectors[name], dtype=np.float64)))
        want = float(want)
        if not math.isclose(got, want, rel_tol=1e-5, abs_tol=1e-9):
            raise SpecError(f"held-out pair {held_out_pair_id!r}: delta_{name} norm {got} != "
                            f"provenance norm {want}; refusing a tampered/mismatched Delta file")
        norms[name] = got
    verified, unverified = [], []
    if capture_hashes:
        for pid in provenance["estimator_pair_ids"]:
            if pid in capture_hashes:
                if capture_hashes[pid] != provenance["capture_hashes"][pid]:
                    raise SpecError(f"held-out pair {held_out_pair_id!r}: estimator capture hash "
                                    f"mismatch for pair {pid!r} (spec donor file "
                                    f"{capture_hashes[pid]!r} != Delta provenance "
                                    f"{provenance['capture_hashes'][pid]!r}); refusing")
                verified.append(str(pid))
            else:
                unverified.append(str(pid))
    else:
        unverified = [str(p) for p in provenance["estimator_pair_ids"]]
    return {"vectors": parsed_vectors, "provenance": provenance, "shapes": shapes,
            "norms": norms, "hash_verified_pair_ids": sorted(verified),
            "hash_unverified_pair_ids": sorted(unverified)}


def validate_loaded_delta_record(record, *, held_out_pair_id, layer,
                                 coordinate_system=STEERING_COORDINATE_SYSTEM,
                                 vectors, k=None) -> dict:
    """Re-verify one factory-loaded Delta record at construction (F2, fail closed).

    A ``delta_files_loaded`` record is normally ``preflight_deltas`` output, but the
    factory must not trust it blindly: the record shape, its provenance
    (``verify_delta_provenance`` keyed to the spec's held-out pair / layer / ``k``),
    the stored vectors (exactly the provenance ``vector_names``, each ``(k, dim)``
    with recomputed norm matching BOTH the provenance norm and the record ``norms``)
    are all rechecked here. Any malformation refuses with ``SpecError`` at factory
    construction -- never a ``KeyError`` mid-generate. Returns the record unchanged."""
    _require_np()
    where = f"held-out pair {held_out_pair_id!r}: loaded steering Delta record"
    if not isinstance(record, dict):
        raise SpecError(f"{where} must be a dict {{vectors, provenance, norms, ...}} "
                        f"(preflight_deltas output), got {type(record).__name__}; refusing")
    missing = [key for key in ("vectors", "provenance", "norms") if key not in record]
    if missing:
        raise SpecError(f"{where} lacks required key(s) {missing}; refusing at factory "
                        f"construction (a malformed loaded record must never surface "
                        f"mid-generate)")
    provenance = record["provenance"]
    verify_delta_provenance(provenance, held_out_pair_id=held_out_pair_id, layer=layer,
                            coordinate_system=coordinate_system, vectors=vectors, k=k)
    rec_vectors = record["vectors"]
    if not hasattr(rec_vectors, "keys"):
        raise SpecError(f"{where}: vectors must be a mapping {{name: (k, dim) array}}, "
                        f"got {type(rec_vectors).__name__}; refusing")
    if set(rec_vectors) != set(provenance["vector_names"]):
        raise SpecError(f"{where}: stored vectors {sorted(map(str, rec_vectors))} != "
                        f"provenance vector_names {sorted(provenance['vector_names'])}; "
                        f"refusing a provenance/record mismatch")
    rec_norms = record["norms"]
    if not isinstance(rec_norms, dict) \
            or any(n not in STEERING_VECTOR_NAMES for n in rec_norms):
        raise SpecError(f"{where}: record norms must be a dict over "
                        f"{list(STEERING_VECTOR_NAMES)}, got {rec_norms!r}; refusing")
    for n, v in rec_norms.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(float(v)) or float(v) < 0:
            raise SpecError(f"{where}: record norms[{n!r}] must be finite >= 0, got {v!r}")
    for name in STEERING_VECTOR_NAMES:
        if name not in rec_vectors:
            continue
        shp = validate_donor_matrix(rec_vectors[name], label=f"delta_{name}")
        if shp != (int(provenance["k"]), int(provenance["dim"])):
            raise SpecError(f"{where}: delta_{name} shape {list(shp)} != provenance "
                            f"(k={provenance['k']}, dim={provenance['dim']}); refusing")
        if name not in rec_norms:
            raise SpecError(f"{where}: record records no norm for stored vector "
                            f"delta_{name}; refusing (norms are required recorded covariates)")
        got = float(np.linalg.norm(np.asarray(rec_vectors[name], dtype=np.float64)))
        for label, want in (("provenance norm", provenance["norms"].get(name)),
                            ("record norm", rec_norms.get(name))):
            if want is None or not math.isclose(got, float(want), rel_tol=1e-5, abs_tol=1e-9):
                raise SpecError(f"{where}: delta_{name} norm {got} != {label} {want}; "
                                f"refusing a tampered/mismatched loaded Delta record")
    for key in ("hash_verified_pair_ids", "hash_unverified_pair_ids"):
        val = record.get(key)
        if val is not None and not isinstance(val, (list, tuple)):
            raise SpecError(f"{where}: {key} must be a list of pair ids or absent, "
                            f"got {type(val).__name__}; refusing")
    return record


def load_delta_file(path) -> dict:
    """Load a Delta ``.npz`` into a raw ``{name: array}`` mapping (no pickle)."""
    _require_np()
    p = Path(path)
    if not p.is_file():
        raise SpecError(f"Delta file not found: {p}")
    try:
        return _load_capture_npz(p)
    except Exception as exc:
        raise SpecError(f"cannot load Delta file {p}: {exc}") from exc


def validate_delta_coverage(selected_bases, delta_files) -> None:
    """Fail closed unless ``steering.delta_files`` covers exactly the selected pairs (pure)."""
    selected = {str(b) for b in selected_bases}
    declared = {str(b) for b in delta_files}
    missing, extra = sorted(selected - declared), sorted(declared - selected)
    if missing or extra:
        raise SpecError(f"steering.delta_files must cover exactly the selected pairs "
                        f"(missing={missing}, extra={extra}); one LOO Delta file per selected "
                        "pair (held-out = that pair); select with --items or fix the spec")


def preflight_deltas(spec, selected_pairs, base_dir=None, donor_hashes=None) -> dict:
    """Load + verify every selected pair's LOO Delta file. Reads only; writes nothing.

    Returns ``{pair_base: {path, declared_path, path_sha256, held_out_pair_id,
    vectors, provenance, shapes, norms, hash_verified_pair_ids,
    hash_unverified_pair_ids}}``. ``donor_hashes`` ({pair_base: sha256 of the spec's
    donor capture file}) optionally cross-checks estimator hashes for declared pairs."""
    spec = validate_spec(spec)
    if "steering" not in spec:
        raise SpecError("preflight_deltas called on a spec without a steering block")
    selected_pairs = list(selected_pairs)
    selected_bases = [str(p["base"]) for p in selected_pairs]
    validate_delta_coverage(selected_bases, spec["steering"]["delta_files"])
    layer = spec["sites"][0]["layer"]
    out = {}
    for base in sorted(selected_bases):
        raw = spec["steering"]["delta_files"][base]
        path = resolve_spec_path(raw, base_dir=base_dir)
        if not path.is_file():
            raise SpecError(f"pair {base!r}: steering Delta file not found: {path} (declared {raw!r})")
        try:
            data = load_delta_file(path)
            record = validate_delta_capture(
                data, held_out_pair_id=base, layer=layer,
                coordinate_system=spec["steering"]["coordinate_system"],
                vectors=spec["steering"]["vectors"], k=spec["anchored"]["k"],
                capture_hashes=donor_hashes)
        except SpecError:
            raise
        except Exception as exc:
            raise SpecError(f"pair {base!r}: steering Delta file {path} failed validation: {exc}") from exc
        out[base] = {"path": str(path), "declared_path": raw,
                     "path_sha256": _sha256_file(path), "held_out_pair_id": base, **record}
    return out


def _steering_summary(spec, deltas):
    """JSON-safe steering provenance summary for marker/instrument/patch_run records."""
    if not deltas:
        return None
    spec = validate_spec(spec)
    st = spec["steering"]
    return {"vectors": list(st["vectors"]), "coordinate_system": st["coordinate_system"],
            "sign": st["sign"], "layer": spec["sites"][0]["layer"],
            "anchored": dict(spec["anchored"]),
            "delta_files": {b: {"path": d["path"], "sha256": d["path_sha256"],
                                "held_out_pair_id": d["held_out_pair_id"],
                                "estimator_pair_ids": list(d["provenance"]["estimator_pair_ids"]),
                                "layer": d["provenance"]["layer"],
                                "coordinate_system": d["provenance"]["coordinate_system"],
                                "k": int(d["provenance"]["k"]),
                                "norms": {n: float(d["norms"][n]) for n in st["vectors"]},
                                "hash_verified_pair_ids": list(d["hash_verified_pair_ids"]),
                                "hash_unverified_pair_ids": list(d["hash_unverified_pair_ids"])}
                            for b, d in sorted(deltas.items())}}


# ----------------------------------------------------------------------------- layer/donor resolution (pure)

def transformer_block_names(names) -> list:
    """Exact ``transformer.layers.<N>`` block module names from discovered names, numeric order (pure)."""
    blocks = set()
    for n in names:
        parts = str(n).split(".")
        if len(parts) == 3 and parts[0] == "transformer" and parts[1] == "layers" and parts[2].isdigit():
            blocks.add(str(n))
    return sorted(blocks, key=lambda x: int(x.split(".")[2]))


def resolve_site_layers(pattern, block_names) -> list:
    """Resolve one site's fnmatch pattern against discovered transformer blocks (pure)."""
    pat = _validate_layer_pattern(pattern, label="site pattern")
    blocks = transformer_block_names(block_names)
    hits = [b for b in blocks if fnmatch.fnmatchcase(b, pat)]
    if not hits:
        raise ValueError(f"layer pattern {pat!r} matched no discovered transformer block; "
                         f"discovered blocks: {blocks}")
    return hits


def donor_key_for_layer(layer, donor_condition) -> str:
    """Exact donor capture key ``<layer>@t0.00__<donor>`` for a resolved block name (pure)."""
    if donor_condition not in CONDITIONS:
        raise SpecError(f"donor condition must be one of {CONDITIONS}, got {donor_condition!r}")
    if (not isinstance(layer, str) or not layer or "@" in layer or "__" in layer
            or any(ch in layer for ch in "*?[]")):
        raise SpecError(f"layer {layer!r} is not an exact resolved module name")
    if _ac is not None and hasattr(_ac, "capture_key"):
        return _ac.capture_key(layer, PRE_FLOW_T, donor_condition)
    return f"{layer}@t{PRE_FLOW_T:.2f}__{donor_condition}"


def prefill_donor_key_for_layer(layer, donor_condition) -> str:
    """Exact donor prefill capture key ``<layer>_prefill@t0.00__<donor>`` (pure).

    Anchored-span mode (Track C v2) patches full prefill-sequence rows captured by
    ``activation_capture --prefill-capture``; the ``_prefill`` label suffix keeps those
    sequence matrices disjoint from the per-token ``@t0.00`` rows."""
    if donor_condition not in CONDITIONS:
        raise SpecError(f"donor condition must be one of {CONDITIONS}, got {donor_condition!r}")
    if (not isinstance(layer, str) or not layer or "@" in layer or "__" in layer
            or any(ch in layer for ch in "*?[]")):
        raise SpecError(f"layer {layer!r} is not an exact resolved module name")
    if _ac is not None and hasattr(_ac, "capture_key"):
        return _ac.capture_key(f"{layer}_prefill", PRE_FLOW_T, donor_condition)
    return f"{layer}_prefill@t{PRE_FLOW_T:.2f}__{donor_condition}"


def donor_keys_for_pattern(capture_keys, pattern, donor_condition, *, anchored=False) -> list:
    """Donor capture keys at ``@t0.00__<donor>`` whose layer fnmatches ``pattern`` (pure).

    Non-capture keys (``tokens_hash``), routing keys (``@attn__``), other flow times and the
    other condition never match -- a single-row capture therefore yields no donor keys."""
    pat = _validate_layer_pattern(pattern, label="site pattern")
    if donor_condition not in CONDITIONS:
        raise SpecError(f"donor condition must be one of {CONDITIONS}, got {donor_condition!r}")
    out = []
    for key in capture_keys:
        if not isinstance(key, str):
            continue
        try:
            if _ac is not None and hasattr(_ac, "parse_capture_key"):
                layer, t, cond = _ac.parse_capture_key(key)
            else:
                layer, rest = key.split("@t", 1)
                tt, cond = rest.rsplit("__", 1)
                t = float(tt)
        except (ValueError, IndexError):
            continue
        if float(t) != PRE_FLOW_T or cond != donor_condition:
            continue
        if anchored:
            # Prefill-sequence keys carry the ``_prefill`` label suffix; match the
            # underlying block name against the site pattern.
            if not layer.endswith("_prefill"):
                continue
            layer = layer[: -len("_prefill")]
        elif layer.endswith("_prefill"):
            continue  # legacy mode: prefill sequence keys never match (F3)
        if fnmatch.fnmatchcase(layer, pat):
            out.append(key)
    return sorted(out)


# ----------------------------------------------------------------------------- tokens-hash alignment (pure+numpy)

def _local_pair_tokens_hash(host_tokens, mod_tokens) -> str:
    """``activation_capture.tokens_hash`` payload, reimplemented only as an import fallback."""
    def _check(seq, label):
        if isinstance(seq, (str, bytes)) or not isinstance(seq, (list, tuple)) or not seq:
            raise SpecError(f"{label} tokens must be a non-empty sequence of strings")
        if any(not isinstance(x, str) or not x for x in seq):
            raise SpecError(f"{label} tokens must be non-empty strings")
        return list(seq)

    h, m = _check(host_tokens, "host"), _check(mod_tokens, "mod")
    return hashlib.sha256(("\n".join(h) + "\n--mod--\n" + "\n".join(m)).encode("utf-8")).hexdigest()


def expected_tokens_hash(pair) -> str:
    """Required donor ``tokens_hash`` for a selected pair dict ``{host, mod}`` (pure)."""
    if not isinstance(pair, dict) or not isinstance(pair.get("host"), dict) or not isinstance(pair.get("mod"), dict):
        raise SpecError("pair must be a dict with host/mod panel rows")
    if _ac is not None and hasattr(_ac, "pair_tokens_hash"):
        return _ac.pair_tokens_hash(pair["host"], pair["mod"])
    return _local_pair_tokens_hash(str(pair["host"]["ipa"]).split(), str(pair["mod"]["ipa"]).split())


def donor_tokens_hash(capture):
    """Stored tokens-identity string of a donor capture mapping, or None (pure+numpy duck-typed).

    Delegates to ``activation_analysis.tokens_hash_of`` when importable."""
    if _aa is not None and hasattr(_aa, "tokens_hash_of"):
        try:
            return _aa.tokens_hash_of(capture)
        except Exception:
            pass
    if not hasattr(capture, "keys"):
        raise TypeError("capture must be a mapping name -> array")
    for key in TOKENS_HASH_KEYS:
        if key not in capture:
            continue
        value = capture[key]
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            try:
                value = value.item()
            except Exception:
                continue
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)
    return None


def assert_donor_aligned(capture, expected_hash, label: str = "") -> str:
    """Fail closed unless the donor capture stores exactly ``expected_hash`` (pure)."""
    if not isinstance(expected_hash, str) or not expected_hash:
        raise SpecError("expected tokens_hash must be a non-empty string")
    got = donor_tokens_hash(capture)
    where = f"pair {label!r}: " if label else ""
    if got is None:
        raise SpecError(f"{where}donor capture stores no tokens_hash; refusing unverified alignment")
    if got != expected_hash:
        raise SpecError(f"{where}donor tokens_hash mismatch (donor={got!r}, expected={expected_hash!r}); "
                        "the donor capture is not token-aligned with this panel pair -- fail closed")
    return got


def donor_shape(arr) -> tuple:
    """Shape of a donor matrix: numpy shape, or a validated rectangular nested sequence (pure)."""
    if np is not None and not isinstance(arr, (list, tuple)):
        try:
            a = np.asarray(arr)
        except (ValueError, TypeError) as exc:
            raise SpecError(f"donor matrix is not a regular array ({exc})") from exc
        return tuple(int(x) for x in a.shape)
    shape = getattr(arr, "shape", None)
    if shape is not None:
        return tuple(int(x) for x in shape)
    if isinstance(arr, (list, tuple)) and arr:
        widths = {len(r) if isinstance(r, (list, tuple)) else None for r in arr}
        if widths == {None} or len(widths) != 1:
            raise SpecError(f"donor matrix rows are ragged or non-sequences: widths {widths}")
        return len(arr), widths.pop()
    raise SpecError(f"donor matrix {type(arr).__name__} has no usable shape")


def validate_donor_matrix(arr, label: str = "donor matrix") -> tuple:
    """Fail closed unless ``arr`` is a finite 2-D (frames, dim) real matrix -> its shape (pure+numpy)."""
    if np is not None and not isinstance(arr, (list, tuple)):
        try:
            a = np.asarray(arr)
        except (ValueError, TypeError) as exc:
            raise SpecError(f"{label}: not a regular array ({exc})") from exc
        if a.dtype.kind not in "fibu":
            raise SpecError(f"{label}: dtype {a.dtype} is not a real numeric dtype")
        if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
            raise SpecError(f"{label}: must be 2-D (frames, dim) with >= 1 frame/dim, got {list(a.shape)}")
        if not np.all(np.isfinite(a)):
            raise SpecError(f"{label}: non-finite values are refused")
        return tuple(int(x) for x in a.shape)
    shape = donor_shape(arr)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise SpecError(f"{label}: must be 2-D (frames, dim) with >= 1 frame/dim, got {list(shape)}")
    for row in arr:
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise SpecError(f"{label}: non-finite or non-numeric values are refused")
    return shape


def validate_donor_capture(capture, spec, pair_base, expected_hash) -> dict:
    """Tokens-alignment + per-site donor-key/matrix preflight for one pair (pure+numpy).

    Every site pattern must match >= 1 donor key at ``@t0.00__<donor>`` here; the exact
    per-resolved-layer key is rechecked at runtime (patterns resolve against live block names)."""
    spec = validate_spec(spec)
    tokens = assert_donor_aligned(capture, expected_hash, label=str(pair_base))
    donor_cond = spec["direction"]["donor"]
    anchored = bool(spec.get("anchored"))
    keys_by_pattern, shapes = {}, {}
    for site in spec["sites"]:
        pat = site["layer"]
        keys = donor_keys_for_pattern(list(capture.keys()), pat, donor_cond, anchored=anchored)
        if not keys:
            kind = "prefill donor capture key" if anchored else "donor capture key"
            raise SpecError(f"pair {pair_base!r}: no {kind} matches site pattern {pat!r} "
                            f"at @t0.00__{donor_cond} (available keys: {sorted(str(k) for k in capture)})")
        keys_by_pattern[pat] = keys
        for key in keys:
            shapes[key] = list(validate_donor_matrix(capture[key], label=f"pair {pair_base!r} donor {key}"))
    result = {"tokens_hash": tokens, "donor_keys": keys_by_pattern, "shapes": shapes}
    if anchored:
        # Prefill geometry extras are mandatory: without the donor offset/segments
        # the sequence row of a donor matrix cannot be located fail-closed.
        if np is None:
            raise SpecError(f"pair {pair_base!r}: anchored validation needs numpy (unavailable)")
        off_key, seg_key = f"prefill_offset__{donor_cond}", f"segments__{donor_cond}"
        if off_key not in capture or seg_key not in capture:
            raise SpecError(f"pair {pair_base!r}: anchored donor capture lacks prefill extras "
                            f"{off_key!r}/{seg_key!r} (re-capture with --prefill-capture)")
        try:
            donor_offset = offset_from_extra(
                capture[off_key], label=f"pair {pair_base!r} {off_key}")
            donor_segs = [str(x) for x in np.asarray(capture[seg_key]).reshape(-1).tolist()]
        except SpecError:
            raise
        except Exception as exc:
            raise SpecError(f"pair {pair_base!r}: unreadable prefill extras in donor capture: {exc}") from exc
        if donor_offset < 0:
            raise SpecError(f"pair {pair_base!r}: negative prefill offset {donor_offset}")
        expect_rows = donor_offset + len(donor_segs) + 1
        for key, shp in shapes.items():
            if int(shp[0]) != expect_rows:
                raise SpecError(f"pair {pair_base!r}: donor prefill matrix {key!r} has {shp[0]} rows, "
                                f"expected offset {donor_offset} + segments {len(donor_segs)} + 1 = "
                                f"{expect_rows}; refusing a misaligned donor sequence")
        result["anchored"] = {"mode": spec["anchored"]["mode"], "k": spec["anchored"]["k"],
                              "donor_offset": donor_offset, "donor_segments": len(donor_segs)}
    return result


def validate_donor_pairing(selected_bases, donor_pairing, all_bases=None) -> dict:
    """Resolve + validate the opt-in mismatched-donor pairing -> ``{selected_base: donor_base}`` (pure).

    ``donor_pairing=None`` (absent) is the identity map and the pre-pairing behaviour. When a
    pairing map is present: keys must be selected pair bases (a stale key refuses), values must
    be pair bases in the full panel ``all_bases`` (a donor outside the panel refuses), and
    mapping to self is allowed (recorded as identity). A mismatched mapping without the full
    panel list cannot be verified and refuses -- fail closed."""
    selected = [str(b) for b in selected_bases]
    if donor_pairing is None:
        return {b: b for b in selected}
    if not isinstance(donor_pairing, dict):
        raise SpecError("donor_pairing must be a mapping {selected_pair_base: donor_pair_base}")
    for key, value in donor_pairing.items():
        _nonempty_str(key, "donor_pairing key (selected pair base)")
        _nonempty_str(value, f"donor_pairing[{key!r}] (donor pair base)")
    stale = sorted(set(donor_pairing) - set(selected))
    if stale:
        raise SpecError(f"donor_pairing key(s) {stale} are not selected pairs (stale mapping); "
                        "mapping keys must be a subset of the selected pair bases "
                        "-- select with --items or fix the spec")
    resolved = {b: str(donor_pairing.get(b, b)) for b in selected}
    mismatched = {b: d for b, d in resolved.items() if d != b}
    if all_bases is None:
        if mismatched:
            raise SpecError(f"donor_pairing maps selected pair(s) {sorted(mismatched)} to a donor "
                            "base outside the selected pairs, but the full panel pair list was not "
                            "supplied; refusing an unverifiable mismatched donor -- supply the "
                            "panel pairs (all_pairs)")
    else:
        panel_bases = {str(b) for b in all_bases}
        outside = sorted(set(resolved.values()) - panel_bases)
        if outside:
            raise SpecError(f"donor_pairing donor base(s) {outside} are not pair bases in the "
                            "panel (donor_pairing values must be present in the full panel "
                            "pair list); refusing a donor outside the panel")
    return resolved


def validate_donor_coverage(selected_bases, donor_captures, donor_pairing=None,
                            all_bases=None) -> None:
    """Fail closed unless declared donor captures cover exactly the required donor bases (pure).

    Without ``donor_pairing`` the required bases are exactly the selected pairs (the original
    refusal, unchanged). With a pairing map the required bases are
    ``{donor_pairing.get(b, b) for b in selected}``; any missing or extra key refuses."""
    if donor_pairing is None:
        selected = {str(b) for b in selected_bases}
        declared = {str(b) for b in donor_captures}
        missing, extra = sorted(selected - declared), sorted(declared - selected)
        if missing or extra:
            raise SpecError(f"donor_captures must cover exactly the selected pairs "
                            f"(missing={missing}, extra={extra}); select with --items or fix the spec")
        return
    resolved = validate_donor_pairing(selected_bases, donor_pairing, all_bases=all_bases)
    required = set(resolved.values())
    declared = {str(b) for b in donor_captures}
    missing, extra = sorted(required - declared), sorted(declared - required)
    if missing or extra:
        raise SpecError(f"donor_captures must cover exactly the donor bases required by "
                        f"donor_pairing {sorted(required)} (missing={missing}, extra={extra}); "
                        "select with --items or fix the spec")


# ----------------------------------------------------------------------------- panel/donor preflight (no writes)

def load_items(value) -> list:
    """--items: a JSON file path, or an inline JSON list, of pair bases / filenames (delegates to capture)."""
    if _ac is not None and hasattr(_ac, "load_items"):
        return _ac.load_items(value)
    text = str(value).strip()
    data = json.loads(text) if text[:1] in ("[", "{") else json.loads(Path(text).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items")
    if not isinstance(data, list) or not all(isinstance(x, str) and x for x in data):
        raise ValueError("--items must be a JSON list of non-empty strings")
    return list(data)


def restrict_pairs(pairs, items, donor_captures, donor_pairing=None) -> list:
    """Select pairs by --items (or all panel pairs), then exact donor-coverage check (pure).

    ``pairs`` is the full panel pair list: with ``donor_pairing`` present its bases are the
    panel-membership universe for donor values (a donor outside the panel refuses there)."""
    pairs = list(pairs)
    if items is not None:
        if _ac is None or not hasattr(_ac, "select_pairs_for_items"):
            raise ImportError("activation_patching needs activation_capture.select_pairs_for_items")
        selected = _ac.select_pairs_for_items(pairs, items)
    else:
        selected = pairs
    validate_donor_coverage([p["base"] for p in selected], donor_captures,
                            donor_pairing=donor_pairing,
                            all_bases=[p["base"] for p in pairs])
    return selected


def build_target_rows(selected_pairs, spec) -> list:
    """Panel rows to generate live: the target condition of each selected pair, in pair order (pure)."""
    target = validate_spec(spec)["direction"]["target"]
    return [p[target] for p in selected_pairs]


def preflight_panel(panel_path, spec, items=None) -> dict:
    """Read the panel and select pairs/target rows + expected hashes. Reads only; writes nothing."""
    spec = validate_spec(spec)
    if _ac is None or not hasattr(_ac, "select_pairs"):
        raise ImportError("activation_patching needs activation_capture.select_pairs")
    panel_text = Path(panel_path).read_text(encoding="utf-8")
    panel_rows = [json.loads(x) for x in panel_text.splitlines() if x.strip()]
    all_pairs, unpaired = _ac.select_pairs(panel_rows)
    selected = restrict_pairs(all_pairs, items, spec["donor_captures"],
                              donor_pairing=spec.get("donor_pairing"))
    if not selected:
        raise SpecError("no pairs selected for patching; refusing an empty patched run")
    resolved = validate_donor_pairing([p["base"] for p in selected], spec.get("donor_pairing"),
                                      all_bases=[p["base"] for p in all_pairs])
    pair_by_base = {str(p["base"]): p for p in all_pairs}
    return {"panel_rows": panel_rows, "pairs": all_pairs, "unpaired": unpaired,
            "selected_pairs": selected, "target_rows": build_target_rows(selected, spec),
            "expected_tokens_hash": {p["base"]: expected_tokens_hash(p) for p in selected},
            "donor_pairing": resolved,
            "expected_donor_tokens_hash": {
                d: expected_tokens_hash(pair_by_base[d]) for d in sorted(set(resolved.values()))}}


def resolve_spec_path(raw_path, base_dir=None) -> Path:
    """Resolve a declared spec path: absolute as-is, else relative to ``base_dir`` (the spec dir)."""
    p = Path(str(raw_path))
    if p.is_absolute() or base_dir is None:
        return p
    return Path(base_dir) / p


def resolve_donor_path(raw_path, base_dir=None) -> Path:
    """Resolve a declared donor capture path (spec-relative; see ``resolve_spec_path``)."""
    return resolve_spec_path(raw_path, base_dir=base_dir)


def _load_capture_npz(path) -> dict:
    """Local ``load_capture`` fallback (allow_pickle=False) when activation_analysis is unavailable."""
    _require_np()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"capture not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        if not hasattr(z, "files"):
            raise ValueError(f"{p}: not an .npz archive of named arrays")
        out = {k: np.array(z[k], copy=True) for k in z.files}
    if not out:
        raise ValueError(f"{p}: empty capture (no arrays)")
    return out


def load_capture_file(path) -> dict:
    """Load a donor capture .npz via ``activation_analysis.load_capture`` where importable."""
    if _aa is not None and hasattr(_aa, "load_capture"):
        return _aa.load_capture(path)
    return _load_capture_npz(path)


def preflight_donors(spec, selected_pairs, base_dir=None, all_pairs=None) -> dict:
    """Load + validate every required donor capture. Reads only; writes nothing.

    Returns ``{donor_base: {path, declared_path, path_sha256, capture, tokens_hash, donor_keys,
    shapes, donor_base, used_for_selected, mismatched}}`` keyed by DONOR base (with no
    ``donor_pairing`` the donor base is the selected pair itself, as before). With a pairing
    map, a selected pair B mapped to D loads ``donor_captures[D]`` and its ``tokens_hash`` is
    checked against the DONOR pair D from ``all_pairs`` (the full panel list, required to
    verify a mismatched donor). Any missing file, unreadable npz, tokens mismatch, missing
    site key or bad matrix raises SpecError -- the caller validates BEFORE creating the
    output directory."""
    spec = validate_spec(spec)
    selected_pairs = list(selected_pairs)
    selected_bases = [str(p["base"]) for p in selected_pairs]
    all_bases = [str(p["base"]) for p in all_pairs] if all_pairs is not None else None
    validate_donor_coverage(selected_bases, spec["donor_captures"],
                            donor_pairing=spec.get("donor_pairing"), all_bases=all_bases)
    resolved = validate_donor_pairing(selected_bases, spec.get("donor_pairing"),
                                      all_bases=all_bases)
    pair_by_base = {str(p["base"]): p for p in (all_pairs or [])}
    pair_by_base.update({str(p["base"]): p for p in selected_pairs})
    out = {}
    for donor_base in sorted(set(resolved.values())):
        used_for = [b for b in selected_bases if resolved[b] == donor_base]
        donor_pair = pair_by_base.get(donor_base)
        if donor_pair is None:
            raise SpecError(f"donor base {donor_base!r} (used for selected pair(s) {used_for}) "
                            "is not a pair base in the panel; refusing a donor outside the panel")
        raw = spec["donor_captures"][donor_base]
        path = resolve_donor_path(raw, base_dir=base_dir)
        if not path.is_file():
            raise SpecError(f"pair {donor_base!r}: donor capture not found: {path} (declared {raw!r})")
        try:
            capture = load_capture_file(path)
        except Exception as exc:
            raise SpecError(f"pair {donor_base!r}: cannot load donor capture {path}: {exc}") from exc
        try:
            record = validate_donor_capture(capture, spec, donor_base,
                                            expected_tokens_hash(donor_pair))
        except SpecError:
            raise
        except Exception as exc:
            raise SpecError(f"pair {donor_base!r}: donor capture {path} failed validation: {exc}") from exc
        out[donor_base] = {"path": str(path), "declared_path": raw,
                           "path_sha256": _sha256_file(path), "capture": capture,
                           "donor_base": donor_base, "used_for_selected": used_for,
                           "mismatched": any(b != donor_base for b in used_for), **record}
    return out


# ----------------------------------------------------------------------------- marker / quarantine / guard (pure)

def marker_body(spec, extra=None) -> dict:
    """PATCHED.json body: the normalised spec + its sha (protected keys cannot be overridden)."""
    spec = validate_spec(spec)
    body = {"schema": MARKER_SCHEMA, "status": "STARTED",
            "specification": spec, "specification_sha256": spec_sha(spec)}
    if extra:
        body.update({k: v for k, v in dict(extra).items()
                     if k not in ("schema", "status", "specification", "specification_sha256")})
    return body


def write_marker(out_dir, spec, extra=None) -> Path:
    """Write ``PATCHED.json`` (fresh dir semantics: an existing marker refuses). No overwrite."""
    out = Path(out_dir)
    path = out / MARKER
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing patch marker: {path}")
    body = marker_body(spec, extra)
    out.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing patch marker: {path}")
    _write_json_atomic(path, body)
    return path


def build_patched_result(evaluated, spec, run_record=None) -> dict:
    """Evaluator result -> ``results.patched.json`` body (schema upb-activation-patched/1) (pure).

    Superset: every evaluator field is kept, its schema moves to ``evaluator_schema``, an evaluator
    ``contract`` is re-labelled ``evaluator_contract_of_unintervened_sources`` (patched sources are
    untouched but the run is not a standard readout), and the spec/sha/run record embed under ``patch``.
    The input dict is not mutated."""
    if not isinstance(evaluated, dict):
        raise TypeError("evaluated result must be a dict")
    spec = validate_spec(spec)
    out = dict(evaluated)
    out["evaluator_schema"] = evaluated.get("schema")
    out["schema"] = RESULT_SCHEMA
    out["patch"] = {"specification": spec, "specification_sha256": spec_sha(spec),
                    "null": is_null(spec), "run": dict(run_record or {})}
    if "contract" in out:
        out["evaluator_contract_of_unintervened_sources"] = out.pop("contract")
    return out


def quarantine_result(results_path, dest_path) -> None:
    """Move the evaluator's standard-named result out of its standard name AND schema.

    Delegates to ``intervene.quarantine`` when importable by path; otherwise the identical local
    semantics: wrap ``{schema: upb-quarantined-evaluator-output/1, sha256_of_original, original}``,
    or keep an unreadable result byte-for-byte under ``<dest>.unreadable``."""
    iv = _intervene_module()
    if iv is not None and hasattr(iv, "quarantine"):
        iv.quarantine(str(results_path), str(dest_path))
        return
    raw = Path(results_path).read_bytes()
    try:
        body = {"schema": "upb-quarantined-evaluator-output/1",
                "sha256_of_original": hashlib.sha256(raw).hexdigest(),
                "original": json.loads(raw.decode("utf-8"))}
    except ValueError:
        os.replace(results_path, str(dest_path) + ".unreadable")
        return
    _write_json_atomic(Path(dest_path), body)
    os.remove(results_path)


def assert_no_standard_result(directory) -> None:
    """Raise if a plain ``results.json`` remains in ``directory`` (rename invariant)."""
    if (Path(directory) / STANDARD_RESULT_NAME).exists():
        raise RuntimeError(f"{directory} still holds a standard-named {STANDARD_RESULT_NAME} "
                           "from a patched run; refusing to leave it readable as a standard readout")


def standard_readout_guard(directory) -> None:
    """For consumers of STANDARD readouts: raise if the directory was written by a patched run.

    Mirrors ``intervene.standard_readout_guard`` and additionally recognises the patched marker and
    result names, so either guard pattern rejects both run kinds (never weaker)."""
    found = [n for n in PATCHED_GUARD_NAMES if (Path(directory) / n).exists()]
    if found:
        raise RuntimeError(f"{directory} holds an activation-patched or intervened run ({found}): "
                           "not a standard readout")


def finalize_patched_result(eval_out_dir, spec, run_record=None, *, ok=True) -> dict:
    """Quarantine the evaluator's ``results.json`` and (on success) emit ``results.patched.json``.

    The standard-named file is removed first, whatever happens next; afterwards the absence of a
    plain ``results.json`` in the evaluator output directory is asserted."""
    eval_out = Path(eval_out_dir)
    res = eval_out / STANDARD_RESULT_NAME
    moved = eval_out / RESULT_NAME
    found = res.exists()
    evaluated = None
    if found:
        try:
            body = json.loads(res.read_text(encoding="utf-8"))
            evaluated = body if isinstance(body, dict) else None
        except (OSError, ValueError):
            evaluated = None
        quarantine_result(res, eval_out / QUARANTINE)
    written = False
    if ok and isinstance(evaluated, dict):
        _write_json_atomic(moved, build_patched_result(evaluated, spec, run_record))
        written = True
    assert_no_standard_result(eval_out)
    return {"evaluator_results_found": bool(found),
            "patched_result": str(moved) if written else None, "patched_written": bool(written),
            "quarantine": str(eval_out / QUARANTINE) if found else None}


# ----------------------------------------------------------------------------- generation loop (lazy torch)

def make_generate_patched(out_dir, pairs, spec, donor_captures_loaded=None, *, cfg_real=2.0,
                          resolution_sink=None, run_sink=None, all_pairs=None,
                          delta_files_loaded=None):
    """Factory with the pinned evaluator's generate signature (plus boundary kwargs).

    Modelled on ``cfg_tomography.make_generate_diag`` / ``activation_capture.make_generate_capture``:
    the evaluator parity probe (cfg=2.0, max_frames<=60) runs coupled with patch hooks inert and
    nothing recorded; real rows arrive with ``cfg=PATCH_CFG_SENTINEL`` (passed through the
    evaluator's own ``--cfg`` list by ``main``) and are generated with ``cfg_real``. Only the
    ``direction.target`` condition of each pair is generated; donor matrices come from
    ``donor_captures_loaded`` (``{donor_base: capture mapping}`` from ``preflight_donors``) or,
    when None, are loaded per item from the spec's declared paths (relative to the cwd). With
    ``donor_pairing`` present, a selected pair B mapped to D uses donor base D (its capture is
    loaded from ``donor_captures[D]`` and its ``tokens_hash`` is checked against the DONOR pair
    D, resolved from ``all_pairs`` -- the full panel pair list, required for any mismatched
    mapping); the per-item record then carries ``donor_base``/``donor_mismatched``. With the A3
    ``steering`` block, ``delta_files_loaded`` (from ``preflight_deltas``) supplies the
    per-held-out-pair Delta records; loaded records are RE-verified here at
    construction (``validate_loaded_delta_record`` keyed to the spec's held-out /
    layer / ``k`` -- a malformed record refuses with ``SpecError`` now, never
    mid-generate); absent it, each item loads and verifies its Delta file from the
    spec. Steering entries record their Delta provenance per site.

    Per-item refusals (unidentifiable row, wrong condition, tokens mismatch, missing/shape-bad
    donor site, donor exhausted mid-generation) are appended to ``<out_dir>/patch_failures.jsonl``
    and then raised -- fail closed, recorded, never silently truncated or skipped. Construction
    itself imports no torch and validates spec/pairs/coverage eagerly."""
    spec = validate_spec(spec)
    if isinstance(cfg_real, bool) or not isinstance(cfg_real, (int, float)) \
            or not math.isfinite(float(cfg_real)) or float(cfg_real) <= 0 \
            or float(cfg_real) == PATCH_CFG_SENTINEL:
        raise ValueError(f"cfg_real must be finite, > 0 and != the sentinel {PATCH_CFG_SENTINEL:g}, "
                         f"got {cfg_real!r}")
    pairs = list(pairs or [])
    if not pairs:
        raise ValueError("patching needs at least one selected pair")
    for p in pairs:
        if not isinstance(p, dict) or not p.get("base") or not isinstance(p.get("host"), dict) \
                or not isinstance(p.get("mod"), dict):
            raise ValueError(f"each pair must be a dict with base/host/mod rows, got {p!r}")
    pairing = spec.get("donor_pairing")
    selected_bases = [str(p["base"]) for p in pairs]
    all_bases = [str(p["base"]) for p in all_pairs] if all_pairs is not None else None
    resolved_pairing = validate_donor_pairing(selected_bases, pairing, all_bases=all_bases)
    validate_donor_coverage(selected_bases, spec["donor_captures"],
                            donor_pairing=pairing, all_bases=all_bases)
    donor_pair_by_base = {str(p["base"]): p for p in (all_pairs or [])}
    donor_pair_by_base.update({str(p["base"]): p for p in pairs})
    loaded = None
    if donor_captures_loaded is not None:
        if not hasattr(donor_captures_loaded, "keys"):
            raise TypeError("donor_captures_loaded must be a mapping {donor_pair_base: capture}")
        validate_donor_coverage(selected_bases, dict(donor_captures_loaded),
                                donor_pairing=pairing, all_bases=all_bases)
        loaded = {str(k): v for k, v in dict(donor_captures_loaded).items()}
    loaded_deltas = None
    if spec.get("steering"):
        # A3 steering: Delta records keyed by held-out (= selected) pair base, exactly
        # covering the selected pairs. Loaded records come from preflight_deltas (main);
        # when absent the per-item path loads + verifies each Delta file fail-closed.
        # F2 (a3review): loaded records are re-verified AT CONSTRUCTION (provenance +
        # shape/norms keyed to spec held-out/layer/k) -- the factory never trusts a
        # hand-built record, and a malformed one refuses here with SpecError instead
        # of surfacing as a KeyError mid-generate. The CLI path is unchanged:
        # preflight_deltas output simply passes this re-verification.
        if delta_files_loaded is not None:
            if not hasattr(delta_files_loaded, "keys"):
                raise TypeError("delta_files_loaded must be a mapping {pair_base: delta record}")
            validate_delta_coverage(selected_bases, dict(delta_files_loaded))
            loaded_deltas = {str(k): v for k, v in dict(delta_files_loaded).items()}
            _st = spec["steering"]
            for _base in sorted(loaded_deltas):
                validate_loaded_delta_record(
                    loaded_deltas[_base], held_out_pair_id=_base,
                    layer=spec["sites"][0]["layer"],
                    coordinate_system=_st["coordinate_system"],
                    vectors=_st["vectors"], k=spec["anchored"]["k"])
    out_dir = Path(out_dir)
    sink = resolution_sink if resolution_sink is not None else {}
    target_cond, donor_cond = spec["direction"]["target"], spec["direction"]["donor"]

    pair_by_filename = {}
    for p in pairs:
        pair_by_filename[str(p["host"]["filename"])] = (p, "host")
        pair_by_filename[str(p["mod"]["filename"])] = (p, "mod")
    by_ipa, ambiguous = {}, set()
    for fn, (p, _c) in pair_by_filename.items():
        row = p["host"] if _c == "host" else p["mod"]
        ip = str(row.get("ipa", ""))
        if ip in by_ipa and by_ipa[ip] != fn:
            ambiguous.add(ip)
        else:
            by_ipa[ip] = fn
    for ip in ambiguous:
        by_ipa.pop(ip, None)

    state = {"resolved": False, "handles": [], "active": None, "sites_by_layer": {}}

    def _record_failure(record):
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / FAILURES_NAME).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _blend_output(out, donor_row, entry, layer, step):
        import torch

        alpha = entry["alpha"]

        def _refuse(msg):
            raise PatchRefusalError(msg, layer=layer, pattern=entry["pattern"], step=step)

        def _blend_tensor(inner):
            if not torch.is_tensor(inner):
                _refuse(f"site layer {layer!r} output head is not a tensor "
                        f"({type(inner).__name__}); cannot patch")
            if inner.ndim == 3:            # (rows, positions, dim): conditional row, newest position
                if inner.shape[0] < 1 or inner.shape[1] < 1:
                    _refuse(f"site layer {layer!r} live activation has shape {list(inner.shape)}; "
                            "expected (rows, positions, dim) with >= 1 row/position")
                live = inner[0, -1]
                if tuple(donor_row.shape) != tuple(live.shape):
                    _refuse(f"shape mismatch at layer {layer!r} step {step}: donor row "
                            f"{list(donor_row.shape)} vs live activation {list(inner.shape)} "
                            f"(live row {list(live.shape)}); refusing")
                if alpha == 0.0:
                    return inner
                new = inner.clone()
                new[0, -1] = (1.0 - alpha) * live.to(dtype=donor_row.dtype) \
                    + alpha * donor_row.to(device=live.device, dtype=live.dtype)
                return new
            if inner.ndim == 2:            # documented approximation: row 0, as in capture extraction
                if inner.shape[0] < 1:
                    _refuse(f"site layer {layer!r} live activation has shape {list(inner.shape)}")
                live = inner[0]
                if tuple(donor_row.shape) != tuple(live.shape):
                    _refuse(f"shape mismatch at layer {layer!r} step {step}: donor row "
                            f"{list(donor_row.shape)} vs live activation {list(inner.shape)}; refusing")
                if alpha == 0.0:
                    return inner
                new = inner.clone()
                new[0] = (1.0 - alpha) * live.to(dtype=donor_row.dtype) \
                    + alpha * donor_row.to(device=live.device, dtype=live.dtype)
                return new
            if inner.ndim == 1:
                if tuple(donor_row.shape) != tuple(inner.shape):
                    _refuse(f"shape mismatch at layer {layer!r} step {step}: donor row "
                            f"{list(donor_row.shape)} vs live activation {list(inner.shape)}; refusing")
                if alpha == 0.0:
                    return inner
                return (1.0 - alpha) * inner.to(dtype=donor_row.dtype) \
                    + alpha * donor_row.to(device=inner.device, dtype=inner.dtype)
            _refuse(f"site layer {layer!r} live activation is {inner.ndim}-D with shape "
                    f"{list(inner.shape)}; only 1/2/3-D block outputs are patchable here")

        if isinstance(out, tuple):
            if not out:
                _refuse(f"site layer {layer!r} returned an empty tuple; cannot patch")
            return (_blend_tensor(out[0]),) + tuple(out[1:])
        if isinstance(out, list):
            if not out:
                _refuse(f"site layer {layer!r} returned an empty list; cannot patch")
            return [_blend_tensor(out[0])] + list(out[1:])
        return _blend_tensor(out)

    def _blend_prefill(out, entry, layer, ctx, step):
        """Anchored-span blend at the single prefill forward (Track C v2).

        Returns the (possibly rebuilt) output when the prefill call is patched,
        None when the call is a post-prefill decode step (entry inert), and raises
        PatchRefusalError on any geometry violation. Only batch row 0 (the
        conditional row, the only row donor prefill captures store) is patched;
        the unconditioned row's KV state is untouched -- the documented
        KV-bypass confound of reviews/20261220_trackc/."""
        import torch

        alpha = entry["alpha"]

        def _refuse(msg):
            raise PatchRefusalError(msg, layer=layer, pattern=entry["pattern"], step=step)

        def _apply(inner):
            if not torch.is_tensor(inner):
                _refuse(f"anchored site layer {layer!r} output head is not a tensor "
                        f"({type(inner).__name__}); cannot patch")
            if inner.ndim != 3:
                _refuse(f"anchored site layer {layer!r} live activation is {inner.ndim}-D with shape "
                        f"{list(inner.shape)}; expected (rows, positions, dim)")
            rows, seq, dim = (int(inner.shape[0]), int(inner.shape[1]), int(inner.shape[2]))
            if rows < 1 or dim < 1:
                _refuse(f"site layer {layer!r} live activation has shape {list(inner.shape)}")
            if seq == 1:
                if entry["applied_prefill_positions"]:
                    return None  # decode step after the prefill: anchored entry is inert
                _refuse(f"anchored site layer {layer!r} saw a single-position call before any "
                        "prefill call; refusing (prefill must be patched, not skipped)")
            if entry["applied_prefill_positions"]:
                _refuse(f"anchored site layer {layer!r} saw a second prefill-shaped call "
                        f"(seq={seq}); refusing a double patch")
            donor = entry["donor_tensor"]
            if donor.ndim != 2 or int(donor.shape[1]) != dim:
                _refuse(f"dim mismatch at layer {layer!r}: donor prefill matrix "
                        f"{list(donor.shape)} vs live activation {list(inner.shape)}; refusing")
            n_seg_live, width = ctx.get("n_seg"), ctx.get("prefill_width")
            if n_seg_live is None or width is None:
                _refuse(f"prefill geometry not recorded for item {ctx.get('filename')!r}; refusing")
            if len(entry["target_tokens"]) != int(n_seg_live):
                _refuse(f"target segment count {len(entry['target_tokens'])} != live n_seg "
                        f"{int(n_seg_live)} at layer {layer!r}; refusing a misaligned span")
            offset = int(width) - int(n_seg_live)
            abs_t = [offset + int(p) for p in entry["target_positions"]]
            abs_d = [int(entry["donor_offset"]) + int(p) for p in entry["donor_positions"]]
            if any(a < 0 or a >= seq for a in abs_t):
                _refuse(f"target prefill positions {abs_t} outside live sequence length {seq} "
                        f"at layer {layer!r} (offset {offset}); refusing")
            if any(a < 0 or a >= int(donor.shape[0]) for a in abs_d):
                _refuse(f"donor prefill positions {abs_d} outside donor sequence length "
                        f"{int(donor.shape[0])} at layer {layer!r}; refusing")
            if len(abs_t) != len(abs_d):
                _refuse(f"target/donor span length mismatch at layer {layer!r}: "
                        f"{len(abs_t)} vs {len(abs_d)}; refusing")
            entry["applied_prefill_positions"] = [int(a) for a in abs_t]
            entry["applied_steps"].append(int(step))
            if alpha == 0.0:
                return inner  # identity control: geometry validated above, nothing blended
            steering = entry.get("steering")
            if steering is not None:
                # A3 steering: new = target + alpha * (sign-summed Delta), identical to
                # the anchored blend below toward donor = target + sign*Delta (Gate-0b
                # semantics: block-output forward hook, conditional row 0 only).
                delta_t = steering["delta_tensor"]
                if delta_t.ndim != 2 or int(delta_t.shape[0]) != len(abs_t) \
                        or int(delta_t.shape[1]) != dim:
                    _refuse(f"steering Delta shape {list(delta_t.shape)} vs anchored span "
                            f"{len(abs_t)} positions x dim {dim} at layer {layer!r}; refusing")
                new = inner.clone()
                for r, at in enumerate(abs_t):
                    new[0, at] = inner[0, at] + alpha * delta_t[r].to(
                        device=inner.device, dtype=inner.dtype)
                return new
            new = inner.clone()
            for at, ad in zip(abs_t, abs_d):
                new[0, at] = (1.0 - alpha) * inner[0, at].to(dtype=donor.dtype) \
                    + alpha * donor[ad].to(device=inner.device, dtype=inner.dtype)
            return new

        if isinstance(out, tuple):
            if not out:
                _refuse(f"site layer {layer!r} returned an empty tuple; cannot patch")
            head = _apply(out[0])
            return None if head is None else (head,) + tuple(out[1:])
        if isinstance(out, list):
            if not out:
                _refuse(f"site layer {layer!r} returned an empty list; cannot patch")
            head = _apply(out[0])
            return None if head is None else [head] + list(out[1:])
        return _apply(out)

    def _make_hook(layer):
        def _hook(_mod, _inputs, out):
            ctx = state["active"]
            if ctx is None:
                return None  # inert: parity probe and any non-recorded call stay bit-identical
            entries = ctx["entries_by_layer"].get(layer) or []
            if not entries:
                return None
            step = int(ctx["step"])
            patched, touched = out, False
            for entry in entries:
                if entry.get("anchored"):
                    blended = _blend_prefill(patched, entry, layer, ctx, step)
                    if blended is not None:
                        patched = blended
                        touched = True
                    continue
                try:
                    idx = donor_row_index(step, entry["frame_range"], entry["donor_len"])
                except ValueError as exc:
                    raise PatchRefusalError(str(exc), layer=layer,
                                            pattern=entry["pattern"], step=step) from exc
                if idx is None:
                    continue
                patched = _blend_output(patched, entry["donor_tensor"][idx], entry, layer, step)
                entry["applied_steps"].append(step)
                touched = True
            return patched if touched else None

        return _hook

    def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold,
                 eos_countdown, max_frames, seed, n_steps=1, boundary_events=None, boundary_known=None):
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from functools import partial
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        if (boundary_events is None) != (boundary_known is None):
            raise ValueError("boundary_events and boundary_known must be supplied together")
        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
                  "pointwise": F.pointwise_decode}[flow_lm.flow_type]
        dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        # ---- resolve + install hooks on the first call (parity included): fail closed
        if not state["resolved"]:
            flow_names = [n for n, _m in flow_lm.named_modules()]
            modules = dict(flow_lm.named_modules())
            blocks = transformer_block_names(flow_names)
            sites_by_layer, resolved_sites = {}, []
            for site in spec["sites"]:
                try:
                    layers = resolve_site_layers(site["layer"], blocks)
                except ValueError as exc:
                    raise RuntimeError(f"activation_patching: {exc}") from exc
                for layer in layers:
                    entry = {"pattern": site["layer"], "layer": layer,
                             "frame_range": site["frame_range"], "alpha": site["alpha"]}
                    resolved_sites.append(entry)
                    sites_by_layer.setdefault(layer, []).append(entry)
            for layer in sites_by_layer:
                mod = modules.get(layer)
                if mod is None or not isinstance(mod, torch.nn.Module):
                    raise RuntimeError(f"resolved patch layer {layer!r} vanished before hooking; "
                                       f"discovered flow modules: {sorted(modules)}")
                state["handles"].append(mod.register_forward_hook(_make_hook(layer)))
            state["resolved"] = True
            state["sites_by_layer"] = sites_by_layer
            sink.update({"discovered_flow_modules": sorted(modules),
                         "transformer_blocks": blocks,
                         "resolved_sites": [{k: e[k] for k in ("pattern", "layer", "frame_range", "alpha")}
                                            for e in resolved_sites],
                         "patch_cfg_sentinel": PATCH_CFG_SENTINEL, "cfg_real": float(cfg_real)})

        is_parity = float(cfg) == 2.0 and int(max_frames) <= 60
        record = not is_parity
        if record and float(cfg) != PATCH_CFG_SENTINEL:
            raise RuntimeError(f"activation_patching: unexpected cfg {cfg!r}; real rows must arrive "
                               f"via the PATCH_CFG_SENTINEL ({PATCH_CFG_SENTINEL}) through the "
                               f"evaluator --cfg list, parity via cfg=2.0")
        c_eff = 2.0 if is_parity else float(cfg_real)

        pair = condition = name = None
        ctx = None
        if record:
            def _refuse_item(reason, **extra):
                rec = {"base": (pair or {}).get("base"), "filename": name,
                       "target_condition": target_cond, "donor_condition": donor_cond,
                       "reason": str(reason), **extra}
                if pairing is not None and pair is not None:
                    _db = resolved_pairing.get(str(pair["base"]))
                    rec["donor_base"] = _db
                    rec["donor_mismatched"] = bool(_db is not None and _db != str(pair["base"]))
                _record_failure(rec)
                raise RuntimeError(f"activation_patching: recorded refusal for item "
                                   f"{name or ipa!r}: {reason}")

            name = by_ipa.get(str(ipa))
            if name is None or name not in pair_by_filename:
                _refuse_item(f"cannot identify the panel row for this generation (ipa={ipa!r}); "
                             "refusing an unlabelled patched generation")
            pair, condition = pair_by_filename[name]
            if condition != target_cond:
                _refuse_item(f"this run patches direction donor={donor_cond!r} -> target={target_cond!r} "
                             f"but the live row is the {condition!r} condition; refusing to generate "
                             "the wrong side live (filter the panel to target rows)")
            donor_base = resolved_pairing[str(pair["base"])]
            try:
                donor_pair = donor_pair_by_base.get(donor_base)
                if donor_pair is None:
                    raise SpecError(f"donor base {donor_base!r} for selected pair "
                                    f"{pair['base']!r} is not a pair base in the panel; "
                                    "refusing a donor outside the panel")
                if loaded is not None:
                    capture = loaded[donor_base]
                else:
                    capture = load_capture_file(resolve_donor_path(spec["donor_captures"][donor_base]))
                assert_donor_aligned(capture, expected_tokens_hash(donor_pair),
                                     label=str(donor_base))
            except Exception as exc:
                _refuse_item(str(exc))
            anchored_info = None
            if spec.get("anchored"):
                # Resolve the per-item span once (fail closed): resolver returns
                # (host_positions, mod_positions) for target=host; abolition swaps.
                wrong_mod = bool(spec["anchored"].get("wrong_modifier"))
                if wrong_mod and not (target_cond == "host" and donor_cond == "mod"):
                    _refuse_item("wrong_modifier falsifier mode is creation-only "
                                 "(target=host, donor=mod); refusing another direction")
                try:
                    # Symbol coordinates (CPE), not whitespace words: the live
                    # encoder segmentation defines prefill positions.
                    host_toks = cpe_symbols(cpe, pair["host"]["ipa"])
                    mod_toks = cpe_symbols(cpe, pair["mod"]["ipa"])
                    if wrong_mod:
                        # Donor coordinates come from the synthetic donor
                        # capture actually generated (segments__<donor>).
                        seg_key0 = f"segments__{donor_cond}"
                        cap_segs = ([str(x) for x in np.asarray(capture[seg_key0]).reshape(-1).tolist()]
                                    if seg_key0 in capture else None)
                        mod_toks = donor_tokens_for_resolution(mod_toks, cap_segs, True)
                    h_pos, m_pos = resolve_anchored_span(host_toks, mod_toks, spec["anchored"])
                except Exception as exc:
                    _refuse_item(str(exc))
                if target_cond == "host" and donor_cond == "mod":
                    t_pos, d_pos = h_pos, m_pos
                    t_toks, d_toks = host_toks, mod_toks
                elif target_cond == "mod" and donor_cond == "host":
                    t_pos, d_pos = m_pos, h_pos
                    t_toks, d_toks = mod_toks, host_toks
                else:
                    _refuse_item(f"anchored mode needs direction host<->mod, got "
                                 f"target={target_cond!r} donor={donor_cond!r}")
                anchored_info = {"target_positions": [int(x) for x in t_pos],
                                 "donor_positions": [int(x) for x in d_pos],
                                 "target_tokens": list(t_toks), "donor_tokens": list(d_toks)}
            entries_by_layer = {}
            for layer, template_entries in state["sites_by_layer"].items():
                for template in template_entries:
                    if anchored_info is not None:
                        key = prefill_donor_key_for_layer(layer, donor_cond)
                        if key not in capture:
                            _refuse_item(f"donor capture has no prefill key {key!r} for resolved "
                                         f"site layer {layer!r} (pattern {template['pattern']!r}); "
                                         "anchored mode needs --prefill-capture donor captures")
                        try:
                            shape = validate_donor_matrix(capture[key], label=key)
                        except Exception as exc:
                            _refuse_item(str(exc))
                        off_key = f"prefill_offset__{donor_cond}"
                        seg_key = f"segments__{donor_cond}"
                        if off_key not in capture or seg_key not in capture:
                            _refuse_item(f"donor capture lacks prefill extras {off_key!r}/{seg_key!r} "
                                         f"for {key!r}; refusing an unlocatable donor sequence",
                                         layer=layer, pattern=template["pattern"], donor_key=key)
                        try:
                            donor_offset = offset_from_extra(capture[off_key], label=off_key)
                            donor_segs = [str(x) for x in np.asarray(capture[seg_key]).reshape(-1).tolist()]
                        except Exception as exc:
                            _refuse_item(f"unreadable prefill extras in donor capture: {exc}",
                                         layer=layer, pattern=template["pattern"], donor_key=key)
                        if donor_segs != anchored_info["donor_tokens"]:
                            _refuse_item(f"donor capture segments {seg_key!r} do not match the donor "
                                         f"pair segments for {key!r}; refusing a misaligned donor",
                                         layer=layer, pattern=template["pattern"], donor_key=key)
                        if int(shape[0]) != donor_offset + len(donor_segs) + 1:
                            _refuse_item(f"donor prefill matrix {key!r} has {int(shape[0])} rows, expected "
                                         f"offset {donor_offset} + segments {len(donor_segs)} + 1; refusing",
                                         layer=layer, pattern=template["pattern"], donor_key=key)
                        if any(int(d) < 0 or int(d) >= len(donor_segs)
                               for d in anchored_info["donor_positions"]):
                            _refuse_item(f"donor positions {anchored_info['donor_positions']} outside the "
                                         f"donor segment list at layer {layer!r}; refusing",
                                         layer=layer, pattern=template["pattern"], donor_key=key)
                        entry = {"pattern": template["pattern"], "layer": layer,
                                 "frame_range": None, "alpha": template["alpha"],
                                 "donor_len": int(shape[0]), "donor_key": key,
                                 "donor_tensor": torch.as_tensor(
                                     np.asarray(capture[key]), dtype=torch.float32),
                                 "applied_steps": [], "anchored": True,
                                 "donor_offset": donor_offset,
                                 "target_positions": anchored_info["target_positions"],
                                 "donor_positions": anchored_info["donor_positions"],
                                 "target_tokens": anchored_info["target_tokens"],
                                 "applied_prefill_positions": []}
                        if spec.get("steering"):
                            _st = spec["steering"]
                            _base = str(pair["base"])
                            try:
                                if loaded_deltas is not None:
                                    _rec = loaded_deltas[_base]
                                    _vecs, _prov = _rec["vectors"], _rec["provenance"]
                                    _dpath, _dsha = _rec.get("path"), _rec.get("path_sha256")
                                    _norms = _rec.get("norms") or {}
                                    _hv = _rec.get("hash_verified_pair_ids") or []
                                    _hu = _rec.get("hash_unverified_pair_ids") or []
                                else:
                                    _dpath_obj = resolve_spec_path(_st["delta_files"][_base])
                                    _val = validate_delta_capture(
                                        load_delta_file(_dpath_obj), held_out_pair_id=_base,
                                        layer=layer, coordinate_system=_st["coordinate_system"],
                                        vectors=_st["vectors"], k=spec["anchored"]["k"])
                                    _vecs, _prov = _val["vectors"], _val["provenance"]
                                    _dpath, _dsha = str(_dpath_obj), _sha256_file(_dpath_obj)
                                    _norms = _val["norms"]
                                    _hv = _val["hash_verified_pair_ids"]
                                    _hu = _val["hash_unverified_pair_ids"]
                                _combined = combine_delta_vectors(
                                    _vecs, _st["vectors"], sign=_st["sign"])
                            except Exception as exc:
                                _refuse_item(f"steering Delta refusal for held-out pair {_base!r}: {exc}",
                                             layer=layer, pattern=template["pattern"], donor_key=key)
                            if int(_combined.shape[0]) != len(anchored_info["target_positions"]) \
                                    or int(_combined.shape[1]) != int(shape[1]):
                                _refuse_item(f"steering Delta shape {list(_combined.shape)} vs anchored "
                                             f"span {len(anchored_info['target_positions'])} x dim "
                                             f"{int(shape[1])} at layer {layer!r}; refusing",
                                             layer=layer, pattern=template["pattern"], donor_key=key)
                            entry["steering"] = {
                                "delta_tensor": torch.as_tensor(
                                    np.asarray(_combined), dtype=torch.float32),
                                "vectors": list(_st["vectors"]), "sign": int(_st["sign"]),
                                "held_out_pair_id": str(_prov["held_out_pair_id"]),
                                "estimator_pair_ids": [str(x) for x in _prov["estimator_pair_ids"]],
                                "layer": str(_prov["layer"]),
                                "coordinate_system": str(_prov["coordinate_system"]),
                                "delta_file": _dpath, "delta_file_sha256": _dsha,
                                "norms": {n: float(_norms[n]) for n in _st["vectors"]},
                                "hash_verified_pair_ids": [str(x) for x in _hv],
                                "hash_unverified_pair_ids": [str(x) for x in _hu]}
                        entries_by_layer.setdefault(layer, []).append(entry)
                        continue
                    key = donor_key_for_layer(layer, donor_cond)
                    if key not in capture:
                        _refuse_item(f"donor capture has no key {key!r} for resolved site layer "
                                     f"{layer!r} (pattern {template['pattern']!r})")
                    try:
                        shape = validate_donor_matrix(capture[key], label=key)
                    except Exception as exc:
                        _refuse_item(str(exc))
                    donor_len = int(shape[0])
                    fr = template["frame_range"]
                    if fr is not None and fr[1] is not None and fr[1] > donor_len:
                        _refuse_item(f"declared frame_range end {fr[1]} exceeds the donor frame "
                                     f"count {donor_len} for {key!r}; refusing silent truncation",
                                     layer=layer, pattern=template["pattern"], donor_key=key)
                    entry = {"pattern": template["pattern"], "layer": layer,
                             "frame_range": fr, "alpha": template["alpha"],
                             "donor_len": donor_len, "donor_key": key,
                             "donor_tensor": torch.as_tensor(
                                 np.asarray(capture[key]), dtype=torch.float32),
                             "applied_steps": []}
                    entries_by_layer.setdefault(layer, []).append(entry)
            ctx = {"pair_base": pair["base"], "filename": name, "step": 0,
                   "donor_base": donor_base,
                   "donor_mismatched": donor_base != str(pair["base"]),
                   "entries_by_layer": entries_by_layer}
            state["active"] = ctx

        try:
            with torch.no_grad():
                if boundary_events is None:
                    emb, lens = cpe.encode_texts([ipa], languages=[language])
                else:
                    try:
                        emb, lens = cpe.encode_texts([ipa], languages=[language],
                                                     boundary_events=[boundary_events],
                                                     boundary_known=[boundary_known])
                    except TypeError as exc:
                        raise RuntimeError("encoder does not accept boundary events; "
                                           "this generate cannot reproduce the pinned evaluator") from exc
                n_seg = int(lens[0])
                t_emb = emb[0, :n_seg].to(dev, dtype)
                v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype),
                                  flow_lm.speaker_proj_weight)[0]
                row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
                use_cfg = c_eff != 1.0
                rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
                width = max(r.shape[0] for r in rows)
                pads = [width - r.shape[0] for r in rows]
                R = len(rows)
                prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
                for b, r in enumerate(rows):
                    prefix[b, width - r.shape[0]:] = r
                if ctx is not None:
                    # Row 0 is exactly `width` long (the conditional row, no left pad),
                    # so segment j sits at absolute prefill position (width - n_seg) + j.
                    ctx["n_seg"] = int(n_seg)
                    ctx["prefill_width"] = int(width)
                state_t = init_states(flow_lm, R, width + int(max_frames) + 2)
                pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
                for s in state_t.values():
                    if isinstance(s, dict) and "pad" in s:
                        s["pad"].copy_(pad_t)
                x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
                first, countdown, kept, ended, trace = True, -1, [], False, []
                for step in range(int(max_frames)):
                    if ctx is not None:
                        ctx["step"] = int(step)
                    inp = flow_lm.input_linear(x_lat)
                    if first:
                        inp = torch.cat([prefix, inp], dim=1)
                        first = False
                    out = flow_lm.out_norm(flow_lm.transformer(inp, state_t))
                    if flow_lm.z_proj is not None:
                        out = flow_lm.z_proj(out)
                    increment_steps(flow_lm, state_t, increment=inp.shape[1])
                    z_all = out[:, -1].float()
                    z = (z_all[1:2] + c_eff * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                    noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
                    latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
                    eos_val = float(flow_lm.out_eos(z).squeeze().item())
                    trace.append(round(eos_val, 3))
                    if eos_val > eos_threshold and countdown < 0:
                        countdown = int(eos_countdown)
                    if countdown > 0:
                        countdown -= 1
                    if countdown == 0:
                        ended = True
                        break
                    kept.append(latent[0].detach().cpu())
                    x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
                if kept:
                    lat_norm = torch.stack(kept, dim=0)
                    lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
                else:
                    lat_norm = torch.zeros(0, flow_lm.ldim)
                    lat_raw = torch.zeros(0, flow_lm.ldim)
                if int(lat_raw.shape[0]) > 0:
                    ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                    mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                    audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                    wav = audio[0, 0].detach().float().cpu().numpy().copy()
                else:
                    wav = np.zeros(0, dtype=np.float32)
        except PatchRefusalError as exc:
            _failure = {"base": (pair or {}).get("base"), "filename": name,
                        "layer": exc.layer, "pattern": exc.pattern, "step": exc.step,
                        "target_condition": target_cond, "donor_condition": donor_cond,
                        "reason": str(exc)}
            if pairing is not None and pair is not None:
                _db = (ctx or {}).get("donor_base", resolved_pairing.get(str(pair["base"])))
                _failure["donor_base"] = _db
                _failure["donor_mismatched"] = bool(_db is not None and _db != str(pair["base"]))
            _record_failure(_failure)
            raise RuntimeError(f"activation_patching: recorded refusal for item {name!r}: {exc}") from exc
        finally:
            state["active"] = None

        if ctx is not None:
            unapplied = anchored_unapplied(ctx["entries_by_layer"])
            if unapplied:
                # F5: an anchored entry that never blended at prefill must not
                # masquerade as an applied patch -- recorded refusal, fail closed.
                _record_failure({"base": pair.get("base") if pair else None, "filename": name,
                                 "target_condition": target_cond, "donor_condition": donor_cond,
                                 "reason": f"anchored entries never applied at prefill: {unapplied}",
                                 "unapplied": [{"layer": l, "pattern": p} for l, p in unapplied]})
                raise RuntimeError(f"activation_patching: anchored entries never applied for item "
                                   f"{name!r}: {unapplied}; refusing an unpatched generation")
        site_records = []
        if ctx is not None:
            for entries in ctx["entries_by_layer"].values():
                for e in entries:
                    rec = {
                        "pattern": e["pattern"], "layer": e["layer"], "alpha": e["alpha"],
                        "frame_range": e["frame_range"], "donor_key": e["donor_key"],
                        "donor_frames": int(e["donor_len"]),
                        "applied_steps": [int(s) for s in e["applied_steps"]],
                        "n_applied": len(e["applied_steps"])}
                    if e.get("anchored"):
                        rec["anchored"] = {"mode": spec["anchored"]["mode"], "k": spec["anchored"]["k"]}
                        if spec["anchored"].get("wrong_modifier"):
                            rec["anchored"]["wrong_modifier"] = True
                        rec["target_positions"] = [int(x) for x in e["target_positions"]]
                        rec["donor_positions"] = [int(x) for x in e["donor_positions"]]
                        rec["donor_offset"] = int(e["donor_offset"])
                        rec["applied_prefill_positions"] = [int(x) for x in e["applied_prefill_positions"]]
                        rec["patched_rows"] = [0]
                    if e.get("steering"):
                        rec["steering"] = {kk: vv for kk, vv in e["steering"].items()
                                           if kk != "delta_tensor"}
                    site_records.append(rec)
        patch_status = "parity_inert" if is_parity else ("null_alpha0" if is_null(spec) else "applied")
        item_record = {"base": (pair or {}).get("base"), "filename": name, "mode": "parity" if is_parity else "patched",
                       "patch_status": patch_status, "live_steps": len(trace),
                       "frames": int(lat_raw.shape[0]), "sites": site_records}
        result_record = {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]),
                         "hit_max_frames": not ended, "segment_length": n_seg,
                         "eos_trace": trace,
                         "mode": "parity" if is_parity else "patched",
                         "patch_status": patch_status, "filename": name,
                         "pair_base": (pair or {}).get("base"),
                         "target_condition": target_cond, "donor_condition": donor_cond,
                         "patch_sites": site_records}
        if pairing is not None:
            # Mismatched-donor provenance: which donor base was actually used for this item,
            # visibly marked. Absent pairing keeps both records in their original shape.
            _used_donor = (ctx or {}).get(
                "donor_base",
                resolved_pairing.get(str(pair["base"])) if pair is not None else None)
            _mismatched = bool(_used_donor is not None and pair is not None
                               and _used_donor != str(pair["base"]))
            item_record["donor_base"] = _used_donor
            item_record["donor_mismatched"] = _mismatched
            result_record["donor_base"] = _used_donor
            result_record["donor_mismatched"] = _mismatched
        if run_sink is not None:
            run_sink.setdefault("items", []).append(item_record)
        return result_record

    return generate


# ----------------------------------------------------------------------------- CLI

def _validate_run_numbers(ap, args) -> None:
    if isinstance(args.cfg, bool) or not math.isfinite(float(args.cfg)) or float(args.cfg) <= 0 \
            or float(args.cfg) == PATCH_CFG_SENTINEL:
        ap.error(f"--cfg must be finite, > 0 and != the sentinel {PATCH_CFG_SENTINEL:g}")
    if isinstance(args.temp, bool) or not math.isfinite(float(args.temp)) or float(args.temp) < 0:
        ap.error("--temp must be finite and >= 0")
    if args.seed < 0:
        ap.error("--seed must be >= 0")
    if args.eos_countdown < 1:
        ap.error("--eos-countdown must be >= 1")
    if args.max_frames < 1:
        ap.error("--max-frames must be >= 1")
    if not math.isfinite(float(args.eos_threshold)):
        ap.error("--eos-threshold must be finite")
    if not math.isfinite(float(args.voice_sec)) or float(args.voice_sec) <= 0:
        ap.error("--voice-sec must be finite and > 0")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path, required=True,
                    help="declared patch spec JSON (schema upb-activation-patch/1); the authority "
                         "for checkpoint/donor_checkpoint/sites/direction/donor captures")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="optional agreement check only: must match spec.checkpoint (the declared "
                         "spec is never overridden from the CLI)")
    ap.add_argument("--panel", type=Path, required=True,
                    help="manifest .jsonl with filename/ipa/language/audio rows (host/mod pairs inside)")
    ap.add_argument("--items", default=None,
                    help="JSON file (or inline JSON list) of pair bases or host/mod filenames; "
                         "default: every panel pair (donor_captures must then cover the required "
                         "donor bases; see donor_pairing in the spec)")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="fresh output directory (must not exist); marker PATCHED.json + "
                         "patch_run.json go here, evaluator outputs to <out-dir>/evaluator")
    ap.add_argument("--cfg", type=float, default=2.0, help="real CFG for patched generations")
    ap.add_argument("--evaluator", type=Path,
                    default=Path(__file__).resolve().parents[2] / "scripts" / "eval_upb_native.py",
                    help="pinned evaluator module to monkeypatch (never edited)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--cpe-root", type=Path, default=None)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--eos-threshold", type=float, default=-1.0)
    ap.add_argument("--eos-countdown", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--lang-mode", choices=("true", "null"), default="true")
    ap.add_argument("--weights", choices=("raw", "ema"), default="raw")
    ap.add_argument("--unknown-language", choices=("error", "null"), default="error")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    # ---- ALL validation before any write (fail closed, exit nonzero, out dir untouched)
    _validate_run_numbers(ap, args)
    spec_path = Path(args.spec)
    try:
        spec_raw = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        ap.error(f"--spec: cannot read/parse {spec_path}: {exc}")
    try:
        spec = validate_spec(spec_raw)
    except SpecError as exc:
        ap.error(f"--spec: {exc}")
    spec_dir = spec_path.resolve().parent
    checkpoint_path = resolve_spec_path(spec["checkpoint"], base_dir=spec_dir)
    donor_checkpoint_path = resolve_spec_path(spec["donor_checkpoint"], base_dir=spec_dir)
    if args.checkpoint is not None:
        if Path(args.checkpoint).resolve() != checkpoint_path.resolve():
            ap.error(f"--checkpoint {args.checkpoint} does not agree with spec.checkpoint "
                     f"{spec['checkpoint']!r}: the declared spec is the authority and is not "
                     "overridden from the CLI")
    if not checkpoint_path.exists():
        ap.error(f"spec.checkpoint does not exist: {checkpoint_path} (declared {spec['checkpoint']!r})")
    if spec["donor_checkpoint"] != spec["checkpoint"] and not donor_checkpoint_path.exists():
        ap.error(f"spec.donor_checkpoint does not exist: {donor_checkpoint_path} "
                 f"(declared {spec['donor_checkpoint']!r})")
    evaluator = Path(args.evaluator).resolve()
    if not evaluator.is_file():
        ap.error(f"--evaluator not found: {evaluator}")
    items = None
    if args.items is not None:
        try:
            items = load_items(args.items)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            ap.error(f"--items: {exc}")
    try:
        panel_ctx = preflight_panel(args.panel, spec, items=items)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        ap.error(f"panel preflight failed: {exc}")
    try:
        donors = preflight_donors(spec, panel_ctx["selected_pairs"],
                                  base_dir=spec_path.resolve().parent,
                                  all_pairs=panel_ctx["pairs"])
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        ap.error(f"donor preflight failed: {exc}")
    steering_present = "steering" in spec
    steering_deltas = None
    if steering_present:
        try:
            steering_deltas = preflight_deltas(
                spec, panel_ctx["selected_pairs"], base_dir=spec_path.resolve().parent,
                donor_hashes={b: d["path_sha256"] for b, d in donors.items()})
        except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
            ap.error(f"steering Delta preflight failed: {exc}")
    pairing_present = "donor_pairing" in spec
    resolved_pairing = {b: panel_ctx["donor_pairing"][b] for b in sorted(panel_ctx["donor_pairing"])}
    mismatched_selected = [b for b in sorted(resolved_pairing) if resolved_pairing[b] != b]
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        ap.error(f"{out_dir} exists: a patched run never reuses a directory")

    # ---- writes begin: marker FIRST (before generation), then filtered panel + instrument
    out_dir.mkdir(parents=True)
    eval_out = out_dir / "evaluator"
    marker_extra = {
        "checkpoint": spec["checkpoint"], "donor_checkpoint": spec["donor_checkpoint"],
        "direction": spec["direction"], "sites": spec["sites"],
        "donor_captures": {b: {"path": d["path"], "sha256": d["path_sha256"],
                               "tokens_hash": d["tokens_hash"]}
                           for b, d in sorted(donors.items())},
        "spec_file": str(spec_path.resolve()),
        "note": "activation PATCHING run: not a standard readout; see patch_run.json verdict",
    }
    if pairing_present:
        marker_extra["donor_pairing"] = resolved_pairing
        marker_extra["donor_pairing_mismatched"] = mismatched_selected
    if steering_present:
        marker_extra["steering"] = _steering_summary(spec, steering_deltas)
    write_marker(out_dir, spec, extra=marker_extra)
    filtered = out_dir / "panel_items.jsonl"
    filtered.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                for r in panel_ctx["target_rows"]), encoding="utf-8")
    launcher_sha = _sha256_file(Path(__file__).resolve())
    _fields = dict(FIELD_DESCRIPTIONS)
    if not pairing_present:
        _fields.pop("donor_pairing", None)
    if not steering_present:
        _fields.pop("steering", None)
    instrument = {
        "schema": INSTRUMENT_SCHEMA, "status": "SMOKE_ONLY_DIAGNOSTIC",
        "note": "GPU path smoke-validated only (coordinator runs one smoke entry first); "
                "counterfactual activation patching from existing donor captures; "
                "see module docstring for seam caveat, hook semantics and unverified list",
        "script": str(Path(__file__).resolve()), "script_sha256": launcher_sha,
        "spec_file": str(spec_path.resolve()), "specification_sha256": spec_sha(spec),
        "specification": spec, "null": is_null(spec),
        "evaluator": str(evaluator), "evaluator_sha256": _sha256_file(evaluator),
        "checkpoint": spec["checkpoint"], "donor_checkpoint": spec["donor_checkpoint"],
        "panel": str(Path(args.panel).resolve()), "panel_sha256": _sha256_file(Path(args.panel)),
        "selected_pairs": [p["base"] for p in panel_ctx["selected_pairs"]],
        **({"donor_pairing": resolved_pairing,
            "donor_pairing_mismatched": mismatched_selected} if pairing_present else {}),
        **({"steering": _steering_summary(spec, steering_deltas)} if steering_present else {}),
        "target_rows": [r["filename"] for r in panel_ctx["target_rows"]],
        "donor_captures": {b: {"path": d["path"], "sha256": d["path_sha256"],
                               "tokens_hash": d["tokens_hash"], "donor_keys": d["donor_keys"],
                               "shapes": d["shapes"]}
                           for b, d in sorted(donors.items())},
        "cfg_real": float(args.cfg), "cfg_sentinel": PATCH_CFG_SENTINEL, "seed": int(args.seed),
        "fields": _fields,
        "evaluator_outputs": str(eval_out),
        "note_parity": "evaluator parity probe (cfg=2.0, max_frames<=60) runs coupled with hooks "
                       "inert; real rows arrive via the PATCH_CFG_SENTINEL intercepted by the "
                       "monkeypatched generate; the null (alpha=0) run vs a clean run is the "
                       "separate null-parity gate",
    }
    instrument_path = out_dir / "instrument.json"
    _write_json_atomic(instrument_path, instrument)

    resolution_sink: dict = {}
    run_sink: dict = {"items": []}
    loaded_captures = {b: d["capture"] for b, d in donors.items()}
    rc, crash = 0, None
    try:
        spec_mod = importlib.util.spec_from_file_location("eval_upb_native", evaluator)
        if spec_mod is None or spec_mod.loader is None:
            raise RuntimeError(f"cannot load evaluator module from {evaluator}")
        ev = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(ev)
        sys.path.insert(0, str(evaluator.parent))
        sys.path.insert(0, str(args.cpe_root or getattr(ev, "DEFAULT_CPE_ROOT", "")))
        sys.path.insert(0, str(args.phoneme_root))
        sys.path.insert(0, str(args.pocket_root))
        ev.generate = make_generate_patched(out_dir, panel_ctx["selected_pairs"], spec,
                                            loaded_captures, cfg_real=float(args.cfg),
                                            resolution_sink=resolution_sink, run_sink=run_sink,
                                            all_pairs=panel_ctx["pairs"],
                                            delta_files_loaded=steering_deltas)
        ev_argv = [str(evaluator), "--checkpoint", str(checkpoint_path),
                   "--model-dir", str(args.model_dir), "--pocket-root", str(args.pocket_root),
                   "--phoneme-root", str(args.phoneme_root), "--manifest", str(filtered),
                   "--out", str(eval_out), "--seed", str(args.seed),
                   "--lang-mode", args.lang_mode, "--temp", str(args.temp),
                   "--eos-threshold", str(args.eos_threshold),
                   "--eos-countdown", str(args.eos_countdown), "--max-frames", str(args.max_frames),
                   "--voice-sec", str(args.voice_sec), "--weights", args.weights,
                   "--unknown-language", args.unknown_language, "--device", args.device,
                   "--cfg", f"{PATCH_CFG_SENTINEL:g}"]
        if args.cpe_root is not None:
            ev_argv += ["--cpe-root", str(args.cpe_root)]
        sys.argv = ev_argv
        try:
            rc = int(ev.main() or 0)
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:  # quarantine below still runs, then the error is re-raised
        rc, crash = 1, e

    # ---- finish: no standard-named result survives in the evaluator dir, whatever happened
    evaluated_peek = None
    res_path = eval_out / STANDARD_RESULT_NAME
    if res_path.exists():
        try:
            peek = json.loads(res_path.read_text(encoding="utf-8"))
            evaluated_peek = peek if isinstance(peek, dict) else None
        except (OSError, ValueError):
            evaluated_peek = None
    ok = rc == 0 and crash is None and isinstance(evaluated_peek, dict) \
        and evaluated_peek.get("status") == "COMPLETE"
    run_record = {"status": "COMPLETE" if ok else "FAILED", "evaluator_rc": int(rc),
                  "specification_sha256": spec_sha(spec), "null": is_null(spec),
                  "launcher_sha256": launcher_sha, "evaluator": str(evaluator),
                  "evaluator_sha256": instrument["evaluator_sha256"],
                  "checkpoint": spec["checkpoint"], "donor_checkpoint": spec["donor_checkpoint"],
                  "direction": spec["direction"], "sites": spec["sites"],
                  "resolved_sites": resolution_sink.get("resolved_sites"),
                  "transformer_blocks": resolution_sink.get("transformer_blocks"),
                  "items": run_sink.get("items", [])}
    if pairing_present:
        run_record["donor_pairing"] = resolved_pairing
        run_record["donor_pairing_mismatched"] = mismatched_selected
    if steering_present:
        run_record["steering"] = _steering_summary(spec, steering_deltas)
    finalize_info = finalize_patched_result(eval_out, spec, run_record, ok=ok)
    run_record.update(finalize_info)
    run_record["status"] = "COMPLETE" if (ok and finalize_info["patched_written"]) else "FAILED"
    _write_json_atomic(out_dir / RUN_RECORD_NAME,
                       {"schema": RUN_SCHEMA, **run_record})
    instrument.update(resolution_sink)
    instrument["patch_run_status"] = run_record["status"]
    instrument["patched_result"] = finalize_info["patched_result"]
    _write_json_atomic(instrument_path, instrument)
    print(json.dumps({"status": run_record["status"], "evaluator_rc": int(rc),
                      "specification_sha256": spec_sha(spec), "null": is_null(spec),
                      "patched_result": finalize_info["patched_result"],
                      "items": len(run_record["items"])}))
    if crash is not None:
        raise crash
    return rc if rc else (0 if run_record["status"] == "COMPLETE" else 4)


if __name__ == "__main__":
    raise SystemExit(main())
