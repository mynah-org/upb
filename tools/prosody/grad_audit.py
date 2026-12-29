#!/usr/bin/env python3
"""Gradient-cosine audit at a checkpoint (ARCH-02 Phase A upgraded; Neon #5 Q4).

Problem (``reviews/20261217_neon5/NEON_RAW5_20261217.txt`` Q4): the measured
weight-delta cosine between the DE and ES steps (+0.0555) is not evidence about
instantaneous gradient opposition at the sequential branch point -- shared AdamW
weight decay, the common W2->finetune shift and adaptive rescaling can mask
local micro-batch conflict. This tool therefore measures, at ONE checkpoint with
ZERO weight updates and NO optimiser (hence no weight decay anywhere in the
computation):

  * per-parameter-group gradients of the trainer's flow+Eos loss
    (``upbn/objective3.native_loss3``, fbm=1, eos_weight default 0.1, no
    dropouts: eval mode) on several named batches;
  * the raw per-group cosine matrix between batches AND the
    ``PV_replay``-projected-out cosine matrix (common-mode removal
    ``g_tilde = g - proj_{g_PV}(g)`` per group);
  * band summaries (``L0_5``/``L6_11``/``L12_17``/``L18_23``, ``encoder_cpe``,
    ``flow_net``, ``out_eos``, ...) matching the weight-delta bands;
  * optionally, per-layer activation drift between two checkpoints on a
    reference batch (mean hidden state over batch and valid audio frames).

Read-out contract (Neon Q4 falsifier, recorded here, not enforced by the tool):
PCGrad Phase B stays dead while the weight-decay-free ``cos(g_DE, g_ES)``
stays ``> -0.05`` across ``L0-17`` with ``<25%`` of micro-batches below
``-0.10``; a ``< -0.10`` (or masked-contrast ``< -0.15``) cosine in >=4 blocks
of ``L0-17`` would promote targeted PCGrad. This tool reports numbers only
(it is Diagnostic-only in ``docs/RESEARCH_TOOLS.md``); the verdict lives in the
calling experiment's pre-registration.

Masked batches (``--batch NAME=MANIFEST:mask=tok1,tok2``)
----------------------------------------------------------
The flow term (and the EOS term) is restricted to frames attributed to the
named tokens. Attribution is an APPROXIMATION, documented here and in every
JSON output: no forced alignment exists in the trainer, so each segment of
the row's IPA (segmented with the checkpoint encoder's own segmenter,
``upbn.phonetics_v2.segment_utterance``) is assigned an equal share of the
row's audio frames (cumulative boundaries at ``round(i * T / n_seg)``) and a
frame is selected iff its segment matches a mask token (exact match after NFC
and leading-stress stripping). Rows without any mask token are dropped from a
masked batch (counted in the JSON); a masked batch with zero selected frames
fails closed. Neither the uniform-duration assumption nor the segment
attribution is calibrated -- a masked cosine isolates the contrast only as
well as this approximation does.

Reuse (no reinvention)
----------------------
Model/encoder loading mirrors ``upbn/acquire3.py`` exactly: ``upbn.train.
make_model`` + base-model sha check, ``build_encoder`` on a private copy of
the checkpoint ``cpe_config``, EMA overlay of ``--weights`` (strict:
unknown EMA group/name or shape mismatch fails closed), ``objective3.
fix_flow_weight`` after the load. Batch assembly mirrors acquire3:
``train_cpe_distill.read_manifest`` semantics (dedup by filename;
``filename`` falls back to ``id`` then audio basename for build_dose-shaped
rows), ``assign_independent_prompts`` over the full manifest pool,
``cache_audio_rows``, ``enc.featurize_texts(..., unknown_language="error")``
packs, ``upbn.train.collate`` / ``upbn.train.assemble``. The unmasked loss is
``objective3.native_loss3`` itself; the masked loss is a local mirror of its
body (same ``assemble``/``_backbone_z``, flow loss on the selected frames,
EOS loss restricted to selected+shifted frames) because ``native_loss3`` has
no frame-selection parameter. Seeds: each micro-batch re-seeds torch and
restores the flow loss's private RNG snapshot taken at batch start, so noise
draws are matched by micro-batch position across named batches (the same
matched-draw convention as the trainer's contrast pass). Micro-batch
gradients are frame-count weighted (a micro-batch's weight is its selected
frame share), so the accumulated gradient is the gradient of the batch-mean
loss up to the EOS denominator's micro-batch rounding.

Parameter set: every ``model.``/``cpe.`` parameter with ``requires_grad``
set, mirroring acquire3's joint scope -- i.e. all of them except the bypassed
``flow_lm.conditioner.embed.weight``. A parameter that receives no gradient
in any micro-batch is recorded as a zero vector and listed in
``params_without_grad``; a batch whose total gradient norm is zero fails
closed. Grouping mirrors ``objective3.group_of`` (pure re-implementation,
since objective3 imports torch): backbone blocks become ``bb_L00``..``bb_L23``,
``cpe.`` becomes ``encoder_cpe``; subgroups split blocks into
``_attn``/``_mlp``/``_other`` by name heuristic (documented, cosmetic).

Activation drift
----------------
With ``--drift-checkpoint CKPT2`` the per-layer hidden states of blocks
``bb_L00``.. plus the mean encoder text embedding are captured on the drift
batch (default: the first named batch) at the primary checkpoint and at
CKPT2, each reduced to its mean over batch and valid audio frames, and
compared per layer (relative L2 drift, cosine, norms). If CKPT2's encoder
languages/atomic vocabulary differ from the primary's effective encoder,
the drift items are re-featurized (re-packed) under CKPT2's encoder instead
of sharing the primary packs; a drift-batch row whose language CKPT2 does
not know fails closed. Subspace overlap (Neon's ``rho_act``) and covariances
are NOT computed in v1.

Drift identity guards (Phase A2, 2026-12-17): the first Phase A run passed
the SAME checkpoint file as ``--checkpoint`` and ``--drift-checkpoint`` in
the queue entry, so the "drift" compared a checkpoint to itself (all-zero,
cos 1.0) while the gradients were measured at the wrong (post-training)
point. The tool now fails closed before writing any output when the drift
checkpoint is the primary checkpoint -- same resolved path (checked before
any model load) or same file sha256, or tensor-identical weights across the
two loaded instances -- unless ``--allow-identical-drift`` marks a deliberate
zero-control. The drift JSON records both checkpoint shas and the
weights-identical verdict.

Branch-point fork mode (``--extend-language LANG[:init1,init2]``)
------------------------------------------------------------------
Neon Q4's protocol measures gradients at the sequential branch point
``theta_DE@500`` -- the parent BEFORE the ES donor-admission fork trains on
it. At that point the parent encoder does not yet know the donor language,
so the audit replicates the trainer's fork exactly as ``upbn/acquire3.py``
does it (donor admission, lines ~514-521): profile
``schema_v3.profile_from_rows(LANG, donor IPAs)`` computed on the prompted
donor pool of the first batch carrying ``LANG``, then
``enc.add_language(LANG, init_from=init or None, profile=profile)`` -- the
new ``lang_film.w`` row is ZERO (identical to the null row) with no init
list, or the MEAN of the init languages' rows with one
(``upbn/encoder.py`` ``add_language``; old rows untouched). The runner
asserts after the call that every other encoder tensor is bitwise unchanged
and that the new row matches the pure mirror in this module; any deviation
fails closed. ``--extend-language es`` is the trainer default (empty
``--init-language-from``); ``es:fr,de`` mirrors ``--init-language-from
fr,de``. The extended audit dict (languages before/after, init list,
profile, new-row norm, unchanged verdict) is recorded in the JSON. The
profile pool mirrors the trainer's post-prompt-assignment donor pool with
the audit seed; trainer-side exclude/max-row filters have no audit analogue
(documented approximation).

Micro-batch cosine distributions (``--microbatch-cosines``)
------------------------------------------------------------
After the accumulated summaries, the tool re-runs the two pair batches
(default ``DE_all,ES_all``; ``--microbatch-pair A,B``) retaining only the
selected subgroups' per-micro-batch gradients: ``encoder_cpe`` always plus
the ``--microbatch-topk`` (default 8) worst backbone subgroups by the pair's
raw accumulated cosine. It reports matched-position (micro-batch i of A vs
micro-batch i of A) cosines per subgroup -- list, mean, min, fraction below
-0.10 and below 0 -- because a global ~0 cosine can hide local conflict the
weight-delta cosine also masks (Neon Q4). The re-run reproduces the first
pass exactly (same per-micro-batch seeding); a weighted-sum consistency
check against the accumulated pass-1 gradients is recorded and fails closed
beyond tolerance. Cost: two extra batch-gradient computations.

Limits
------
* A gradient AT a point is not a training trajectory: Adam state, clipping,
  schedules and curvature between the two branch points are invisible here
  (the first-order proxy ``<g_DE, dESstep>`` of Neon Q4 needs the realised ES
  step, which this tool does not take as input in v1).
* Masked-frame attribution is the uniform-segment approximation above.
* Common-mode removal subtracts only the ``PV_replay`` direction; any other
  shared component (e.g. a generic finetune shift not present in PV) remains
  in the projected cosines.
* GPU/CPU execution loads the full trainer model; on unified-memory workers
  CPU runs go through ``$STAGE/cpu.sh`` (see docs/dgx.md).
* The ``--evaluator``/``--phoneme-root`` flags are accepted for CLI symmetry
  with ``activation_capture.py`` and recorded (with existence checks), but v1
  loads through the trainer path above and does not use them.

CLI
---
    grad_audit.py --checkpoint CKPT --batch NAME=MANIFEST[:mask=tokens] ...
                  --model-dir DIR --pocket-root DIR [--phoneme-root DIR]
                  [--evaluator FILE] [--weights ema|raw] [--out JSON]
                  [--drift-checkpoint CKPT2] [--drift-batch NAME]
                  [--allow-identical-drift]
                  [--extend-language LANG[:init,...]]
                  [--microbatch-cosines [--microbatch-pair A,B]
                   [--microbatch-topk 8]]
                  [--rows 64] [--micro-batch-size 8] [--seed 11]
                  [--eos-weight 0.1] [--device cuda]

Output JSON schema ``upb-grad-audit/1`` (deterministic, sorted keys; written
atomically and only after every computation succeeded; an existing ``--out``
is refused). Fail closed (nonzero exit, no output) on: missing files,
malformed/duplicate batch specs, unknown encoder language, zero rows or zero
selected frames in a batch, zero total gradient, gradient shape/group
mismatches across batches, non-finite losses/gradients, drift layer or
vocabulary mismatches.

Tests: ``python3 -m pytest -q tests/test_grad_audit.py`` (pure core only;
the torch runner is smoke-validated by the coordinator on a worker).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
except Exception:  # numpy is optional at import time (prosody-tools style)
    np = None

SCHEMA = "upb-grad-audit/1"
CHECKPOINT_SCHEMA = "upb-native-full-checkpoint/2"  # mirror upbn.train.CHECKPOINT_SCHEMA
GROUP_LEVELS = ("group", "subgroup")
BAND_ORDER = ("L0_5", "L6_11", "L12_17", "L18_23", "L24_plus", "encoder_cpe", "flow_net",
              "out_eos", "flow_objective", "input_linear", "speaker_proj", "out_norm",
              "other_backbone")
LIMITS = [
    "gradient at a point, not a training trajectory (no optimiser, clipping, schedule or curvature)",
    "masked frames use uniform per-segment duration attribution (no forced alignment); "
    "rows without a mask token are dropped from masked batches",
    "common-mode removal subtracts only the reference (PV_replay) direction per group",
    "activation drift is the mean hidden state over batch+frames; no subspace/covariance overlap in v1",
    "eval mode, no dropouts, matched noise draws per micro-batch position; masked loss mirrors "
    "objective3.native_loss3 with the frame selection applied to both flow and EOS terms",
    "--extend-language replicates the trainer donor-admission fork (zero or mean-init FiLM row, "
    "donor-pool profile); the profile pool has no trainer exclude/max-row filters",
    "micro-batch cosines are matched-position pairs for encoder_cpe + worst backbone subgroups "
    "only (second pass, consistency-checked against the accumulated gradients)",
    "drift fails closed when the drift checkpoint is the primary checkpoint (path/sha/weights) "
    "unless --allow-identical-drift; cross-vocabulary drift re-featurizes items under CKPT2",
]
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_STRESS = "ˈˌ"


def _require_np() -> None:
    if np is None:
        raise ImportError("grad_audit pure core requires numpy")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- batch specs (pure)

@dataclass(frozen=True)
class BatchSpec:
    """One named audit batch: ``NAME=MANIFEST[:mask=tok,tok]`` (pure)."""
    name: str
    manifest: str
    mask_tokens: tuple | None

    def as_dict(self) -> dict:
        return {"name": self.name, "manifest": self.manifest,
                "mask_tokens": list(self.mask_tokens) if self.mask_tokens else None}


def parse_batch_spec(spec) -> BatchSpec:
    """Parse ``NAME=MANIFEST[:mask=tok1,tok2]`` -> BatchSpec (pure, fail closed)."""
    if not isinstance(spec, str) or "=" not in spec:
        raise ValueError(f"batch spec {spec!r} must look like NAME=MANIFEST[:mask=tok,...]")
    name, rest = spec.split("=", 1)
    name = name.strip()
    rest = rest.strip()
    if not _NAME_RE.match(name):
        raise ValueError(f"batch name {name!r} must match {_NAME_RE.pattern}")
    if not rest:
        raise ValueError(f"batch {name!r}: empty manifest path")
    mask_tokens = None
    if ":mask=" in rest:
        manifest, tokstr = rest.split(":mask=", 1)
        manifest = manifest.strip()
        tokens = [t.strip() for t in tokstr.split(",")]
        if not tokens or any(not t for t in tokens):
            raise ValueError(f"batch {name!r}: mask token list is empty or has an empty entry")
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"batch {name!r}: duplicate mask tokens in {tokens}")
        if not manifest:
            raise ValueError(f"batch {name!r}: empty manifest path before ':mask='")
        mask_tokens = tuple(tokens)
        rest = manifest
    elif ":mask" in rest or rest.endswith(":") or re.search(r":[A-Za-z_]+=", rest.rsplit("/", 1)[-1]):
        raise ValueError(f"batch {name!r}: malformed mask (expected ':mask=tok,...' at the end)")
    return BatchSpec(name=name, manifest=rest, mask_tokens=mask_tokens)


def parse_batch_specs(specs) -> tuple:
    """Validate a --batch list (repeatable): non-empty, unique names (pure)."""
    if isinstance(specs, (str, bytes)) or not specs:
        raise ValueError("--batch needs at least one NAME=MANIFEST[:mask=...] spec")
    out = [parse_batch_spec(s) for s in specs]
    names = [b.name for b in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate batch names in {names}")
    return tuple(out)


# ----------------------------------------------------------------------------- grouping (pure)

def audit_group_of(name: str) -> str:
    """Parameter group of a ``model.``/``cpe.`` name (pure mirror of ``objective3.group_of``).

    Renames only: ``layer_NN`` -> ``bb_LNN``, ``upb_encoder`` -> ``encoder_cpe``."""
    if not isinstance(name, str) or not name:
        raise ValueError("parameter name must be a non-empty string")
    if name.startswith("cpe."):
        return "encoder_cpe"
    n = name.removeprefix("model.")
    if n.startswith("flow_lm.transformer.layers."):
        part = n.split(".")[3]
        if not part.isdigit():
            raise ValueError(f"transformer layer index {part!r} in {name!r} is not a number")
        return f"bb_L{int(part):02d}"
    for key, grp in (("flow_lm.flow_net", "flow_net"), ("flow_lm.out_eos", "out_eos"),
                     ("flow_lm.input_linear", "input_linear"),
                     ("flow_lm.speaker_proj_weight", "speaker_proj"),
                     ("flow_lm.out_norm", "out_norm")):
        if n.startswith(key):
            return grp
    if n.startswith("flow."):
        return "flow_objective"
    return "other_backbone"


def subgroup_of(name: str) -> str:
    """Finer group: backbone blocks split ``_attn``/``_mlp``/``_other`` by name (pure heuristic)."""
    grp = audit_group_of(name)
    if not grp.startswith("bb_L"):
        return grp
    if "mlp" in name:
        return grp + "_mlp"
    if "attn" in name or "attention" in name:
        return grp + "_attn"
    return grp + "_other"


def band_of_group(group: str) -> str:
    """Band of a group: ``L0_5``/``L6_11``/``L12_17``/``L18_23`` (``L24_plus`` beyond); singletons pass through (pure)."""
    m = re.fullmatch(r"bb_L(\d+)(?:_attn|_mlp|_other)?", str(group))
    if m:
        idx = int(m.group(1))
        return "L24_plus" if idx >= 24 else f"L{idx // 6 * 6}_{idx // 6 * 6 + 5}"
    return str(group)


def _group_fn(level: str):
    if level == "group":
        return audit_group_of
    if level == "subgroup":
        return subgroup_of
    raise ValueError(f"unknown group level {level!r}; expected one of {GROUP_LEVELS}")


# ----------------------------------------------------------------------------- gradient core (pure)

def _flat(name, value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "fibu":
        raise ValueError(f"{name}: dtype {arr.dtype} is not a real numeric dtype")
    out = np.array(arr, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: non-finite gradient values are refused")
    return out


def flatten_grads(named_grads: dict, level: str = "group") -> dict:
    """``{param_name: gradient}`` -> ``{group: flat float64 vector}`` at the given level (pure).

    Parameters are concatenated in sorted-name order within each group, so the
    same parameter set always yields the same layout. Empty input refuses."""
    _require_np()
    fn = _group_fn(level)
    if not isinstance(named_grads, dict) or not named_grads:
        raise ValueError("gradient dict must be a non-empty {param_name: gradient} mapping")
    grouped: dict[str, list] = {}
    for name in sorted(named_grads):
        grouped.setdefault(fn(name), []).append(_flat(name, named_grads[name]))
    return {g: np.concatenate(parts) if len(parts) > 1 else parts[0].copy()
            for g, parts in sorted(grouped.items())}


def validate_named_grads(named_per_batch: dict) -> list:
    """Same parameter names AND shapes in every batch's gradient dict (pure, fail closed)."""
    _require_np()
    if not isinstance(named_per_batch, dict) or not named_per_batch:
        raise ValueError("need at least one named batch gradient dict")
    ref_name = next(iter(named_per_batch))
    ref = {k: np.asarray(v).shape for k, v in named_per_batch[ref_name].items()}
    if not ref:
        raise ValueError(f"batch {ref_name!r} has an empty gradient dict")
    for batch, grads in named_per_batch.items():
        shapes = {k: np.asarray(v).shape for k, v in grads.items()}
        if set(shapes) != set(ref):
            only_ref = sorted(set(ref) - set(shapes))[:5]
            only_this = sorted(set(shapes) - set(ref))[:5]
            raise ValueError(f"batch {batch!r} parameter set differs from {ref_name!r} "
                             f"(only in {ref_name}: {only_ref}; only in {batch}: {only_this})")
        bad = [(k, ref[k], shapes[k]) for k in sorted(ref) if shapes[k] != ref[k]]
        if bad:
            raise ValueError(f"batch {batch!r} gradient shape mismatch vs {ref_name!r}: {bad[:5]}")
    return sorted(ref)


def vec_norm(vec) -> float:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    return float(np.sqrt(np.dot(arr, arr)))


def cosine(a, b):
    """Cosine similarity; ``None`` when either norm is zero (undefined, not 0) (pure)."""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError(f"cosine needs equal lengths, got {x.shape} vs {y.shape}")
    nx, ny = float(np.sqrt(np.dot(x, x))), float(np.sqrt(np.dot(y, y)))
    if nx == 0.0 or ny == 0.0:
        return None
    return float(min(1.0, max(-1.0, float(np.dot(x, y)) / (nx * ny))))


def project_out(vec, direction) -> np.ndarray:
    """``vec`` with its component along ``direction`` removed (pure); zero direction -> copy of vec."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    d = np.asarray(direction, dtype=np.float64).reshape(-1)
    if v.shape != d.shape:
        raise ValueError(f"project_out needs equal lengths, got {v.shape} vs {d.shape}")
    dd = float(np.dot(d, d))
    if dd == 0.0:
        return v.copy()
    return v - (float(np.dot(v, d)) / dd) * d


def _validate_grouped(grouped: dict) -> list:
    """Identical group sets and per-group lengths across batches (pure, fail closed)."""
    if not isinstance(grouped, dict) or not grouped:
        raise ValueError("need at least one batch of grouped gradients")
    ref_name = next(iter(grouped))
    ref_groups = set(grouped[ref_name])
    if not ref_groups:
        raise ValueError(f"batch {ref_name!r} has no groups")
    for batch, groups in grouped.items():
        if set(groups) != ref_groups:
            raise ValueError(f"batch {batch!r} group set differs from {ref_name!r}: "
                             f"only in {ref_name}: {sorted(ref_groups - set(groups))[:5]}; "
                             f"only in {batch}: {sorted(set(groups) - ref_groups)[:5]}")
    for g in sorted(ref_groups):
        lengths = {b: np.asarray(grouped[b][g]).reshape(-1).shape[0] for b in grouped}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"group {g!r} length mismatch across batches: {lengths}")
    return sorted(ref_groups)


def _matrix(vecs: dict, batches: list) -> dict:
    """Cosine matrix {a: {b: cos|None}} over one vector-per-batch mapping (pure)."""
    return {a: {b: cosine(vecs[a], vecs[b]) for b in batches} for a in batches}


def cosine_matrix(grouped: dict) -> dict:
    """Per-group raw cosine matrices ``{group: {a: {b: cos|None}}}`` (pure)."""
    _require_np()
    groups = _validate_grouped(grouped)
    batches = list(grouped)
    return {g: _matrix({b: grouped[b][g] for b in batches}, batches) for g in groups}


def projected_cosine_matrix(grouped: dict, reference: str) -> dict:
    """Per-group cosines after removing the reference batch's direction (pure).

    ``g_tilde = g - proj_{g_ref}(g)`` per group. A zero reference vector makes
    every projected cosine in that group ``None`` (the removal is undefined);
    the reference batch itself projects to ~0, so its cosines are ``None``."""
    _require_np()
    groups = _validate_grouped(grouped)
    if reference not in grouped:
        raise ValueError(f"reference batch {reference!r} not among {sorted(grouped)}")
    batches = list(grouped)
    out = {}
    for g in groups:
        ref = np.asarray(grouped[reference][g], dtype=np.float64).reshape(-1)
        if float(np.dot(ref, ref)) == 0.0:
            out[g] = {a: {b: None for b in batches} for a in batches}
            continue
        out[g] = _matrix({b: project_out(grouped[b][g], ref) for b in batches}, batches)
    return out


def norms_by_group(grouped: dict) -> dict:
    """``{batch: {group: norm}}``; a zero vector's norm is 0.0 (defined) (pure)."""
    _require_np()
    _validate_grouped(grouped)
    return {b: {g: vec_norm(grouped[b][g]) for g in sorted(grouped[b])} for b in grouped}


def band_grads(grouped: dict) -> dict:
    """``{batch: {band: concatenated vector}}`` (groups in sorted order within a band) (pure)."""
    _require_np()
    _validate_grouped(grouped)
    out = {}
    for batch, groups in grouped.items():
        bands: dict[str, list] = {}
        for g in sorted(groups):
            bands.setdefault(band_of_group(g), []).append(np.asarray(groups[g], dtype=np.float64).reshape(-1))
        out[batch] = {bd: (np.concatenate(parts) if len(parts) > 1 else parts[0].copy())
                      for bd, parts in sorted(bands.items())}
    return out


def band_members(grouped: dict) -> dict:
    """``{band: [groups]}`` for one ``grouped`` mapping (any batch; sets are validated equal) (pure)."""
    _require_np()
    _validate_grouped(grouped)
    ref = next(iter(grouped.values()))
    members: dict[str, list] = {}
    for g in sorted(ref):
        members.setdefault(band_of_group(g), []).append(g)
    return {bd: members[bd] for bd in BAND_ORDER if bd in members} | \
           {bd: members[bd] for bd in sorted(members) if bd not in BAND_ORDER}


def summarize_gradients(grouped: dict, reference: str) -> dict:
    """Full pure summary for one grouping level: norms + raw/projected cosines + bands (pure)."""
    _require_np()
    batches = list(grouped)
    if reference not in grouped:
        raise ValueError(f"reference batch {reference!r} not among {sorted(grouped)}")
    bands = band_grads(grouped)
    banded = {bd: _matrix({b: bands[b][bd] for b in batches}, batches)
              for bd in band_members(grouped)}
    banded_proj = {bd: _matrix({b: project_out(bands[b][bd], bands[reference][bd]) for b in batches}, batches)
                   if vec_norm(bands[reference][bd]) > 0 else
                   {a: {b: None for b in batches} for a in batches} for bd in banded}
    return {"batches": batches, "reference_batch": reference,
            "norms": norms_by_group(grouped),
            "cosines": cosine_matrix(grouped),
            "projected_cosines": projected_cosine_matrix(grouped, reference),
            "bands": {"members": band_members(grouped), "cosines": banded,
                      "projected_cosines": banded_proj}}


# ----------------------------------------------------------------------------- activations (pure)

def _matrix2d(layer, mat) -> np.ndarray:
    arr = np.asarray(mat)
    if arr.dtype.kind not in "fibu":
        raise ValueError(f"{layer}: dtype {arr.dtype} is not a real numeric dtype")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{layer}: must be 2-D (rows, dim) with >= 1 row/dim, got {list(arr.shape)}")
    out = np.array(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{layer}: non-finite values are refused")
    return out


def mean_activation(captures: dict) -> dict:
    """``{layer: [matrices]}`` -> ``{layer: mean vector over all rows of all matrices}`` (pure).

    This is the drift reduction ("mean over batch"): every captured matrix is
    (positions, dim) for one row/chunk; the mean pools all positions."""
    _require_np()
    if not isinstance(captures, dict) or not captures:
        raise ValueError("captures must be a non-empty {layer: [matrices]} mapping")
    out = {}
    for layer, mats in captures.items():
        if isinstance(mats, (str, bytes)) or not mats:
            raise ValueError(f"{layer}: capture list must be a non-empty sequence of matrices")
        total, count, dim = None, 0, None
        for mat in mats:
            arr = _matrix2d(layer, mat)
            if dim is None:
                dim, total = arr.shape[1], np.zeros(arr.shape[1], dtype=np.float64)
            elif arr.shape[1] != dim:
                raise ValueError(f"{layer}: dim mismatch across captures ({arr.shape[1]} vs {dim})")
            total += arr.sum(axis=0)
            count += int(arr.shape[0])
        out[layer] = total / count
    return out


def drift_stats(reference_means: dict, other_means: dict) -> dict:
    """Per-layer drift of ``other`` vs ``reference`` mean activations (pure).

    ``rel`` = ``||other - reference|| / ||reference||`` (``None`` when the
    reference mean is zero); ``cos`` is ``None`` when either norm is zero.
    Identical layer sets and dims are required (fail closed)."""
    _require_np()
    if set(reference_means) != set(other_means):
        raise ValueError(f"drift layer sets differ: only in reference "
                         f"{sorted(set(reference_means) - set(other_means))[:5]}; "
                         f"only in other {sorted(set(other_means) - set(reference_means))[:5]}")
    out = {}
    for layer in sorted(reference_means):
        r = np.asarray(reference_means[layer], dtype=np.float64).reshape(-1)
        o = np.asarray(other_means[layer], dtype=np.float64).reshape(-1)
        if r.shape != o.shape:
            raise ValueError(f"{layer}: dim mismatch reference {r.shape} vs other {o.shape}")
        nr, no = vec_norm(r), vec_norm(o)
        out[layer] = {"rel": (vec_norm(o - r) / nr if nr > 0 else None),
                      "cos": cosine(r, o), "norm_reference": nr, "norm_other": no,
                      "delta_norm": vec_norm(o - r), "dim": int(r.shape[0])}
    return out


# ----------------------------------------------------------------------------- token-frame mask (pure)

def token_matches(segment_text: str, targets) -> bool:
    """Exact segment match after NFC + leading-stress strip (pure).

    No substring/base-char tolerance: ``tˤ`` does not match ``t``, and ``ç``
    (one NFC codepoint) matches only the segment ``ç``."""
    seg = unicodedata.normalize("NFC", str(segment_text)).lstrip(_STRESS)
    return any(seg == unicodedata.normalize("NFC", str(t)).lstrip(_STRESS) for t in targets)


def uniform_token_frame_mask(segment_texts, targets, n_frames) -> list:
    """Frame mask from uniform per-segment duration attribution (pure; see module docstring).

    Segment ``i`` of ``n_seg`` owns frames ``[round(i*T/n_seg), round((i+1)*T/n_seg))``;
    a frame is selected iff its segment matches a target token. Returns a
    ``list[bool]`` of length ``n_frames`` (all False when nothing matches)."""
    if isinstance(targets, (str, bytes)) or not targets or any(
            not isinstance(t, str) or not t for t in targets):
        raise ValueError("mask targets must be a non-empty sequence of non-empty strings")
    if isinstance(n_frames, bool) or not isinstance(n_frames, int) or n_frames < 1:
        raise ValueError(f"n_frames must be an int >= 1, got {n_frames!r}")
    segs = list(segment_texts)
    if not segs or any(not isinstance(s, str) or not s for s in segs):
        raise ValueError("segment_texts must be a non-empty sequence of non-empty strings")
    n = len(segs)
    bounds = [round(i * n_frames / n) for i in range(n + 1)]
    mask = [False] * n_frames
    for i, seg in enumerate(segs):
        if token_matches(seg, targets):
            for f in range(bounds[i], bounds[i + 1]):
                mask[f] = True
    return mask


# ----------------------------------------------------------------------------- fork extension (pure)

def parse_extend_language(spec) -> tuple:
    """Parse ``LANG`` or ``LANG:init1,init2`` -> ``(lang, init_tuple)`` (pure, syntax only).

    Mirrors the trainer's ``--donor-language`` + ``--init-language-from`` pair
    (``upbn/acquire3.py``): no init list -> the new FiLM row is the zero row;
    an init list -> the mean of those languages' rows. Known-language checks
    need the loaded checkpoint and live in :func:`validate_extend_against_languages`."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("--extend-language must look like LANG or LANG:init1,init2 (non-empty)")
    text = spec.strip()
    if ":" in text:
        lang, initstr = text.split(":", 1)
        lang, initstr = lang.strip(), initstr.strip()
        if not initstr:
            raise ValueError(f"--extend-language {spec!r}: empty init list after ':' "
                             f"(use plain LANG for the trainer's zero-row default)")
        init = tuple(x.strip() for x in initstr.split(","))
        if any(not x for x in init):
            raise ValueError(f"--extend-language {spec!r}: init list has an empty entry")
        if len(set(init)) != len(init):
            raise ValueError(f"--extend-language {spec!r}: duplicate init languages in {list(init)}")
    else:
        lang, init = text, ()
    if not lang or not _NAME_RE.match(lang):
        raise ValueError(f"--extend-language {spec!r}: language {lang!r} must match {_NAME_RE.pattern}")
    if lang in init:
        raise ValueError(f"--extend-language {spec!r}: a language cannot initialise from itself")
    return lang, init


def validate_extend_against_languages(lang, init_from, languages) -> None:
    """Fail closed unless ``lang`` is absent and every init language is registered (pure)."""
    known = list(languages)
    if not known or any(not isinstance(x, str) or not x for x in known):
        raise ValueError("checkpoint language list is empty or malformed")
    if len(set(known)) != len(known):
        raise ValueError(f"checkpoint language list has duplicates: {known}")
    if lang in known:
        raise ValueError(f"language {lang!r} is already in the checkpoint encoder {known}; "
                         f"--extend-language is for the donor-admission fork point only")
    missing = [x for x in init_from if x not in known]
    if missing:
        raise ValueError(f"cannot initialise {lang!r} from unregistered languages {missing} "
                         f"(registered: {known})")


def extended_languages(languages, lang) -> list:
    """Language list after the fork: append-only, old ids unchanged (pure mirror of ``add_language``)."""
    validate_extend_against_languages(lang, (), languages)
    return list(languages) + [lang]


def _film_rows(rows, languages) -> np.ndarray:
    arr = np.asarray(rows)
    if arr.dtype.kind not in "fibu" or arr.ndim != 2 or arr.shape[0] != len(languages) + 1:
        raise ValueError(f"lang_film.w rows must be (n_languages+1, rank) = "
                         f"({len(languages) + 1}, rank), got {list(arr.shape)} dtype {arr.dtype}")
    out = np.array(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError("lang_film.w rows contain non-finite values")
    return out


def new_language_row(rows, languages, init_from) -> np.ndarray:
    """The fork's new FiLM row (pure mirror of ``upbn.encoder.UPBEncoder.add_language``).

    ``rows`` is ``lang_film.w`` including the null row 0 (language ids are
    ``index + 1``). No init list -> zeros (identical to null); otherwise the
    mean of the init languages' rows."""
    _require_np()
    langs = list(languages)
    arr = _film_rows(rows, langs)
    init = tuple(init_from or ())
    missing = [x for x in init if x not in langs]
    if missing:
        raise ValueError(f"cannot initialise from unregistered languages {missing}")
    if not init:
        return np.zeros(arr.shape[1], dtype=np.float64)
    ids = [langs.index(x) + 1 for x in init]
    return arr[ids].mean(axis=0)


def extend_film_rows(rows, languages, init_from) -> np.ndarray:
    """``lang_film.w`` after the fork: old rows bitwise unchanged, new row appended (pure)."""
    _require_np()
    arr = _film_rows(rows, languages)
    row = new_language_row(arr, languages, init_from)
    return np.vstack([arr, row[None, :]])


# ----------------------------------------------------------------------------- drift identity (pure)

def drift_identity_violation(ref_path, other_path, ref_sha, other_sha, allow_identical=False):
    """Message when the drift checkpoint IS the primary checkpoint, else ``None`` (pure).

    Same resolved path or same non-empty sha256 without the deliberate-control
    flag means the drift would compare a checkpoint to itself -- the Phase A
    queue-entry failure of 2026-12-17 (same SEQ checkpoint passed twice)."""
    if allow_identical:
        return None
    def _norm(p):
        return str(Path(p).resolve()) if p else None
    rp, op = _norm(ref_path), _norm(other_path)
    if rp is not None and rp == op:
        return (f"--drift-checkpoint resolves to the primary --checkpoint ({rp}); "
                f"drift would compare a checkpoint to itself (pass --allow-identical-drift "
                f"only for a deliberate zero control)")
    rs, os_ = (str(ref_sha) if ref_sha else None), (str(other_sha) if other_sha else None)
    if rs is not None and rs == os_:
        return (f"--drift-checkpoint sha256 equals the primary checkpoint sha256 ({rs[:16]}...); "
                f"drift would compare a checkpoint to itself (pass --allow-identical-drift "
                f"only for a deliberate zero control)")
    return None


# ----------------------------------------------------------------------------- micro-batch cosines (pure)

def microbatch_cosine_summary(values) -> dict:
    """Distribution summary of matched-position micro-batch cosines (pure).

    ``values`` is a list of floats and/or ``None`` (undefined cosine). The
    summary covers the defined values; ``n_none`` counts the undefined ones
    so a silent drop cannot masquerade as agreement."""
    _require_np()
    if isinstance(values, (str, bytes)) or values is None:
        raise ValueError("micro-batch cosine values must be a sequence of floats/None")
    vals = list(values)
    defined = []
    for v in vals:
        if v is None:
            continue
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"non-finite micro-batch cosine {v!r} is refused")
        defined.append(f)
    n = len(defined)
    return {"values": vals, "n": n, "n_none": len(vals) - n,
            "mean": (sum(defined) / n if n else None),
            "min": (min(defined) if n else None),
            "frac_lt_minus_0_10": (sum(1 for v in defined if v < -0.10) / n if n else None),
            "frac_lt_0": (sum(1 for v in defined if v < 0.0) / n if n else None)}


def select_microbatch_subgroups(cosines, pair, topk=8) -> tuple:
    """Encoder + worst backbone subgroups for the micro-batch pass (pure).

    ``cosines`` is one level's ``{group: {a: {b: cos|None}}}`` matrix and
    ``pair`` a 2-tuple of batch names. ``encoder_cpe`` is always selected
    (when present); the worst ``topk`` ``bb_*`` subgroups by raw pair cosine
    (ascending, ``None`` skipped) follow. Returns ``(selected, selection)``
    with ``selection`` mapping group -> the cosine that selected it."""
    a, b = pair
    first = next(iter(cosines.values()), {})
    if a not in first or b not in first.get(a, {}):
        raise ValueError(f"micro-batch pair {pair} not in the cosine matrix batches {sorted(first)}")
    selected, selection = {}, {}
    if "encoder_cpe" in cosines:
        selected["encoder_cpe"] = cosines["encoder_cpe"][a][b]
    ranked = []
    for grp, mat in cosines.items():
        if grp == "encoder_cpe" or not grp.startswith("bb_L"):
            continue
        c = mat[a][b]
        if c is not None:
            ranked.append((float(c), grp))
    ranked.sort()
    for c, grp in ranked[:max(0, int(topk))]:
        selected[grp] = c
    return sorted(selected), {g: selected[g] for g in sorted(selected)}


# ----------------------------------------------------------------------------- torch runner (lazy)

def _read_manifest_rows(path: Path) -> list:
    """JSONL manifest rows with filename normalised (mirror of read_manifest + build_dose fallback).

    ``filename`` <- row ``filename``, else ``id``, else audio basename. Duplicate
    filenames keep the first row, exactly like ``train_cpe_distill.read_manifest``."""
    if not Path(path).is_file():
        raise SystemExit(f"grad_audit: manifest not found: {path}")
    rows, seen = [], set()
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"grad_audit: {path}:{ln} is not JSON: {exc}") from exc
        if not isinstance(r, dict):
            raise SystemExit(f"grad_audit: {path}:{ln} is not a JSON object")
        fn = r.get("filename") or r.get("id")
        if not fn:
            if not r.get("audio"):
                raise SystemExit(f"grad_audit: {path}:{ln} has neither filename/id nor audio")
            fn = Path(str(r["audio"])).stem
        r["filename"] = str(fn)
        if r["filename"] in seen:
            continue
        seen.add(r["filename"])
        rows.append(r)
    if not rows:
        raise SystemExit(f"grad_audit: manifest {path} has no rows")
    return rows


def _weights_of(ck: dict, which: str, src) -> tuple:
    """Raw (model, cpe) state dicts with the EMA overlay applied (mirror of acquire3.weights_of, strict)."""
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict) or not isinstance(ck.get("cpe"), dict):
        raise SystemExit(f"grad_audit: {src} lacks model/cpe state dicts")
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if which == "ema":
        ema = ck.get("ema")
        if not ema:
            raise SystemExit(f"grad_audit: --weights ema but {src} has no EMA")
        for k, t in ema.items():
            if "." not in str(k):
                raise SystemExit(f"grad_audit: malformed EMA key {k!r} in {src}")
            group, name = str(k).split(".", 1)
            tgt = model_state if group == "model" else cpe_state if group == "cpe" else None
            if tgt is None or name not in tgt:
                raise SystemExit(f"grad_audit: EMA key {k!r} has no raw tensor in {src}")
            if tuple(t.shape) != tuple(tgt[name].shape):
                raise SystemExit(f"grad_audit: EMA/raw shape mismatch for {k!r} in {src}")
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    return model_state, cpe_state


def _err(msg: str) -> SystemExit:
    return SystemExit(f"grad_audit: {msg}")


def _load_pair(ck_path, weights_kind, model_dir, pocket_root, batch_size, device, T):
    """Load (model, mimi, enc, meta) from a checkpoint, acquire3-style. Torch side only."""
    import torch
    from upbn import objective3 as O
    from upbn.encoder import build_encoder

    src = Path(ck_path)
    if not src.is_file():
        raise _err(f"checkpoint not found: {src}")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("schema") != CHECKPOINT_SCHEMA:
        raise _err(f"{src} is not a {CHECKPOINT_SCHEMA} checkpoint")
    cfg = ck.get("config") or {}
    want_sha = cfg.get("model_sha256")
    model_file = Path(model_dir) / "model.safetensors"
    if not model_file.is_file():
        raise _err(f"base model file not found: {model_file}")
    got_sha = T.sha256(model_file)
    if not want_sha:
        raise _err(f"{src} records no base-model sha256; refusing unverified pairing")
    if got_sha != want_sha:
        raise _err("the base model is not the checkpoint's base model (sha256 mismatch)")
    model_state, cpe_state = _weights_of(ck, weights_kind, src)
    model, mimi = T.make_model(Path(model_dir), Path(pocket_root), batch_size, device)
    try:
        model.load_state_dict(model_state, strict=True)
    except Exception as exc:
        raise _err(f"loading {weights_kind} model weights from {src} failed: {exc}") from exc
    O.fix_flow_weight(model)  # after the load: stored loss-weight values become inert buffers
    enc = build_encoder(copy.deepcopy(ck["cpe_config"]), cpe_state).to(device)
    meta = {"path": str(src.resolve()), "sha256": _sha256(src), "step": ck.get("step"),
            "weights": weights_kind,
            "languages": list(enc.cfg.languages),
            "atomic_vocab": list(getattr(enc.cfg, "atomic_vocab", []) or [])}
    return model, mimi, enc, meta, ck


def _masked_loss(model, enc, batch, frame_mask, *, assemble_fn, eos_weight):
    """Mirror of objective3.native_loss3 with both terms restricted to frame_mask (eval, no dropouts)."""
    import torch
    import torch.nn.functional as F
    from functools import partial
    from upbn.objective3 import _backbone_z

    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T_audio, _ = normalized.shape
    text_emb = enc(batch["pack"])
    keep_text = keep_voice = torch.ones(B, dtype=torch.bool)
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    x, prefix = assemble_fn(fl, normalized, text_emb, lens, voice, vframes, keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, T_audio)
    sel_z, target = z[frame_mask].float(), normalized[frame_mask].float()
    if sel_z.shape[0] == 0:
        raise _err("masked loss has zero selected frames in a micro-batch")
    vec, _metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    mask = batch["mask"]
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    w = (frame_mask & shifted).float()
    eos_loss = ((is_eos * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * w).sum() / w.sum().clamp_min(1)
    total = flow_loss + eos_weight * eos_loss
    return total, {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
                   "total": float(total.detach())}


def _prepare_batch(spec: BatchSpec, *, enc, mimi, model, device, seed, rows_limit,
                   max_s, prompt_s, T):
    """Manifest -> cached, packed items for one named batch (acquire3 pipeline)."""
    import torch
    from upbn import phonetics_v2 as v2

    sys.path.insert(0, str(T.CPE_ROOT / "bin"))
    sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows
    from pocket_tts.data.audio_utils import convert_audio

    raw = _read_manifest_rows(Path(spec.manifest))
    seg_cfg = enc.cfg.segmenter
    n_no_token = 0
    pool = raw
    if spec.mask_tokens:
        kept = []
        for r in raw:
            if not isinstance(r.get("ipa"), str) or not r["ipa"].strip():
                raise _err(f"batch {spec.name}: row {r['filename']!r} has no ipa")
            segs = [t.text for t in v2.segment_utterance(r["ipa"], seg_cfg)]
            if any(token_matches(s, spec.mask_tokens) for s in segs):
                kept.append(r)
            else:
                n_no_token += 1
        pool = kept
        if not pool:
            raise _err(f"batch {spec.name}: no manifest row contains any mask token "
                       f"{list(spec.mask_tokens)}; refusing an empty masked batch")
    for r in pool:
        if not r.get("language"):
            raise _err(f"batch {spec.name}: row {r['filename']!r} has no language "
                       f"(build_dose rows carry it; the trainer contract needs it)")
        if str(r["language"]) not in enc.cfg.languages:
            raise _err(f"batch {spec.name}: language {r['language']!r} is not in the checkpoint "
                       f"encoder {enc.cfg.languages}; refusing to add it (vocabulary would change)")
        if not r.get("audio") or not r.get("ipa"):
            raise _err(f"batch {spec.name}: row {r['filename']!r} needs audio and ipa")
        if not Path(str(r["audio"])).is_file():
            raise _err(f"batch {spec.name}: audio file not found for {r['filename']!r}: {r['audio']}")
        r.setdefault("speaker", "unknown")
    prompted, dropped_no_mate = assign_independent_prompts(pool, pool, seed)
    if not prompted:
        raise _err(f"batch {spec.name}: prompt assignment dropped every row (no same-speaker mate)")
    selected = prompted[:rows_limit] if rows_limit else prompted
    items, dropped_long = cache_audio_rows(
        selected, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer,
        convert_audio=convert_audio, device=device, max_s=max_s, prompt_s=prompt_s)
    if not items:
        raise _err(f"batch {spec.name}: audio caching kept no rows (dropped_long={dropped_long})")
    for it in items:
        pk = enc.featurize_texts([it["ipa"]], [it.get("language")],
                                 device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        it["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n],
                      "lang_id": int(pk["lang_ids"][0])}
    meta = {"manifest": str(Path(spec.manifest)), "manifest_sha256": _sha256(spec.manifest),
            "manifest_rows": len(raw), "rows_without_mask_token": n_no_token,
            "prompt_assign_dropped": dropped_no_mate, "dropped_long": dropped_long,
            "n_rows": len(items),
            "languages": sorted({str(r["language"]) for r in pool})}
    return items, meta


def _chunk_frame_mask(chunk, mask_tokens, seg_cfg, T_collate, device):
    import torch
    from upbn import phonetics_v2 as v2

    if not mask_tokens:
        return None
    rows = []
    for it in chunk:
        n_frames = int(it["latents"].shape[0])
        segs = [t.text for t in v2.segment_utterance(it["ipa"], seg_cfg)]
        m = uniform_token_frame_mask(segs, mask_tokens, n_frames)
        rows.append(m + [False] * (T_collate - n_frames))
    return torch.tensor(rows, dtype=torch.bool, device=device)


def _batch_gradients(spec, items, *, model, enc, named_params, device, seed, batch_idx,
                     micro_size, eos_weight, T, O, retain_subgroups=None):
    """Accumulated (frame-weighted) gradient of the batch loss; zero weight updates (runner side).

    With ``retain_subgroups`` (micro-batch pass), also returns per-micro-batch
    flattened subgroup vectors (float32, sorted-name layout of
    :func:`flatten_grads`) in the meta under ``microbatch_subgroup_grads`` --
    the caller must pop it before serialising. The seeding is identical to
    the accumulation pass, so retained vectors reproduce it exactly."""
    import torch

    model.eval()
    enc.eval()
    retained = None
    if retain_subgroups:
        retained = {}
        for sg in retain_subgroups:
            ks = [k for k in sorted(named_params) if subgroup_of(k) == sg]
            if ks:
                retained[sg] = ks
    chunks = [items[i:i + micro_size] for i in range(0, len(items), micro_size)]
    seg_cfg = enc.cfg.segmenter
    plans = []
    total_sel = 0
    for chunk in chunks:
        t_collate = max(int(x["latents"].shape[0]) for x in chunk) + 1
        fmask = _chunk_frame_mask(chunk, spec.mask_tokens, seg_cfg, t_collate, device)
        if fmask is None:
            sel = sum(int(x["latents"].shape[0]) for x in chunk)
        else:
            sel = int(fmask.sum())
        if sel <= 0:
            raise _err(f"batch {spec.name}: a micro-batch has zero selected frames")
        plans.append((chunk, fmask, sel))
        total_sel += sel
    flow_snap = T.flow_rng_state(model)  # restored before every micro-batch: matched draws per position
    acc = {k: torch.zeros(tuple(p.shape), dtype=torch.float32) for k, p in named_params.items()}  # CPU accumulators
    seen_grad = set()
    sums = {"flow": 0.0, "eos": 0.0, "total": 0.0}
    n_frames_selected = 0
    micro_weights = []
    micro_vecs = {sg: [] for sg in (retained or {})}
    for ci, (chunk, fmask, sel) in enumerate(plans):
        w = sel / total_sel
        micro_weights.append(w)
        for p in named_params.values():
            p.grad = None
        torch.manual_seed(seed + batch_idx * 100000 + ci)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + batch_idx * 100000 + ci)
        T.set_flow_rng_state(model, flow_snap)
        batch = T.collate(chunk, device)
        if fmask is None:
            loss, m = O.native_loss3(model, enc, batch, assemble=T.assemble,
                                     text_dropout=0.0, voice_dropout=0.0, fbm=1,
                                     eos_weight=eos_weight)
            loss_path = "objective3.native_loss3"
        else:
            loss, m = _masked_loss(model, enc, batch, fmask, assemble_fn=T.assemble,
                                   eos_weight=eos_weight)
            loss_path = "grad_audit.masked_mirror(native_loss3 body, frame-masked)"
        if not torch.isfinite(loss):
            raise _err(f"batch {spec.name}: non-finite loss in micro-batch {ci}")
        loss.backward()
        for k, p in named_params.items():
            if p.grad is not None:
                seen_grad.add(k)
                acc[k] += p.grad.detach().float().cpu() * w
        if retained:
            for sg, ks in retained.items():
                parts = []
                for k in ks:
                    p = named_params[k]
                    g = p.grad
                    parts.append(np.zeros(tuple(p.shape), dtype=np.float32).reshape(-1) if g is None
                                 else g.detach().float().cpu().numpy().reshape(-1).astype(np.float32))
                micro_vecs[sg].append(np.concatenate(parts) if len(parts) > 1 else parts[0])
        for key in sums:
            sums[key] += float(m[key]) * w
        n_frames_selected += sel
    named_np = {}
    for k, p in named_params.items():
        arr = acc[k].numpy()
        if not np.all(np.isfinite(arr)):
            raise _err(f"batch {spec.name}: non-finite accumulated gradient for {k}")
        named_np[k] = arr
    total_norm = math.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in named_np.values()))
    if total_norm == 0.0:
        raise _err(f"batch {spec.name}: zero total gradient at this checkpoint (refusing a vacuous audit)")
    meta = {"loss": sums, "loss_path": loss_path, "n_microbatches": len(plans),
            "n_frames_selected": n_frames_selected, "microbatch_weights": micro_weights,
            "microbatch_subgroup_grads": (micro_vecs if retained else None),
            "params_without_grad": sorted(set(named_params) - seen_grad)}
    return named_np, meta


def _fork_profile(manifest_path, lang, seed, T):
    """Donor profile exactly as the trainer computes it at the fork (runner side).

    Mirrors ``acquire3`` lines ~506-515: read the donor manifest, keep the
    donor language's rows, prompt-assign them with the run seed, then
    ``schema_v3.profile_from_rows`` over the prompted pool's IPAs. Trainer
    exclude/max-row filters have no audit analogue (documented)."""
    import torch  # noqa: F401  (keeps the CPE import context identical to _prepare_batch)
    from upbn import schema_v3 as v3

    sys.path.insert(0, str(T.CPE_ROOT / "bin"))
    sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts

    raw = _read_manifest_rows(Path(manifest_path))
    pool = [r for r in raw if str(r.get("language")) == lang]
    if not pool:
        raise _err(f"--extend-language {lang}: no row with language {lang!r} in {manifest_path}; "
                   f"the trainer's profile needs the donor pool (pass the donor batch)")
    prompted, dropped = assign_independent_prompts(pool, pool, seed)
    if not prompted:
        raise _err(f"--extend-language {lang}: prompt assignment dropped every donor row "
                   f"(dropped={dropped}); cannot compute the fork profile")
    profile = v3.profile_from_rows(lang, [str(r["ipa"]) for r in prompted])
    return profile, len(prompted)


def _apply_fork_extension(enc, lang, init_from, profile):
    """``enc.add_language`` at the branch point, asserted tensor-exact (runner side).

    Snapshots every encoder tensor before the call; afterwards requires the
    language list to have grown by exactly ``lang``, the FiLM matrix to match
    the pure mirror (:func:`extend_film_rows`), and every other tensor to be
    bitwise unchanged. Returns the audit dict recorded in the JSON."""
    import torch

    languages_before = list(enc.cfg.languages)
    try:
        validate_extend_against_languages(lang, init_from, languages_before)
    except ValueError as exc:
        raise _err(str(exc)) from exc
    before = {k: v.detach().cpu().clone() for k, v in enc.named_parameters()}
    if "lang_film.w" not in before:
        raise _err("encoder has no lang_film.w parameter; donor-admission fork undefined")
    mirror = extend_film_rows(before["lang_film.w"].numpy(), languages_before, init_from)
    enc.add_language(lang, init_from=list(init_from) or None, profile=profile)
    if list(enc.cfg.languages) != languages_before + [lang]:
        raise _err(f"fork extension changed the language list unexpectedly: "
                   f"{languages_before} -> {list(enc.cfg.languages)}")
    after = dict(enc.named_parameters())
    if set(after) != set(before):
        raise _err("fork extension changed the encoder parameter set")
    mirror_diff = 0.0
    for k in before:
        now = after[k].detach().cpu()
        if k == "lang_film.w":
            want = torch.as_tensor(mirror, dtype=now.dtype)
            if tuple(now.shape) != tuple(want.shape):
                raise _err(f"fork extension: lang_film.w shape {tuple(now.shape)} != mirror {tuple(want.shape)}")
            mirror_diff = float((now.double() - want.double()).abs().max()) if now.numel() else 0.0
            if mirror_diff > 1e-6:
                raise _err(f"fork extension: lang_film.w deviates from the trainer-rule mirror "
                           f"by {mirror_diff:g} (refusing a non-replica fork)")
        elif tuple(now.shape) != tuple(before[k].shape) or not torch.equal(now, before[k]):
            raise _err(f"fork extension mutated encoder tensor {k!r}; refusing (only lang_film.w may grow)")
    return {"language": lang, "init_from": list(init_from),
            "languages_before": languages_before, "languages_after": list(enc.cfg.languages),
            "profile": dict(profile), "new_row_norm": float(np.linalg.norm(mirror[-1])),
            "other_tensors_unchanged": True, "mirror_max_abs_diff": mirror_diff}


def _repack_items(items, enc2, drift_batch_name):
    """Shallow-copy drift items with packs re-featurized under ``enc2`` (runner side)."""
    import torch

    out = []
    for it in items:
        pk = enc2.featurize_texts([it["ipa"]], [it.get("language")],
                                  device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        copied = dict(it)
        copied["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n],
                          "lang_id": int(pk["lang_ids"][0])}
        out.append(copied)
    return out


def _instances_weights_equal(model_a, enc_a, model_b, enc_b) -> bool:
    """True iff both (model, encoder) instances are tensor-identical (runner side).

    Key/shape mismatches (e.g. fork-grown FiLM, added atomic rows) count as
    not identical. This is the runtime backstop behind the path/sha guards:
    two different FILES carrying identical weights would still be caught."""
    import torch

    for a, b in ((model_a, model_b), (enc_a, enc_b)):
        sa, sb = a.state_dict(), b.state_dict()
        if set(sa) != set(sb):
            return False
        for k in sa:
            ta, tb = sa[k], sb[k]
            if tuple(ta.shape) != tuple(tb.shape):
                return False
            if not torch.equal(ta.detach().cpu(), tb.detach().cpu()):
                return False
    return True


def _microbatch_pair_audit(pair, specs_by_name, items_per_batch, idx_by_name, named_per_batch,
                           summary_sub, *, model, enc, named_params, device, seed, micro_size,
                           eos_weight, topk, T, O):
    """Matched-position micro-batch cosines for the pair (runner side; second pass).

    Selects encoder + worst backbone subgroups from the accumulated
    subgroup summary, re-runs both pair batches retaining those subgroups,
    consistency-checks the weighted sums against pass 1, and summarises the
    matched-position cosine distribution per subgroup."""
    a_name, b_name = pair
    try:
        selected, selection = select_microbatch_subgroups(summary_sub["cosines"], pair, topk)
    except ValueError as exc:
        raise _err(str(exc)) from exc
    if not selected:
        raise _err("micro-batch pass: no subgroup selected (encoder_cpe absent and no backbone subgroup?)")
    per_batch = {}
    for name in pair:
        spec = specs_by_name[name]
        _grads2, meta2 = _batch_gradients(spec, items_per_batch[name], model=model, enc=enc,
                                          named_params=named_params, device=device, seed=seed,
                                          batch_idx=idx_by_name[name], micro_size=micro_size,
                                          eos_weight=eos_weight, T=T, O=O,
                                          retain_subgroups=selected)
        vecs = meta2.pop("microbatch_subgroup_grads")
        weights = meta2["microbatch_weights"]
        flat1 = flatten_grads(named_per_batch[name], "subgroup")
        consistency = {}
        for sg in selected:
            if sg not in vecs or sg not in flat1:
                raise _err(f"micro-batch pass: subgroup {sg!r} missing for batch {name}")
            summed = np.zeros_like(np.asarray(vecs[sg][0], dtype=np.float64))
            for w_i, v_i in zip(weights, vecs[sg]):
                summed += float(w_i) * np.asarray(v_i, dtype=np.float64)
            consistency[sg] = float(np.max(np.abs(summed - np.asarray(flat1[sg], dtype=np.float64)))) \
                if summed.size else 0.0
            if consistency[sg] > 1e-4:
                raise _err(f"micro-batch pass: batch {name} subgroup {sg!r} weighted-sum consistency "
                           f"{consistency[sg]:g} exceeds 1e-4; the re-run did not reproduce pass 1")
        per_batch[name] = {"vecs": vecs, "weights": weights, "consistency": consistency,
                           "n_microbatches": meta2["n_microbatches"]}
    n_pair = min(per_batch[a_name]["n_microbatches"], per_batch[b_name]["n_microbatches"])
    subgroups = {}
    for sg in selected:
        values = [cosine(per_batch[a_name]["vecs"][sg][i], per_batch[b_name]["vecs"][sg][i])
                  for i in range(n_pair)]
        subgroups[sg] = {**microbatch_cosine_summary(values),
                         "accumulated_cosine": selection.get(sg),
                         "norms": {a_name: [vec_norm(per_batch[a_name]["vecs"][sg][i]) for i in range(n_pair)],
                                   b_name: [vec_norm(per_batch[b_name]["vecs"][sg][i]) for i in range(n_pair)]}}
    return {"pair": [a_name, b_name], "n_microbatches_a": per_batch[a_name]["n_microbatches"],
            "n_microbatches_b": per_batch[b_name]["n_microbatches"], "n_matched": n_pair,
            "selected_subgroups": selected, "selection_accumulated_cosines": selection,
            "consistency_max_abs_diff": {name: per_batch[name]["consistency"] for name in pair},
            "subgroups": subgroups}


def _capture_means(model, enc, items, device, micro_size, T):
    """Mean-over-batch hidden states per backbone block + encoder_output (runner side, no_grad)."""
    import torch

    fl = model.flow_lm
    layers = list(fl.transformer.layers)
    sums = {f"bb_L{i:02d}": None for i in range(len(layers))}
    counts = {k: 0 for k in sums}
    enc_sum, enc_count = None, 0
    state = {"prefix": None, "mask": None}

    def make_hook(key):
        def hook(_mod, _inp, out):
            if state["prefix"] is None:
                return
            prefix, mask = state["prefix"], state["mask"]
            B, T_audio = mask.shape
            for b in range(B):
                start = int(prefix[b])
                seg = out[b, start:start + T_audio][mask[b]].detach().float().cpu()
                if seg.shape[0]:
                    s = seg.sum(dim=0).numpy()
                    sums[key] = s if sums[key] is None else sums[key] + s
                    counts[key] += int(seg.shape[0])
        return hook

    handles = [layer.register_forward_hook(make_hook(f"bb_L{i:02d}"))
               for i, layer in enumerate(layers)]
    try:
        model.eval()
        enc.eval()
        with torch.no_grad():
            for i in range(0, len(items), micro_size):
                chunk = items[i:i + micro_size]
                batch = T.collate(chunk, device)
                text_emb = enc(batch["pack"])
                for b, it in enumerate(chunk):
                    n = int(batch["pack"]["lengths"][b])
                    seg = text_emb[b, :n].detach().float().cpu()
                    enc_sum = seg.sum(dim=0).numpy() if enc_sum is None else enc_sum + seg.sum(dim=0).numpy()
                    enc_count += n
                B = len(chunk)
                keep = torch.ones(B, dtype=torch.bool)
                x, prefix = T.assemble(fl, (batch["latents"] - fl.emb_mean) / fl.emb_std,
                                       text_emb, batch["pack"]["lengths"], batch["voice"],
                                       batch["voice_frames"], keep, keep)
                state["prefix"], state["mask"] = prefix.detach().cpu(), batch["mask"].detach().cpu()
                fl.transformer(x, model_state=None)
                state["prefix"] = state["mask"] = None
    finally:
        for h in handles:
            h.remove()
    out = {}
    for key in sorted(sums):
        if counts[key] == 0 or sums[key] is None:
            raise _err(f"drift capture: layer {key} saw no valid audio positions")
        out[key] = sums[key] / counts[key]
    if enc_count == 0:
        raise _err("drift capture: encoder_output saw no segments")
    out["encoder_output"] = enc_sum / enc_count
    return out


def _write_json_refuse(path: Path, obj) -> None:
    if Path(path).exists():
        raise _err(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if Path(path).exists():  # raced creation between the check and the write
        tmp.unlink(missing_ok=True)
        raise _err(f"refusing to overwrite existing output: {path}")
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--batch", action="append", required=True, metavar="NAME=MANIFEST[:mask=tokens]",
                    help="repeatable; mask=tokens is a comma-separated token list (uniform-attribution frames)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, default=None,
                    help="accepted for CLI symmetry with activation_capture; v1 loads via the trainer path")
    ap.add_argument("--evaluator", type=Path, default=None,
                    help="accepted for CLI symmetry with activation_capture; recorded, not used to load in v1")
    ap.add_argument("--cpe-root", type=Path, default=None,
                    help="trainer CPE root (default: upbn.train.CPE_ROOT / UPB_CPE_ROOT)")
    ap.add_argument("--weights", choices=("raw", "ema"), default="ema")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drift-checkpoint", type=Path, default=None)
    ap.add_argument("--drift-batch", default=None, help="default: first --batch")
    ap.add_argument("--project-reference", default=None,
                    help="common-mode reference batch (default: 'PV_replay' if present, else first batch)")
    ap.add_argument("--rows", type=int, default=64, help="rows per named batch (0 = all selected rows)")
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--eos-weight", type=float, default=0.1)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--prompt-seconds", type=float, default=5.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-identical-drift", action="store_true",
                    help="deliberate zero control: permit --drift-checkpoint == --checkpoint "
                         "(default: fail closed -- drift would compare a checkpoint to itself)")
    ap.add_argument("--extend-language", default=None, metavar="LANG[:init,...]",
                    help="replicate the trainer donor-admission fork at the branch point: "
                         "add LANG to the checkpoint encoder (zero FiLM row, or mean of the "
                         "init languages' rows) with the donor-pool profile, as acquire3 does")
    ap.add_argument("--microbatch-cosines", action="store_true",
                    help="second pass: matched-position micro-batch cosine distributions for "
                         "encoder_cpe + worst backbone subgroups of the pair")
    ap.add_argument("--microbatch-pair", default=None, metavar="A,B",
                    help="the two batch names for --microbatch-cosines (default: DE_all,ES_all "
                         "when present, else the first two batches)")
    ap.add_argument("--microbatch-topk", type=int, default=8,
                    help="worst backbone subgroups to retain in the micro-batch pass (default 8)")
    args = ap.parse_args(argv)

    # ---- validation BEFORE any model work (fail closed, no output)
    try:
        specs = parse_batch_specs(args.batch)
    except ValueError as exc:
        ap.error(str(exc))
    if args.out.exists():
        raise _err(f"refusing to overwrite existing output: {args.out}")
    for label, p in (("--checkpoint", args.checkpoint), ("--model-dir", args.model_dir),
                     ("--pocket-root", args.pocket_root)):
        if not Path(p).exists():
            raise _err(f"{label} path does not exist: {p}")
    if not (Path(args.model_dir) / "model.safetensors").is_file():
        raise _err(f"--model-dir lacks model.safetensors: {args.model_dir}")
    for label, p in (("--phoneme-root", args.phoneme_root), ("--evaluator", args.evaluator),
                     ("--cpe-root", args.cpe_root), ("--drift-checkpoint", args.drift_checkpoint)):
        if p is not None and not Path(p).exists():
            raise _err(f"{label} path does not exist: {p}")
    for spec in specs:
        if not Path(spec.manifest).is_file():
            raise _err(f"batch {spec.name}: manifest not found: {spec.manifest}")
    names = [s.name for s in specs]
    reference = args.project_reference or ("PV_replay" if "PV_replay" in names else names[0])
    if reference not in names:
        raise _err(f"--project-reference {reference!r} is not a named batch {names}")
    drift_batch = args.drift_batch or names[0]
    if drift_batch not in names:
        raise _err(f"--drift-batch {drift_batch!r} is not a named batch {names}")
    if args.drift_checkpoint is None and args.drift_batch is not None:
        ap.error("--drift-batch needs --drift-checkpoint")
    if args.rows < 0 or args.micro_batch_size < 1:
        ap.error("--rows must be >= 0 and --micro-batch-size >= 1")
    if not math.isfinite(args.eos_weight) or args.eos_weight < 0:
        ap.error("--eos-weight must be finite and >= 0")
    extend_lang, extend_init = None, ()
    if args.extend_language is not None:
        try:
            extend_lang, extend_init = parse_extend_language(args.extend_language)
        except ValueError as exc:
            ap.error(str(exc))
    micro_pair = None
    if args.microbatch_cosines:
        if args.microbatch_topk < 0:
            ap.error("--microbatch-topk must be >= 0")
        if args.microbatch_pair:
            parts = [x.strip() for x in args.microbatch_pair.split(",")]
            if len(parts) != 2 or parts[0] == parts[1] or any(p not in names for p in parts):
                ap.error(f"--microbatch-pair {args.microbatch_pair!r} must name two distinct "
                         f"batches among {names}")
            micro_pair = tuple(parts)
        elif "DE_all" in names and "ES_all" in names:
            micro_pair = ("DE_all", "ES_all")
        elif len(names) >= 2:
            micro_pair = (names[0], names[1])
        else:
            ap.error("--microbatch-cosines needs at least two named batches")
    elif args.microbatch_pair:
        ap.error("--microbatch-pair needs --microbatch-cosines")
    if args.drift_checkpoint is not None:
        violation = drift_identity_violation(args.checkpoint, args.drift_checkpoint, None, None,
                                             args.allow_identical_drift)
        if violation:
            raise _err(violation)

    import torch
    from upbn import train as T
    from upbn import objective3 as O

    if args.cpe_root is not None:
        sys.path.insert(0, str(Path(args.cpe_root) / "bin"))
        sys.path.insert(0, str(Path(args.cpe_root)))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise _err("--device cuda requested but CUDA is unavailable (fail closed; use --device cpu via cpu.sh)")

    model, mimi, enc, ck_meta, _ck = _load_pair(args.checkpoint, args.weights, args.model_dir,
                                                args.pocket_root, args.micro_batch_size, device, T)
    fork_extension = None
    if extend_lang is not None:
        donor_manifest = None
        for spec in specs:
            if any(str(r.get("language")) == extend_lang
                   for r in _read_manifest_rows(Path(spec.manifest))):
                donor_manifest = spec.manifest
                break
        if donor_manifest is None:
            raise _err(f"--extend-language {extend_lang}: no named batch's manifest carries "
                       f"language {extend_lang!r}; the trainer's fork profile needs the donor pool")
        profile, pool_rows = _fork_profile(donor_manifest, extend_lang, args.seed, T)
        fork_extension = _apply_fork_extension(enc, extend_lang, extend_init, profile)
        fork_extension["donor_manifest"] = str(Path(donor_manifest))
        fork_extension["donor_pool_rows_prompted"] = pool_rows
        ck_meta["languages"] = list(enc.cfg.languages)  # effective encoder actually audited
        print(f"[grad_audit] fork extension: +{extend_lang} init={list(extend_init)} "
              f"profile={profile} donor_pool_rows={pool_rows}")
    for p in mimi.parameters():
        p.requires_grad_(False)

    named_params: dict = {}
    for k, p in model.named_parameters():
        p.requires_grad_(not k.endswith("conditioner.embed.weight"))
        if p.requires_grad:
            named_params[f"model.{k}"] = p
    for k, p in enc.named_parameters():
        p.requires_grad_(True)
        named_params[f"cpe.{k}"] = p
    if any(".flow.w_s_t." in k for k in named_params):
        raise _err("the fixed loss-weight module entered the audit parameter set")

    batches_meta: dict = {}
    named_per_batch: dict = {}
    items_per_batch: dict = {}
    for bi, spec in enumerate(specs):
        items, meta = _prepare_batch(spec, enc=enc, mimi=mimi, model=model, device=device,
                                     seed=args.seed + bi, rows_limit=args.rows,
                                     max_s=args.max_seconds, prompt_s=args.prompt_seconds, T=T)
        items_per_batch[spec.name] = items
        grads, gmeta = _batch_gradients(spec, items, model=model, enc=enc,
                                        named_params=named_params, device=device,
                                        seed=args.seed, batch_idx=bi,
                                        micro_size=args.micro_batch_size,
                                        eos_weight=args.eos_weight, T=T, O=O)
        named_per_batch[spec.name] = grads
        batches_meta[spec.name] = {**spec.as_dict(), **meta, **gmeta}
        print(f"[grad_audit] {spec.name}: rows={meta['n_rows']} frames={gmeta['n_frames_selected']} "
              f"loss={gmeta['loss']} params_without_grad={len(gmeta['params_without_grad'])}")

    try:
        validate_named_grads(named_per_batch)
        grouped_group = {b: flatten_grads(g, "group") for b, g in named_per_batch.items()}
        grouped_sub = {b: flatten_grads(g, "subgroup") for b, g in named_per_batch.items()}
        summary_group = summarize_gradients(grouped_group, reference)
        summary_sub = summarize_gradients(grouped_sub, reference)
    except ValueError as exc:
        raise _err(str(exc)) from exc

    microbatch_audit = None
    if micro_pair is not None:
        microbatch_audit = _microbatch_pair_audit(
            micro_pair, {s.name: s for s in specs}, items_per_batch,
            {s.name: i for i, s in enumerate(specs)}, named_per_batch, summary_sub,
            model=model, enc=enc, named_params=named_params, device=device, seed=args.seed,
            micro_size=args.micro_batch_size, eos_weight=args.eos_weight,
            topk=args.microbatch_topk, T=T, O=O)
        print(f"[grad_audit] micro-batch cosines {micro_pair}: "
              f"subgroups={microbatch_audit['selected_subgroups']} "
              f"n_matched={microbatch_audit['n_matched']}")

    drift = None
    if args.drift_checkpoint is not None:
        ref_means = _capture_means(model, enc, items_per_batch[drift_batch], device,
                                   args.micro_batch_size, T)
        _m2, _mimi2, enc2, meta2, _ck2 = _load_pair(args.drift_checkpoint, args.weights,
                                                    args.model_dir, args.pocket_root,
                                                    args.micro_batch_size, device, T)
        violation = drift_identity_violation(ck_meta["path"], meta2["path"],
                                             ck_meta["sha256"], meta2["sha256"],
                                             args.allow_identical_drift)
        if violation:
            raise _err(violation)
        weights_identical = _instances_weights_equal(model, enc, _m2, enc2)
        if weights_identical and not args.allow_identical_drift:
            raise _err("--drift-checkpoint weights are tensor-identical to the primary checkpoint "
                       "across both loaded instances (different files, same weights); drift would "
                       "compare a checkpoint to itself (pass --allow-identical-drift only for a "
                       "deliberate zero control)")
        drift_items = items_per_batch[drift_batch]
        repacked = (meta2["languages"] != ck_meta["languages"]
                    or meta2["atomic_vocab"] != ck_meta["atomic_vocab"])
        if repacked:
            try:
                drift_items = _repack_items(drift_items, enc2, drift_batch)
            except Exception as exc:
                raise _err(f"--drift-checkpoint encoder cannot featurize drift batch "
                           f"{drift_batch!r} under its own languages/vocabulary: {exc}") from exc
        other_means = _capture_means(_m2, enc2, drift_items, device,
                                     args.micro_batch_size, T)
        try:
            drift = {"batch": drift_batch, "reference_checkpoint": ck_meta["path"],
                     "other_checkpoint": meta2["path"], "other_step": meta2["step"],
                     "reference_checkpoint_sha256": ck_meta["sha256"],
                     "other_checkpoint_sha256": meta2["sha256"],
                     "weights_tensor_identical": weights_identical,
                     "repacked_under_other_encoder": repacked,
                     "allow_identical_drift": bool(args.allow_identical_drift),
                     "layers": drift_stats(ref_means, other_means)}
        except ValueError as exc:
            raise _err(str(exc)) from exc
        print(f"[grad_audit] drift on {drift_batch}: layers={len(drift['layers'])} "
              f"repacked={repacked} weights_identical={weights_identical}")

    report = {
        "schema": SCHEMA,
        "status": "EXPERIMENTAL_DIAGNOSTIC",
        "note": "instantaneous gradients at one checkpoint, zero weight updates, no weight decay; "
                "numbers only -- the PCGrad verdict lives in the calling pre-registration (Neon #5 Q4)",
        "script_sha256": _sha256(Path(__file__).resolve()),
        "checkpoint": ck_meta,
        "config": {"weights": args.weights, "seed": args.seed, "eos_weight": args.eos_weight,
                   "rows_per_batch_limit": args.rows, "micro_batch_size": args.micro_batch_size,
                   "max_seconds": args.max_seconds, "prompt_seconds": args.prompt_seconds,
                   "device": str(device), "reference_batch": reference,
                   "extend_language": ({"language": extend_lang, "init_from": list(extend_init)}
                                       if extend_lang else None),
                   "allow_identical_drift": bool(args.allow_identical_drift),
                   "microbatch_cosines": ({"pair": list(micro_pair), "topk": args.microbatch_topk}
                                          if micro_pair else None),
                   "model_dir": str(Path(args.model_dir)),
                   "evaluator_recorded_not_used": str(args.evaluator) if args.evaluator else None,
                   "phoneme_root_recorded_not_used": str(args.phoneme_root) if args.phoneme_root else None},
        "batches": batches_meta,
        "fork_extension": fork_extension,
        "groups": sorted(summary_group["norms"][names[0]]),
        "gradients": {"group": summary_group, "subgroup": summary_sub},
        "gradients_microbatch": microbatch_audit,
        "activation_drift": drift,
        "limits": LIMITS,
    }
    _write_json_refuse(args.out, report)
    print(f"[grad_audit] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
