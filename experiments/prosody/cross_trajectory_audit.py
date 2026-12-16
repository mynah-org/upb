#!/usr/bin/env python3
"""Cross-trajectory teacher-forced audit (parent W2 vs child, section 26.1 F4 / Neon Q2).

Design
------
For the same PV panel items, evaluate BOTH checkpoints teacher-forced on three
trajectory sets: ``Y_GT`` (real target audio, the panel row's ``audio``),
``Y_p`` (parent-generated wavs) and ``Y_c`` (child-generated wavs).  That is
six (evaluator, trajectory) cells per item -- ``l_p(Y_GT)``, ``l_p(Y_p)``,
``l_p(Y_c)``, ``l_c(Y_GT)``, ``l_c(Y_p)``, ``l_c(Y_c)`` -- where ``l_m(Y)`` is
the EOS decision model ``m`` makes teacher-forced on trajectory ``Y``.

Per item / trajectory / evaluator model this tool records:
  (a) an EOS logit trace summary -- the logit at the true end (terminal)
      frame, whether any frame at/before the end first crosses the serving
      threshold, and the first-crossing frame vs the trajectory length; and
  (b) the teacher-forced flow loss under the evaluating model (read
      ``l_p(Y_c)`` flow loss as a parent-manifold OOD score for the child
      trajectory, and ``l_c(...)`` likewise for the child).  Flow loss is
      reported evidence only: the reading table below has no flow-loss
      threshold, and none is invented here.

Reading table (implemented exactly by ``classify_reading``; ``A`` means
``l_c(Y_GT)`` or ``l_c(Y_p)`` broken, ``B`` means ``l_p(Y_c)`` broken, ``C``
means ``l_c(Y_c)`` broken; "broken" is defined under EOS summary below):
  * ``l_c(Y_GT)`` or ``l_c(Y_p)`` broken while ``l_p(Y_c)`` clean -> H1/H2
    (child stop decision broken even on clean acoustics);
  * ``l_c(GT/Yp)`` clean AND ``l_p(Y_c)`` also fails (no/early EOS agreement)
    -> H4 (child acoustics themselves not finished/garbled);
  * only ``l_c(Y_c)`` fails -> pure H3 (child OOD on own latents);
  * all clean but free-running child caps -> report INCONSISTENT_WITH_TF
    (generation-time stochasticity itemised).
The ``A``-and-``B`` cell is not covered by the table above; it is reported as
label ``H1_H2_AND_H4`` (both patterns co-occur) instead of forcing one label.
All-clean with no free-running cap evidence is label ``CLEAN``.  Parent broken
on clean acoustics (``l_p(Y_GT)`` / ``l_p(Y_p)``) does not change the table
label; it is recorded as a flag/reason so the reading can be discounted.

EOS summary / "broken" (``summarize_eos_trace``): the teacher-forced trace has
one logit per step, step ``i`` consuming teacher frame ``i-1`` (step 0 consumes
bos), so a trajectory of ``T`` frames has ``T+1`` logits and the EOS-positive
terminal step is index ``T`` (the training terminal slot).  A cell is clean iff
the logit at the end is strictly above ``eos_threshold + margin`` AND no frame
strictly before the end crosses ``eos_threshold`` (strict ``>``, the serving
test).  Broken iff either fails (no EOS at the end, or a premature crossing).
Defaults: ``eos_threshold=-1.0`` (the serving threshold), ``margin=0.0``.

Guided-logit mode (``--guided-cfg``, off by default)
-----------------------------------------------------
With ``--guided-cfg FLOAT`` each combo also computes a teacher-forced
UNCONDITIONED EOS trace on the same collated batch and the guided trace
``l_guided = l_uncond + cfg * (l_cond - l_uncond)`` (``l_cond`` is the existing
``eos_trace``), summarised per branch with ``summarize_eos_trace`` at the same
``--eos-threshold``/``--margin``.  Off (None) the behaviour, records and config
fingerprint are exactly as before; on, combo records gain ``eos_trace_uncond``,
``eos_trace_guided`` and ``guided_cfg``, item cells gain
``branch_eos_summaries`` {cond, uncond, guided} (each carrying its end margin
and first crossing), and the report summary gains a ``by_child_capped``
capped/uncapped/unknown split with guided broken counts per cell.

Serving semantics this mirrors (read in source 2026-12-16; pinned evaluator
``~/upb-runtime/pinned/eval_e1108354_upbn_16ceef2/eval_upb_native.py`` on both
dgx and dgx2, sha256 ``e1108354...``, lines 236-238/261-268; identical logic in
this repo's ``scripts/eval_upb_native.py:346-348,371-383``, in
``runtime/cpe/neon_cpe/serving_bridge.py:85-88,120-125`` and in
``inference/upb_tts.py:141-143,165-172``):

* The unconditional row drops BOTH voice and text: the conditional row is
  ``[bos_before_voice, v_emb(voice), t_emb(text)]`` and the unconditional row
  is ``[bos_before_voice]`` alone -- one token, nothing else.
* Guidance blends the backbone state ``z`` (after ``out_norm``/``z_proj``, at
  the last position), not the logits directly:
  ``z_guided = z_uncond + cfg * (z_cond - z_uncond)``, then
  ``eos_val = out_eos(z_guided)``; at ``cfg == 1.0`` no unconditional row is
  run at all (``use_cfg = cfg != 1.0``) and the logit is the conditional one.
* ``out_eos`` is affine (``nn.Linear(z_dim, 1)``, pocket_tts
  ``models/flow_lm.py:127`` on the workers), so
  ``out_eos(z_uncond + cfg*(z_cond - z_uncond))`` equals
  ``l_uncond + cfg*(l_cond - l_uncond)`` in real arithmetic (the head bias
  satisfies ``(1-cfg)*b + cfg*b = b``), up to float rounding.  The same
  identity is documented in ``docs/SUPERVISED_TRACK.md:1307`` and
  ``cfg_tomography.py:23-27``.  This tool therefore blends the recorded
  logits (exactly reproducible from the stored traces) rather than blending
  ``z`` and re-applying the head.
* Condition ``upb_true_cfg2`` is ``upb_<lang-mode>_cfg<cfg>`` with lang-mode
  ``true`` (the row's true language, not null) and ``cfg=2.0`` (evaluator
  ``--cfg``; default list ``[1.0, 2.0]``).  The stop test is strict
  ``eos_val > eos_threshold`` (default ``-1.0``) with ``eos_countdown``
  default 1: at countdown 1 the first crossing step itself stops (its latent
  is discarded).  This audit's per-branch summary reports the first crossing
  only -- it does not simulate a countdown > 1.
* Teacher-forced construction of the unconditional branch here is
  ``train.assemble(keep_text=False, keep_voice=False)`` on the same collated
  batch (train.py:204-228; the same both-dropped construction as
  ``objective3.native_loss3`` ``force_null``, objective3.py:117-118): the
  prefix lengths are multiplied by the keep flags, leaving the single
  ``bos_before_voice`` token -- the same token content as the serving
  unconditional row.  It is a separate left-aligned TF pass, whereas serving
  runs one right-aligned R=2 pass; whether the transformer's pad/position
  handling makes those bitwise equivalent is SMOKE_UNVERIFIED (see Limits).

CLI
---
  cross_trajectory_audit.py --parent CKPT --child CKPT --panel PANEL.jsonl \\
      --parent-wavs DIR --child-wavs DIR --out OUT.json \\
      [--weights ema] [--device cuda] [--eos-threshold -1.0] [--margin 0.0] \\
      --model-dir MD --pocket-root PR [--wav-seed N] \\
      [--parent-condition C] [--child-condition C] [--child-capped JSONL] \\
      [--guided-cfg FLOAT] [--eos-weight 0.1] [--fbm 4] [--eval-seed 424242] \\
      [--max-seconds 20.0] [--prompt-seconds 5.0]

``--model-dir``/``--pocket-root`` are required by ``make_model`` (as in
split_loss_eval); they are additions to the minimal CLI above because the
checkpoint does not reliably carry worker-local paths.  ``--weights`` defaults
to ``ema`` (split_loss_eval/acquire3 semantics).

Wav-dir layout: each of ``--parent-wavs``/``--child-wavs`` is a preserve
generation directory.  Wavs are read from ``<DIR>/wav/*.wav`` when that
subdirectory exists, else directly from ``<DIR>/*.wav``.  Every wav name must
match ``<condition>__<filename>__s<seed>.wav`` (condition must not contain
``__``); condition and seed are parsed from the name and two files mapping to
the same ``(filename, seed)`` (e.g. two conditions) are refused as ambiguous
unless ``--parent-condition``/``--child-condition`` selects one condition.
Alignment is by panel filename + seed: with no ``--wav-seed``, the parent and
child seed sets for an item must be identical (missing-set / seed-mismatch
refusals); parent/child conditions may differ.  GT wavs come from the panel
rows' ``audio`` paths as written.  Panel rows must carry non-empty
``filename``, ``audio``, ``ipa``, ``language`` and ``prompt_audio``; the prompt
is the panel prompt for every trajectory/evaluator (the generation condition),
encoded the same way as the trajectories.

Optional ``--child-capped`` JSONL supplies per-item free-running cap evidence
for the INCONSISTENT_WITH_TF branch: rows ``{"filename": ..., "seed": int
(optional wildcard), "hit_max_frames": bool}`` (aliases ``capped`` /
``free_running_child_capped`` accepted).  Without it, all-clean items are
``CLEAN`` with the cap flag recorded as unknown -- INCONSISTENT_WITH_TF is
never asserted from wav length alone.

Outputs / resume: the final report ``--out`` is refused if it already exists.
Per-combo records are appended incrementally (flush+fsync per combo) to the
sidecar ``<out-stem>.items.jsonl`` next to ``--out``.  Re-running with the same
``--out`` resumes: completed (item, model, trajectory) combos whose sidecar
record matches the current config fingerprint and wav are skipped, a torn
final sidecar line (killed mid-write) is dropped, anything else fails closed.
With ``--guided-cfg`` the fingerprint also carries ``guided_cfg`` (the key is
absent when guided is off, so off-mode fingerprints are unchanged from before
this mode existed) and guided combo records must carry all three guided
fields with ``eos_trace_guided`` consistent with the blend of the stored
conditional/unconditional traces; resuming guided records without the flag
(or vice versa) fails closed on the fingerprint.
Checkpoints are loaded one at a time (parent phase, then child phase); latent
encodings are computed once with the first phase's Mimi (same base model,
SHA-checked) and reused for the child phase so both evaluators see identical
latents.  The per-combo eval seed depends on (filename, seed, trajectory) but
not on the evaluator, so parent/child flow losses are noise-paired per cell.

Status: the torch/GPU loop is SMOKE_UNVERIFIED -- it has not run on a worker.
Release it as ONE small (1-2 item) entry first and read the sidecar/report
(exit 0 is not a pass).  The pure core (manifest, EOS summary, classifier,
aggregation, sidecar/resume, CLI validation, guided blend/branch summaries)
is unit-tested without torch.  The guided branch is likewise
SMOKE_UNVERIFIED; its exact 2-item smoke (coordinator substitutes the eos28
checkpoint/panel/wav paths; pick one capped and one uncapped item):

  head -n 2 PANEL.jsonl > /tmp/audit_smoke2.jsonl
  python3 experiments/prosody/cross_trajectory_audit.py \
      --parent W2.ckpt --child CHILD.ckpt --panel /tmp/audit_smoke2.jsonl \
      --parent-wavs PARENT_GEN_DIR --child-wavs CHILD_GEN_DIR \
      --parent-condition upb_true_cfg2 --child-condition upb_true_cfg2 \
      --child-capped CAPPED.jsonl --guided-cfg 2.0 --eos-threshold -1.0 \
      --model-dir MODEL_DIR --pocket-root POCKET_ROOT \
      --out /tmp/audit_smoke2.json

Read the sidecar ``/tmp/audit_smoke2.items.jsonl`` (not just the exit code):
every combo must carry ``eos_trace_uncond``/``eos_trace_guided``/``guided_cfg``
with the blend identity intact, and the parent's guided summary on its own
trajectory should cross near the end (the sanity check that the conditional
audit could not perform).  A guided trace that never crosses on ``Y_p`` for
the parent means the TF unconditioned construction (separate left-aligned
passes) does not reproduce serving's right-aligned R=2 pass -- stop and
revisit that construction instead of interpreting the margins.

Reuse / verified API lines (read in source at implementation time)
-------------------------------------------------------------------
* Flow/EOS losses: ``upbn.objective3.native_loss3`` (objective3.py:102-159)
  via ``experiments/prosody/split_loss_eval.evaluate_rows`` (:436-441)
  imported by path, with batch=1 per item (per-item records are the product;
  a batched native_loss3 mean cannot be split per item afterwards).
  ``native_loss3`` metrics ``flow``/``eos`` are used as-is; the loss is not
  re-implemented.  Dropout is 0.0, matching split_loss_eval's eval pattern.
* EOS trace: a second backbone pass on the same collated batch reusing
  ``upbn.objective3._backbone_z`` (:85-90) and ``upbn.objective3._eos_loss``
  (:93-99) logits, with ``upbn.train.assemble`` (train.py:204-228) -- the
  plumbing of native_loss3:112-133, read-only for logits.  This is the
  conditional (training-path) EOS logit, not the cfg-guided serving logit.
* Guided branch (``--guided-cfg``): a third backbone pass on the same
  collated batch with ``assemble`` keep flags both False (the serving
  unconditional construction, token-wise: ``[bos_before_voice]`` only), then
  the pure logit blend of ``blend_guided_trace`` -- algebraically the serving
  ``z``-blend through the affine ``out_eos`` head (see Guided-logit mode).
* Encoding: wav -> mono -> ``convert_audio`` to the Mimi rate ->
  ``mimi.encode_to_latent``, the cfg_tomography teacher-encoding steps
  (cfg_tomography.py:297-313).  Unlike ``cache_audio_rows`` there is no
  silence trimming and no silent drop of long rows: a trajectory longer than
  ``--max-seconds`` fails closed naming the item.  Normalisation stays inside
  native_loss3 (objective3.py:113); latents are cached raw, as in training.
* Crossing semantics: ``eos_offline_roc.trigger_crossing`` (:460-466), strict
  ``>``, imported by path from the sibling file when present (identical local
  fallback otherwise, matching cfg_tomography.first_crossing:126-131).
* Model construction mirrors split_loss_eval._run_gpu: ``make_model``
  (train.py:320-333), base-model SHA check (train.py:50-55), checkpoint
  schema (train.py:47), ``_weights_of`` semantics (split_loss_eval.py:703),
  ``fresh_encoder`` (acquire3.py:369-374), pack featurization
  (split_loss_eval.py:781-788), ``collate`` (train.py:180-201), seeded eval
  with RNG snapshot/restore (acquire3.py:262-281 pattern).

Limits
------
* TF-only audit: sampling noise, countdown and free-running dynamics are
  absent by construction; a TF-clean item can still cap or stop early in
  free-running generation (that is exactly INCONSISTENT_WITH_TF).  Even in
  guided mode both branches are teacher-forced on the trajectory wav's
  latents, whereas serving's history is its own guided generations -- the
  guided TF trace is the serving stopping LOGIT at fixed history, not a
  serving simulation, and exposure bias is invisible to it by construction.
* The conditional EOS logits are training-path logits (text+voice kept, no
  cfg blend); applying the serving threshold -1.0 to them is the instructed
  comparison, not a serving simulation.  Guided summaries apply the same
  threshold test to the blended trace (first crossing / at-end), with no
  ``eos_countdown`` simulation beyond the default-countdown-1 reading.
* Guided-mode equivalence open risk: the unconditional TF trace comes from a
  separate left-aligned ``assemble`` pass (prefix ``[bos_before_voice]``),
  while serving computes cond/uncond in one right-aligned R=2 pass with pad
  state.  Token content and the blend algebra match serving; pad/position
  equivalence of the two constructions is unverified until the 2-item smoke
  (see Status) shows the parent's guided trace crossing near the end of its
  own trajectory.
* Wav-set alignment is by filename+seed only; whether a wav truly came from
  the named checkpoint/condition is the caller's directory hygiene (the
  condition parsed from the name is recorded per item).
* Flow loss per item is a single seeded draw (times ``--fbm`` repeats inside
  the loss); it is an OOD score for reading beside the EOS cells, not a
  calibrated likelihood.  Comparing flow losses needs matched
  ``--fbm``/``--eos-weight``/``--eval-seed`` (recorded in the report).
* Panel prompts are taken as the conditioning for all cells; an independent
  (non-panel) prompt would be a different audit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

SCHEMA = "upb-cross-trajectory-audit/1"
COMBO_SCHEMA = "upb-cross-trajectory-audit-combo/1"
GPU_PATH_STATUS = "SMOKE_UNVERIFIED"

MODELS = ("parent", "child")
TRAJECTORIES = ("GT", "parent", "child")
DEFAULT_EOS_THRESHOLD = -1.0
DEFAULT_MARGIN = 0.0

LABEL_H1_H2 = "H1_H2"
LABEL_H4 = "H4"
LABEL_H3 = "H3"
LABEL_MIXED = "H1_H2_AND_H4"
LABEL_INCONSISTENT = "INCONSISTENT_WITH_TF"
LABEL_CLEAN = "CLEAN"
ALL_LABELS = (LABEL_H1_H2, LABEL_H4, LABEL_H3, LABEL_MIXED, LABEL_INCONSISTENT, LABEL_CLEAN)

READING_TABLE = {
    LABEL_H1_H2: "l_c(Y_GT) or l_c(Y_p) broken while l_p(Y_c) clean -> H1/H2 "
                 "(child stop decision broken even on clean acoustics)",
    LABEL_H4: "l_c(GT/Yp) clean AND l_p(Y_c) also fails (no/early EOS agreement) "
              "-> H4 (child acoustics themselves not finished/garbled)",
    LABEL_H3: "only l_c(Y_c) fails -> pure H3 (child OOD on own latents)",
    LABEL_INCONSISTENT: "all clean but free-running child caps -> INCONSISTENT_WITH_TF "
                        "(generation-time stochasticity itemised)",
    LABEL_CLEAN: "all relevant cells clean and no free-running cap evidence -> CLEAN",
    LABEL_MIXED: "l_c(GT/Yp) broken AND l_p(Y_c) broken -> H1_H2_AND_H4 "
                 "(cell not covered above; both patterns co-occur)",
}

_GENERATED_WAV_RE = re.compile(r"^(?P<condition>.+?)__(?P<filename>.+)__s(?P<seed>-?\d+)\.wav$", re.IGNORECASE)


def _load_sibling_module(module_name: str, filename: str):
    """Load a sibling pure module by file path (works as script or package
    import, and in a deployed tree).  Returns None if unavailable/broken;
    callers with a mandatory dependency fail closed on None."""
    path = Path(__file__).resolve().parent / filename
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


_eos_offline_roc = _load_sibling_module("upb_eos_offline_roc_for_cross_trajectory", "eos_offline_roc.py")


def _load_split_loss_eval():
    return _load_sibling_module("upb_split_loss_eval_for_cross_trajectory", "split_loss_eval.py")


# --------------------------------------------------------------------------
# Small pure helpers (no torch)
# --------------------------------------------------------------------------

def _finite_number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return v


def _positive_int(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive int, got {value!r}")
    return value


def _seed_int(value, what: str = "seed") -> int:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value.strip())
    raise ValueError(f"{what} must be an integer, got {value!r}")


def _nonempty_str(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def file_sha256(path) -> str:
    """Hex SHA-256 of a file (same chunking as split_loss_eval.file_sha256)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj) -> None:
    """Atomic JSON write (split_loss_eval.write_json_atomic semantics).
    ``allow_nan=False`` fails closed instead of emitting non-standard JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def first_crossing(trace, thr: float = DEFAULT_EOS_THRESHOLD) -> int | None:
    """First index whose value is strictly above ``thr`` (the serving test),
    or None.  Uses ``eos_offline_roc.trigger_crossing`` imported by path when
    available; the local fallback has identical semantics on finite traces
    (cfg_tomography.first_crossing)."""
    threshold = _finite_number(thr, "eos threshold")
    if _eos_offline_roc is not None and hasattr(_eos_offline_roc, "trigger_crossing"):
        return _eos_offline_roc.trigger_crossing(trace, threshold)
    if isinstance(trace, (str, bytes, Mapping)):
        raise ValueError(f"trace must be a sequence of numbers, got {type(trace).__name__}")
    for i, v in enumerate(trace):
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"trace[{i}] must be a number, got {v!r}") from exc
        if fv > threshold:
            return int(i)
    return None


# --------------------------------------------------------------------------
# Panel loading and trajectory manifest
# --------------------------------------------------------------------------

def load_panel_rows(path) -> list[dict]:
    """Load a panel JSONL.  Blank lines skipped; malformed JSON, a non-object
    row, or a missing/blank ``filename`` raises ValueError naming the line.
    Unlike split_loss_eval (which dedups keeping the first), a duplicate
    ``filename`` fails closed: the audit aligns wavs by filename, so a
    duplicate panel filename would make alignment ambiguous."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"panel not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read panel {path}: {exc}") from exc
    rows, seen = [], set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {i + 1} is not JSON: {exc}") from exc
        if not isinstance(r, dict):
            raise ValueError(f"{path}: line {i + 1} is not a JSON object")
        fn = _nonempty_str(r.get("filename"))
        if fn is None:
            raise ValueError(f"{path}: line {i + 1} has no non-empty 'filename'")
        if fn in seen:
            raise ValueError(f"{path}: duplicate panel filename {fn!r} (line {i + 1})")
        seen.add(fn)
        rows.append(r)
    if not rows:
        raise ValueError(f"panel {path}: no rows")
    return rows


def parse_generated_wav_name(name) -> dict | None:
    """Parse ``<condition>__<filename>__s<seed>.wav`` (basename only).
    Returns ``{"condition", "filename", "seed"}`` or None if the name does
    not match.  The filename group is greedy up to the last ``__s<seed>``
    suffix, so panel filenames containing ``.wav``/underscores parse."""
    base = Path(str(name)).name
    m = _GENERATED_WAV_RE.match(base)
    if m is None:
        return None
    return {"condition": m.group("condition"), "filename": m.group("filename"),
            "seed": int(m.group("seed"))}


def _resolve_wav_scan_dir(dirpath) -> Path:
    d = Path(dirpath)
    if not d.is_dir():
        raise ValueError(f"generated wav dir not found (expected a directory): {d}")
    sub = d / "wav"
    return sub if sub.is_dir() else d


def scan_generated_wavs(dirpath, *, condition: str | None = None) -> dict:
    """Scan a generation dir (``<DIR>/wav`` if present, else ``<DIR>``) for
    ``<condition>__<filename>__s<seed>.wav`` files.  Returns
    ``{(filename, seed): {"path": Path, "condition": str}}``.  Every ``.wav``
    file must parse (unparseable raises); files of other conditions are
    ignored when ``condition`` selects one; two files mapping to the same
    ``(filename, seed)`` raise as ambiguous."""
    scan_dir = _resolve_wav_scan_dir(dirpath)
    cond = _nonempty_str(condition) if condition is not None else None
    if condition is not None and cond is None:
        raise ValueError(f"condition filter must be a non-empty string, got {condition!r}")
    out: dict[tuple[str, int], dict] = {}
    for p in sorted(scan_dir.iterdir(), key=lambda x: x.name):
        if not p.is_file() or p.suffix.lower() != ".wav":
            continue
        parsed = parse_generated_wav_name(p.name)
        if parsed is None:
            raise ValueError(
                f"unparseable generated wav name in {scan_dir}: {p.name!r} "
                "(expected <condition>__<filename>__s<seed>.wav)")
        if cond is not None and parsed["condition"] != cond:
            continue
        key = (parsed["filename"], parsed["seed"])
        if key in out:
            raise ValueError(
                f"ambiguous generated wavs for filename={key[0]!r} seed={key[1]}: "
                f"{out[key]['path']} (condition {out[key]['condition']!r}) and {p} "
                f"(condition {parsed['condition']!r}); select one condition explicitly")
        out[key] = {"path": p, "condition": parsed["condition"]}
    return out


def build_trajectory_manifest(panel_rows, parent_wavs_dir, child_wavs_dir, *,
                              seed: int | None = None,
                              parent_condition: str | None = None,
                              child_condition: str | None = None) -> list[dict]:
    """Build one manifest entry per (panel item, seed) with all three
    trajectory wavs: ``{"filename", "language", "seed", "wav": {"GT",
    "parent", "child"}, "conditions": {"parent", "child"}, "row"}``, sorted
    by (filename, seed).  Missing-set refusals (fail closed, naming the item):
    a panel row without ``filename``/``audio``, a duplicate panel filename,
    no parent and/or child wav for an item, parent/child seed sets that
    differ (unless ``seed`` selects one seed explicitly), or the selected
    ``seed`` absent on either side."""
    if seed is not None:
        seed = _seed_int(seed, "seed")
    parent_map = scan_generated_wavs(parent_wavs_dir, condition=parent_condition)
    child_map = scan_generated_wavs(child_wavs_dir, condition=child_condition)

    def by_filename(m):
        out: dict[str, dict[int, dict]] = {}
        for (fn, s), info in m.items():
            out.setdefault(fn, {})[s] = info
        return out

    parent_by_fn, child_by_fn = by_filename(parent_map), by_filename(child_map)
    seen: set[str] = set()
    entries: list[dict] = []
    for i, row in enumerate(panel_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"panel row {i} is not a JSON object")
        fn = _nonempty_str(row.get("filename"))
        if fn is None:
            raise ValueError(f"panel row {i} has no non-empty 'filename'")
        if fn in seen:
            raise ValueError(f"duplicate panel filename {fn!r}")
        seen.add(fn)
        gt = _nonempty_str(row.get("audio"))
        if gt is None:
            raise ValueError(f"panel row {fn!r} has no non-empty 'audio' (GT wav)")
        p_seeds = parent_by_fn.get(fn, {})
        c_seeds = child_by_fn.get(fn, {})
        if seed is not None:
            missing = [side for side, m in (("parent", p_seeds), ("child", c_seeds)) if seed not in m]
            if missing:
                raise ValueError(
                    f"missing trajectory set for {fn!r} seed {seed}: no {' and '.join(missing)} wav "
                    f"(parent seeds {sorted(p_seeds)}, child seeds {sorted(c_seeds)})")
            use_seeds = [seed]
        else:
            if not p_seeds or not c_seeds:
                missing = [side for side, m in (("parent", p_seeds), ("child", c_seeds)) if not m]
                raise ValueError(
                    f"missing trajectory set for {fn!r}: no {' and '.join(missing)} wav "
                    f"(parent seeds {sorted(p_seeds)}, child seeds {sorted(c_seeds)})")
            if set(p_seeds) != set(c_seeds):
                raise ValueError(
                    f"seed mismatch / missing trajectory set for {fn!r}: "
                    f"parent seeds {sorted(p_seeds)} vs child seeds {sorted(c_seeds)} "
                    "(select one seed with --wav-seed, or align the wav dirs)")
            use_seeds = sorted(p_seeds)
        lang = _nonempty_str(row.get("language"))
        for s in use_seeds:
            entries.append({
                "filename": fn,
                "language": lang,
                "seed": s,
                "wav": {"GT": gt, "parent": str(p_seeds[s]["path"]), "child": str(c_seeds[s]["path"])},
                "conditions": {"parent": p_seeds[s]["condition"], "child": c_seeds[s]["condition"]},
                "row": dict(row),
            })
    entries.sort(key=lambda e: (e["filename"], e["seed"]))
    if not entries:
        raise ValueError("empty trajectory manifest: no panel item has all three trajectory sets")
    return entries


# --------------------------------------------------------------------------
# Free-running child cap evidence (optional)
# --------------------------------------------------------------------------

_CAPPED_KEYS = ("hit_max_frames", "capped", "free_running_child_capped")


def load_child_capped(path) -> dict:
    """Load optional free-running cap evidence JSONL.  Each row needs a
    non-empty ``filename`` and a boolean ``hit_max_frames`` (aliases
    ``capped``/``free_running_child_capped``); ``seed`` is optional (absent =
    wildcard for that filename).  Returns ``{(filename, seed|None): bool}``;
    conflicting duplicates fail closed."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"child-capped file not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read child-capped file {path}: {exc}") from exc
    out: dict[tuple[str, int | None], bool] = {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {i + 1} is not JSON: {exc}") from exc
        if not isinstance(r, dict):
            raise ValueError(f"{path}: line {i + 1} is not a JSON object")
        fn = _nonempty_str(r.get("filename"))
        if fn is None:
            raise ValueError(f"{path}: line {i + 1} has no non-empty 'filename'")
        key_field = next((k for k in _CAPPED_KEYS if k in r), None)
        if key_field is None:
            raise ValueError(f"{path}: line {i + 1} has no hit_max_frames/capped field")
        val = r[key_field]
        if type(val) is not bool:
            raise ValueError(f"{path}: line {i + 1} {key_field!r} must be a boolean, got {val!r}")
        s = _seed_int(r["seed"]) if r.get("seed") is not None else None
        key = (fn, s)
        if key in out and out[key] is not val:
            raise ValueError(f"{path}: conflicting cap evidence for filename={fn!r} seed={s}")
        out[key] = val
    return out


def child_capped_for(capped_map, filename: str, seed: int) -> bool | None:
    """Cap evidence for one item: exact (filename, seed) wins over the
    (filename, None) wildcard; None when the map has neither."""
    if not capped_map:
        return None
    if (filename, seed) in capped_map:
        return capped_map[(filename, seed)]
    return capped_map.get((filename, None))


# --------------------------------------------------------------------------
# EOS trace summary and the 2x2 reading classifier (pure)
# --------------------------------------------------------------------------

def summarize_eos_trace(trace, *, n_frames: int, eos_threshold: float = DEFAULT_EOS_THRESHOLD,
                        margin: float = DEFAULT_MARGIN) -> dict:
    """Summarise one teacher-forced EOS trace.  ``trace`` must have exactly
    ``n_frames + 1`` finite logits (step ``n_frames`` is the EOS-positive
    terminal step; see module docstring).  Clean iff
    ``logit_at_end > eos_threshold + margin`` (strict) and no crossing
    strictly before the end; broken otherwise.  Crossing uses the serving
    threshold itself (strict ``>``), the at-end test uses threshold+margin."""
    n = _positive_int(n_frames, "n_frames")
    thr = _finite_number(eos_threshold, "eos_threshold")
    marg = _finite_number(margin, "margin")
    if marg < 0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    if isinstance(trace, (str, bytes, Mapping)) or trace is None:
        raise ValueError(f"trace must be a sequence of numbers, got {type(trace).__name__}")
    try:
        values = [_finite_number(v, f"trace[{i}]") for i, v in enumerate(trace)]
    except TypeError as exc:
        raise ValueError(f"trace must be a sequence of numbers: {exc}") from exc
    if len(values) != n + 1:
        raise ValueError(
            f"trace length {len(values)} does not match n_frames+1={n + 1} "
            "(teacher-forced traces include the terminal EOS step)")
    logit_at_end = values[n]
    fc = first_crossing(values, thr)
    at_end_clean = logit_at_end > thr + marg
    crossing_before_end = fc is not None and fc < n
    reasons: list[str] = []
    if not at_end_clean:
        reasons.append("eos_at_end_not_above_threshold_plus_margin")
    if crossing_before_end:
        reasons.append("crossing_before_end")
    broken = not at_end_clean or crossing_before_end
    return {
        "n_frames": n,
        "trace_len": len(values),
        "end_index": n,
        "logit_at_end": logit_at_end,
        "end_margin": logit_at_end - thr,
        "eos_at_end_clean": bool(at_end_clean),
        "first_crossing_frame": fc,
        "crossing_before_end": bool(crossing_before_end),
        "crossing_at_end": bool(fc is not None and fc == n),
        "any_crossing_at_or_before_end": bool(fc is not None and fc <= n),
        "broken": bool(broken),
        "clean": bool(not broken),
        "broken_reasons": reasons,
        "eos_threshold": thr,
        "margin": marg,
    }


# --------------------------------------------------------------------------
# Guided-logit blend and per-branch summaries (pure; optional --guided-cfg)
# --------------------------------------------------------------------------

GUIDED_BLEND_TOLERANCE = 1e-6


def _trace_values(trace, what: str) -> list[float]:
    """Finite-float list form of a logit trace (fail closed on bad shapes)."""
    if isinstance(trace, (str, bytes, Mapping)) or trace is None:
        raise ValueError(f"{what} must be a sequence of numbers, got {type(trace).__name__}")
    try:
        return [_finite_number(v, f"{what}[{i}]") for i, v in enumerate(trace)]
    except TypeError as exc:
        raise ValueError(f"{what} must be a sequence of numbers: {exc}") from exc


def blend_guided_trace(cond_trace, uncond_trace, guided_cfg) -> list[float]:
    """Guided EOS logits ``l_uncond + cfg * (l_cond - l_uncond)`` (pure).

    This is the serving blend written on logits: serving blends the backbone
    state ``z_guided = z_uncond + cfg * (z_cond - z_uncond)`` and applies
    ``out_eos`` to it; ``out_eos`` is affine, so the two forms agree in real
    arithmetic (module docstring).  ``cfg=0`` returns the unconditional trace
    exactly, ``cfg=1`` the conditional one (up to float rounding).  Both
    traces must be non-empty, equal-length sequences of finite numbers."""
    cfg = _finite_number(guided_cfg, "guided_cfg")
    cond = _trace_values(cond_trace, "cond_trace")
    uncond = _trace_values(uncond_trace, "uncond_trace")
    if len(cond) != len(uncond):
        raise ValueError(
            f"cond_trace length {len(cond)} != uncond_trace length {len(uncond)}; "
            "guided blend needs paired traces")
    if not cond:
        raise ValueError("guided blend needs a non-empty trace")
    return [u + cfg * (c - u) for c, u in zip(cond, uncond)]


def branch_eos_summaries(cond_trace, uncond_trace, guided_cfg, *, n_frames: int,
                         eos_threshold: float = DEFAULT_EOS_THRESHOLD,
                         margin: float = DEFAULT_MARGIN) -> dict:
    """Per-branch ``summarize_eos_trace`` dicts for one combo (pure):
    ``{"guided_cfg", "cond", "uncond", "guided"}`` where each branch summary
    carries its ``logit_at_end``/``end_margin``/``first_crossing_frame``/
    ``broken`` at the given serving threshold and margin.  All three traces
    must have ``n_frames + 1`` finite logits (enforced via the summaries)."""
    cfg = _finite_number(guided_cfg, "guided_cfg")
    guided = blend_guided_trace(cond_trace, uncond_trace, cfg)
    return {
        "guided_cfg": cfg,
        "cond": summarize_eos_trace(cond_trace, n_frames=n_frames,
                                     eos_threshold=eos_threshold, margin=margin),
        "uncond": summarize_eos_trace(uncond_trace, n_frames=n_frames,
                                       eos_threshold=eos_threshold, margin=margin),
        "guided": summarize_eos_trace(guided, n_frames=n_frames,
                                       eos_threshold=eos_threshold, margin=margin),
    }


def _validate_broken_map(broken) -> dict:
    if not isinstance(broken, Mapping):
        raise ValueError(f"broken map must be an object per model, got {type(broken).__name__}")
    unknown_models = sorted(set(broken) - set(MODELS))
    if unknown_models:
        raise ValueError(f"unknown evaluator model(s) {unknown_models}; expected {sorted(MODELS)}")
    out: dict[str, dict[str, bool]] = {}
    for model in MODELS:
        per = broken.get(model)
        if not isinstance(per, Mapping):
            raise ValueError(f"broken[{model!r}] is missing or not an object")
        unknown = sorted(set(per) - set(TRAJECTORIES))
        if unknown:
            raise ValueError(f"unknown trajectory set(s) {unknown} for model {model!r}")
        row: dict[str, bool] = {}
        for traj in TRAJECTORIES:
            if traj not in per:
                raise ValueError(f"broken[{model!r}] has no {traj!r} cell")
            v = per[traj]
            if type(v) is not bool:
                raise ValueError(f"broken[{model!r}][{traj!r}] must be a boolean, got {v!r}")
            row[traj] = v
        out[model] = row
    return out


def classify_reading(broken, *, child_free_running_capped: bool | None = None) -> dict:
    """The 2x2 reading classifier (module docstring table, verbatim).
    ``broken`` is ``{model: {trajectory: bool}}`` over MODELS x TRAJECTORIES
    (bool = EOS-broken per ``summarize_eos_trace``).  Derived cells:
    A = child broken on GT or parent trajectory (clean acoustics);
    B = parent broken on child trajectory; C = child broken on own trajectory.
    Returns ``{"label", "reasons", "flags", "derived"}``."""
    if child_free_running_capped is not None and type(child_free_running_capped) is not bool:
        raise ValueError(f"child_free_running_capped must be a boolean or None, got {child_free_running_capped!r}")
    b = _validate_broken_map(broken)
    a = b["child"]["GT"] or b["child"]["parent"]
    bb = b["parent"]["child"]
    c = b["child"]["child"]
    parent_clean = b["parent"]["GT"] or b["parent"]["parent"]
    derived = {
        "child_broken_on_clean_acoustics": bool(a),
        "parent_broken_on_child_trajectory": bool(bb),
        "child_broken_on_own_trajectory": bool(c),
        "parent_broken_on_clean_acoustics": bool(parent_clean),
    }
    flags = dict(derived)
    flags["child_free_running_capped"] = child_free_running_capped
    flags["only_child_on_child_broken"] = bool(not a and not bb and c)
    reasons: list[str] = []
    if a and bb:
        label = LABEL_MIXED
        reasons.append(
            f"l_c(GT)={b['child']['GT']}, l_c(Yp)={b['child']['parent']} broken (A) and "
            f"l_p(Y_c)={bb} broken (B): H1/H2 and H4 patterns co-occur; "
            "this cell is not covered by the reading table and is reported mixed")
    elif a:
        label = LABEL_H1_H2
        reasons.append(
            f"l_c(GT)={b['child']['GT']} or l_c(Yp)={b['child']['parent']} broken while "
            f"l_p(Y_c)={bb} clean: child stop decision broken even on clean acoustics (H1/H2)")
    elif bb:
        label = LABEL_H4
        reasons.append(
            f"l_c(GT/Yp) clean and l_p(Y_c) broken (l_c(Y_c)={c}): parent does not agree "
            "the child trajectory is finished; child acoustics themselves not "
            "finished/garbled (H4)")
    elif c:
        label = LABEL_H3
        reasons.append(
            "only l_c(Y_c) broken (l_c(GT/Yp) clean, l_p(Y_c) clean): "
            "child OOD on own latents (pure H3)")
    elif child_free_running_capped is True:
        label = LABEL_INCONSISTENT
        reasons.append(
            "all relevant EOS cells clean teacher-forced (l_c(GT/Yp), l_p(Y_c), l_c(Y_c)) "
            "but the free-running child generation capped: "
            "INCONSISTENT_WITH_TF (generation-time stochasticity)")
    else:
        label = LABEL_CLEAN
        if child_free_running_capped is None:
            reasons.append(
                "all relevant EOS cells clean teacher-forced; free-running cap status "
                "unknown (no --child-capped evidence), so INCONSISTENT_WITH_TF cannot be asserted")
        else:
            reasons.append(
                "all relevant EOS cells clean teacher-forced and the free-running child "
                "generation did not cap: CLEAN")
    if parent_clean:
        reasons.append(
            f"parent control not clean on clean acoustics (l_p(GT)={b['parent']['GT']}, "
            f"l_p(Yp)={b['parent']['parent']}): label follows the table on the "
            "child / parent-on-Y_c cells; read with this flag")
    return {"label": label, "reasons": reasons, "flags": flags, "derived": derived}


def broken_from_summary(summary) -> bool:
    """Broken boolean from one ``summarize_eos_trace`` dict (validated)."""
    if not isinstance(summary, Mapping):
        raise ValueError("EOS summary must be an object")
    if "broken" in summary:
        if type(summary["broken"]) is not bool:
            raise ValueError(f"summary 'broken' must be a boolean, got {summary['broken']!r}")
        return summary["broken"]
    if "eos_at_end_clean" in summary and "crossing_before_end" in summary:
        return bool(not summary["eos_at_end_clean"] or summary["crossing_before_end"])
    raise ValueError("EOS summary has neither 'broken' nor eos_at_end_clean/crossing_before_end")


def classify_from_summaries(summaries, *, child_free_running_capped: bool | None = None) -> dict:
    """``classify_reading`` over nested ``{model: {trajectory: eos_summary}}``."""
    if not isinstance(summaries, Mapping):
        raise ValueError("summaries must be an object per model")
    broken = {}
    for model in MODELS:
        per = summaries.get(model)
        if not isinstance(per, Mapping):
            raise ValueError(f"summaries[{model!r}] is missing or not an object")
        broken[model] = {traj: broken_from_summary(per.get(traj)) for traj in TRAJECTORIES}
    return classify_reading(broken, child_free_running_capped=child_free_running_capped)


# --------------------------------------------------------------------------
# Combo records, sidecar (incremental JSONL + resume), aggregation
# --------------------------------------------------------------------------

def item_key(entry) -> tuple[str, int]:
    return (str(entry["filename"]), _seed_int(entry["seed"]))


def combo_key(filename: str, seed: int, model: str, trajectory: str) -> tuple[str, int, str, str]:
    return (str(filename), _seed_int(seed), str(model), str(trajectory))


def validate_combo_record(rec) -> dict:
    """Validate (and normalise) one per-combo sidecar record:
    ``{filename, seed, model, trajectory, wav, n_frames, flow_loss, eos_loss,
    eos_trace (len n_frames+1), [flow_diag, flow_distill,
    config_fingerprint]}``.  Raises ValueError naming the defect.

    Guided mode adds an all-or-none triple: ``eos_trace_uncond`` and
    ``eos_trace_guided`` (both len n_frames+1) plus finite ``guided_cfg``;
    the stored guided trace must match the pure blend of the stored
    conditional/unconditional traces within ``GUIDED_BLEND_TOLERANCE``
    (the GPU loop computes it with that same pure blend, so guided records
    are internally exact -- a swapped or stale guided trace fails closed)."""
    if not isinstance(rec, Mapping):
        raise ValueError(f"combo record must be an object, got {type(rec).__name__}")
    fn = _nonempty_str(rec.get("filename"))
    if fn is None:
        raise ValueError("combo record has no non-empty 'filename'")
    s = _seed_int(rec.get("seed"))
    model = rec.get("model")
    if model not in MODELS:
        raise ValueError(f"combo record model must be one of {MODELS}, got {model!r}")
    traj = rec.get("trajectory")
    if traj not in TRAJECTORIES:
        raise ValueError(f"combo record trajectory must be one of {TRAJECTORIES}, got {traj!r}")
    wav = _nonempty_str(rec.get("wav"))
    if wav is None:
        raise ValueError(f"combo record ({fn!r}, {s}, {model}, {traj}) has no non-empty 'wav'")
    n = _positive_int(rec.get("n_frames"), f"combo ({fn!r}, {s}, {model}, {traj}) n_frames")
    flow = _finite_number(rec.get("flow_loss"), f"combo ({fn!r}, {s}, {model}, {traj}) flow_loss")
    eos = _finite_number(rec.get("eos_loss"), f"combo ({fn!r}, {s}, {model}, {traj}) eos_loss")
    raw_trace = rec.get("eos_trace")
    if isinstance(raw_trace, (str, bytes, Mapping)) or raw_trace is None:
        raise ValueError(f"combo ({fn!r}, {s}, {model}, {traj}) eos_trace must be a sequence of numbers")
    trace = [_finite_number(v, f"combo ({fn!r}, {s}, {model}, {traj}) eos_trace[{i}]")
             for i, v in enumerate(raw_trace)]
    if len(trace) != n + 1:
        raise ValueError(
            f"combo ({fn!r}, {s}, {model}, {traj}) eos_trace length {len(trace)} != n_frames+1={n + 1}")
    out: dict = {"filename": fn, "seed": s, "model": model, "trajectory": traj, "wav": wav,
                 "n_frames": n, "flow_loss": flow, "eos_loss": eos, "eos_trace": trace}
    for opt in ("flow_diag", "flow_distill"):
        if opt in rec:
            out[opt] = None if rec[opt] is None else _finite_number(rec[opt], f"combo {opt}")
    if "config_fingerprint" in rec:
        fp = _nonempty_str(rec.get("config_fingerprint"))
        if fp is None:
            raise ValueError("combo record config_fingerprint must be a non-empty string")
        out["config_fingerprint"] = fp
    guided_fields = ("eos_trace_uncond", "eos_trace_guided", "guided_cfg")
    present = [f for f in guided_fields if f in rec]
    if present and len(present) != len(guided_fields):
        missing = [f for f in guided_fields if f not in rec]
        raise ValueError(
            f"combo ({fn!r}, {s}, {model}, {traj}) guided fields are all-or-none; "
            f"present {present}, missing {missing}")
    if present:
        gcfg = _finite_number(rec.get("guided_cfg"), f"combo ({fn!r}, {s}, {model}, {traj}) guided_cfg")
        for field in ("eos_trace_uncond", "eos_trace_guided"):
            raw = rec.get(field)
            if isinstance(raw, (str, bytes, Mapping)) or raw is None:
                raise ValueError(f"combo ({fn!r}, {s}, {model}, {traj}) {field} must be a sequence of numbers")
            vals = [_finite_number(v, f"combo ({fn!r}, {s}, {model}, {traj}) {field}[{i}]")
                    for i, v in enumerate(raw)]
            if len(vals) != n + 1:
                raise ValueError(
                    f"combo ({fn!r}, {s}, {model}, {traj}) {field} length {len(vals)} != n_frames+1={n + 1}")
            out[field] = vals
        expected = blend_guided_trace(trace, out["eos_trace_uncond"], gcfg)
        for i, (g, e) in enumerate(zip(out["eos_trace_guided"], expected)):
            if abs(g - e) > GUIDED_BLEND_TOLERANCE:
                raise ValueError(
                    f"combo ({fn!r}, {s}, {model}, {traj}) eos_trace_guided[{i}]={g!r} does not match "
                    f"l_uncond + cfg*(l_cond - l_uncond) = {e!r} (cfg={gcfg!r}, tolerance "
                    f"{GUIDED_BLEND_TOLERANCE}); refusing an inconsistent guided trace")
        out["guided_cfg"] = gcfg
    return out


def load_combo_records_jsonl(path) -> tuple[list[dict], bool]:
    """Load sidecar combo records.  Returns ``(records, torn_tail)``: an
    invalid FINAL non-blank line is treated as a torn write from a killed run
    (dropped, torn_tail=True); an invalid line anywhere else fails closed."""
    path = Path(path)
    if not path.is_file():
        return [], False
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError as exc:
        raise ValueError(f"cannot read sidecar {path}: {exc}") from exc
    records: list[dict] = []
    torn = False
    for i, line in enumerate(lines):
        try:
            records.append(validate_combo_record(json.loads(line)))
        except (ValueError, json.JSONDecodeError) as exc:
            if i == len(lines) - 1:
                torn = True
                break
            raise ValueError(f"{path}: invalid combo record on line {i + 1}: {exc}") from exc
    return records, torn


def rewrite_combo_records(path, records) -> None:
    """Rewrite the sidecar working file atomically (used to drop a torn tail
    before resuming appends).  This is the resumable working file, not the
    final report; the final ``--out`` is never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(validate_combo_record(rec), ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_combo_record(path, rec) -> dict:
    """Append one validated combo record to the sidecar, flush+fsync."""
    rec = validate_combo_record(rec)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return rec


def sidecar_path_for_out(out) -> Path:
    """Sidecar JSONL for a final report path: ``OUT.json`` -> ``OUT.items.jsonl``."""
    out = Path(out)
    return out.with_name(f"{out.stem}.items.jsonl")


def config_fingerprint(config: dict) -> str:
    """Deterministic fingerprint of the configuration that produced combo
    records (excludes eos_threshold/margin: summaries are recomputed from
    stored traces, so a resume may change those two)."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def config_with_guided_cfg(config: dict, guided_cfg) -> dict:
    """Copy of a fingerprint config with the guided mode folded in (pure).
    ``guided_cfg=None`` (guided off, the default) returns the config
    unchanged -- no ``guided_cfg`` key -- so off-mode fingerprints are
    identical to those from before this mode existed and legacy sidecars
    remain resumable.  Any finite guided value adds the key, changing the
    fingerprint, so guided and unguided sidecars can never cross-resume."""
    out = dict(config)
    if guided_cfg is not None:
        out["guided_cfg"] = _finite_number(guided_cfg, "guided_cfg")
    return out


def validate_resume_records(entries, records, *, config_fingerprint_value: str | None = None) -> set:
    """Check loaded sidecar records against the current manifest/config.
    Returns the set of completed combo keys.  Unknown items, duplicate
    combos, wav mismatches, or a config-fingerprint mismatch/missing value
    (when one is required) fail closed -- a sidecar from a different run
    must never be silently resumed."""
    expected: dict[tuple, str] = {}
    for e in entries:
        fn, s = item_key(e)
        for traj in TRAJECTORIES:
            expected[combo_key(fn, s, "parent", traj)] = str(e["wav"][traj])
            expected[combo_key(fn, s, "child", traj)] = str(e["wav"][traj])
    done: set = set()
    for rec in records:
        rec = validate_combo_record(rec)
        key = combo_key(rec["filename"], rec["seed"], rec["model"], rec["trajectory"])
        if key not in expected:
            raise ValueError(f"sidecar record for unknown combo {key} (not in the current manifest)")
        if rec["wav"] != expected[key]:
            raise ValueError(
                f"sidecar wav mismatch for combo {key}: recorded {rec['wav']!r} "
                f"vs manifest {expected[key]!r}; refusing to resume a different wav set")
        if key in done:
            raise ValueError(f"duplicate sidecar record for combo {key}")
        if config_fingerprint_value is not None and rec.get("config_fingerprint") != config_fingerprint_value:
            raise ValueError(
                f"sidecar record for combo {key} has a different/missing config fingerprint; "
                "refusing to resume across configurations (use a fresh --out)")
        done.add(key)
    return done


def run_pending_combos(entries, combo_fn, *, done=frozenset(), emit=None, models=MODELS) -> list[dict]:
    """Evaluate pending (entry, model, trajectory) combos through an injected
    ``combo_fn(entry, model, trajectory) -> combo_record`` (the GPU loop
    wraps native_loss3; pure tests fake it).  Order is model-outer (one
    checkpoint loaded per phase), then manifest order, then trajectory order.
    Completed keys in ``done`` are skipped; each validated record is passed
    to ``emit`` (sidecar append) before being returned."""
    models = tuple(models)
    if not models or len(set(models)) != len(models) or any(m not in MODELS for m in models):
        raise ValueError(f"models must be a non-empty duplicate-free subset of {MODELS}, got {models!r}")
    done_set = set(done)
    out: list[dict] = []
    for model in models:
        for entry in entries:
            fn, s = item_key(entry)
            for traj in TRAJECTORIES:
                key = combo_key(fn, s, model, traj)
                if key in done_set:
                    continue
                rec = validate_combo_record(combo_fn(entry, model, traj))
                rkey = combo_key(rec["filename"], rec["seed"], rec["model"], rec["trajectory"])
                if rkey != key:
                    raise ValueError(f"combo_fn returned record for {rkey}, expected {key}")
                if rec["wav"] != str(entry["wav"][traj]):
                    raise ValueError(
                        f"combo_fn wav mismatch for {key}: {rec['wav']!r} vs manifest {entry['wav'][traj]!r}")
                if emit is not None:
                    emit(rec)
                out.append(rec)
    return out


def aggregate_combo_records(entries, combo_records, *, eos_threshold: float = DEFAULT_EOS_THRESHOLD,
                            margin: float = DEFAULT_MARGIN, capped_map=None) -> list[dict]:
    """Aggregate validated combo records into one record per manifest entry:
    per-cell flow/eos losses + EOS summaries, the broken map, derived cells,
    optional free-running cap evidence, and the reading-table classification.
    All six cells per item are required; extra/duplicate records, per-trajectory
    frame-count disagreement between evaluators, and bad traces fail closed.
    Guided fields are all-or-none across the whole record set (and a single
    ``guided_cfg``): a mixed set fails closed rather than aggregating some
    cells guided and others not.  Guided cells additionally carry
    ``eos_trace_uncond``/``eos_trace_guided``/``guided_cfg`` and
    ``branch_eos_summaries`` (cond summary also remains ``eos_summary``)."""
    thr = _finite_number(eos_threshold, "eos_threshold")
    marg = _finite_number(margin, "margin")
    if marg < 0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    expected: dict[tuple, dict] = {}
    for e in entries:
        fn, s = item_key(e)
        for model in MODELS:
            for traj in TRAJECTORIES:
                expected[combo_key(fn, s, model, traj)] = e
    index: dict[tuple, dict] = {}
    for rec in combo_records:
        rec = validate_combo_record(rec)
        key = combo_key(rec["filename"], rec["seed"], rec["model"], rec["trajectory"])
        if key not in expected:
            raise ValueError(f"combo record for unknown combo {key} (not in the manifest)")
        if key in index:
            raise ValueError(f"duplicate combo record for {key}")
        entry = expected[key]
        if rec["wav"] != str(entry["wav"][rec["trajectory"]]):
            raise ValueError(
                f"combo record wav mismatch for {key}: {rec['wav']!r} vs manifest {entry['wav'][rec['trajectory']]!r}")
        index[key] = rec
    guided_cfgs = {rec["guided_cfg"] for rec in index.values() if "guided_cfg" in rec}
    n_guided = sum(1 for rec in index.values() if "guided_cfg" in rec)
    if n_guided and n_guided != len(index):
        raise ValueError(
            f"guided fields present on only some combo records "
            f"({n_guided} of {len(index)} combos carry guided fields, guided_cfg values "
            f"{sorted(guided_cfgs)}); refusing a mixed guided/unguided aggregation")
    if len(guided_cfgs) > 1:
        raise ValueError(f"multiple guided_cfg values {sorted(guided_cfgs)} across combo records; "
                         "refusing a mixed-cfg aggregation")
    records: list[dict] = []
    for entry in entries:
        fn, s = item_key(entry)
        missing = [combo_key(fn, s, m, t) for m in MODELS for t in TRAJECTORIES
                   if combo_key(fn, s, m, t) not in index]
        if missing:
            raise ValueError(f"missing combo records for {fn!r} seed {s}: {missing}")
        combos: dict[str, dict] = {}
        broken: dict[str, dict[str, bool]] = {}
        for model in MODELS:
            combos[model] = {}
            broken[model] = {}
            for traj in TRAJECTORIES:
                rec = index[combo_key(fn, s, model, traj)]
                summary = summarize_eos_trace(rec["eos_trace"], n_frames=rec["n_frames"],
                                              eos_threshold=thr, margin=marg)
                cell = {"wav": rec["wav"], "n_frames": rec["n_frames"],
                        "flow_loss": rec["flow_loss"], "eos_loss": rec["eos_loss"],
                        "eos_trace": rec["eos_trace"], "eos_summary": summary,
                        "broken": summary["broken"], "clean": summary["clean"]}
                for opt in ("flow_diag", "flow_distill"):
                    if opt in rec:
                        cell[opt] = rec[opt]
                if "guided_cfg" in rec:
                    cell["guided_cfg"] = rec["guided_cfg"]
                    cell["eos_trace_uncond"] = rec["eos_trace_uncond"]
                    cell["eos_trace_guided"] = rec["eos_trace_guided"]
                    cell["branch_eos_summaries"] = branch_eos_summaries(
                        rec["eos_trace"], rec["eos_trace_uncond"], rec["guided_cfg"],
                        n_frames=rec["n_frames"], eos_threshold=thr, margin=marg)
                combos[model][traj] = cell
                broken[model][traj] = summary["broken"]
        for traj in TRAJECTORIES:
            if combos["parent"][traj]["n_frames"] != combos["child"][traj]["n_frames"]:
                raise ValueError(
                    f"n_frames disagreement for {fn!r} seed {s} trajectory {traj}: "
                    f"parent {combos['parent'][traj]['n_frames']} vs child {combos['child'][traj]['n_frames']} "
                    "(the same wav must encode to the same frame count under both evaluators)")
        capped = child_capped_for(capped_map, fn, s) if capped_map is not None else None
        reading = classify_reading(broken, child_free_running_capped=capped)
        row = entry.get("row") or {}
        records.append({
            "filename": fn,
            "language": entry.get("language") or _nonempty_str(row.get("language")),
            "seed": s,
            "wav": dict(entry["wav"]),
            "conditions": dict(entry.get("conditions") or {}),
            "prompt_audio": _nonempty_str(row.get("prompt_audio")),
            "combos": combos,
            "broken": broken,
            "child_free_running_capped": capped,
            "reading": reading,
        })
    return records


def _capped_stratum(capped) -> str:
    if capped is True:
        return "capped"
    if capped is False:
        return "uncapped"
    if capped is None:
        return "unknown"
    raise ValueError(f"child_free_running_capped must be a boolean or None, got {capped!r}")


def summarize_capped_strata(records: list[dict]) -> dict | None:
    """Capped/uncapped/unknown split of aggregated records (pure), for the
    guided audit's stratified reading: per stratum, item count, reading-label
    counts (conditional, zero-filled), conditional broken counts per cell,
    and -- when the stratum's items carry guided branch summaries -- guided
    broken counts per cell over ``guided_n`` items.  ``child_free_running_capped``
    None (no ``--child-capped`` evidence for the item) is its own ``unknown``
    stratum, never silently counted as uncapped.  Returns None when NO record
    carries guided cells, so unguided reports keep their exact legacy shape.
    Partial guided coverage inside one item (some cells guided, some not --
    impossible via ``aggregate_combo_records``) fails closed."""
    strata: dict[str, dict] = {}
    for name in ("capped", "uncapped", "unknown"):
        strata[name] = {
            "total": 0,
            "by_label": {label: 0 for label in ALL_LABELS},
            "broken_counts": {m: {t: 0 for t in TRAJECTORIES} for m in MODELS},
            "guided_n": 0,
            "guided_broken_counts": {m: {t: 0 for t in TRAJECTORIES} for m in MODELS},
        }
    any_guided = False
    for rec in records:
        label = rec["reading"]["label"]
        if label not in ALL_LABELS:
            raise ValueError(f"unknown reading label {label!r}")
        s = strata[_capped_stratum(rec.get("child_free_running_capped"))]
        s["total"] += 1
        s["by_label"][label] += 1
        guided_broken: dict[str, dict[str, bool]] = {}
        for m in MODELS:
            for t in TRAJECTORIES:
                if rec["broken"][m][t]:
                    s["broken_counts"][m][t] += 1
                cell = rec["combos"][m][t]
                branches = cell.get("branch_eos_summaries") if isinstance(cell, Mapping) else None
                if branches is not None:
                    g = branches.get("guided") if isinstance(branches, Mapping) else None
                    if not isinstance(g, Mapping) or type(g.get("broken")) is not bool:
                        raise ValueError(
                            f"guided branch summary for {m}/{t} has no boolean 'broken'")
                    guided_broken.setdefault(m, {})[t] = g["broken"]
        if guided_broken:
            if len(guided_broken) != len(MODELS) or any(
                    len(guided_broken.get(m, {})) != len(TRAJECTORIES) for m in MODELS):
                raise ValueError(
                    f"partial guided branch summaries for item {rec.get('filename')!r}: "
                    "guided cells must cover all six model/trajectory cells or none")
            any_guided = True
            s["guided_n"] += 1
            for m in MODELS:
                for t in TRAJECTORIES:
                    if guided_broken[m][t]:
                        s["guided_broken_counts"][m][t] += 1
    if not any_guided:
        return None
    for s in strata.values():
        if s["guided_n"] == 0:
            s["guided_broken_counts"] = None
    return strata


def summarize_records(records: list[dict]) -> dict:
    """Counts by reading label (zero-filled) overall and per language, broken
    counts per cell, and mean flow/eos losses per cell (None when no records
    carry a cell).  A missing/blank language is reported as ``"unknown"``.
    When any record carries guided branch summaries, the summary additionally
    gains ``by_child_capped`` (see ``summarize_capped_strata``); unguided
    summaries are byte-shape identical to before guided mode existed."""
    by_label = {label: 0 for label in ALL_LABELS}
    by_lang_label: dict[str, dict[str, int]] = {}
    by_language: dict[str, int] = {}
    broken_counts = {m: {t: 0 for t in TRAJECTORIES} for m in MODELS}
    flow_vals = {m: {t: [] for t in TRAJECTORIES} for m in MODELS}
    eos_vals = {m: {t: [] for t in TRAJECTORIES} for m in MODELS}
    for rec in records:
        label = rec["reading"]["label"]
        if label not in by_label:
            raise ValueError(f"unknown reading label {label!r}")
        by_label[label] += 1
        lang = _nonempty_str(rec.get("language")) or "unknown"
        by_language[lang] = by_language.get(lang, 0) + 1
        lang_map = by_lang_label.setdefault(lang, {x: 0 for x in ALL_LABELS})
        lang_map[label] += 1
        for m in MODELS:
            for t in TRAJECTORIES:
                if rec["broken"][m][t]:
                    broken_counts[m][t] += 1
                cell = rec["combos"][m][t]
                flow_vals[m][t].append(_finite_number(cell["flow_loss"], f"{m}/{t} flow_loss"))
                eos_vals[m][t].append(_finite_number(cell["eos_loss"], f"{m}/{t} eos_loss"))

    def _mean(vals):
        return sum(vals) / len(vals) if vals else None

    summary = {
        "total": len(records),
        "by_label": by_label,
        "by_language": {k: by_language[k] for k in sorted(by_language)},
        "by_label_x_language": {k: by_lang_label[k] for k in sorted(by_lang_label)},
        "broken_counts": broken_counts,
        "flow_loss_mean": {m: {t: _mean(flow_vals[m][t]) for t in TRAJECTORIES} for m in MODELS},
        "eos_loss_mean": {m: {t: _mean(eos_vals[m][t]) for t in TRAJECTORIES} for m in MODELS},
    }
    strata = summarize_capped_strata(records)
    if strata is not None:
        summary["by_child_capped"] = strata
    return summary


def build_final_report(*, config: dict, inputs: dict, records: list[dict],
                       sidecar_path, combo_records_count: int) -> dict:
    """Assemble the final report dict (pure).  ``inputs`` carries checkpoint/
    panel paths with SHA-256s as computed by the GPU driver."""
    return {
        "schema": SCHEMA,
        "gpu_path_status": GPU_PATH_STATUS,
        "config": config,
        "inputs": inputs,
        "sidecar": {"path": str(sidecar_path), "combo_records": combo_records_count},
        "reading_table": dict(READING_TABLE),
        "summary": summarize_records(records),
        "items": records,
    }


# --------------------------------------------------------------------------
# CLI (argparse only at import time; validation is pure, pre-torch)
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cross-trajectory teacher-forced audit: both checkpoints (parent, child) "
                    "teacher-forced on GT / parent-generated / child-generated trajectories, "
                    "with EOS-at-end + first-crossing summaries and flow losses per cell.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent", type=Path, required=True, help="parent checkpoint")
    p.add_argument("--child", type=Path, required=True, help="child checkpoint")
    p.add_argument("--panel", type=Path, required=True,
                   help="panel JSONL; rows need filename/audio/ipa/language/prompt_audio")
    p.add_argument("--parent-wavs", type=Path, required=True,
                   help="parent generation dir (<DIR>/wav/*.wav or <DIR>/*.wav named "
                        "<condition>__<filename>__s<seed>.wav)")
    p.add_argument("--child-wavs", type=Path, required=True,
                   help="child generation dir (same naming layout)")
    p.add_argument("--out", type=Path, required=True,
                   help="final report JSON (refused if it exists); sidecar goes to "
                        "<out-stem>.items.jsonl next to it")
    p.add_argument("--weights", choices=("raw", "ema"), default="ema",
                   help="checkpoint weights to evaluate")
    p.add_argument("--device", default="cuda")
    p.add_argument("--eos-threshold", type=float, default=DEFAULT_EOS_THRESHOLD,
                   help="serving EOS threshold the at-end/crossing tests compare against")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                   help="extra logit margin required at the end frame (>= 0); clean needs "
                        "logit_at_end > eos_threshold + margin")
    p.add_argument("--model-dir", type=Path, required=True, help="base model dir (make_model)")
    p.add_argument("--pocket-root", type=Path, required=True, help="pocket-tts root (make_model)")
    p.add_argument("--wav-seed", type=int, default=None,
                   help="select this generation seed explicitly (default: require identical "
                        "parent/child seed sets per item)")
    p.add_argument("--parent-condition", default=None,
                   help="select a parent wav condition if the dir holds several")
    p.add_argument("--child-condition", default=None,
                   help="select a child wav condition if the dir holds several")
    p.add_argument("--child-capped", type=Path, default=None,
                   help="optional JSONL with per-item free-running hit_max_frames booleans "
                        "(for INCONSISTENT_WITH_TF); rows: filename, seed (optional), hit_max_frames")
    p.add_argument("--guided-cfg", type=float, default=None,
                   help="also compute the serving-unconditional TF trace (text AND voice "
                        "dropped, bos_before_voice only) and the guided trace "
                        "l_uncond + cfg*(l_cond - l_uncond) per combo, with per-branch "
                        "summaries; off (default) preserves the conditional-only audit exactly")
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--fbm", type=int, default=4,
                   help="flow batch multiplier inside native_loss3; 4 matches split_loss_eval eval")
    p.add_argument("--eval-seed", type=int, default=424242,
                   help="base seed; per-combo seed also hashes (filename, wav seed, trajectory)")
    p.add_argument("--max-seconds", type=float, default=20.0,
                   help="fail closed on a trajectory wav longer than this")
    p.add_argument("--prompt-seconds", type=float, default=5.0,
                   help="voice prompt truncation in seconds at the codec rate")
    return p


def _preflight(parser: argparse.ArgumentParser, a):
    """Pure fail-closed validation BEFORE any torch import / write.  Returns
    (entries, capped_map, sidecar_path)."""
    def fail(msg: str):
        parser.error(msg)

    if not (math.isfinite(a.eos_threshold)):
        fail("--eos-threshold must be a finite number")
    if a.guided_cfg is not None and not math.isfinite(a.guided_cfg):
        fail("--guided-cfg must be a finite number when given")
    if not (math.isfinite(a.margin) and a.margin >= 0):
        fail("--margin must be a finite number >= 0")
    if a.fbm < 1:
        fail("--fbm must be >= 1")
    if not (math.isfinite(a.eos_weight) and a.eos_weight >= 0):
        fail("--eos-weight must be a finite number >= 0")
    if not (math.isfinite(a.max_seconds) and a.max_seconds > 0):
        fail("--max-seconds must be a finite number > 0")
    if not (math.isfinite(a.prompt_seconds) and a.prompt_seconds > 0):
        fail("--prompt-seconds must be a finite number > 0")
    if not a.parent.is_file():
        fail(f"parent checkpoint not found: {a.parent}")
    if not a.child.is_file():
        fail(f"child checkpoint not found: {a.child}")
    if a.parent.resolve() == a.child.resolve():
        fail("--parent and --child are the same checkpoint; the audit compares two checkpoints")
    if not a.model_dir.is_dir():
        fail(f"model dir not found: {a.model_dir}")
    if not a.pocket_root.is_dir():
        fail(f"pocket root not found: {a.pocket_root}")
    if a.out.exists():
        fail(f"--out already exists; refusing to overwrite the final report: {a.out}")
    if a.out.is_dir():
        fail(f"--out is a directory: {a.out}")
    for flag, cond in (("--parent-condition", a.parent_condition), ("--child-condition", a.child_condition)):
        if cond is not None and not _nonempty_str(cond):
            fail(f"{flag} must be a non-empty string when given")
    a.parent_condition = _nonempty_str(a.parent_condition) if a.parent_condition else None
    a.child_condition = _nonempty_str(a.child_condition) if a.child_condition else None
    try:
        rows = load_panel_rows(a.panel)
        for i, row in enumerate(rows):
            fn = row.get("filename")
            for field in ("audio", "ipa", "language", "prompt_audio"):
                if _nonempty_str(row.get(field)) is None:
                    fail(f"panel row {i} ({fn!r}) has no non-empty {field!r}")
            if not Path(str(row["audio"])).is_file():
                fail(f"panel row {i} ({fn!r}): GT audio not found as written: {row['audio']}")
            if not Path(str(row["prompt_audio"])).is_file():
                fail(f"panel row {i} ({fn!r}): prompt audio not found as written: {row['prompt_audio']}")
        entries = build_trajectory_manifest(
            rows, a.parent_wavs, a.child_wavs, seed=a.wav_seed,
            parent_condition=a.parent_condition, child_condition=a.child_condition)
        capped_map = load_child_capped(a.child_capped) if a.child_capped is not None else {}
    except ValueError as exc:
        fail(str(exc))
    return entries, capped_map, sidecar_path_for_out(a.out)


# --------------------------------------------------------------------------
# GPU runner (lazy torch; SMOKE_UNVERIFIED -- see module docstring)
# --------------------------------------------------------------------------

def _run_gpu(a, entries, capped_map, sidecar_path) -> dict:
    sle = _load_split_loss_eval()
    if sle is None or not hasattr(sle, "evaluate_rows") or not hasattr(sle, "_weights_of"):
        raise SystemExit("split_loss_eval.py (sibling) is required by the GPU path but was not loadable")

    guided_cfg = getattr(a, "guided_cfg", None)
    fingerprint_config = config_with_guided_cfg({
        "schema": SCHEMA, "weights": a.weights,
        "parent_checkpoint_sha256": file_sha256(a.parent),
        "child_checkpoint_sha256": file_sha256(a.child),
        "panel_sha256": file_sha256(a.panel),
        "model_dir": str(a.model_dir.resolve()), "pocket_root": str(a.pocket_root.resolve()),
        "fbm": a.fbm, "eos_weight": a.eos_weight, "eval_seed": a.eval_seed,
        "max_seconds": a.max_seconds, "prompt_seconds": a.prompt_seconds,
        "wav_seed": a.wav_seed, "parent_condition": a.parent_condition,
        "child_condition": a.child_condition,
    }, guided_cfg)
    fp = config_fingerprint(fingerprint_config)

    resumed, torn = load_combo_records_jsonl(sidecar_path)
    if torn:
        rewrite_combo_records(sidecar_path, resumed)
    done = validate_resume_records(entries, resumed, config_fingerprint_value=fp) if resumed else set()
    all_records = list(resumed)

    import torch

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from upbn import train as T          # noqa: E402
    from upbn import objective3 as O     # noqa: E402
    from upbn.acquire3 import fresh_encoder  # noqa: E402

    device = torch.device(a.device)
    encode_cache: dict[tuple, object] = {}
    voice_cache: dict[tuple, object] = {}
    ckpt_info: dict[str, dict] = {}

    for model_label, ckpt_path in (("parent", a.parent), ("child", a.child)):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck.get("schema") != T.CHECKPOINT_SCHEMA:
            raise SystemExit(f"{ckpt_path} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
        model_state, cpe_state = sle._weights_of(ck, a.weights)
        model, mimi = T.make_model(a.model_dir, a.pocket_root, 1, device)
        model_sha = T.sha256(a.model_dir / "model.safetensors")
        expected_sha = (ck.get("config") or {}).get("model_sha256")
        if expected_sha is None:
            raise SystemExit("checkpoint config has no model_sha256; refusing to guess the base model")
        if model_sha != expected_sha:
            raise SystemExit("the base model is not the checkpoint's base model")
        model.load_state_dict(model_state, strict=True)
        O.fix_flow_weight(model)                       # after the load (acquire3.py:461)
        enc = fresh_encoder(ck["cpe_config"], cpe_state).to(device)
        ckpt_info[model_label] = {"checkpoint": str(ckpt_path),
                                  "checkpoint_sha256": file_sha256(ckpt_path),
                                  "step": ck.get("step"), "weights": a.weights}
        del ck, model_state, cpe_state

        from pocket_tts.data.audio_utils import convert_audio  # noqa: E402 (after make_model inserted pocket_root)
        import soundfile as sf  # noqa: E402

        def encode_wav(wav_path, *, truncate_s=None, check_max=False, what="wav"):
            """cfg_tomography teacher encoding (cfg_tomography.py:301-311):
            mono mixdown, resample to the codec rate, whole-file encode."""
            if check_max:
                dur = float(sf.info(str(wav_path)).duration)
                if dur > a.max_seconds:
                    raise SystemExit(
                        f"trajectory wav longer than --max-seconds ({dur:.2f}s > {a.max_seconds}s): "
                        f"{wav_path} ({what})")
            wave, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            wave_t = torch.from_numpy(wave.T.copy()).mean(0, keepdim=True)
            expected = int(getattr(mimi, "sample_rate", 24000) or 24000)
            wave_t = convert_audio(wave_t, sr, expected, 1)
            if truncate_s is not None:
                wave_t = wave_t[..., : int(float(truncate_s) * expected)]
            with torch.no_grad():
                lat = mimi.encode_to_latent(wave_t[None].to(device).float())
            return lat[0].detach().float().cpu()

        if not encode_cache:
            for entry in entries:
                fn, s = item_key(entry)
                voice_cache[(fn, s)] = encode_wav(
                    entry["row"]["prompt_audio"], truncate_s=a.prompt_seconds,
                    what=f"prompt for {fn!r} seed {s}")
                for traj in TRAJECTORIES:
                    encode_cache[(fn, s, traj)] = encode_wav(
                        entry["wav"][traj], check_max=True,
                        what=f"{fn!r} seed {s} trajectory {traj}")

        pack_cache: dict[tuple, dict] = {}

        def pack_for(entry):
            key = item_key(entry)
            if key not in pack_cache:
                pk = enc.featurize_texts([entry["row"]["ipa"]], [entry["row"].get("language")],
                                         device=torch.device("cpu"), unknown_language="error")
                n = int(pk["lengths"][0])
                pack_cache[key] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n],
                                   "lang_id": int(pk["lang_ids"][0])}
            return pack_cache[key]

        def eos_trace_for_batch(batch, n_frames, *, conditioned=True):
            """EOS logits (incl. terminal step) on the collated batch, reusing
            objective3._backbone_z/_eos_loss plumbing exactly as
            native_loss3:112-133 builds z.  No loss is recomputed here.
            ``conditioned=False`` is the serving unconditional construction:
            keep_text and keep_voice both False, so ``assemble`` (train.py:
            204-228) leaves only the ``bos_before_voice`` prefix token -- text
            AND voice dropped, as in serving's ``[bos_before_voice]`` row."""
            fl = model.flow_lm
            normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
            B, T_audio, _ = normalized.shape
            text_emb = enc(batch["pack"])
            keep = (torch.ones(B, dtype=torch.bool) if conditioned
                    else torch.zeros(B, dtype=torch.bool))
            x, prefix = T.assemble(fl, normalized, text_emb, batch["pack"]["lengths"],
                                   batch["voice"], batch["voice_frames"], keep, keep)
            z = O._backbone_z(fl, x, prefix, T_audio)
            _, logits = O._eos_loss(fl, z, batch["mask"])
            return logits[0, : n_frames + 1].detach().float().cpu().tolist()

        def combo_fn(entry, model_arg, traj):
            fn, s = item_key(entry)
            latents = encode_cache[(fn, s, traj)]
            n_frames = int(latents.shape[0])
            item = {"filename": fn, "language": entry["row"].get("language"),
                    "latents": latents, "voice": voice_cache[(fn, s)], "pack": pack_for(entry)}
            batch = T.collate([item], device)
            stash: list = []
            combo_seed = (int(a.eval_seed)
                          + int(hashlib.sha256(f"{fn}\0{s}\0{traj}".encode()).hexdigest()[:8], 16)) % (2 ** 63)

            def batch_loss(chunk):
                torch.manual_seed(combo_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(combo_seed)
                _, m = O.native_loss3(model, enc, batch, assemble=T.assemble,
                                      text_dropout=0.0, voice_dropout=0.0,
                                      fbm=a.fbm, eos_weight=a.eos_weight)
                if m.get("dropped_text") or m.get("dropped_voice"):
                    raise RuntimeError("dropout counters non-zero at dropout=0; loss path changed under us")
                trace_cond = eos_trace_for_batch(batch, n_frames, conditioned=True)
                if guided_cfg is None:
                    stash.append({"cond": trace_cond, "uncond": None, "guided": None})
                else:
                    # Same collated batch, serving-unconditional construction;
                    # blend with the pure logit blend (algebraically the
                    # serving z-blend through the affine out_eos head).  Runs
                    # after native_loss3 returned, so the seeded flow-loss
                    # draws above are unaffected.
                    trace_uncond = eos_trace_for_batch(batch, n_frames, conditioned=False)
                    stash.append({"cond": trace_cond, "uncond": trace_uncond,
                                  "guided": blend_guided_trace(trace_cond, trace_uncond, guided_cfg)})
                return {"flow": m["flow"], "eos": m["eos"],
                        "flow_diag": m.get("flow_diag"), "flow_distill": m.get("flow_distill"),
                        "frames": int(batch["mask"].sum()),
                        "tokens": sum(int(x["pack"]["features"].shape[0]) for x in chunk)}

            state, flow_rng = O.rng_snapshot(device), T.flow_rng_state(model)
            model.eval(); enc.eval()
            try:
                with torch.no_grad():
                    agg = sle.evaluate_rows([item], batch_loss, batch_size=1)
            finally:
                O.rng_restore(state)
                T.set_flow_rng_state(model, flow_rng)
            traces = stash[0]
            trace = traces["cond"]
            if len(trace) != n_frames + 1:
                raise RuntimeError(
                    f"EOS trace length {len(trace)} != n_frames+1={n_frames + 1} for {fn!r} seed {s} "
                    f"{model_label}/{traj}; refusing to summarise a misaligned trace")
            rec = {"filename": fn, "seed": s, "model": model_label, "trajectory": traj,
                   "wav": entry["wav"][traj], "n_frames": n_frames,
                   "flow_loss": agg["flow"], "eos_loss": agg["eos"],
                   "flow_diag": agg.get("flow_diag"), "flow_distill": agg.get("flow_distill"),
                   "eos_trace": trace, "config_fingerprint": fp}
            if guided_cfg is not None:
                for name in ("uncond", "guided"):
                    if len(traces[name]) != n_frames + 1:
                        raise RuntimeError(
                            f"{name} EOS trace length {len(traces[name])} != n_frames+1={n_frames + 1} "
                            f"for {fn!r} seed {s} {model_label}/{traj}; refusing a misaligned trace")
                rec["eos_trace_uncond"] = traces["uncond"]
                rec["eos_trace_guided"] = traces["guided"]
                rec["guided_cfg"] = float(guided_cfg)
            return rec

        new_records = run_pending_combos(
            entries, combo_fn, done=done,
            emit=lambda rec: append_combo_record(sidecar_path, rec), models=(model_label,))
        all_records.extend(new_records)
        for rec in new_records:
            done.add(combo_key(rec["filename"], rec["seed"], rec["model"], rec["trajectory"]))
        del model, enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    records = aggregate_combo_records(entries, all_records, eos_threshold=a.eos_threshold,
                                      margin=a.margin, capped_map=capped_map)
    config = {**fingerprint_config, "config_fingerprint": fp,
              "guided_cfg": guided_cfg,
              "eos_threshold": a.eos_threshold, "margin": a.margin,
              "device": a.device, "text_dropout": 0.0, "voice_dropout": 0.0,
              "batch_size_per_item": 1, "checkpoint_steps": {k: v.get("step") for k, v in ckpt_info.items()}}
    inputs = {
        "parent": ckpt_info["parent"], "child": ckpt_info["child"],
        "panel": {"path": str(a.panel), "sha256": file_sha256(a.panel)},
        "parent_wavs_dir": str(a.parent_wavs), "child_wavs_dir": str(a.child_wavs),
        "child_capped": str(a.child_capped) if a.child_capped is not None else None,
    }
    return build_final_report(config=config, inputs=inputs, records=records,
                              sidecar_path=sidecar_path, combo_records_count=len(all_records))


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    entries, capped_map, sidecar_path = _preflight(parser, a)
    try:
        result = _run_gpu(a, entries, capped_map, sidecar_path)
    except SystemExit:
        raise
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"cross-trajectory audit failed: {exc}") from exc
    if a.out.exists():
        raise SystemExit(f"--out appeared during the run; refusing to overwrite: {a.out}")
    write_json_atomic(a.out, result)
    print(json.dumps({"out": str(a.out), "sidecar": str(sidecar_path),
                      "items": result["summary"]["total"],
                      "by_label": result["summary"]["by_label"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
