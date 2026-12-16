#!/usr/bin/env python3
"""Prefix-rollout diagnostic (section 26.1 F4 secondary; SUPERVISED_TRACK.md:1679-1682).

Question
--------
The primary F4 cross-trajectory audit (``cross_trajectory_audit.py``) teacher-forces
both models on whole trajectories.  This secondary diagnostic localises a failure
*in horizon*: for each panel item it teacher-forces the ground-truth (GT) latents
up to ``T - delta`` frames, replaces the last ``delta`` frames by the generator's
own free-running continuation (end-anchored), and -- schema v2 -- keeps generating
past ``T`` until the guided EOS countdown completes or a cap (``T +
--extra-frames``, default +90) is hit.  The F4 statistic is the resulting
**stop-time error** ``stop_frame - T``.  ``delta`` defaults to ``{1, 3, 8, 20, T}``.

Why v2 (smoke finding, 2026-12-16): v1 forced exactly ``T`` steps and read
EOS-at-``T``.  On dgx smoke v1 (2 items) baselines were clean (end margin +8.7)
but delta=1 rollouts were "broken" for ALL generators/evaluators (end margin
~-2.4): at delta=1 the hybrid's final frame is a generated frame replacing the
GT terminal frame that carries the end cue, so EOS-at-T saturates by
construction (the same phenomenon as TF-on-generated-trajectory saturation in
the primary audit).  Stop-time -- how long the model itself takes to stop after
the true end -- is the non-saturating statistic.  End margin at T and margin at
stop are still recorded for continuity.

Generators/evaluators and statistics
------------------------------------
The child checkpoint generates; **W2 and CTRL@2000 are dual nulls**: each also
generates its own rollouts (same GT prefix, same ``delta``, paired noise) and
every checkpoint additionally teacher-forces every extended hybrid.  Per item,
per (generator, evaluator, delta):

* stop-time: ``stop_frame`` under serving countdown semantics
  (``countdown_stop_frame``), **stop-time error** ``stop_frame - T``
  (negative premature, 0 at T, positive late) and censoring when the countdown
  never completes by the cap (censored != 0 error), from both the generator's
  guided trace and each evaluator's teacher-forced trace
  (``summarize_rollout_trace``);
* ``margin_at_stop`` (logit at the stop frame minus threshold; ``None`` when
  censored) and, for continuity, ``end_margin`` at step ``T`` (with the legacy
  ``broken_at_end`` criterion reported beside, never gating);
* flow/EOS losses under every evaluator on the extended hybrid, in particular
  **Lp**: the parent (W2) flow loss, reported as growth ``deltaLp = Lp(delta) -
  Lp(GT)`` against the same evaluator's teacher-forced GT baseline (means over
  frames of different length than the baseline -- see Limits);
* hidden-norm proxies during generation: guided-``z`` norm and ``x_lat`` input
  norm per step, summarised as free-segment (extension included) minus
  teacher-forced segment growth (``segment_growth``).  **No attention cursor is
  recorded** (that needs the ``activation_capture.py`` SDPA wrap).

Reading (``classify_rollout`` on stop-time errors; exact rule)
-------------------------------------------------------------
A cell FAILS iff its stop-time error is **censored** (None), **premature**
(< 0), or **late beyond tolerance** (> ``--stop-tolerance-frames``, default 20,
a stated uncalibrated constant, summary/classifier-only).  Reading the
child-on-own-rollout failure sequence over increasing ``delta``:

* child stop-time fails teacher-forced on GT (baseline) -> ``BASELINE_TF_FAILURE``;
* **zero-horizon falsifier**: child fails on own rollout at ``delta=1`` AND both
  dual nulls stop near T at delta=1 (own errors within [0, tolerance], not
  censored) -> ``ZERO_HORIZON_FAILURE_AT_DELTA1``.  If a null also fails at
  delta=1 the label is ``SHARED_HORIZON_EFFECT`` with the near-clean-null
  harness sanity flagged failed (suspect the construction, do not read the
  child) -- this is the harness check replacing v1's delta=1 cleanliness hope;
* first failure at an observed ``delta <= 5`` (and no null failure there) ->
  ``EARLY_FAILURE_BY_5`` (second falsifier);
* clean through delta=5, first failure later, both nulls clean at that delta ->
  ``HORIZON_DEPENDENT_CHILD_SPECIFIC`` (onset-vs-5 unresolved between observed
  deltas on the default grid -- add ``5`` via ``--deltas``);
* a null also fails at the first child-failure delta -> ``SHARED_HORIZON_EFFECT``;
* no failure anywhere -> ``NO_ROLLOUT_FAILURE``; non-monotone after a late first
  failure, or a grid with no delta <= 5 -> ``INCONCLUSIVE``.
``deltaLp`` growth is reported beside every label and gates nothing.

Serving-loop semantics this mirrors (read in source 2026-12-16)
----------------------------------------------------------------
Pinned evaluator ``~/upb-runtime/pinned/eval_e1108354_upbn_16ceef2/eval_upb_native.py``
on both dgx and dgx2 (sha256 ``e1108354...``, verified identical 2026-12-16),
``generate`` lines 216-285; identical logic in this repo's
``scripts/eval_upb_native.py:326-397`` and in the ``cfg_tomography.py`` loop
(:248-440), whose teacher/free hybrid feeding this loop follows:

* Prefix rows: conditional ``[bos_before_voice, v_emb(voice), t_emb(text)]`` and,
  when ``cfg != 1.0``, unconditional ``[bos_before_voice]`` alone; right-aligned
  with pad state (pinned :236-249).  Step 0 consumes the prefix plus ``bos``.
* Per step: backbone -> ``out_norm``/``z_proj`` -> last position ``z_all``; guided
  blend ``z = z_uncond + cfg*(z_cond - z_uncond)`` (:262); flow decode
  ``decode(partial(flow_net, z), noise, n_steps)`` with
  ``noise = sqrt(temp) * randn(1, ldim)`` (:263-264); EOS logit
  ``out_eos(z_guided)`` (:265); strict ``eos_val > eos_threshold`` arms the
  countdown (:267-275; at the default countdown 1 the breaking step's latent is
  discarded).  Steps ``0..T`` are forced (end-anchored readout; a countdown
  completing at/before T yields hybrid length T); beyond T the loop breaks when
  ``countdown_stop_frame`` completes (breaking latent discarded, hybrid length
  == stop frame) or at step ``T+extra_frames`` (censored, hybrid length
  ``T+extra_frames``).
* Noise pairing (unchanged from v1; deliberate deviation from serving's single
  global seed :228): each generated frame ``j`` (including extension frames
  ``>= T``) draws from its own ``torch.Generator`` seeded by
  ``paired_noise_seed(base, filename, j)`` -- independent of generator,
  evaluator and ``delta``.  Teacher-forced steps draw no noise.  Caveat: pairing
  controls the initial noise only; histories diverge once frames differ.
* Teacher-forced evaluator readout mirrors ``cross_trajectory_audit.py``:
  ``native_loss3`` flow/EOS losses (objective3.py:102-159) plus a second
  ``_backbone_z``/``_eos_loss`` pass (objective3.py:85-99) with
  ``train.assemble`` (train.py:204-228) on the collated batch, batch=1, dropout 0,
  seeded eval with RNG snapshot/restore, now over the extended hybrid.  The
  per-record flow-loss seed ``flow_loss_seed(eval_seed, filename, generator,
  delta)`` excludes the evaluator, so Lp losses are noise-paired.
* Encoding mirrors ``cfg_tomography.py:297-313`` / ``cross_trajectory_audit.py``
  (mono -> ``convert_audio`` -> ``encode_to_latent``, whole file, fail closed
  beyond ``--max-seconds``); GT/prompt latents encoded once and reused.
  Model/encoder construction mirrors ``split_loss_eval._run_gpu``.

CLI
---
  prefix_rollout.py --child CHILD.pt --null-w2 W2.pt --null-ctrl2000 CTRL2000.pt \
      --panel PANEL.jsonl --out OUT.json --model-dir MD --pocket-root PR \
      [--weights ema] [--device cuda] [--deltas 1,3,8,20,T] [--cfg 2.0] \
      [--temp 0.3] [--n-steps 1] [--noise-seed 11] [--extra-frames 90] \
      [--eos-countdown 1] [--stop-tolerance-frames 20] [--eos-threshold -1.0] \
      [--margin 0.0] [--fbm 4] [--eos-weight 0.1] [--eval-seed 424242] \
      [--max-seconds 20.0] [--prompt-seconds 5.0] [--max-items N]

Panel rows need non-empty ``filename`` (unique), ``audio``, ``ipa``, ``language``,
``prompt_audio`` (as written).  ``--weights`` defaults to ``ema``.  All three
checkpoints must be distinct files.

Outputs / resume (schema v2)
----------------------------
Report schema ``upb-prefix-rollout/2``, refused if ``--out`` exists.  Sidecar
records (incremental JSONL, flush+fsync) MUST carry
``record_schema="upb-prefix-rollout-record/2"``: **schema-v1 sidecars
(traces truncated at T) are refused fail-closed** -- start a fresh ``--out``.
Kinds: ``baseline`` (generator ``GT``, delta 0, trace length T+1) and
``rollout`` (traces length ``hybrid_frames+1``; ``hybrid_frames``, ``extra_frames``,
``eos_countdown``, ``eos_threshold``, ``rollout_stop_frame``,
``rollout_censored``; the recorded generator stop frame is recomputed from the
stored guided trace in validation and must match).  The config fingerprint now
includes ``eos_threshold``/``eos_countdown``/``extra_frames`` (they determine
generation) but not ``stop_tolerance``/``margin`` (summary-only, recomputed from
stored traces).  Resume skips completed (item, generator, evaluator, delta)
records matching plans+fingerprint; torn final line dropped; anything else
fails closed.  ``delta=0`` baseline and paired-noise design are unchanged from v1.

Status: v1's forced-to-T loop ran as a 2-item dgx smoke (finding above); the v2
extended loop is SMOKE_UNVERIFIED.  Release as ONE 2-item entry first and read
the sidecar (exit 0 is not a pass).  Coordinator smoke (substitute paths; pick
one capped and one uncapped item):

  head -n 2 PANEL.jsonl > /tmp/rollout_smoke2.jsonl
  python3 experiments/prosody/prefix_rollout.py \
      --child CHILD.ckpt --null-w2 W2.ckpt --null-ctrl2000 CTRL2000.ckpt \
      --panel /tmp/rollout_smoke2.jsonl \
      --model-dir MODEL_DIR --pocket-root POCKET_ROOT \
      --out /tmp/rollout_smoke2_v2.json

Read ``/tmp/rollout_smoke2_v2.items.jsonl`` before interpreting anything: every
rollout record must carry ``hybrid_frames >= T`` traces with a recomputation-
consistent ``rollout_stop_frame`` (or censored at ``T+extra_frames``), baseline
records for all three evaluators must stop at T, and the harness check is now
stop-time based: **W2/CTRL delta=1 own-rollout stop errors must be near T**
(within tolerance, not censored).  A null censored/premature/late at delta=1
means the extended construction -- not the child -- is suspect: stop and
revisit before reading labels.

Limits
------
* TF/free-running mismatch by construction (GT prefix is real speech, not the
  model's own beginning); ``delta=T`` is closest to a true run but still
  end-anchored at T before extension.
* Generation now stops on the GUIDED EOS countdown, so the recorded generator
  stop is a serving stop; evaluator stop-times are teacher-forced conditional
  logits on the extended hybrid (the primary audit's saturation caveat applies
  to the discrete failure labels -- read stop errors/margins/DeltaLp beside them).
* ``deltaLp`` compares per-frame mean flow loss over hybrids of different
  lengths (extension frames included) against the T-frame GT baseline.
* Paired noise pairs only the initial per-frame noise (see above); with
  ``n_steps > 1`` internal sampler RNG is unpaired (SMOKE_UNVERIFIED).
* Norm growth: free segment includes extension; at ``delta=T`` there is no TF
  reference (growth ``None``).  No attention cursor is captured.
* ``--stop-tolerance-frames`` (20) and ``--margin`` are stated, uncalibrated
  constants; quote them with any label.  Language must be known to every
  encoder (``unknown_language="error"``), no silent fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path

SCHEMA = "upb-prefix-rollout/2"
RECORD_SCHEMA = "upb-prefix-rollout-record/2"
GPU_PATH_STATUS = "SMOKE_UNVERIFIED"
DEFAULT_EXTRA_FRAMES = 90
DEFAULT_EOS_COUNTDOWN = 1
DEFAULT_STOP_TOLERANCE_FRAMES = 20

MODELS = ("child", "w2", "ctrl2000")
NULL_MODELS = ("w2", "ctrl2000")
PARENT_MODEL = "w2"
GENERATOR_GT = "GT"

DEFAULT_DELTAS = ("1", "3", "8", "20", "T")
DEFAULT_EOS_THRESHOLD = -1.0
DEFAULT_MARGIN = 0.0
EARLY_HORIZON = 5
ZERO_HORIZON_DELTA = 1

LABEL_BASELINE = "BASELINE_TF_FAILURE"
LABEL_ZERO = "ZERO_HORIZON_FAILURE_AT_DELTA1"
LABEL_EARLY = "EARLY_FAILURE_BY_5"
LABEL_HORIZON = "HORIZON_DEPENDENT_CHILD_SPECIFIC"
LABEL_SHARED = "SHARED_HORIZON_EFFECT"
LABEL_NONE = "NO_ROLLOUT_FAILURE"
LABEL_INCONCLUSIVE = "INCONCLUSIVE"
ALL_LABELS = (LABEL_BASELINE, LABEL_ZERO, LABEL_EARLY, LABEL_HORIZON,
              LABEL_SHARED, LABEL_NONE, LABEL_INCONCLUSIVE)

READING_TABLE = {
    LABEL_BASELINE: "child stop-time fails teacher-forced on GT itself (baseline: "
                    "premature or censored): cross-trajectory A-cell; no rollout "
                    "reading is attributable",
    LABEL_ZERO: "child stop-time already fails on own rollout at delta=1 "
                "(censored, premature, or late beyond tolerance) while both dual "
                "nulls stop near T at delta=1 (section 26.1 falsifier 1: "
                "zero-horizon failure is not horizon accumulation)",
    LABEL_EARLY: "child first stop-time failure at an observed delta <= 5 with "
                 "no null failure at that delta (section 26.1 falsifier 2: "
                 "failure already at a 5-frame horizon)",
    LABEL_HORIZON: "child stop-time clean through delta=5, first failure later, "
                   "both dual nulls clean on own rollouts (and child clean on "
                   "null rollouts) at that delta -> child-specific horizon dependence",
    LABEL_SHARED: "child fails but a dual null also fails at that delta (own "
                  "rollout, or child evaluator on a null rollout) -> shared "
                  "horizon/procedure effect, not child-specific; at delta=1 this "
                  "also means the near-clean-null harness sanity failed",
    LABEL_NONE: "child stop-time clean on own rollouts at every observed delta",
    LABEL_INCONCLUSIVE: "non-monotone child-own failure sequence after a late "
                        "first failure, or the delta grid cannot support the reading",
}

_INT_TOKEN_RE = re.compile(r"^\d+$")


def _load_sibling_module(module_name: str, filename: str):
    """Load a sibling pure module by file path.  Returns None if unavailable;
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


def _load_split_loss_eval():
    return _load_sibling_module("upb_split_loss_eval_for_prefix_rollout", "split_loss_eval.py")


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


def _positive_int(value, what: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{what} must be {'a non-negative' if allow_zero else 'a positive'} int, got {value!r}")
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


def _trace_values(trace, what: str) -> list[float]:
    if isinstance(trace, (str, bytes, Mapping)) or trace is None:
        raise ValueError(f"{what} must be a sequence of numbers, got {type(trace).__name__}")
    try:
        return [_finite_number(v, f"{what}[{i}]") for i, v in enumerate(trace)]
    except TypeError as exc:
        raise ValueError(f"{what} must be a sequence of numbers: {exc}") from exc


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj) -> None:
    """Atomic JSON write; ``allow_nan=False`` fails closed on non-standard JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)


def first_crossing(trace, thr: float = DEFAULT_EOS_THRESHOLD) -> int | None:
    """First index whose value is strictly above ``thr`` (the serving test), or None."""
    threshold = _finite_number(thr, "eos threshold")
    for i, v in enumerate(_trace_values(trace, "trace")):
        if v > threshold:
            return int(i)
    return None


# --------------------------------------------------------------------------
# Rollout schedule planning (pure): end-anchored deltas
# --------------------------------------------------------------------------

def parse_deltas(spec) -> tuple[str, ...]:
    """Parse a ``--deltas`` value ("1,3,8,20,T" or a sequence) into canonical
    tokens.  ``T`` (full length) is the only non-integer token; integers are
    normalised (``"03"`` -> ``"3"``).  Empty/duplicate/unknown tokens fail closed."""
    if isinstance(spec, (list, tuple)):
        raw = [str(x).strip() for x in spec]
    elif isinstance(spec, str):
        raw = [x.strip() for x in spec.split(",")]
    else:
        raise ValueError(f"deltas must be a comma string or a sequence, got {type(spec).__name__}")
    tokens = [t for t in raw if t != ""]
    if not tokens:
        raise ValueError("no deltas given")
    out: list[str] = []
    for t in tokens:
        if t == "T":
            out.append("T")
        elif _INT_TOKEN_RE.fullmatch(t):
            out.append(str(int(t)))
        else:
            raise ValueError(f"unknown delta token {t!r} (expected a non-negative integer or 'T')")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate delta tokens in {out}")
    return tuple(out)


def resolve_delta(token, n_frames: int) -> dict:
    """Resolve one delta token against an item's frame count ``T`` (pure).

    ``"T"`` -> ``delta_eff=T`` (``is_full=True``).  An integer ``delta > T``
    clamps to ``T`` with ``clamped=True`` (never silently: the flag is recorded
    per record).  ``delta=0`` is the pure teacher-forced baseline (allowed here;
    the default schedule does not request it as a rollout)."""
    t = _positive_int(n_frames, "n_frames")
    tok = str(token).strip()
    if tok == "T":
        return {"requested": "T", "delta_eff": t, "clamped": False, "is_full": True}
    if not _INT_TOKEN_RE.fullmatch(tok):
        raise ValueError(f"unknown delta token {token!r} (expected a non-negative integer or 'T')")
    d = int(tok)
    if d > t:
        return {"requested": str(d), "delta_eff": t, "clamped": True, "is_full": True}
    return {"requested": str(d), "delta_eff": d, "clamped": False, "is_full": d == t}


def plan_schedule(n_frames: int, deltas) -> list[dict]:
    """End-anchored rollout schedule for one item (pure): one entry per distinct
    ``delta_eff``, sorted ascending.  Tokens resolving to the same effective delta
    (e.g. ``20`` clamped and ``T`` when ``T<=20``) merge into one entry whose
    ``requested`` lists every token.  Entry: ``{requested (list), delta_eff,
    clamped, is_full, tf_frames, free_frame_start, free_frames, terminal_step,
    n_steps}`` where ``free_frames = [T-delta, ..., T-1]`` are the generated
    frame indices and step ``T`` (consuming the last frame) is the terminal
    EOS-positive step."""
    t = _positive_int(n_frames, "n_frames")
    tokens = parse_deltas(deltas)
    by_eff: dict[int, dict] = {}
    for tok in tokens:
        r = resolve_delta(tok, t)
        eff = r["delta_eff"]
        entry = by_eff.get(eff)
        if entry is None:
            entry = {
                "requested": [],
                "delta_eff": eff,
                "clamped": False,
                "is_full": False,
                "tf_frames": t - eff,
                "free_frame_start": t - eff,
                "free_frames": list(range(t - eff, t)),
                "terminal_step": t,
                "n_steps": t + 1,
            }
            by_eff[eff] = entry
        if r["requested"] not in entry["requested"]:
            entry["requested"].append(r["requested"])
        entry["clamped"] = bool(entry["clamped"] or r["clamped"])
        entry["is_full"] = bool(entry["is_full"] or r["is_full"])
    return [by_eff[k] for k in sorted(by_eff)]


# --------------------------------------------------------------------------
# Paired-noise + flow-loss seeds (pure)
# --------------------------------------------------------------------------

def _hash_seed(blob: str) -> int:
    return int.from_bytes(hashlib.sha256(blob.encode("utf-8")).digest()[:8], "big") % (2 ** 63)


def paired_noise_seed(base_seed, filename: str, frame_index: int, *, stream: str = "flow") -> int:
    """Deterministic per-frame noise seed (pure).  Depends on
    (base_seed, filename, absolute frame_index, stream) -- deliberately *not* on
    generator, evaluator or delta -- so the same absolute frame draws the same
    initial noise in every rollout of every checkpoint (paired noise).  Result
    is in ``[0, 2**63)``, suitable for ``torch.Generator.manual_seed``."""
    base = _seed_int(base_seed, "base_seed")
    fn = _nonempty_str(filename)
    if fn is None:
        raise ValueError("filename must be a non-empty string")
    j = _positive_int(frame_index, "frame_index", allow_zero=True)
    st = _nonempty_str(stream)
    if st is None:
        raise ValueError("stream must be a non-empty string")
    return _hash_seed(f"upb-prefix-rollout-noise\0{base}\0{fn}\0{j}\0{st}")


def flow_loss_seed(eval_seed, filename: str, generator: str, delta_eff: int) -> int:
    """Per-record flow-loss seed (pure), mirroring ``cross_trajectory_audit``:
    depends on (eval_seed, filename, generator, delta) but not the evaluator, so
    all evaluators' flow losses on the same hybrid (in particular Lp) are paired."""
    base = _seed_int(eval_seed, "eval_seed")
    fn = _nonempty_str(filename)
    if fn is None:
        raise ValueError("filename must be a non-empty string")
    gen = _nonempty_str(generator)
    if gen is None:
        raise ValueError("generator must be a non-empty string")
    d = _positive_int(delta_eff, "delta_eff", allow_zero=True)
    return _hash_seed(f"upb-prefix-rollout-flow\0{base}\0{fn}\0{gen}\0{d}") + 0  # in [0, 2**63)


# --------------------------------------------------------------------------
# Trace summaries + growth statistics (pure)
# --------------------------------------------------------------------------

def countdown_stop_frame(trace, thr: float = DEFAULT_EOS_THRESHOLD,
                         eos_countdown: int = DEFAULT_EOS_COUNTDOWN) -> int | None:
    """Primary breaking frame under the pinned countdown semantics (pure;
    ``cfg_tomography.countdown_stop_frame``): a value strictly above ``thr``
    arms ``countdown`` once, every following frame (crossing or not) decrements
    it, and the frame bringing it to 0 is the breaking frame.  ``None`` when
    the countdown never completes within the trace.  At countdown 1 this is
    exactly ``first_crossing``."""
    threshold = _finite_number(thr, "eos threshold")
    cd = _positive_int(eos_countdown, "eos_countdown")
    countdown = -1
    for i, v in enumerate(_trace_values(trace, "trace")):
        if v > threshold and countdown < 0:
            countdown = cd
        if countdown > 0:
            countdown -= 1
        if countdown == 0:
            return int(i)
    return None


def summarize_rollout_trace(trace, *, n_frames: int, free_start: int,
                            hybrid_frames: int | None = None,
                            eos_threshold: float = DEFAULT_EOS_THRESHOLD,
                            margin: float = DEFAULT_MARGIN,
                            eos_countdown: int = DEFAULT_EOS_COUNTDOWN,
                            stop_tolerance: int = DEFAULT_STOP_TOLERANCE_FRAMES) -> dict:
    """Summarise one EOS trace over an EXTENDED hybrid (schema v2).  The trace
    has ``hybrid_frames + 1`` logits (steps ``0..hybrid_frames``; step ``i``
    consumes frame ``i-1``); ``n_frames=T`` is the true GT end the stop-time
    error is measured against; ``free_start=T-delta`` (steps ``<= free_start``
    still consume GT history).  ``hybrid_frames`` defaults to ``len(trace)-1``
    and must be ``>= T``.

    Primary statistic -- STOP-TIME (v1's EOS-at-end saturates by construction on
    a generated final frame, smoke 2026-12-16): ``stop_frame`` =
    ``countdown_stop_frame`` (serving countdown), ``stop_time_error =
    stop_frame - T`` (negative premature, 0 at T, positive late), censored
    (``None`` + ``stop_time_error_censored``) when the countdown never completes
    by the cap.  ``broken`` (the classifier's failure) := censored OR premature
    (error < 0) OR late beyond ``stop_tolerance`` frames.  Continuity fields are
    kept: ``logit_at_end``/``end_margin`` at step T, plus ``margin_at_stop``.
    ``broken_at_end`` is the legacy v1 criterion (no above-threshold+margin
    logit at T, or a crossing before T), reported for comparison only and never
    gating the label.  At countdown 1, ``stop_frame == first_crossing_frame``."""
    t = _positive_int(n_frames, "n_frames")
    fs = _positive_int(free_start, "free_start", allow_zero=True)
    if fs > t:
        raise ValueError(f"free_start {fs} exceeds n_frames {t}")
    thr = _finite_number(eos_threshold, "eos_threshold")
    marg = _finite_number(margin, "margin")
    if marg < 0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    cd = _positive_int(eos_countdown, "eos_countdown")
    tol = _positive_int(stop_tolerance, "stop_tolerance", allow_zero=True)
    values = _trace_values(trace, "trace")
    hybrid = (len(values) - 1) if hybrid_frames is None else _positive_int(hybrid_frames, "hybrid_frames", allow_zero=True)
    if hybrid < t:
        raise ValueError(f"hybrid_frames {hybrid} < n_frames {t} (the hybrid extends the GT trajectory, never shortens it)")
    if len(values) != hybrid + 1:
        raise ValueError(f"trace length {len(values)} does not match hybrid_frames+1={hybrid + 1}")
    logit_at_end = values[t]
    fc = first_crossing(values, thr)
    stop = countdown_stop_frame(values, thr, cd)
    err = (stop - t) if stop is not None else None
    at_end_clean = logit_at_end > thr + marg
    crossing_before_end = fc is not None and fc < t
    if fc is None:
        region = None
    elif fc == t:
        region = "at_end"
    elif fc <= fs:
        region = "tf_prefix"
    elif fc < t:
        region = "free_history"
    else:
        region = "extension"
    censored = stop is None
    premature = err is not None and err < 0
    late = err is not None and err > tol
    broken = bool(censored or premature or late)
    reasons: list[str] = []
    if censored:
        reasons.append("stop_censored_at_cap")
    if premature:
        reasons.append("premature_stop_before_T")
    if late:
        reasons.append("late_stop_beyond_tolerance")
    return {
        "n_frames": t,
        "hybrid_frames": hybrid,
        "free_start": fs,
        "trace_len": len(values),
        "end_index": t,
        "logit_at_end": logit_at_end,
        "end_margin": logit_at_end - thr,
        "eos_at_end_clean": bool(at_end_clean),
        "logit_at_stop": values[stop] if stop is not None else None,
        "margin_at_stop": (values[stop] - thr) if stop is not None else None,
        "first_crossing_frame": fc,
        "stop_frame": stop,
        "stop_time_error": err,
        "stop_time_error_censored": bool(censored),
        "premature_stop": bool(premature),
        "late_stop": bool(late),
        "crossing_before_end": bool(crossing_before_end),
        "crossing_at_end": bool(fc is not None and fc == t),
        "any_crossing_at_or_before_end": bool(fc is not None and fc <= t),
        "crossing_region": region,
        "broken": broken,
        "clean": bool(not broken),
        "broken_at_end": bool(not at_end_clean or crossing_before_end),
        "broken_reasons": reasons,
        "eos_threshold": thr,
        "margin": marg,
        "eos_countdown": cd,
        "stop_tolerance": tol,
    }


def segment_growth(values, *, n_frames: int, delta_eff: int) -> dict:
    """Free-segment vs teacher-forced-segment growth of a per-step trace
    (``z`` norm, ``x_lat`` norm, or a cursor trace) over an EXTENDED trace
    (schema v2: ``len(values) >= T+1``): mean over steps consuming generated
    history (``free_start+1 .. end``, extension included) minus mean over steps
    consuming GT history (``0 .. free_start``).  ``growth`` is ``None`` when
    either segment is empty (``delta=0`` has no free segment in the forced part
    but may have extension steps -- those count as free; ``delta>=T`` has no TF
    reference beyond the ``bos`` step).  ``terminal`` is the value at step T
    (continuity); ``last`` is the final recorded step.  Pure."""
    t = _positive_int(n_frames, "n_frames")
    d = _positive_int(delta_eff, "delta_eff", allow_zero=True)
    if d > t:
        raise ValueError(f"delta_eff {d} exceeds n_frames {t}")
    vals = _trace_values(values, "values")
    if len(vals) < t + 1:
        raise ValueError(f"values length {len(vals)} does not match at least n_frames+1={t + 1}")
    fs = t - d
    tf_vals = vals[: fs + 1]
    free_vals = vals[fs + 1:]
    tf_mean = (sum(tf_vals) / len(tf_vals)) if (tf_vals and d < t) else None
    free_mean = (sum(free_vals) / len(free_vals)) if free_vals else None
    growth = (free_mean - tf_mean) if (tf_mean is not None and free_mean is not None) else None
    return {
        "mean_tf": tf_mean,
        "mean_free": free_mean,
        "growth": growth,
        "terminal": vals[t],
        "last": vals[-1],
        "n_tf_steps": len(tf_vals),
        "n_free_steps": len(free_vals),
    }


def delta_lp_curve(baseline_lp, lp_by_delta) -> dict:
    """``{delta_eff: Lp(delta) - Lp_baseline}`` (pure).  ``lp_by_delta`` keys must
    be non-negative ints; values and the baseline must be finite."""
    base = _finite_number(baseline_lp, "baseline Lp")
    if not isinstance(lp_by_delta, Mapping) or not lp_by_delta:
        raise ValueError("lp_by_delta must be a non-empty object keyed by delta_eff")
    out: dict[int, float] = {}
    for k in sorted(lp_by_delta, key=lambda x: str(x)):
        d = _positive_int(k, "delta_eff", allow_zero=True) if not isinstance(k, str) else _positive_int(int(k), "delta_eff", allow_zero=True)
        out[d] = _finite_number(lp_by_delta[k], f"Lp(delta={k})") - base
    return out


# --------------------------------------------------------------------------
# Panel loading / item plans (pure)
# --------------------------------------------------------------------------

def load_panel_rows(path) -> list[dict]:
    """Load a panel JSONL (blank lines skipped).  Malformed JSON, a non-object
    row, or a missing/blank/duplicate ``filename`` fails closed (alignment is by
    filename, as in ``cross_trajectory_audit.load_panel_rows``)."""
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


def build_item_manifest(panel_rows, deltas) -> list[dict]:
    """One entry per panel row (sorted by filename):
    ``{filename, language, deltas (tokens), row}``.  Rows must carry non-empty
    ``filename``/``audio``/``ipa``/``language``/``prompt_audio``; duplicates and
    missing fields fail closed naming the row."""
    tokens = parse_deltas(deltas)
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
        for field in ("audio", "ipa", "language", "prompt_audio"):
            if _nonempty_str(row.get(field)) is None:
                raise ValueError(f"panel row {i} ({fn!r}) has no non-empty {field!r}")
        entries.append({"filename": fn, "language": _nonempty_str(row.get("language")),
                        "deltas": tokens, "row": dict(row)})
    entries.sort(key=lambda e: e["filename"])
    if not entries:
        raise ValueError("empty item manifest: no panel rows")
    return entries


def build_item_plan(entry, n_frames: int, deltas) -> dict:
    """Per-item plan once the GT frame count ``T`` is known (pure):
    ``{filename, language, n_frames, schedule, baseline_delta_eff: 0}``."""
    t = _positive_int(n_frames, "n_frames")
    return {
        "filename": str(entry["filename"]),
        "language": entry.get("language"),
        "n_frames": t,
        "schedule": plan_schedule(t, deltas),
        "baseline_delta_eff": 0,
    }


def expected_record_keys(plan) -> list[tuple]:
    """All (filename, generator, evaluator, delta_eff) keys one item plan requires:
    baseline (``GT`` generator, delta 0) for every evaluator, plus every
    (generator, evaluator, scheduled delta) rollout.  Pure."""
    fn = str(plan["filename"])
    keys = [(fn, GENERATOR_GT, e, 0) for e in MODELS]
    for sched in plan["schedule"]:
        eff = int(sched["delta_eff"])
        for g in MODELS:
            for e in MODELS:
                keys.append((fn, g, e, eff))
    return keys


def record_key(rec) -> tuple:
    return (str(rec["filename"]), str(rec["generator"]), str(rec["evaluator"]),
            _positive_int(rec["delta_eff"], "delta_eff", allow_zero=True))


# --------------------------------------------------------------------------
# F4 reading classifier (pure)
# --------------------------------------------------------------------------

def _validate_stop_error_map(stop_errors, stop_tolerance) -> tuple[dict, list[int]]:
    """Validate ``{generator: {evaluator: {delta_eff: int | None}}}`` (None =
    censored).  One shared delta grid (>= 1) across all cells; fail closed."""
    tol = _positive_int(stop_tolerance, "stop_tolerance", allow_zero=True)
    if not isinstance(stop_errors, Mapping):
        raise ValueError(f"stop-error map must be an object, got {type(stop_errors).__name__}")
    unknown_g = sorted(set(stop_errors) - set(MODELS))
    if unknown_g:
        raise ValueError(f"unknown generator(s) {unknown_g}; expected {sorted(MODELS)}")
    out: dict[str, dict[str, dict[int, int | None]]] = {}
    delta_sets = []
    for g in MODELS:
        per_g = stop_errors.get(g)
        if not isinstance(per_g, Mapping):
            raise ValueError(f"stop_errors[{g!r}] is missing or not an object")
        unknown_e = sorted(set(per_g) - set(MODELS))
        if unknown_e:
            raise ValueError(f"unknown evaluator(s) {unknown_e} for generator {g!r}; expected {sorted(MODELS)}")
        out[g] = {}
        for e in MODELS:
            per = per_g.get(e)
            if not isinstance(per, Mapping) or not per:
                raise ValueError(f"stop_errors[{g!r}][{e!r}] is missing or empty")
            row: dict[int, int | None] = {}
            for k, v in per.items():
                d = _positive_int(k, "delta_eff") if isinstance(k, int) and not isinstance(k, bool) \
                    else _positive_int(int(str(k)), "delta_eff")
                if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
                    raise ValueError(f"stop_errors[{g!r}][{e!r}][{k!r}] must be an int stop-time error or None (censored), got {v!r}")
                if d in row:
                    raise ValueError(f"duplicate delta_eff {d} in stop_errors[{g!r}][{e!r}]")
                row[d] = v
            out[g][e] = row
            delta_sets.append(frozenset(row))
    first = delta_sets[0]
    if any(s_ != first for s_ in delta_sets):
        raise ValueError("stop-error delta sets disagree across (generator, evaluator) cells; "
                         "the reading needs one shared end-anchored delta grid per item")
    return out, sorted(first)


def _stop_failure(err, tol: int) -> bool:
    """Stop-time failure of one cell: censored (None), premature (< 0), or late
    beyond tolerance (> tol).  Pure."""
    return err is None or err < 0 or err > tol


def _failure_kind(err, tol: int) -> str | None:
    if err is None:
        return "censored"
    if err < 0:
        return "premature"
    if err > tol:
        return "late"
    return None


def _validate_baseline_stop_errors(baseline_stop_errors) -> dict | None:
    if baseline_stop_errors is None:
        return None
    if not isinstance(baseline_stop_errors, Mapping):
        raise ValueError("baseline_stop_errors must be an object per evaluator or None")
    unknown = sorted(set(baseline_stop_errors) - set(MODELS))
    if unknown:
        raise ValueError(f"unknown evaluator(s) {unknown} in baseline_stop_errors; expected {sorted(MODELS)}")
    out = {}
    for e in MODELS:
        if e not in baseline_stop_errors:
            raise ValueError(f"baseline_stop_errors has no {e!r} cell")
        v = baseline_stop_errors[e]
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError(f"baseline_stop_errors[{e!r}] must be an int or None (censored), got {v!r}")
        out[e] = v
    return out


def classify_rollout(stop_errors, *, baseline_stop_errors=None, delta_lp=None,
                     stop_tolerance: int = DEFAULT_STOP_TOLERANCE_FRAMES) -> dict:
    """The F4 prefix-rollout reading on STOP-TIME errors (pure; docstring table).

    ``stop_errors`` is ``{generator: {evaluator: {delta_eff: int | None}}}`` over
    MODELS x MODELS on one shared delta grid (``delta_eff >= 1``; the GT baseline
    belongs in ``baseline_stop_errors`` = ``{evaluator: int | None}``).  A cell
    FAILS iff its error is censored (None: countdown never completed by the
    cap), premature (< 0), or late beyond ``stop_tolerance`` -- the exact rule,
    applied uniformly.  ``delta_lp`` optionally supplies
    ``{generator: {delta_eff: growth}}`` reported beside the label at the first
    child failure delta (evidence only, never a gate).

    Zero-horizon falsifier (redefined for stop-time, schema v2): the child fails
    on its own rollout at delta=1 (censored / premature / late) WHILE both dual
    nulls stop near T at delta=1 (own-rollout errors within [0, tolerance], not
    censored).  If a null also fails at delta=1 the label is
    ``SHARED_HORIZON_EFFECT`` and the near-clean-null harness sanity is flagged
    failed -- the construction, not the child, is suspect.  Returns
    ``{"label", "reasons", "flags", "derived"}``."""
    tol = _positive_int(stop_tolerance, "stop_tolerance", allow_zero=True)
    b, deltas = _validate_stop_error_map(stop_errors, tol)
    base = _validate_baseline_stop_errors(baseline_stop_errors)

    def fails(g, e, d):
        return _stop_failure(b[g][e][d], tol)

    child_seq = [fails("child", "child", d) for d in deltas]
    nonmonotone = any(child_seq[i] and not child_seq[j]
                      for i in range(len(deltas)) for j in range(i + 1, len(deltas)))
    first_fail_idx = next((i for i, v in enumerate(child_seq) if v), None)
    first_fail = deltas[first_fail_idx] if first_fail_idx is not None else None
    prev_delta = deltas[first_fail_idx - 1] if (first_fail_idx or 0) > 0 else None
    first_kind = _failure_kind(b["child"]["child"][first_fail], tol) if first_fail is not None else None

    if first_fail is None:
        onset_vs_5 = None
    elif first_fail <= EARLY_HORIZON:
        onset_vs_5 = "at_or_before_5"
    elif prev_delta is not None and prev_delta < EARLY_HORIZON:
        onset_vs_5 = f"unresolved_between_{prev_delta}_and_{first_fail}"
    elif prev_delta is not None and prev_delta >= EARLY_HORIZON:
        onset_vs_5 = "after_5"
    else:
        onset_vs_5 = "unobserved_at_or_before_5"

    nulls_near_clean_d1 = None
    if ZERO_HORIZON_DELTA in deltas:
        nulls_near_clean_d1 = bool(not fails("w2", "w2", ZERO_HORIZON_DELTA)
                                   and not fails("ctrl2000", "ctrl2000", ZERO_HORIZON_DELTA))
    null_self = None
    child_on_null = None
    parent_on_child = None
    if first_fail is not None:
        null_self = bool(fails("w2", "w2", first_fail) or fails("ctrl2000", "ctrl2000", first_fail))
        child_on_null = bool(fails("w2", "child", first_fail) or fails("ctrl2000", "child", first_fail))
        parent_on_child = bool(fails("child", "w2", first_fail))

    lp_at_first = None
    if delta_lp is not None and first_fail is not None:
        if not isinstance(delta_lp, Mapping):
            raise ValueError("delta_lp must be an object per generator or None")
        lp_at_first = {}
        for g in MODELS:
            per = delta_lp.get(g)
            val = None
            if isinstance(per, Mapping):
                for k in (first_fail, str(first_fail)):
                    if k in per:
                        val = _finite_number(per[k], f"delta_lp[{g!r}][{first_fail}]")
                        break
            lp_at_first[g] = val
        if all(v is None for v in lp_at_first.values()):
            lp_at_first = None

    derived = {
        "child_stop_error_at_baseline": base["child"] if base else None,
        "child_broken_at_baseline": bool(_stop_failure(base["child"], tol)) if base else None,
        "child_first_failure_delta": first_fail,
        "child_first_failure_kind": first_kind,
        "child_own_stop_errors_by_delta": {d: b["child"]["child"][d] for d in deltas},
        "onset_vs_5": onset_vs_5,
        "nulls_near_clean_at_delta1": nulls_near_clean_d1,
        "null_self_failing_at_first_failure": null_self,
        "child_failing_on_null_roll_at_first_failure": child_on_null,
        "parent_failing_on_child_roll_at_first_failure": parent_on_child,
        "nonmonotone_child_own": bool(nonmonotone),
        "observed_deltas": list(deltas),
        "stop_tolerance": tol,
    }
    flags = dict(derived)
    flags["lp_growth_at_first_failure"] = lp_at_first

    reasons: list[str] = []
    if base is not None and _stop_failure(base["child"], tol):
        label = LABEL_BASELINE
        reasons.append(f"child stop-time fails teacher-forced on GT at the baseline "
                       f"(error/baseline={base['child']!r}): the failure precedes any "
                       "rollout, so no horizon reading is attributable (primary-audit A-cell)")
    elif first_fail is not None and first_fail == ZERO_HORIZON_DELTA and nulls_near_clean_d1:
        label = LABEL_ZERO
        reasons.append(f"child stop-time fails on own rollout at delta=1 "
                       f"(kind={first_kind}, error={b['child']['child'][1]!r}) while both "
                       f"dual nulls stop near T at delta=1 (W2 error="
                       f"{b['w2']['w2'][1]!r}, CTRL@2000 error={b['ctrl2000']['ctrl2000'][1]!r}): "
                       "zero-horizon failure (section 26.1 falsifier 1) -- not horizon accumulation")
    elif first_fail is not None and first_fail == ZERO_HORIZON_DELTA:
        label = LABEL_SHARED
        reasons.append("child stop-time fails at delta=1 but the near-clean-null "
                       "harness sanity FAILED at delta=1 (a dual null own-rollout "
                       f"also fails: W2 error={b['w2']['w2'][1]!r}, CTRL@2000 error="
                       f"{b['ctrl2000']['ctrl2000'][1]!r}): shared horizon/procedure "
                       "effect -- suspect the construction, do not read the child")
    elif first_fail is not None and first_fail <= EARLY_HORIZON:
        if null_self or child_on_null:
            label = LABEL_SHARED
            reasons.append(f"child first stop-time failure at delta={first_fail} <= 5 "
                           "but a dual null also fails at that delta: shared effect, "
                           "not the 5-frame falsifier reading")
        else:
            label = LABEL_EARLY
            reasons.append(f"child first stop-time failure on own rollout at delta={first_fail} <= 5 "
                           f"(kind={first_kind}, error={b['child']['child'][first_fail]!r}; "
                           "failure already at a 5-frame horizon, section 26.1 falsifier 2)")
    elif first_fail is None:
        label = LABEL_NONE
        reasons.append("child stop-time clean on own rollouts at every observed delta "
                       f"{deltas}: no rollout failure observed")
    elif first_fail_idx == 0:
        label = LABEL_INCONCLUSIVE
        reasons.append(f"child fails at the smallest observed delta={first_fail} (> 5) "
                       "with no delta<=5 observed: the grid cannot support a "
                       "zero-horizon / early-horizon reading")
    elif nonmonotone:
        label = LABEL_INCONCLUSIVE
        reasons.append(f"child-own failure sequence is non-monotone (first failure at "
                       f"delta={first_fail}, clean again at a larger delta): not a "
                       "horizon onset reading")
    elif null_self or child_on_null:
        label = LABEL_SHARED
        reasons.append(
            f"child first stop-time failure at delta={first_fail} but a dual null also "
            f"fails at that delta (null-self failing={null_self}, child-on-null-roll "
            f"failing={child_on_null}): shared horizon/procedure effect, not "
            "child-specific")
    else:
        label = LABEL_HORIZON
        reasons.append(
            f"child stop-time clean through delta={prev_delta}, first failure at "
            f"delta={first_fail} (kind={first_kind}, error={b['child']['child'][first_fail]!r}) "
            "on own rollout while both dual nulls are clean on their own rollouts "
            "and the child is clean on the nulls' rollouts at that delta: "
            "child-specific horizon dependence"
            + (f" (onset vs the 5-frame falsifier: {onset_vs_5})"
               if onset_vs_5 and onset_vs_5.startswith("unresolved") else ""))
    if nonmonotone and label not in (LABEL_INCONCLUSIVE,):
        reasons.append("note: the child-own stop-time failure sequence is non-monotone "
                       f"over {deltas}; read the per-delta cells, not only the onset label")
    if parent_on_child:
        reasons.append(f"parent (W2) evaluator also stop-time-fails on the child rollout at "
                       f"the first child failure delta={first_fail} "
                       "(parent-OOD flag; cf. primary-audit H4 cell)")
    if lp_at_first is not None:
        reasons.append(f"deltaLp growth at first child failure delta={first_fail}: "
                       f"{lp_at_first} (reported evidence only; no threshold gates the label)")
    return {"label": label, "reasons": reasons, "flags": flags, "derived": derived}


# --------------------------------------------------------------------------
# Combo records, sidecar (incremental JSONL + resume), aggregation (pure)
# --------------------------------------------------------------------------

def _validate_delta_tokens(value, what: str) -> list[str]:
    if isinstance(value, (str, bytes, Mapping)) or value is None:
        raise ValueError(f"{what} must be a non-empty list of delta tokens")
    out = []
    for i, v in enumerate(value):
        tok = str(v).strip()
        if tok != "T" and not _INT_TOKEN_RE.fullmatch(tok):
            raise ValueError(f"{what}[{i}] is not a valid delta token: {v!r}")
        out.append(tok)
    if not out:
        raise ValueError(f"{what} must be a non-empty list of delta tokens")
    return out


def validate_combo_record(rec) -> dict:
    """Validate (and normalise) one sidecar record (schema v2).

    Every record MUST carry ``record_schema == RECORD_SCHEMA`` (``.../2``):
    schema-v1 sidecars (traces truncated at T, no stop-time fields) are refused
    fail-closed -- start a fresh ``--out``; they cannot be resumed or mixed.

    Kinds: ``baseline`` -- ``{filename, generator:"GT", evaluator, delta_eff:0,
    n_frames=T, flow_loss, eos_loss, eos_trace_cond}`` (length T+1, rollout
    fields forbidden); ``rollout`` -- additionally ``delta_requested``,
    ``delta_clamped``, ``is_full``, ``hybrid_frames=L >= T``, ``extra_frames``,
    ``eos_countdown``, ``eos_threshold``, ``rollout_stop_frame`` (int | None),
    ``rollout_censored`` (bool, == stop is None), and traces
    ``eos_trace_cond``/``rollout_eos_trace``/``rollout_z_norm``/
    ``rollout_x_lat_norm`` each of length ``L+1``.  Structural invariants are
    checked and the recorded generator stop frame is recomputed from the stored
    guided trace (countdown semantics) and must match exactly.  Optional
    ``config_fingerprint`` / ``flow_diag`` / ``flow_distill`` ride along."""
    if not isinstance(rec, Mapping):
        raise ValueError(f"combo record must be an object, got {type(rec).__name__}")
    if rec.get("record_schema") != RECORD_SCHEMA:
        raise ValueError(
            f"combo record record_schema must be {RECORD_SCHEMA!r}, got {rec.get('record_schema')!r}: "
            "schema-v1 (EOS-at-end, traces truncated at T) sidecars are refused fail-closed; "
            "start a fresh --out for the stop-time (v2) diagnostic")
    kind = rec.get("kind")
    if kind not in ("baseline", "rollout"):
        raise ValueError(f"combo record kind must be 'baseline' or 'rollout', got {kind!r}")
    fn = _nonempty_str(rec.get("filename"))
    if fn is None:
        raise ValueError("combo record has no non-empty 'filename'")
    gen = rec.get("generator")
    ev = rec.get("evaluator")
    if ev not in MODELS:
        raise ValueError(f"combo record evaluator must be one of {MODELS}, got {ev!r}")
    d = _positive_int(rec.get("delta_eff"), "combo delta_eff", allow_zero=True)
    n = _positive_int(rec.get("n_frames"), f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) n_frames")
    flow = _finite_number(rec.get("flow_loss"), f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) flow_loss")
    eos = _finite_number(rec.get("eos_loss"), f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) eos_loss")
    trace = _trace_values(rec.get("eos_trace_cond"), f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) eos_trace_cond")
    out: dict = {"record_schema": RECORD_SCHEMA, "kind": kind, "filename": fn,
                 "generator": gen, "evaluator": ev, "delta_eff": d, "n_frames": n,
                 "flow_loss": flow, "eos_loss": eos, "eos_trace_cond": trace}
    rollout_fields = ("rollout_eos_trace", "rollout_z_norm", "rollout_x_lat_norm")
    if kind == "baseline":
        if gen != GENERATOR_GT:
            raise ValueError(f"baseline record generator must be {GENERATOR_GT!r}, got {gen!r}")
        if d != 0:
            raise ValueError(f"baseline record delta_eff must be 0, got {d}")
        present = [f for f in rollout_fields if f in rec]
        if present:
            raise ValueError(f"baseline record must not carry rollout traces {present}")
        if len(trace) != n + 1:
            raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) eos_trace_cond length {len(trace)} != n_frames+1={n + 1}")
        out["delta_requested"] = ["0"]
        out["delta_clamped"] = False
        out["is_full"] = False
    else:
        if gen not in MODELS:
            raise ValueError(f"rollout record generator must be one of {MODELS}, got {gen!r}")
        hybrid = _positive_int(rec.get("hybrid_frames"), "combo hybrid_frames", allow_zero=True)
        if hybrid < n:
            raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) hybrid_frames {hybrid} < n_frames {n}")
        extra = _positive_int(rec.get("extra_frames"), "combo extra_frames", allow_zero=True)
        countdown = _positive_int(rec.get("eos_countdown"), "combo eos_countdown")
        thr_used = _finite_number(rec.get("eos_threshold"), "combo eos_threshold")
        if len(trace) != hybrid + 1:
            raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) eos_trace_cond length {len(trace)} != hybrid_frames+1={hybrid + 1}")
        for f in rollout_fields:
            vals = _trace_values(rec.get(f), f"combo rollout {f}")
            if len(vals) != hybrid + 1:
                raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) {f} length {len(vals)} != hybrid_frames+1={hybrid + 1}")
            out[f] = vals
        censored = rec.get("rollout_censored")
        if type(censored) is not bool:
            raise ValueError(f"rollout record rollout_censored must be a boolean, got {censored!r}")
        stop = rec.get("rollout_stop_frame")
        if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int) or stop < 0):
            raise ValueError(f"rollout record rollout_stop_frame must be a non-negative int or None, got {stop!r}")
        if censored != (stop is None):
            raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) rollout_censored={censored} disagrees with rollout_stop_frame={stop!r}")
        if censored and hybrid != n + extra:
            raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) censored hybrid_frames {hybrid} != n_frames+extra_frames {n + extra}")
        if stop is not None:
            if stop > hybrid:
                raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) rollout_stop_frame {stop} > hybrid_frames {hybrid}")
            if stop < n and hybrid != n:
                raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) premature stop_frame {stop} < n_frames {n} requires hybrid_frames == n_frames, got {hybrid}")
            if stop >= n and stop != hybrid:
                raise ValueError(f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) stop_frame {stop} >= n_frames {n} requires stop_frame == hybrid_frames {hybrid}")
        recomputed = countdown_stop_frame(out["rollout_eos_trace"], thr_used, countdown)
        if recomputed != stop:
            raise ValueError(
                f"combo ({fn!r}, {gen!r}, {ev!r}, {d}) rollout_stop_frame {stop!r} does not match "
                f"countdown_stop_frame(rollout_eos_trace) = {recomputed!r} at eos_threshold={thr_used!r}, "
                f"eos_countdown={countdown}; refusing an inconsistent stop-time record")
        out["hybrid_frames"] = hybrid
        out["extra_frames"] = extra
        out["eos_countdown"] = countdown
        out["eos_threshold"] = thr_used
        out["rollout_stop_frame"] = stop
        out["rollout_censored"] = censored
        out["delta_requested"] = _validate_delta_tokens(rec.get("delta_requested"), "delta_requested")
        for flag in ("delta_clamped", "is_full"):
            if type(rec.get(flag)) is not bool:
                raise ValueError(f"rollout record {flag} must be a boolean, got {rec.get(flag)!r}")
            out[flag] = rec[flag]
        out["paired_noise_base_seed"] = _seed_int(rec.get("paired_noise_base_seed"), "paired_noise_base_seed")
        out["flow_loss_seed"] = _seed_int(rec.get("flow_loss_seed"), "flow_loss_seed")
    for opt in ("flow_diag", "flow_distill"):
        if opt in rec:
            out[opt] = None if rec[opt] is None else _finite_number(rec[opt], f"combo {opt}")
    if "config_fingerprint" in rec:
        fp = _nonempty_str(rec.get("config_fingerprint"))
        if fp is None:
            raise ValueError("combo record config_fingerprint must be a non-empty string")
        out["config_fingerprint"] = fp
    return out


def load_combo_records_jsonl(path) -> tuple[list[dict], bool]:
    """Load sidecar records.  Returns ``(records, torn_tail)``: an invalid FINAL
    non-blank line is a torn write from a killed run (dropped, torn_tail=True);
    an invalid line anywhere else fails closed."""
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
    """Rewrite the sidecar working file atomically (drops a torn tail before
    resuming appends).  The final ``--out`` report is never overwritten."""
    import os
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
    import os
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
    """Deterministic fingerprint of the configuration that produced records
    (excludes eos_threshold/margin: summaries are recomputed from stored traces)."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def validate_resume_records(plans, records, *, config_fingerprint_value: str | None = None) -> set:
    """Check loaded sidecar records against the current item plans.  Returns the
    set of completed record keys.  Unknown items, duplicate records, schedule
    mismatches (requested tokens / clamped / is_full / n_frames), or a
    config-fingerprint mismatch/missing value (when required) fail closed."""
    expected: dict[tuple, dict] = {}
    for plan in plans:
        sched_by_eff = {int(s["delta_eff"]): s for s in plan["schedule"]}
        for key in expected_record_keys(plan):
            expected[key] = {"n_frames": int(plan["n_frames"]), "filename": key[0],
                             "delta_eff": key[3], "generator": key[1],
                             "sched": sched_by_eff.get(key[3])}
    done: set = set()
    for rec in records:
        rec = validate_combo_record(rec)
        key = record_key(rec)
        if key not in expected:
            raise ValueError(f"sidecar record for unknown combo {key} (not in the current item plans)")
        exp = expected[key]
        want_kind = "baseline" if key[1] == GENERATOR_GT else "rollout"
        if rec["kind"] != want_kind:
            raise ValueError(f"sidecar record kind mismatch for combo {key}: {rec['kind']!r} vs {want_kind!r}")
        if rec["n_frames"] != exp["n_frames"]:
            raise ValueError(f"sidecar n_frames mismatch for combo {key}: {rec['n_frames']} vs plan {exp['n_frames']}")
        if key[1] != GENERATOR_GT:
            sched = exp["sched"]
            if rec["delta_requested"] != list(sched["requested"]) or rec["delta_clamped"] != bool(sched["clamped"]) \
                    or rec["is_full"] != bool(sched["is_full"]):
                raise ValueError(
                    f"sidecar schedule mismatch for combo {key}: recorded requested={rec['delta_requested']} "
                    f"clamped={rec['delta_clamped']} is_full={rec['is_full']} vs plan "
                    f"requested={list(sched['requested'])} clamped={bool(sched['clamped'])} is_full={bool(sched['is_full'])}")
        if key in done:
            raise ValueError(f"duplicate sidecar record for combo {key}")
        if config_fingerprint_value is not None and rec.get("config_fingerprint") != config_fingerprint_value:
            raise ValueError(
                f"sidecar record for combo {key} has a different/missing config fingerprint; "
                "refusing to resume across configurations (use a fresh --out)")
        done.add(key)
    return done


def aggregate_records(plans, combo_records, *, eos_threshold: float = DEFAULT_EOS_THRESHOLD,
                      margin: float = DEFAULT_MARGIN,
                      eos_countdown: int = DEFAULT_EOS_COUNTDOWN,
                      stop_tolerance: int = DEFAULT_STOP_TOLERANCE_FRAMES) -> list[dict]:
    """Aggregate validated records into one record per item plan (pure): baseline
    evaluator cells, per-(generator, delta) rollout summaries + norm growth +
    per-evaluator cells + ``deltaLp`` under W2, the stop-error map, and the F4
    classification.  ``broken`` in every cell is the STOP-TIME failure
    (censored / premature / late beyond ``stop_tolerance``; summaries also carry
    the legacy ``broken_at_end``).  Completeness is fail-closed (all expected
    keys required; duplicates/unknowns/schedule or frame-count mismatches
    refused)."""
    thr = _finite_number(eos_threshold, "eos_threshold")
    marg = _finite_number(margin, "margin")
    if marg < 0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    cd = _positive_int(eos_countdown, "eos_countdown")
    tol = _positive_int(stop_tolerance, "stop_tolerance", allow_zero=True)
    plans = list(plans)
    plan_by_fn: dict[str, dict] = {}
    for plan in plans:
        fn = str(plan["filename"])
        if fn in plan_by_fn:
            raise ValueError(f"duplicate item plan for {fn!r}")
        plan_by_fn[fn] = plan
    index: dict[tuple, dict] = {}
    for rec in combo_records:
        rec = validate_combo_record(rec)
        key = record_key(rec)
        if rec["filename"] not in plan_by_fn:
            raise ValueError(f"combo record for unknown item {rec['filename']!r} (not in the item plans)")
        plan = plan_by_fn[rec["filename"]]
        if key not in set(expected_record_keys(plan)):
            raise ValueError(f"combo record for unknown combo {key} (not scheduled for {rec['filename']!r})")
        if key in index:
            raise ValueError(f"duplicate combo record for {key}")
        if rec["n_frames"] != int(plan["n_frames"]):
            raise ValueError(f"combo record n_frames mismatch for {key}: {rec['n_frames']} vs plan {plan['n_frames']}")
        if rec["kind"] == "rollout":
            sched = {int(s["delta_eff"]): s for s in plan["schedule"]}[key[3]]
            if rec["delta_requested"] != list(sched["requested"]) or rec["delta_clamped"] != bool(sched["clamped"]) \
                    or rec["is_full"] != bool(sched["is_full"]):
                raise ValueError(f"combo record schedule mismatch for {key}")
        index[key] = rec

    records: list[dict] = []
    for plan in plans:
        fn = str(plan["filename"])
        t = int(plan["n_frames"])
        missing = [k for k in expected_record_keys(plan) if k not in index]
        if missing:
            raise ValueError(f"missing combo records for {fn!r}: {missing[:5]}{'...' if len(missing) > 5 else ''} ({len(missing)} missing)")
        sched_by_eff = {int(s["delta_eff"]): s for s in plan["schedule"]}
        baseline: dict[str, dict] = {}
        baseline_broken: dict[str, bool] = {}
        baseline_stop_errors: dict[str, int | None] = {}
        for e in MODELS:
            rec = index[(fn, GENERATOR_GT, e, 0)]
            summary = summarize_rollout_trace(rec["eos_trace_cond"], n_frames=t, free_start=t,
                                              hybrid_frames=t, eos_threshold=thr, margin=marg,
                                              eos_countdown=cd, stop_tolerance=tol)
            cell = {"flow_loss": rec["flow_loss"], "eos_loss": rec["eos_loss"],
                    "eos_summary": summary, "broken": summary["broken"], "clean": summary["clean"],
                    "stop_time_error": summary["stop_time_error"],
                    "stop_time_error_censored": summary["stop_time_error_censored"],
                    "margin_at_stop": summary["margin_at_stop"]}
            for opt in ("flow_diag", "flow_distill"):
                if opt in rec:
                    cell[opt] = rec[opt]
            baseline[e] = cell
            baseline_broken[e] = summary["broken"]
            baseline_stop_errors[e] = summary["stop_time_error"]
        rolls: dict[str, dict] = {}
        broken: dict[str, dict[str, dict[int, bool]]] = {g: {e: {} for e in MODELS} for g in MODELS}
        stop_errors: dict[str, dict[str, dict[int, int | None]]] = {g: {e: {} for e in MODELS} for g in MODELS}
        delta_lp_map: dict[str, dict[int, float]] = {g: {} for g in MODELS}
        lp0 = baseline[PARENT_MODEL]["flow_loss"]
        for g in MODELS:
            rolls[g] = {}
            for sched in plan["schedule"]:
                eff = int(sched["delta_eff"])
                fs = t - eff
                roll_rec = index[(fn, g, "child", eff)]  # rollout traces are generator-side; any evaluator copy must agree
                for e in MODELS:
                    r = index[(fn, g, e, eff)]
                    if r["rollout_eos_trace"] != roll_rec["rollout_eos_trace"] \
                            or r["rollout_z_norm"] != roll_rec["rollout_z_norm"] \
                            or r["rollout_x_lat_norm"] != roll_rec["rollout_x_lat_norm"] \
                            or r["hybrid_frames"] != roll_rec["hybrid_frames"] \
                            or r["extra_frames"] != roll_rec["extra_frames"] \
                            or r["eos_countdown"] != roll_rec["eos_countdown"] \
                            or r["eos_threshold"] != roll_rec["eos_threshold"] \
                            or r["rollout_stop_frame"] != roll_rec["rollout_stop_frame"] \
                            or r["rollout_censored"] != roll_rec["rollout_censored"]:
                        raise ValueError(
                            f"rollout traces/stop fields disagree across evaluators for ({fn!r}, generator {g!r}, delta {eff}): "
                            "the generator-side fields must be identical on every evaluator copy")
                hybrid = int(roll_rec["hybrid_frames"])
                rollout_summary = summarize_rollout_trace(
                    roll_rec["rollout_eos_trace"], n_frames=t, free_start=fs, hybrid_frames=hybrid,
                    eos_threshold=thr, margin=marg, eos_countdown=cd, stop_tolerance=tol)
                evaluators: dict[str, dict] = {}
                for e in MODELS:
                    r = index[(fn, g, e, eff)]
                    summary = summarize_rollout_trace(r["eos_trace_cond"], n_frames=t, free_start=fs,
                                                      hybrid_frames=hybrid, eos_threshold=thr, margin=marg,
                                                      eos_countdown=cd, stop_tolerance=tol)
                    cell = {"flow_loss": r["flow_loss"], "eos_loss": r["eos_loss"],
                            "eos_summary": summary, "broken": summary["broken"], "clean": summary["clean"],
                            "stop_time_error": summary["stop_time_error"],
                            "stop_time_error_censored": summary["stop_time_error_censored"],
                            "margin_at_stop": summary["margin_at_stop"],
                            "stop_frame": summary["stop_frame"]}
                    for opt in ("flow_diag", "flow_distill"):
                        if opt in r:
                            cell[opt] = r[opt]
                    evaluators[e] = cell
                    broken[g][e][eff] = summary["broken"]
                    stop_errors[g][e][eff] = summary["stop_time_error"]
                lp = evaluators[PARENT_MODEL]["flow_loss"]
                dlp = lp - lp0
                delta_lp_map[g][eff] = dlp
                rolls[g][str(eff)] = {
                    "delta_eff": eff,
                    "requested": list(sched["requested"]),
                    "clamped": bool(sched["clamped"]),
                    "is_full": bool(sched["is_full"]),
                    "free_start": fs,
                    "free_frames": list(sched["free_frames"]),
                    "hybrid_frames": hybrid,
                    "extra_frames": int(roll_rec["extra_frames"]),
                    "generator_stop_frame": roll_rec["rollout_stop_frame"],
                    "generator_censored": bool(roll_rec["rollout_censored"]),
                    "rollout_summary": rollout_summary,
                    "rollout_stop_time_error": rollout_summary["stop_time_error"],
                    "rollout_stop_time_error_censored": rollout_summary["stop_time_error_censored"],
                    "rollout_margin_at_stop": rollout_summary["margin_at_stop"],
                    "z_norm_growth": segment_growth(roll_rec["rollout_z_norm"], n_frames=t, delta_eff=eff),
                    "x_lat_norm_growth": segment_growth(roll_rec["rollout_x_lat_norm"], n_frames=t, delta_eff=eff),
                    "cursor_growth": None,
                    "evaluators": evaluators,
                    "lp_under_w2": lp,
                    "delta_lp": dlp,
                    "paired_noise_base_seed": roll_rec["paired_noise_base_seed"],
                }
        classification = classify_rollout(
            stop_errors, baseline_stop_errors=baseline_stop_errors,
            delta_lp={g: dict(delta_lp_map[g]) for g in MODELS}, stop_tolerance=tol)
        records.append({
            "filename": fn,
            "language": plan.get("language"),
            "n_frames": t,
            "baseline": baseline,
            "baseline_broken": baseline_broken,
            "baseline_stop_errors": baseline_stop_errors,
            "rolls": rolls,
            "broken": {g: {e: {str(d): broken[g][e][d] for d in sorted(broken[g][e])} for e in MODELS} for g in MODELS},
            "stop_errors": {g: {e: {str(d): stop_errors[g][e][d] for d in sorted(stop_errors[g][e])} for e in MODELS} for g in MODELS},
            "stop_censored": {g: {e: {str(d): (stop_errors[g][e][d] is None) for d in sorted(stop_errors[g][e])} for e in MODELS} for g in MODELS},
            "delta_lp": {g: {str(d): delta_lp_map[g][d] for d in sorted(delta_lp_map[g])} for g in MODELS},
            "classification": classification,
        })
    return records


def summarize_items(records: list[dict]) -> dict:
    """Counts by reading label (zero-filled) overall and per language, stop-time
    failure (``broken_counts``) and censored counts per (generator, evaluator,
    delta), mean stop-time error per cell over non-censored items (None when
    all censored), mean deltaLp per (generator, delta), and mean child-own end
    margin (at T, continuity) per delta.  Pure."""
    by_label = {label: 0 for label in ALL_LABELS}
    by_lang_label: dict[str, dict[str, int]] = {}
    by_language: dict[str, int] = {}
    broken_counts: dict[str, dict[str, dict[str, int]]] = {}
    lp_vals: dict[str, dict[str, list[float]]] = {}
    margin_vals: dict[str, list[float]] = {}
    stop_vals: dict[str, dict[str, dict[str, list[float]]]] = {}
    censored_counts: dict[str, dict[str, dict[str, int]]] = {}
    for rec in records:
        label = rec["classification"]["label"]
        if label not in by_label:
            raise ValueError(f"unknown reading label {label!r}")
        by_label[label] += 1
        lang = _nonempty_str(rec.get("language")) or "unknown"
        by_language[lang] = by_language.get(lang, 0) + 1
        by_lang_label.setdefault(lang, {x: 0 for x in ALL_LABELS})[label] += 1
        for g in MODELS:
            broken_counts.setdefault(g, {e: {} for e in MODELS})
            lp_vals.setdefault(g, {})
            stop_vals.setdefault(g, {e: {} for e in MODELS})
            censored_counts.setdefault(g, {e: {} for e in MODELS})
            for e in MODELS:
                for d_str, is_broken in rec["broken"][g][e].items():
                    cell = broken_counts[g][e]
                    cell[d_str] = cell.get(d_str, 0) + (1 if is_broken else 0)
                for d_str, err in rec["stop_errors"][g][e].items():
                    if err is None:
                        cc = censored_counts[g][e]
                        cc[d_str] = cc.get(d_str, 0) + 1
                    else:
                        if isinstance(err, bool) or not isinstance(err, (int, float)):
                            raise ValueError(f"stop_errors[{g}][{e}][{d_str}] must be a number or None")
                        stop_vals[g][e].setdefault(d_str, []).append(float(err))
            for d_str, v in rec["delta_lp"][g].items():
                lp_vals[g].setdefault(d_str, []).append(_finite_number(v, f"delta_lp[{g}][{d_str}]"))
        for d_str, roll in rec["rolls"]["child"].items():
            margin_vals.setdefault(d_str, []).append(
                _finite_number(roll["evaluators"]["child"]["eos_summary"]["end_margin"],
                               f"child-own end_margin delta={d_str}"))

    def _sorted_int_keys(d):
        return {k: d[k] for k in sorted(d, key=lambda x: int(x))}

    def _mean(vals):
        return (sum(vals) / len(vals)) if vals else None

    return {
        "total": len(records),
        "by_label": by_label,
        "by_language": {k: by_language[k] for k in sorted(by_language)},
        "by_label_x_language": {k: by_lang_label[k] for k in sorted(by_lang_label)},
        "broken_counts": {g: {e: _sorted_int_keys(broken_counts.get(g, {}).get(e, {})) for e in MODELS} for g in MODELS},
        "delta_lp_mean": {g: {k: _mean(lp_vals.get(g, {}).get(k, []))
                              for k in sorted(lp_vals.get(g, {}), key=lambda x: int(x))} for g in MODELS},
        "child_own_end_margin_mean": {k: _mean(margin_vals[k]) for k in sorted(margin_vals, key=lambda x: int(x))},
        "stop_error_mean": {g: {e: {k: _mean(stop_vals.get(g, {}).get(e, {}).get(k, []))
                                    for k in sorted({**broken_counts.get(g, {}).get(e, {}),
                                                     **stop_vals.get(g, {}).get(e, {})}, key=lambda x: int(x))}
                              for e in MODELS} for g in MODELS},
        "censored_counts": {g: {e: _sorted_int_keys(censored_counts.get(g, {}).get(e, {})) for e in MODELS} for g in MODELS},
    }


def build_final_report(*, config: dict, inputs: dict, records: list[dict],
                       sidecar_path, combo_records_count: int) -> dict:
    """Assemble the final report dict (pure)."""
    return {
        "schema": SCHEMA,
        "gpu_path_status": GPU_PATH_STATUS,
        "config": config,
        "inputs": inputs,
        "sidecar": {"path": str(sidecar_path), "combo_records": combo_records_count},
        "reading_table": dict(READING_TABLE),
        "summary": summarize_items(records),
        "items": records,
    }


# --------------------------------------------------------------------------
# CLI (argparse only at import time; validation is pure, pre-torch)
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prefix-rollout diagnostic (section 26.1 F4 secondary): end-anchored "
                    "free-running suffixes of the GT trajectory (delta in 1,3,8,20,T) generated "
                    "by the child with W2 and CTRL@2000 as dual nulls (paired noise), read out "
                    "by every checkpoint teacher-forced on every extended hybrid (stop-time "
                    "error vs the true end, end margin at T, parent flow-loss growth Lp, "
                    "norm growth).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--child", type=Path, required=True, help="child checkpoint (generator + evaluator)")
    p.add_argument("--null-w2", type=Path, required=True, help="parent W2 checkpoint (dual null; Lp evaluator)")
    p.add_argument("--null-ctrl2000", type=Path, required=True, help="CTRL@2000 checkpoint (dual null)")
    p.add_argument("--panel", type=Path, required=True,
                   help="panel JSONL; rows need filename/audio/ipa/language/prompt_audio")
    p.add_argument("--out", type=Path, required=True,
                   help="final report JSON (refused if it exists); sidecar goes to "
                        "<out-stem>.items.jsonl next to it")
    p.add_argument("--weights", choices=("raw", "ema"), default="ema", help="checkpoint weights to evaluate")
    p.add_argument("--device", default="cuda")
    p.add_argument("--deltas", default=",".join(DEFAULT_DELTAS),
                   help="end-anchored horizons: non-negative integers and/or T (full length), "
                        "comma-separated; integers > T clamp to T and are flagged")
    p.add_argument("--cfg", type=float, default=2.0, help="serving guidance for the rollout generation")
    p.add_argument("--temp", type=float, default=0.3, help="serving noise temperature (sqrt(temp) scaling)")
    p.add_argument("--n-steps", type=int, default=1, help="flow decode steps per frame (serving default 1)")
    p.add_argument("--noise-seed", type=int, default=11,
                   help="base seed for paired per-frame noise (hashes filename + absolute frame)")
    p.add_argument("--extra-frames", type=int, default=DEFAULT_EXTRA_FRAMES,
                   help="extension cap past T: generation continues free-running until the "
                        "guided EOS countdown completes or step T+extra_frames (censored)")
    p.add_argument("--eos-countdown", type=int, default=DEFAULT_EOS_COUNTDOWN,
                   help="serving EOS countdown for the generator stop (pinned default 1)")
    p.add_argument("--stop-tolerance-frames", type=int, default=DEFAULT_STOP_TOLERANCE_FRAMES,
                   help="late-stop tolerance: stop_time_error above this is a stop-time "
                        "failure (summary/classifier only; not in the record fingerprint)")
    p.add_argument("--eos-threshold", type=float, default=DEFAULT_EOS_THRESHOLD,
                   help="serving EOS threshold the at-end/crossing tests compare against")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                   help="extra logit margin required at the end frame (>= 0)")
    p.add_argument("--model-dir", type=Path, required=True, help="base model dir (make_model)")
    p.add_argument("--pocket-root", type=Path, required=True, help="pocket-tts root (make_model)")
    p.add_argument("--fbm", type=int, default=4,
                   help="flow batch multiplier inside native_loss3; 4 matches split_loss_eval eval")
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--eval-seed", type=int, default=424242,
                   help="base seed for evaluator flow losses; per-record seed hashes "
                        "(filename, generator, delta) but not the evaluator (paired Lp)")
    p.add_argument("--max-seconds", type=float, default=20.0,
                   help="fail closed on a GT wav longer than this")
    p.add_argument("--prompt-seconds", type=float, default=5.0,
                   help="voice prompt truncation in seconds at the codec rate")
    p.add_argument("--max-items", type=int, default=0,
                   help="cap items after sorting by filename (0 = all panel rows)")
    return p


def _preflight(parser: argparse.ArgumentParser, a):
    """Pure fail-closed validation BEFORE any torch import / write.  Returns
    (entries, sidecar_path)."""
    def fail(msg: str):
        parser.error(msg)

    if not math.isfinite(a.eos_threshold):
        fail("--eos-threshold must be a finite number")
    if not (math.isfinite(a.margin) and a.margin >= 0):
        fail("--margin must be a finite number >= 0")
    if not (math.isfinite(a.cfg) and a.cfg >= 0):
        fail("--cfg must be a finite number >= 0")
    if not (math.isfinite(a.temp) and a.temp >= 0):
        fail("--temp must be a finite number >= 0")
    if a.fbm < 1:
        fail("--fbm must be >= 1")
    if a.n_steps < 1:
        fail("--n-steps must be >= 1")
    if not (math.isfinite(a.eos_weight) and a.eos_weight >= 0):
        fail("--eos-weight must be a finite number >= 0")
    if not (math.isfinite(a.max_seconds) and a.max_seconds > 0):
        fail("--max-seconds must be a finite number > 0")
    if not (math.isfinite(a.prompt_seconds) and a.prompt_seconds > 0):
        fail("--prompt-seconds must be a finite number > 0")
    if a.max_items < 0:
        fail("--max-items must be >= 0")
    if a.extra_frames < 0:
        fail("--extra-frames must be >= 0")
    if a.eos_countdown < 1:
        fail("--eos-countdown must be >= 1")
    if a.stop_tolerance_frames < 0:
        fail("--stop-tolerance-frames must be >= 0")
    deltas = None
    try:
        deltas = parse_deltas(a.deltas)
    except ValueError as exc:
        fail(f"--deltas invalid: {exc}")
    ckpts = {"--child": a.child, "--null-w2": a.null_w2, "--null-ctrl2000": a.null_ctrl2000}
    resolved = {}
    for flag, path in ckpts.items():
        if not path.is_file():
            fail(f"checkpoint {flag} not found: {path}")
        resolved[flag] = path.resolve()
    if len(set(resolved.values())) != len(resolved):
        fail("--child/--null-w2/--null-ctrl2000 must be three distinct checkpoints "
             "(the child and both dual nulls are load-bearing)")
    if not a.model_dir.is_dir():
        fail(f"model dir not found: {a.model_dir}")
    if not a.pocket_root.is_dir():
        fail(f"pocket root not found: {a.pocket_root}")
    if a.out.exists() or a.out.is_dir():
        fail(f"--out already exists (or is a directory); refusing to overwrite the final report: {a.out}")
    try:
        rows = load_panel_rows(a.panel)
        entries = build_item_manifest(rows, deltas)
        for entry in entries:
            row = entry["row"]
            if not Path(str(row["audio"])).is_file():
                fail(f"panel row ({entry['filename']!r}): GT audio not found as written: {row['audio']}")
            if not Path(str(row["prompt_audio"])).is_file():
                fail(f"panel row ({entry['filename']!r}): prompt audio not found as written: {row['prompt_audio']}")
    except ValueError as exc:
        fail(str(exc))
    if a.max_items:
        entries = entries[: a.max_items]
    a.deltas = deltas
    return entries, sidecar_path_for_out(a.out)


# --------------------------------------------------------------------------
# GPU runner (lazy torch; SMOKE_UNVERIFIED -- see module docstring)
# --------------------------------------------------------------------------

def _run_gpu(a, entries, sidecar_path) -> dict:
    sle = _load_split_loss_eval()
    if sle is None or not hasattr(sle, "evaluate_rows") or not hasattr(sle, "_weights_of"):
        raise SystemExit("split_loss_eval.py (sibling) is required by the GPU path but was not loadable")

    ckpt_paths = {"child": a.child, "w2": a.null_w2, "ctrl2000": a.null_ctrl2000}
    deltas_tokens = parse_deltas(a.deltas)
    fingerprint_config = {
        "schema": SCHEMA, "weights": a.weights,
        "child_checkpoint_sha256": file_sha256(a.child),
        "w2_checkpoint_sha256": file_sha256(a.null_w2),
        "ctrl2000_checkpoint_sha256": file_sha256(a.null_ctrl2000),
        "panel_sha256": file_sha256(a.panel),
        "model_dir": str(a.model_dir.resolve()), "pocket_root": str(a.pocket_root.resolve()),
        "deltas": list(deltas_tokens), "cfg": float(a.cfg), "temp": float(a.temp),
        "n_steps": int(a.n_steps), "noise_seed": int(a.noise_seed),
        "extra_frames": int(a.extra_frames), "eos_countdown": int(a.eos_countdown),
        "eos_threshold": float(a.eos_threshold),
        "fbm": a.fbm, "eos_weight": a.eos_weight, "eval_seed": a.eval_seed,
        "max_seconds": a.max_seconds, "prompt_seconds": a.prompt_seconds,
        "max_items": int(a.max_items),
        "items": [e["filename"] for e in entries],
    }
    fp = config_fingerprint(fingerprint_config)

    resumed, torn = load_combo_records_jsonl(sidecar_path)
    if torn:
        rewrite_combo_records(sidecar_path, resumed)
    all_records = list(resumed)

    import torch

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from upbn import train as T          # noqa: E402
    from upbn import objective3 as O     # noqa: E402
    from upbn.acquire3 import fresh_encoder  # noqa: E402

    device = torch.device(a.device)
    gt_cache: dict[str, object] = {}
    voice_cache: dict[str, object] = {}
    plans: list[dict] = []
    hybrid_cache: dict[tuple, object] = {}   # (filename, generator, delta_eff) -> raw latents [T, ldim] CPU
    rollout_trace_cache: dict[tuple, dict] = {}
    ckpt_info: dict[str, dict] = {}
    done: set = set()

    def load_checkpoint(role):
        ckpt_path = ckpt_paths[role]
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
        info = {"checkpoint": str(ckpt_path), "checkpoint_sha256": file_sha256(ckpt_path),
                "step": ck.get("step"), "weights": a.weights}
        del ck, model_state, cpe_state
        return model, enc, mimi, info

    def free_model(model):
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -- generator/evaluator phases, one checkpoint at a time ------------------
    for role in MODELS:
        model, enc, mimi, info = load_checkpoint(role)
        ckpt_info[role] = info
        fl = model.flow_lm

        from pocket_tts.data.audio_utils import convert_audio  # noqa: E402 (after make_model inserted pocket_root)
        import soundfile as sf  # noqa: E402

        def encode_wav(wav_path, *, truncate_s=None, check_max=False, what="wav"):
            """cfg_tomography teacher encoding: mono mixdown, resample to the codec
            rate, whole-file encode (cached raw; normalisation stays in the losses)."""
            if check_max:
                dur = float(sf.info(str(wav_path)).duration)
                if dur > a.max_seconds:
                    raise SystemExit(f"GT wav longer than --max-seconds ({dur:.2f}s > {a.max_seconds}s): {wav_path} ({what})")
            wave, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            wave_t = torch.from_numpy(wave.T.copy()).mean(0, keepdim=True)
            expected = int(getattr(mimi, "sample_rate", 24000) or 24000)
            wave_t = convert_audio(wave_t, sr, expected, 1)
            if truncate_s is not None:
                wave_t = wave_t[..., : int(float(truncate_s) * expected)]
            with torch.no_grad():
                lat = mimi.encode_to_latent(wave_t[None].to(device).float())
            return lat[0].detach().float().cpu()

        if not gt_cache:
            for entry in entries:
                fn = entry["filename"]
                gt_cache[fn] = encode_wav(entry["row"]["audio"], check_max=True, what=f"GT for {fn!r}")
                voice_cache[fn] = encode_wav(entry["row"]["prompt_audio"],
                                             truncate_s=a.prompt_seconds, what=f"prompt for {fn!r}")
            plans = [build_item_plan(e, int(gt_cache[e["filename"]].shape[0]), deltas_tokens) for e in entries]
            done = validate_resume_records(plans, all_records, config_fingerprint_value=fp) if all_records else set()
            # A fully-resumed run still loads each checkpoint once (for its info
            # record); every rollout/eval below is skipped via `done`.

        # ---- generator phase for this role: hybrid rollouts (stateful, serving loop)
        def rollout_for(entry, plan, sched):
            """One end-anchored EXTENDED hybrid (schema v2): TF GT frames
            [0, free_start), free frames [free_start, T), then free-running
            extension past T until the guided EOS countdown completes (serving
            semantics: breaking latent discarded) or step T+extra_frames
            (censored).  Steps 0..T are always forced (end-anchored readout at
            T); a countdown completing at or before T stops the extension with
            hybrid length T.  Mirrors the pinned generate loop (prefix rows,
            pad state, guided z, decode) with cfg_tomography-style hybrid
            feeding.  Returns (hybrid_raw [L, ldim], traces incl. stop fields)
            with L == stop_frame (stop >= T), L == T (premature/at-T stop), or
            L == T+extra_frames (censored)."""
            import torch.nn.functional as Fn
            from functools import partial
            from pocket_tts.models import flow_lm as F
            from pocket_tts.modules.stateful_module import increment_steps, init_states

            fn = entry["filename"]
            t_frames = int(plan["n_frames"])
            eff = int(sched["delta_eff"])
            free_start = t_frames - eff
            extra = int(a.extra_frames)
            max_step = t_frames + extra
            decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode,
                      "drifting": F.drifting_decode, "pointwise": F.pointwise_decode}[fl.flow_type]
            dev, dtype = fl.bos_emb.device, fl.bos_emb.dtype
            gt_raw = gt_cache[fn].detach().float().cpu()
            mean = fl.emb_mean.detach().float().cpu()
            std = fl.emb_std.detach().float().cpu()
            gt_norm = (gt_raw - mean) / std
            with torch.no_grad():
                emb, lens = enc.encode_texts([entry["row"]["ipa"]], [entry["row"].get("language")],
                                             unknown_language="error")
                n_seg = int(lens[0])
                t_emb = emb[0, :n_seg].to(dev, dtype)
                v_emb = Fn.linear(voice_cache[fn][None].to(dev, fl.speaker_proj_weight.dtype),
                                  fl.speaker_proj_weight)[0]
                row_cond = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)
                use_cfg = float(a.cfg) != 1.0
                rows = [row_cond, fl.bos_before_voice[0]] if use_cfg else [row_cond]
                width = max(r.shape[0] for r in rows)
                pads = [width - r.shape[0] for r in rows]
                R = len(rows)
                prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
                for b, r in enumerate(rows):
                    prefix[b, width - r.shape[0]:] = r
                state = init_states(fl, R, width + max_step + 2)
                pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
                for s_ in state.values():
                    if isinstance(s_, dict) and "pad" in s_:
                        s_["pad"].copy_(pad_t)
                x_lat = fl.bos_emb.view(1, 1, -1).expand(R, 1, -1)
                eos_trace: list[float] = []
                z_norms: list[float] = []
                x_norms: list[float] = []
                generated: list[object] = []
                first = True
                stop_frame = None
                censored = False
                step = 0
                while True:
                    inp = fl.input_linear(x_lat)
                    if first:
                        inp = torch.cat([prefix, inp], dim=1)
                        first = False
                    out = fl.out_norm(fl.transformer(inp, state))
                    if fl.z_proj is not None:
                        out = fl.z_proj(out)
                    increment_steps(fl, state, increment=inp.shape[1])
                    z_all = out[:, -1].float()
                    z = (z_all[1:2] + float(a.cfg) * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                    eos_trace.append(float(fl.out_eos(z).squeeze().item()))
                    z_norms.append(float(z[0].norm().item()))
                    x_norms.append(float(x_lat[0].float().norm().item()))
                    if step < free_start:
                        nxt = gt_norm[step].to(dev, dtype)
                        x_lat = nxt.view(1, 1, -1).expand(R, 1, -1).contiguous()
                        step += 1
                        continue
                    if step >= t_frames:
                        # Extension gate: stop iff the countdown has completed by
                        # now (covers premature/at-T completion at step==T and
                        # completion exactly at this extension step); the breaking
                        # latent is discarded, as in serving.  At the cap step
                        # with no completion the rollout is censored.
                        s0 = countdown_stop_frame(eos_trace, float(a.eos_threshold), int(a.eos_countdown))
                        if s0 is not None:
                            stop_frame = int(s0)
                            break
                        if step >= max_step:
                            censored = True
                            break
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(paired_noise_seed(a.noise_seed, fn, step))
                    noise = (float(a.temp) ** 0.5) * torch.randn(
                        1, fl.ldim, device=dev, dtype=z.dtype, generator=gen)
                    latent = decode(partial(fl.flow_net, z), noise, int(a.n_steps))
                    gen_frame = latent[0].detach().float().cpu()
                    generated.append(gen_frame)
                    x_lat = gen_frame.to(dev, dtype).view(1, 1, -1).expand(R, 1, -1).contiguous()
                    step += 1
            hybrid_norm = torch.cat([gt_norm[:free_start], torch.stack(generated, dim=0)], dim=0) \
                if generated else gt_norm.clone()
            hybrid_len = int(hybrid_norm.shape[0])
            # Structural invariants (mirrored by validate_combo_record).
            if censored:
                ok = hybrid_len == t_frames + extra and stop_frame is None
            elif stop_frame is not None and stop_frame < t_frames:
                ok = hybrid_len == t_frames
            elif stop_frame is not None:
                ok = hybrid_len == stop_frame
            else:  # pragma: no cover - loop always breaks with stop or censored
                ok = False
            if not ok:
                raise RuntimeError(
                    f"rollout ({fn!r}, delta={eff}) length invariant violated: hybrid_len={hybrid_len}, "
                    f"T={t_frames}, extra={extra}, stop_frame={stop_frame}, censored={censored}")
            if tuple(hybrid_norm.shape) != (hybrid_len, fl.ldim):
                raise RuntimeError(f"hybrid shape {tuple(hybrid_norm.shape)} != ({hybrid_len}, {fl.ldim}) for {fn!r}")
            hybrid_raw = hybrid_norm * std + mean
            traces = {"eos": eos_trace, "z_norm": z_norms, "x_lat_norm": x_norms,
                      "hybrid_frames": hybrid_len, "stop_frame": stop_frame, "censored": bool(censored)}
            for name in ("eos", "z_norm", "x_lat_norm"):
                if len(traces[name]) != hybrid_len + 1:
                    raise RuntimeError(f"rollout trace {name} length {len(traces[name])} != L+1={hybrid_len + 1} for {fn!r}")
            return hybrid_raw, traces

        plan_by_fn = {p["filename"]: p for p in plans}
        for entry in entries:
            fn = entry["filename"]
            plan = plan_by_fn[fn]
            for sched in plan["schedule"]:
                eff = int(sched["delta_eff"])
                # Regenerate unless every evaluator record for this hybrid is done.
                if all((fn, role, e, eff) in done for e in MODELS):
                    continue
                hybrid_raw, traces = rollout_for(entry, plan, sched)
                hybrid_cache[(fn, role, eff)] = hybrid_raw
                rollout_trace_cache[(fn, role, eff)] = traces
        free_model(model)
        del model, enc

    # If a resume found everything complete, plans/hybrids are already consistent.
    if not plans:
        raise SystemExit("no item plans were built (empty panel?)")
    expected_total = sum(len(expected_record_keys(p)) for p in plans)
    if len(done) < expected_total:
        # ---- evaluator phase: every checkpoint teacher-forces every hybrid + GT
        for role in MODELS:
            model, enc, mimi, info = load_checkpoint(role)
            ckpt_info[role] = info
            fl = model.flow_lm
            pack_cache: dict[str, dict] = {}

            def pack_for(entry):
                key = entry["filename"]
                if key not in pack_cache:
                    pk = enc.featurize_texts([entry["row"]["ipa"]], [entry["row"].get("language")],
                                             device=torch.device("cpu"), unknown_language="error")
                    n = int(pk["lengths"][0])
                    pack_cache[key] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n],
                                       "lang_id": int(pk["lang_ids"][0])}
                return pack_cache[key]

            def eos_trace_for_batch(batch, n_frames):
                """Conditional EOS logits incl. terminal step (cross_trajectory_audit
                plumbing: objective3._backbone_z/_eos_loss on the collated batch)."""
                normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
                B, T_audio, _ = normalized.shape
                text_emb = enc(batch["pack"])
                keep = torch.ones(B, dtype=torch.bool)
                x, prefix = T.assemble(fl, normalized, text_emb, batch["pack"]["lengths"],
                                       batch["voice"], batch["voice_frames"], keep, keep)
                z = O._backbone_z(fl, x, prefix, T_audio)
                _, logits = O._eos_loss(fl, z, batch["mask"])
                return logits[0, : n_frames + 1].detach().float().cpu().tolist()

            def evaluate_latents(entry, latents_raw, *, seed_value):
                """One seeded native_loss3 pass (batch=1) + conditional EOS trace."""
                fn = entry["filename"]
                voice = voice_cache[fn]
                item = {"filename": fn, "language": entry["row"].get("language"),
                        "latents": latents_raw, "voice": voice, "pack": pack_for(entry)}
                batch = T.collate([item], device)
                stash: list = []

                def batch_loss(chunk):
                    torch.manual_seed(int(seed_value))
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(int(seed_value))
                    _, m = O.native_loss3(model, enc, batch, assemble=T.assemble,
                                          text_dropout=0.0, voice_dropout=0.0,
                                          fbm=a.fbm, eos_weight=a.eos_weight)
                    if m.get("dropped_text") or m.get("dropped_voice"):
                        raise RuntimeError("dropout counters non-zero at dropout=0; loss path changed under us")
                    stash.append(eos_trace_for_batch(batch, int(latents_raw.shape[0])))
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
                trace = stash[0]
                if len(trace) != int(latents_raw.shape[0]) + 1:
                    raise RuntimeError(f"EOS trace length {len(trace)} != n_frames+1 for {fn!r}; refusing a misaligned trace")
                return agg, trace

            plan_by_fn = {p["filename"]: p for p in plans}
            for entry in entries:
                fn = entry["filename"]
                plan = plan_by_fn[fn]
                # baseline (GT) record for this evaluator
                bkey = (fn, GENERATOR_GT, role, 0)
                if bkey not in done:
                    agg, trace = evaluate_latents(
                        entry, gt_cache[fn],
                        seed_value=flow_loss_seed(a.eval_seed, fn, GENERATOR_GT, 0))
                    rec = {"record_schema": RECORD_SCHEMA, "kind": "baseline", "filename": fn, "generator": GENERATOR_GT,
                           "evaluator": role, "delta_eff": 0,
                           "n_frames": int(plan["n_frames"]),
                           "flow_loss": agg["flow"], "eos_loss": agg["eos"],
                           "flow_diag": agg.get("flow_diag"), "flow_distill": agg.get("flow_distill"),
                           "eos_trace_cond": trace, "config_fingerprint": fp}
                    append_combo_record(sidecar_path, rec)
                    all_records.append(rec)
                    done.add(bkey)
                for sched in plan["schedule"]:
                    eff = int(sched["delta_eff"])
                    for gen_role in MODELS:
                        key = (fn, gen_role, role, eff)
                        if key in done:
                            continue
                        hybrid_raw = hybrid_cache.get((fn, gen_role, eff))
                        traces = rollout_trace_cache.get((fn, gen_role, eff))
                        if hybrid_raw is None or traces is None:
                            raise RuntimeError(
                                f"missing hybrid for ({fn!r}, generator {gen_role!r}, delta {eff}) "
                                "in the evaluator phase; refusing to fabricate it")
                        fseed = flow_loss_seed(a.eval_seed, fn, gen_role, eff)
                        agg, trace = evaluate_latents(entry, hybrid_raw, seed_value=fseed)
                        rec = {"record_schema": RECORD_SCHEMA, "kind": "rollout", "filename": fn, "generator": gen_role,
                               "evaluator": role, "delta_eff": eff,
                               "delta_requested": list(sched["requested"]),
                               "delta_clamped": bool(sched["clamped"]), "is_full": bool(sched["is_full"]),
                               "n_frames": int(plan["n_frames"]),
                               "flow_loss": agg["flow"], "eos_loss": agg["eos"],
                               "flow_diag": agg.get("flow_diag"), "flow_distill": agg.get("flow_distill"),
                               "eos_trace_cond": trace,
                               "rollout_eos_trace": traces["eos"],
                               "rollout_z_norm": traces["z_norm"],
                               "rollout_x_lat_norm": traces["x_lat_norm"],
                               "hybrid_frames": int(traces["hybrid_frames"]),
                               "extra_frames": int(a.extra_frames),
                               "eos_countdown": int(a.eos_countdown),
                               "eos_threshold": float(a.eos_threshold),
                               "rollout_stop_frame": traces["stop_frame"],
                               "rollout_censored": bool(traces["censored"]),
                               "paired_noise_base_seed": int(a.noise_seed),
                               "flow_loss_seed": int(fseed),
                           "config_fingerprint": fp}
                        append_combo_record(sidecar_path, rec)
                        all_records.append(rec)
                        done.add(key)
            free_model(model)
            del model, enc

    if len(done) != expected_total:
        raise SystemExit(f"internal: {len(done)} of {expected_total} expected records completed; refusing a partial report")
    records = aggregate_records(plans, all_records, eos_threshold=a.eos_threshold, margin=a.margin,
                                eos_countdown=a.eos_countdown, stop_tolerance=a.stop_tolerance_frames)
    config = {**fingerprint_config, "config_fingerprint": fp,
              "eos_threshold": a.eos_threshold, "margin": a.margin,
              "eos_countdown": int(a.eos_countdown), "extra_frames": int(a.extra_frames),
              "stop_tolerance_frames": int(a.stop_tolerance_frames),
              "device": a.device, "text_dropout": 0.0, "voice_dropout": 0.0,
              "batch_size_per_item": 1,
              "checkpoint_steps": {k: v.get("step") for k, v in ckpt_info.items()}}
    inputs = {
        "child": ckpt_info["child"], "w2": ckpt_info["w2"], "ctrl2000": ckpt_info["ctrl2000"],
        "panel": {"path": str(a.panel), "sha256": file_sha256(a.panel)},
        "deltas": list(deltas_tokens),
    }
    return build_final_report(config=config, inputs=inputs, records=records,
                              sidecar_path=sidecar_path, combo_records_count=len(all_records))


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    entries, sidecar_path = _preflight(parser, a)
    try:
        result = _run_gpu(a, entries, sidecar_path)
    except SystemExit:
        raise
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"prefix rollout failed: {exc}") from exc
    if a.out.exists():
        raise SystemExit(f"--out appeared during the run; refusing to overwrite: {a.out}")
    write_json_atomic(a.out, result)
    print(json.dumps({"out": str(a.out), "sidecar": str(sidecar_path),
                      "items": result["summary"]["total"],
                      "by_label": result["summary"]["by_label"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

