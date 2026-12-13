"""Checks that make a resume and a save refuse what they cannot vouch for (trainer revision 8a, wired into
`upbn/acquire3.py`).

Source of the rules: the independent review of 13 December 2026 (findings 03 and 04) and the patch specification
`reviews/20261213_astra_63_upb_review/TRAINER_PATCH_SPEC.md`; the recovery cadence is section 8.1 of
`docs/RECOVERY_CHECKPOINTS.md`. Every function is pure (no model, no audio); `finite_state_problem` imports torch
only when it is called."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

ROLES = ("donor", "donor_dev", "replay", "replay_dev")
POOL_FIELDS = ("filename", "audio", "prompt_audio", "ipa", "language", "speaker")     # what identifies a row a step can draw


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def effective_pools_digest(rows_by_role: dict) -> str:
    """SHA-256 over the ORDERED rows each role will actually draw from (after language, exclusion, cap and duration
    filters and after prompts were assigned). The order matters: the sampler's saved indices mean positions in these
    lists. A missing field is hashed as null, never skipped; every role must be given (an empty list is a pool)."""
    missing = [r for r in ROLES if r not in rows_by_role]
    if missing:
        raise ValueError(f"effective pools digest: roles not given: {missing}")
    h = hashlib.sha256()
    for role in ROLES:
        rows = rows_by_role[role]
        h.update(json.dumps(["role", role, len(rows)]).encode())
        for row in rows:
            h.update(json.dumps([None if row.get(k) is None else str(row.get(k)) for k in POOL_FIELDS], ensure_ascii=False).encode())
    return h.hexdigest()


def resume_input_problems(stored_config: dict, manifests_by_role_now: dict, tokenizer_sha_now: str | None, effective_digest_now: str | None = None,
                          digest_known: bool = True) -> list:
    """Why a resume must be refused because its inputs are not provably those of the run being continued; [] = none.
    `stored_config`: the `config` kept in the checkpoint. Compared: the manifest of each role, the tokenizer, and —
    when `digest_known` (the pools exist) — the ordered effective pools. A value that the checkpoint does not record
    refuses: a run that cannot be validated is not continued."""
    out = []
    stored = stored_config.get("manifests_sha256_by_role")
    if not isinstance(stored, dict):
        out.append("--resume: the manifests' hashes by role are not recorded in the checkpoint; cannot validate the resume")
    else:
        for role in ROLES:
            if role not in stored:
                out.append(f"--resume: the {role} manifest's hash is not recorded in the checkpoint; cannot validate the resume")
            elif manifests_by_role_now.get(role) != stored[role]:
                out.append(f"--resume: {role} manifest sha256 differs from the run being continued (stored {str(stored[role])[:12]}…, "
                           f"given {str(manifests_by_role_now.get(role))[:12]}…); a different pool needs a fresh --out")
    if not stored_config.get("tokenizer_sha256"):
        out.append("--resume: the tokenizer's hash is not recorded in the checkpoint; cannot validate the resume")
    elif tokenizer_sha_now != stored_config["tokenizer_sha256"]:
        out.append("--resume: tokenizer sha256 differs from the run being continued; a different tokenizer needs a fresh --out")
    if digest_known:
        if not stored_config.get("effective_pools_sha256"):
            out.append("--resume: the effective pools' digest is not recorded in the checkpoint; cannot validate the resume")
        elif effective_digest_now != stored_config["effective_pools_sha256"]:
            out.append("--resume: the ordered effective pools differ from the run being continued (rows, order, prompts or filters changed); "
                       "the saved sampler positions would mean other rows: use a fresh --out")
    return out


_CK = re.compile(r"^checkpoint_(\d+)\.pt$")


def checkpoint_index_problems(out_dir, resume_path, resume_step: int) -> list:
    """Why `resume_path` cannot be trusted as the point to continue from inside `out_dir`; [] = none. The checkpoint's
    index file must exist beside it, name the same step and the file's own SHA-256; and no later checkpoint may exist
    in the output directory (resuming behind it would leave newer, now foreign, files in the run)."""
    out_dir, resume_path = Path(out_dir), Path(resume_path)
    out = []
    index = resume_path.with_name(resume_path.stem + ".json")
    if not resume_path.is_file():
        return [f"--resume: {resume_path} does not exist"]
    try:
        rec = json.loads(index.read_text(encoding="utf-8"))
    except FileNotFoundError:
        rec = None; out.append(f"--resume: {resume_path.name} has no index file beside it: an unindexed checkpoint is not a verified state")
    except (OSError, ValueError) as exc:
        rec = None; out.append(f"--resume: the index of {resume_path.name} cannot be read ({type(exc).__name__})")
    else:
        if not isinstance(rec, dict):
            out.append(f"--resume: the index of {resume_path.name} is not a JSON object")
            rec = None
    if isinstance(rec, dict):
        filename_match = _CK.match(resume_path.name)
        if filename_match and int(filename_match.group(1)) != resume_step:
            out.append(f"--resume: the filename {resume_path.name} names step {filename_match.group(1)}, not {resume_step}")
        if rec.get("step") != resume_step:
            out.append(f"--resume: the index of {resume_path.name} names step {rec.get('step')}, not {resume_step}")
        if rec.get("full_sha256") != sha256_file(resume_path):
            out.append(f"--resume: {resume_path.name} is not the file its index describes (sha256 differs): a torn or replaced checkpoint")
    later = sorted(int(m.group(1)) for p in (out_dir.iterdir() if out_dir.is_dir() else []) for m in [_CK.match(p.name)] if m and int(m.group(1)) > resume_step)
    if later:
        out.append(f"--resume: {out_dir} already holds checkpoint_{later[-1]:06d}.pt beyond resume step {resume_step}; "
                   "resume from the latest verified checkpoint or use a fresh directory")
    return out


def existing_checkpoint_problem(path, step: int) -> str | None:
    """A refusal message when a save would silently adopt bytes already at its checkpoint path."""
    path = Path(path)
    if path.exists():
        return (f"refusing to reuse existing checkpoint {path} at step {step}: stale or foreign bytes must never "
                "stand as this run's checkpoint")
    return None


def checkpoint_state_problems(checkpoint: dict, device_type: str, require_ema: bool) -> list[str]:
    """Refuse resume payloads that would make the trainer fall back to fresh EMA or generator state.

    The CPU trainer deliberately stores ``rng_cuda=None`` because no CUDA generator exists there.  The field must
    still be present, and a CUDA resume must carry a non-empty list of states.  The flow setter is a no-op when the
    model has no private generator or the saved state is ``None``; the current acquisition checkpoint contract still
    requires the flow field so that generator-bearing resumes cannot silently continue without their state.
    """
    out = []
    if require_ema and not checkpoint.get("ema"):
        out.append("--resume: the checkpoint has no EMA state; refusing to continue with a fresh EMA")
    for field in ("rng_python", "rng_cpu", "rng_flow"):
        if field not in checkpoint or checkpoint[field] is None:
            out.append(f"--resume: the checkpoint has no {field} random-generator state; refusing to continue with fresh state")
    if "rng_cuda" not in checkpoint:
        out.append("--resume: the checkpoint has no rng_cuda random-generator state field; cannot validate the resume")
    elif device_type == "cuda" and (not isinstance(checkpoint["rng_cuda"], list) or not checkpoint["rng_cuda"]):
        out.append("--resume: the checkpoint has no non-empty CUDA random-generator state list; refusing to continue with fresh state")
    clip_stats = checkpoint.get("clip_stats")
    if (not isinstance(clip_stats, dict)
            or any(not isinstance(clip_stats.get(field), dict) for field in ("n", "hit", "peak"))):
        out.append("--resume: the checkpoint has no valid clip_stats state (n/hit/peak); refusing to continue with fresh clipping statistics")
    return out


def empty_pool_problems(pool_sizes: dict, requests: dict) -> list:
    """Pools that a step asks rows from and that are empty; [] = none. A request of zero is an intentional zero share.
    A pool that is requested and not listed is treated as empty (it cannot be drawn from)."""
    out = []
    for name, n in requests.items():
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            out.append(f"{name} pool: the number of rows requested per step is not a non-negative integer ({n!r})")
        elif n > 0 and int(pool_sizes.get(name, 0)) <= 0:
            out.append(f"empty {name} pool: {n} rows requested per step but the effective pool is empty after language/exclusion/cap/duration filtering")
    return out


def nonfinite_grad_problem(step: int, backbone_norm, encoder_norm):
    """A message when a pre-clip gradient norm is NaN or infinite (the optimizer step must not happen), else None."""
    bad = [f"{n}={v}" for n, v in (("backbone", backbone_norm), ("encoder", encoder_norm)) if not (isinstance(v, (int, float)) and math.isfinite(v))]
    return f"non-finite gradient norm at step {step} ({', '.join(bad)}): refusing optimizer step" if bad else None


def finite_state_problem(named, ema_shadow, step: int):
    """A message when a trained parameter or an averaged tensor holds a non-finite value (the state must not be saved
    or reported COMPLETE), else None. `named`: iterable of (name, tensor); `ema_shadow`: {name: tensor} or None."""
    import torch
    for where, items in (("parameter", named), ("EMA", (ema_shadow or {}).items())):
        for name, t in items:
            if torch.is_tensor(t) and t.is_floating_point() and not bool(torch.isfinite(t).all()):
                return f"non-finite {where} state at step {step} ({name}); not saving"
    return None


# ---- recovery cadence (docs/RECOVERY_CHECKPOINTS.md section 8.1) ---------------------------------------------------
RECOVERY_TIERS = ((30.0, None), (60.0, 15.0), (120.0, 10.0), (math.inf, 5.0))      # (expected minutes up to, cadence in minutes or None)


def recovery_cadence_minutes(expected_minutes: float):
    """The tier's cadence in minutes, or None when no extra recovery point is written (up to 30 minutes)."""
    if not (isinstance(expected_minutes, (int, float)) and math.isfinite(expected_minutes) and expected_minutes > 0):
        raise ValueError(f"expected minutes must be a finite number > 0, not {expected_minutes!r}")
    for upto, cadence in RECOVERY_TIERS:
        if expected_minutes <= upto:
            return cadence
    raise AssertionError("unreachable")


def recovery_interval_steps(expected_minutes: float, seconds_per_step: float, multiple: int = 50):
    """The FIXED recovery interval in steps for a training of that expected duration, or None. Fixed before the run from
    a MEASURED step time, rounded down to a multiple of `multiple` (never 0): every arm of a block shares its steps."""
    if not (isinstance(seconds_per_step, (int, float)) and math.isfinite(seconds_per_step) and seconds_per_step > 0):
        raise ValueError(f"seconds per step must be a finite number > 0, not {seconds_per_step!r}")
    cadence = recovery_cadence_minutes(expected_minutes)
    if cadence is None:
        return None
    return max(multiple, int(cadence * 60.0 / seconds_per_step) // multiple * multiple)


def recovery_steps(total_steps: int, interval: int | None, scientific_steps, near: float = 0.2) -> list:
    """The steps at which a recovery point is written: every `interval` steps, EXCEPT a step that has a scientific save
    (that checkpoint is itself a recovery point) and a step at most `near` × interval BEFORE the next scientific save
    (no duplicate write), and never the last step. The longest stretch without any valid point is then at most
    (1 + near) × interval."""
    if not interval:
        return []
    sci = sorted(set(int(s) for s in scientific_steps))
    out = []
    for s in range(interval, total_steps, interval):
        nxt = next((x for x in sci if x >= s), None)
        if nxt is not None and nxt - s <= near * interval:
            continue
        out.append(s)
    return out


def longest_unprotected_stretch(total_steps: int, recovery, scientific_steps) -> int:
    """The largest number of steps between two consecutive valid points (start, recovery, scientific, end)."""
    pts = sorted({0, int(total_steps)} | {int(x) for x in recovery} | {int(x) for x in scientific_steps if x <= total_steps})
    return max(b - a for a, b in zip(pts, pts[1:]))
