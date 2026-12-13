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
import os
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
            if not stored.get(role):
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


_CK = re.compile(r"\Acheckpoint_([0-9]+)\.pt\Z")
_CK_TMP = re.compile(r"\Acheckpoint_([0-9]+)\.pt\.tmp(?:\.[0-9]+\.[0-9A-Fa-f]+)?\Z")
_IDX = re.compile(r"\Acheckpoint_([0-9]+)\.json\Z")
_IDX_TMP = re.compile(r"\Acheckpoint_([0-9]+)\.json\.tmp(?:\.[0-9]+\.[0-9A-Fa-f]+)?\Z")


def checkpoint_leftovers(out_dir) -> dict[str, list[Path]]:
    """Classify incomplete scientific-save artifacts without treating them as checkpoints.

    The lists are informational and deliberately include only exact scientific
    names.  Temporary files, a published checkpoint without its index, and an
    index without its checkpoint are all incomplete artifacts: they are never
    selected as a resume source and never count as a later checkpoint.
    """
    out_dir = Path(out_dir)
    found = {"temporary": [], "checkpoint_without_index": [], "index_without_checkpoint": []}
    if not out_dir.is_dir():
        return found
    for p in out_dir.iterdir():
        if _CK_TMP.match(p.name) or _IDX_TMP.match(p.name):
            found["temporary"].append(p)
        elif _CK.match(p.name) and not p.with_suffix(".json").is_file():
            found["checkpoint_without_index"].append(p)
        elif _IDX.match(p.name) and not p.with_suffix(".pt").is_file():
            found["index_without_checkpoint"].append(p)
    for value in found.values():
        value.sort(key=lambda p: p.name)
    return found


def incomplete_checkpoint_artifacts(path) -> list[Path]:
    """Return artifacts that a retry of this exact save may quarantine.

    A complete checkpoint/index pair is intentionally absent from this list;
    callers must continue to refuse it as an existing target.  The artifacts
    here are only the names that can be left by an interrupted publication.
    """
    path = Path(path)
    index = path.with_suffix(".json")
    candidates = []
    if path.parent.is_dir():
        for candidate in path.parent.iterdir():
            if _CK_TMP.match(candidate.name) and candidate.name.startswith(path.name + ".tmp."):
                candidates.append(candidate)
            elif _IDX_TMP.match(candidate.name) and candidate.name.startswith(index.name + ".tmp."):
                candidates.append(candidate)
    # Keep accepting the fixed names from an interrupted pre-8a writer.
    candidates.extend([path.with_name(path.name + ".tmp"), index.with_name(index.name + ".tmp")])
    path_present = path.exists() or path.is_symlink()
    index_present = index.exists() or index.is_symlink()
    if path_present and not index.is_file():
        candidates.append(path)
        if index_present:
            candidates.append(index)
    elif index_present and not path.is_file():
        candidates.append(index)
        if path_present:
            candidates.append(path)
    unique = []
    seen = set()
    for candidate in candidates:
        if (candidate.exists() or candidate.is_symlink()) and candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
    unique.sort(key=lambda p: p.name)
    return unique


def quarantine_incomplete_checkpoint_artifacts(path) -> list[Path]:
    """Move retryable interrupted-save artifacts aside, preserving their bytes."""
    moved = []
    for source in incomplete_checkpoint_artifacts(path):
        target = source.with_name(source.name + ".interrupted")
        serial = 1
        while target.exists() or target.is_symlink():
            target = source.with_name(source.name + f".interrupted.{serial}")
            serial += 1
        source.replace(target)
        moved.append(target)
    if moved:
        fd = os.open(Path(path).parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return moved


def _read_checkpoint_index(resume_path):
    resume_path = Path(resume_path)
    if not resume_path.is_file():
        return None, None, [f"--resume: {resume_path} does not exist"]
    if _CK.fullmatch(resume_path.name) is None:
        return None, None, [f"--resume: {resume_path.name} is not a published checkpoint; temporary or quarantined files are not resume sources"]
    index = resume_path.with_name(resume_path.stem + ".json")
    try:
        rec = json.loads(index.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None, [f"--resume: {resume_path.name} has no index file beside it: an unindexed checkpoint is not a verified state"]
    except (OSError, ValueError) as exc:
        return None, None, [f"--resume: the index of {resume_path.name} cannot be read ({type(exc).__name__})"]
    if not isinstance(rec, dict):
        return None, None, [f"--resume: the index of {resume_path.name} is not a JSON object"]
    return rec, None, []


def _checkpoint_file_hash_problem(resume_path) -> tuple[object | None, str | None]:
    resume_path = Path(resume_path)
    try:
        actual = sha256_file(resume_path)
    except OSError as exc:
        return None, f"--resume: {resume_path.name} cannot be read ({type(exc).__name__})"
    return actual, None


def _is_valid_checkpoint_file(path: Path) -> bool:
    """Whether an exact scientific checkpoint is complete and hash-valid."""
    path = Path(path)
    match = _CK.fullmatch(path.name)
    if not match or not path.is_file():
        return False
    index = path.with_suffix(".json")
    try:
        rec = json.loads(index.read_text(encoding="utf-8"))
        if not isinstance(rec, dict) or type(rec.get("step")) is not int:
            return False
        if rec["step"] != int(match.group(1)) or not isinstance(rec.get("full_sha256"), str):
            return False
        return rec["full_sha256"] == sha256_file(path)
    except (OSError, ValueError, TypeError):
        return False


def _checkpoint_directory_problems(out_dir, resume_path, resume_step: int) -> list[str]:
    out_dir, resume_path = Path(out_dir), Path(resume_path)
    later = []
    foreign_same_step = []
    for p in (out_dir.iterdir() if out_dir.is_dir() else []):
        m = _CK.fullmatch(p.name)
        if not m:
            continue
        # A file reached before its index publication is an interrupted-save
        # leftover.  It is refused when named as the source, but it must not
        # deadlock a resume from the previous valid checkpoint (section 9/F9).
        if not _is_valid_checkpoint_file(p):
            continue
        step = int(m.group(1))
        if step > resume_step:
            later.append((step, p.name))
        elif step == resume_step and p.resolve() != resume_path.resolve():
            foreign_same_step.append(p.name)
    out = []
    if later:
        _, later_name = max(later, key=lambda item: (item[0], item[1]))
        out.append(f"--resume: {out_dir} already holds {later_name} beyond resume step {resume_step}; "
                   "resume from the latest verified checkpoint or use a fresh directory")
    if foreign_same_step:
        out.append(f"--resume: {out_dir} already holds {sorted(foreign_same_step)[-1]} at the same resume step {resume_step}; "
                   "a foreign checkpoint must be moved aside before continuing")
    return out


def checkpoint_index_step(resume_path) -> tuple[int | None, list[str]]:
    """Read the indexed step without deserializing the checkpoint pickle.

    The caller must still run :func:`checkpoint_index_problems` before loading the checkpoint; this helper only
    obtains the step needed to perform those checks before ``torch.load``.
    """
    resume_path = Path(resume_path)
    rec, _, out = _read_checkpoint_index(resume_path)
    if not isinstance(rec, dict):
        return None, out
    step = rec.get("step")
    if type(step) is not int or step < 0:
        out.append(f"--resume: the index of {resume_path.name} names invalid step {step!r}")
        return None, out
    filename_match = _CK.match(resume_path.name)
    if filename_match and int(filename_match.group(1)) != step:
        out.append(f"--resume: the filename {resume_path.name} names step {filename_match.group(1)}, not {step}")
    return (step if not out else None), out


def checkpoint_index_payload(out_dir, resume_path) -> tuple[int | None, bytes | None, list[str]]:
    """Return the verified checkpoint bytes so the loader consumes the exact bytes that were hashed."""
    resume_path = Path(resume_path)
    rec, payload, out = _read_checkpoint_index(resume_path)
    if not isinstance(rec, dict):
        return None, None, out
    step = rec.get("step")
    if type(step) is not int or step < 0:
        out.append(f"--resume: the index of {resume_path.name} names invalid step {step!r}")
        return None, None, out
    filename_match = _CK.match(resume_path.name)
    if filename_match and int(filename_match.group(1)) != step:
        out.append(f"--resume: the filename {resume_path.name} names step {filename_match.group(1)}, not {step}")
    try:
        payload = resume_path.read_bytes()
    except OSError as exc:
        out.append(f"--resume: {resume_path.name} cannot be read ({type(exc).__name__})")
    else:
        if rec.get("full_sha256") != hashlib.sha256(payload).hexdigest():
            out.append(f"--resume: {resume_path.name} is not the file its index describes (sha256 differs): a torn or replaced checkpoint")
    out += _checkpoint_directory_problems(out_dir, resume_path, step)
    return (step, payload, out) if not out else (None, None, out)


def open_verified_checkpoint(out_dir, resume_path):
    """Open a verified checkpoint once and rewind it, so validation and deserialization share one file handle."""
    resume_path = Path(resume_path)
    rec, _, out = _read_checkpoint_index(resume_path)
    if not isinstance(rec, dict):
        return None, None, None, out
    step = rec.get("step")
    if type(step) is not int or step < 0:
        out.append(f"--resume: the index of {resume_path.name} names invalid step {step!r}")
        return None, None, None, out
    filename_match = _CK.match(resume_path.name)
    if filename_match and int(filename_match.group(1)) != step:
        out.append(f"--resume: the filename {resume_path.name} names step {filename_match.group(1)}, not {step}")
    fh = None
    try:
        fh = resume_path.open("rb")
        h = hashlib.sha256()
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
        actual = h.hexdigest()
    except OSError as exc:
        if fh is not None:
            fh.close()
        out.append(f"--resume: {resume_path.name} cannot be read ({type(exc).__name__})")
        return None, None, None, out
    if rec.get("full_sha256") != actual:
        fh.close()
        out.append(f"--resume: {resume_path.name} is not the file its index describes (sha256 differs): a torn or replaced checkpoint")
        return None, None, None, out
    out += _checkpoint_directory_problems(out_dir, resume_path, step)
    if out:
        fh.close()
        return None, None, None, out
    fh.seek(0)
    return step, fh, actual, []


def checkpoint_index_problems(out_dir, resume_path, resume_step: int) -> list:
    """Why `resume_path` cannot be trusted as the point to continue from inside `out_dir`; [] = none. The checkpoint's
    index file must exist beside it, name the same step and the file's own SHA-256; and no later checkpoint may exist
    in the output directory (resuming behind it would leave newer, now foreign, files in the run)."""
    out_dir, resume_path = Path(out_dir), Path(resume_path)
    rec, _, out = _read_checkpoint_index(resume_path)
    if isinstance(rec, dict):
        filename_match = _CK.match(resume_path.name)
        if filename_match and int(filename_match.group(1)) != resume_step:
            out.append(f"--resume: the filename {resume_path.name} names step {filename_match.group(1)}, not {resume_step}")
        if type(rec.get("step")) is not int or rec.get("step") != resume_step:
            out.append(f"--resume: the index of {resume_path.name} names step {rec.get('step')}, not {resume_step}")
        actual, read_problem = _checkpoint_file_hash_problem(resume_path)
        if read_problem:
            out.append(read_problem)
        elif rec.get("full_sha256") != actual:
            out.append(f"--resume: {resume_path.name} is not the file its index describes (sha256 differs): a torn or replaced checkpoint")
    out += _checkpoint_directory_problems(out_dir, resume_path, resume_step)
    return out


def existing_checkpoint_problem(path, step: int) -> str | None:
    """A refusal message when a save would silently adopt bytes already at its checkpoint path."""
    path = Path(path)
    index = path.with_name(path.stem + ".json")
    if path.exists() or path.is_symlink() or index.exists() or index.is_symlink():
        return (f"refusing to reuse existing checkpoint {path} at step {step}: stale or foreign bytes must never "
                "stand as this run's checkpoint")
    return None


def checkpoint_state_problems(checkpoint: dict, device_type: str, require_ema: bool, require_flow_rng: bool = True) -> list[str]:
    """Refuse resume payloads that would make the trainer fall back to fresh EMA or generator state.

    The CPU trainer deliberately stores ``rng_cuda=None`` because no CUDA generator exists there.  The field must
    still be present, and a CUDA resume must carry a non-empty list of states.  The flow setter is a no-op when the
    model has no private generator or the saved state is ``None``; the current acquisition checkpoint contract still
    requires the flow field so that generator-bearing resumes cannot silently continue without their state.
    """
    out = []
    if require_ema and (not isinstance(checkpoint.get("ema"), dict) or not checkpoint["ema"]):
        out.append("--resume: the checkpoint has no EMA state; refusing to continue with a fresh EMA")
    for field in ("rng_python", "rng_cpu"):
        if field not in checkpoint or checkpoint[field] is None:
            out.append(f"--resume: the checkpoint has no {field} random-generator state; refusing to continue with fresh state")
    if "rng_flow" not in checkpoint or (require_flow_rng and checkpoint["rng_flow"] is None):
        out.append("--resume: the checkpoint has no rng_flow random-generator state; refusing to continue with fresh state")
    elif not require_flow_rng and checkpoint["rng_flow"] is not None:
        out.append("--resume: the checkpoint has flow-generator state but the model has no private flow generator")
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
    bad = [f"{n}={v}" for n, v in (("backbone", backbone_norm), ("encoder", encoder_norm))
           if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))]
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
    if not (isinstance(expected_minutes, (int, float)) and not isinstance(expected_minutes, bool)
            and math.isfinite(expected_minutes) and expected_minutes > 0):
        raise ValueError(f"expected minutes must be a finite number > 0, not {expected_minutes!r}")
    for upto, cadence in RECOVERY_TIERS:
        if expected_minutes <= upto:
            return cadence
    raise AssertionError("unreachable")


def recovery_interval_steps(expected_minutes: float, seconds_per_step: float, multiple: int = 50):
    """The FIXED recovery interval in steps for a training of that expected duration, or None. Fixed before the run from
    a MEASURED step time, rounded down to a multiple of `multiple` (never 0): every arm of a block shares its steps."""
    if not isinstance(multiple, int) or isinstance(multiple, bool) or multiple <= 0:
        raise ValueError(f"multiple must be a positive integer, not {multiple!r}")
    if not (isinstance(seconds_per_step, (int, float)) and not isinstance(seconds_per_step, bool)
            and math.isfinite(seconds_per_step) and seconds_per_step > 0):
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
    if interval is None:
        return []
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps < 0:
        raise ValueError(f"total steps must be a non-negative integer, not {total_steps!r}")
    if not isinstance(interval, int) or isinstance(interval, bool) or interval <= 0:
        raise ValueError(f"interval must be a positive integer or None, not {interval!r}")
    sci = sorted({int(s) for s in scientific_steps if 0 <= int(s) <= total_steps})
    out = []
    for s in range(interval, total_steps, interval):
        nxt = next((x for x in sci if x >= s), None)
        if nxt is not None and nxt - s <= near * interval:
            continue
        out.append(s)
    return out


def longest_unprotected_stretch(total_steps: int, recovery, scientific_steps) -> int:
    """The largest number of steps between two consecutive valid points (start, recovery, scientific, end)."""
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps < 0:
        raise ValueError(f"total steps must be a non-negative integer, not {total_steps!r}")
    pts = {0, total_steps}
    pts |= {int(x) for x in recovery if 0 <= int(x) <= total_steps}
    pts |= {int(x) for x in scientific_steps if 0 <= int(x) <= total_steps}
    ordered = sorted(pts)
    return max((b - a for a, b in zip(ordered, ordered[1:])), default=0)
