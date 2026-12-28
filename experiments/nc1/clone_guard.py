#!/usr/bin/env python3
"""Fail-closed guards for cloned queue entries (2026-12-27 LAN-night defects).

Hand-cloning a queue entry with ``str.replace`` caused five distinct
production failures on the night of 2026-12-27 (evidence:
``reviews/20261227_night2/NIGHT2_RECEIPT.md`` addendum, ledger S74-06):

D1  A checkpoint substitution silently no-opped because the clone script
    searched for the ``$HOME/...`` form while the stored command carried
    the expanded absolute path (or vice versa). The entry then measured
    the *parent* checkpoint while claiming to measure the donor.
D2  ``run.sh gen`` takes the eval-bundle revision from BOTH the
    ``UPB_EVAL_UPBN_REV`` env and a positional REV argument, and the
    positional silently wins (``run.sh`` overwrites the env with ``$REV``).
    A clone that updated only one slot queued generation under the wrong
    bundle and died with CONTRACT_VIOLATION only after queueing, when the
    bundle's ``upbn/encoder.py`` did not match the checkpoint's
    training-time ``config.sources`` hash.
D3  Stored SCORE commands carry ``{run_dir}`` (worker-substituted) and
    doubled ``{{ }}`` literals (worker-unescaped). Re-running or retrying
    such a command by hand with a naive ``.format()``/``.replace()``
    breaks both: literal dicts die as format fields, placeholders leak
    into shell commands.
D4  A scoring-selection filter keyed on ``id.endswith("SCORE")`` missed
    SCORE entries whose ids end in the arm name (``...-R4DONOR``), so
    finished generations were never scored by that path.
D5  The worker wrapper marked GEN entries INCONCLUSIVE on COMPLETE
    producer artifacts (status-taxonomy mismatch, S74-03 family), which
    blocked the dependent SCORE even though every contract check passed
    and the wavs were on disk.

This module is the structural fix surface: small pure-stdlib helpers a
clone/queue script calls instead of bare ``str.replace`` / suffix
filters / dual-rev handling. ``torch`` is imported lazily and only as a
guarded fallback (see ``training_encoder_sha256``).

Usage sketch (clone with verification)::

    new = clone_entry(old_entry, {old_ckpt: new_ckpt}, new_id=new_id)
    verify_entry_before_queue(new, new_ckpt, bundle_dir=<pinned bundle>)

``verify_entry_before_queue`` is the pre-queue gate for D1+D2: it proves
the entry actually references the checkpoint it claims to measure, that
the env/positional bundle revs do not conflict, and that the selected
bundle's ``upbn/encoder.py`` hash equals the checkpoint's training-time
recorded hash -- before anything is queued and burned.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import string
import subprocess
from pathlib import Path

__all__ = [
    "CloneGuardError",
    "assert_substitution",
    "clone_entry",
    "resolve_bundle",
    "bundle_revs_from_entry",
    "substitute_queue_template",
    "substitute_entry_for_manual_run",
    "is_score_entry",
    "score_entry_selector",
    "score_entry_ids",
    "training_encoder_sha256",
    "bundle_encoder_sha256",
    "verify_entry_before_queue",
    "producer_allows_dependent",
]

#: run.sh steps whose positional REV argument (if any) selects the eval bundle.
_BUNDLE_STEPS_WITH_REV = ("read", "gen", "preserve", "gen-lang")
#: run.sh steps that measure a checkpoint (verify_entry_before_queue applies).
_GEN_STEPS = ("read", "gen", "preserve", "gen-lang")


class CloneGuardError(ValueError):
    """A clone/verification guard refused to proceed (fail-closed)."""


# --------------------------------------------------------------------------
# D1: fail-closed substitution
# --------------------------------------------------------------------------

def _path_form_hints(cmd: str, old: str, home: str | None) -> list[str]:
    """Near-miss diagnostics for a missing anchor (no silent no-op)."""
    hints: list[str] = []
    expanded_home = str(Path(home).expanduser()) if home else str(Path.home())
    if old.startswith("$HOME/"):
        absolute = expanded_home + old[len("$HOME"):]
        if absolute in cmd:
            hints.append(
                f"the command carries the expanded absolute form {absolute!r}, "
                f"not the $HOME form searched for -- this is the D1 form "
                f"mismatch; search for the absolute form (or expand both sides)")
    elif old.startswith("~/"):
        absolute = str(Path(old).expanduser())
        if absolute in cmd:
            hints.append(
                f"the command carries the expanded absolute form {absolute!r}, "
                f"not the ~/ form searched for")
    elif os.path.isabs(old):
        try:
            rel = os.path.relpath(old, expanded_home)
        except ValueError:
            rel = None
        if rel and not rel.startswith(".."):
            home_form = "$HOME/" + rel
            if home_form in cmd:
                hints.append(
                    f"the command carries the $HOME form {home_form!r}, not "
                    f"the absolute form searched for -- this is the D1 form "
                    f"mismatch; search for the form actually stored")
    base = Path(old).name
    if base and base not in hints:
        near = [t for t in cmd.split() if base in t][:3]
        if near:
            hints.append(
                f"tokens containing {base!r}: {near} (same file under a "
                f"different path form?)")
    return hints


def assert_substitution(cmd: str, old: str, new: str, home: str | None = None) -> str:
    """``cmd.replace(old, new)`` that refuses to no-op silently (D1).

    Raises :class:`CloneGuardError` when ``old`` does not occur in ``cmd``
    (with a form-mismatch hint when the command carries the ``$HOME`` vs
    absolute twin of ``old``), when ``old == new``, or when the
    replacement did not land. Returns the substituted command.
    """
    if not isinstance(cmd, str):
        raise CloneGuardError(f"command is not a string ({type(cmd).__name__})")
    if not old or not isinstance(old, str):
        raise CloneGuardError("substitution anchor `old` must be a non-empty string")
    if not isinstance(new, str):
        raise CloneGuardError(f"replacement `new` is not a string ({type(new).__name__})")
    if old == new:
        raise CloneGuardError(f"refusing no-op substitution {old!r} -> {new!r}")
    count = cmd.count(old)
    if count == 0:
        hints = _path_form_hints(cmd, old, home)
        hint_text = ("; ".join(hints)) if hints else "no near-miss form found in the command"
        raise CloneGuardError(
            f"substitution anchor not found: {old!r} does not occur in the "
            f"command; refusing the silent no-op clone (D1). {hint_text}")
    result = cmd.replace(old, new)
    if new not in result:
        raise CloneGuardError(
            f"substitution did not land: {new!r} absent after replacing {old!r}")
    if old not in new and old in result:
        raise CloneGuardError(
            f"substitution incomplete: anchor {old!r} still present after "
            f"replacing {count} occurrence(s)")
    return result


def clone_entry(entry: dict, replacements: dict, *, new_id: str | None = None,
                home: str | None = None) -> dict:
    """Clone a queue entry applying ``replacements`` ({old: new}) fail-closed.

    The ``command`` must contain every anchor (D1: a checkpoint clone
    whose command still points at the parent is refused here, not
    discovered after measuring the wrong checkpoint). ``result_file`` /
    ``preflight`` / ``env`` values are substituted when they carry the
    anchor; a basename-only partial match there (same file, other path
    form) is also refused. The original entry is not mutated; ``depends``
    is copied so later edits cannot alias the source entry.
    """
    if not isinstance(entry, dict):
        raise CloneGuardError(f"entry is not a dict ({type(entry).__name__})")
    if not replacements:
        raise CloneGuardError("clone_entry needs at least one replacement")
    new = dict(entry)
    if isinstance(new.get("depends"), (list, tuple)):
        new["depends"] = list(new["depends"])
    if new_id is not None:
        new["id"] = new_id
    command = new.get("command")
    if not isinstance(command, str) or not command:
        raise CloneGuardError(
            f"entry {entry.get('id')!r} has no command string to clone")
    for old, new_text in replacements.items():
        command = assert_substitution(command, old, new_text, home=home)
        for field in ("result_file", "preflight"):
            value = new.get(field)
            if not isinstance(value, str):
                continue
            if old in value:
                new[field] = assert_substitution(value, old, new_text, home=home)
            elif Path(old).name and Path(old).name in value:
                raise CloneGuardError(
                    f"clone anchor {old!r} matches {field} only by basename "
                    f"({value!r}): path-form mismatch would leave {field} "
                    f"pointing at the un-cloned file; refusing (D1)")
        env = new.get("env")
        if isinstance(env, dict):
            env = dict(env)
            for key, value in env.items():
                if isinstance(value, str) and old in value:
                    env[key] = assert_substitution(value, old, new_text, home=home)
            new["env"] = env
    new["command"] = command
    return new


# --------------------------------------------------------------------------
# D2: eval-bundle revision resolution (run.sh positional wins)
# --------------------------------------------------------------------------

def _norm_rev(rev) -> str | None:
    if rev is None:
        return None
    text = str(rev).strip()
    return text.lower() or None


def resolve_bundle(rev_env, rev_positional, *, default=None) -> str:
    """Resolve the effective eval-bundle revision the way ``run.sh`` will.

    ``run.sh`` (gen/read/preserve/gen-lang) computes
    ``REV=${N:-$(upb_commit)}`` from the *positional* argument and then
    exports ``UPB_EVAL_UPBN_REV=$REV`` over any ambient env, so when both
    slots are present the positional wins and the env is silently
    ignored (D2). This helper makes that visible:

    - both present and equal (or one a >=4-char abbreviation prefix of
      the other, i.e. the same commit): returns the longer/full form;
    - both present and different commits: raises
      :class:`CloneGuardError` naming both slots;
    - exactly one present: returns it;
    - neither: returns ``default`` if given, else raises (fail-closed:
      the caller must not guess which bundle an entry meant).
    """
    env_rev = _norm_rev(rev_env)
    pos_rev = _norm_rev(rev_positional)
    if env_rev and pos_rev:
        if env_rev == pos_rev:
            return pos_rev
        short, long_ = (env_rev, pos_rev) if len(env_rev) < len(pos_rev) else (pos_rev, env_rev)
        if len(short) >= 4 and long_.startswith(short):
            return long_
        raise CloneGuardError(
            f"eval-bundle revision conflict: env UPB_EVAL_UPBN_REV={env_rev!r} "
            f"vs positional REV={pos_rev!r}. run.sh lets the positional win "
            f"and silently overwrites the env, so the entry would generate "
            f"under bundle {pos_rev!r} while claiming {env_rev!r} (D2: the "
            f"2026-12-27 Gate1 R1 failure). Set both slots to the bundle "
            f"that matches the checkpoint's training-time sources.")
    if pos_rev:
        return pos_rev
    if env_rev:
        return env_rev
    fallback = _norm_rev(default)
    if fallback:
        return fallback
    raise CloneGuardError(
        "no eval-bundle revision supplied (env UPB_EVAL_UPBN_REV empty, no "
        "positional REV, no default): refusing to guess the bundle (D2)")


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def _env_prefix(tokens):
    env, rest = {}, []
    for tok in tokens:
        if not rest and "=" in tok and not tok.startswith("="):
            key, value = tok.split("=", 1)
            if key.isidentifier() or (key and all(c.isalnum() or c == "_" for c in key)):
                env[key] = value
                continue
        rest.append(tok)
    return env, rest


def _basename(tok: str) -> str:
    return tok.rsplit("/", 1)[-1]


def bundle_revs_from_entry(entry: dict) -> dict:
    """Parse bundle revs + checkpoint/arm from a stored entry command.

    Returns ``{env_rev, positional_rev, step, kind, arm, checkpoint,
    run_sh}`` (missing pieces are ``None``). Handles the ``run.sh``
    steps read/gen (REV = 5th arg after RESULT), preserve (3rd),
    gen-lang (6th), and direct ``run_generate.sh`` entries (OUT CKPT
    PANEL CFG..., rev only from the leading env). The env is read from
    the *leading* ``KEY=value`` prefix -- the form ``entries.py`` and
    hand-built entries store. Underivable shapes yield ``None`` fields
    rather than raising: callers decide whether that is an error.
    """
    info = {"env_rev": None, "positional_rev": None, "step": None,
            "kind": None, "arm": None, "checkpoint": None, "run_sh": None}
    if not isinstance(entry, dict):
        return info
    env, rest = _env_prefix(_tokens(entry.get("command") or ""))
    info["env_rev"] = _norm_rev(env.get("UPB_EVAL_UPBN_REV"))
    for idx, tok in enumerate(rest):
        if _basename(tok) == "run_generate.sh":
            info["kind"] = "run_generate"
            info["run_sh"] = tok
            if idx + 2 < len(rest):
                info["checkpoint"] = rest[idx + 2]
            return info
    for idx, tok in enumerate(rest):
        if _basename(tok) == "run.sh":
            info["run_sh"] = tok
            seg = rest[idx + 1:]
            if not seg:
                info["kind"] = "run_sh"
                return info
            step = seg[0]
            info["step"] = step
            info["kind"] = step
            args = seg[2:]  # skip RESULT.json
            if step in ("read", "gen") and len(args) >= 4:
                info["arm"], info["checkpoint"] = args[0], args[1]
                if len(args) >= 5:
                    info["positional_rev"] = _norm_rev(args[4])
            elif step == "preserve" and len(args) >= 2:
                info["arm"], info["checkpoint"] = args[0], args[1]
                if len(args) >= 3:
                    info["positional_rev"] = _norm_rev(args[2])
            elif step == "gen-lang" and len(args) >= 5:
                info["arm"], info["checkpoint"] = args[0], args[1]
                if len(args) >= 6:
                    info["positional_rev"] = _norm_rev(args[5])
            return info
    info["kind"] = "other"
    return info


# --------------------------------------------------------------------------
# D3: queue-template substitution for manual / stage-retry execution
# --------------------------------------------------------------------------

def substitute_queue_template(cmd: str, run_dir=None, extra_ctx=None) -> str:
    """Render a stored queue command exactly as the worker would (D3).

    The worker applies one ``str.format(**ctx)`` pass: ``{run_dir}``
    becomes the run directory and doubled ``{{``/``}}`` become literal
    braces in the shell command. Manual/stage-retry execution must
    reproduce that pass -- a naive ``.replace("{run_dir}", ...)`` leaves
    ``{{"status": ...}}`` double-braced in the shell, and a naive
    ``.format(run_dir=...)`` dies on unknown fields. This helper walks
    ``string.Formatter.parse`` (which already unescapes the literals),
    substitutes ``run_dir`` (and any ``extra_ctx`` fields), and refuses
    -- fail-closed -- any other field instead of guessing its value.
    """
    if not isinstance(cmd, str):
        raise CloneGuardError(f"command is not a string ({type(cmd).__name__})")
    ctx: dict = {}
    if run_dir is not None:
        ctx["run_dir"] = str(run_dir)
    if extra_ctx:
        ctx.update({k: str(v) for k, v in extra_ctx.items()})
    try:
        parsed = list(string.Formatter().parse(cmd))
    except ValueError as exc:
        raise CloneGuardError(
            f"unbalanced braces in stored command ({exc}); literal braces "
            f"must be doubled {{{{...}}}} for the worker format pass (D3)") from exc
    formatter = string.Formatter()
    out: list[str] = []
    for literal, field, spec, conv in parsed:
        out.append(literal)
        if field is None:
            continue
        base = field.split(".")[0].split("[")[0]
        if field == "" or base == "" or base.isdigit() or field != base:
            raise CloneGuardError(
                f"format field {{{field}}} is not a bare named field; the "
                f"worker pass supports only named ctx fields (D3)")
        if base not in ctx:
            raise CloneGuardError(
                f"unknown format field {field!r}: manual rendering has no "
                f"value for it (available: {sorted(ctx)}); supply it via "
                f"extra_ctx or double the braces if it is a literal (D3)")
        value = formatter.convert_field(ctx[base], conv) if conv else ctx[base]
        try:
            out.append(format(value, spec) if spec else str(value))
        except (ValueError, TypeError) as exc:
            raise CloneGuardError(
                f"formatting field {field!r} with spec {spec!r} failed: {exc}") from exc
    rendered = "".join(out)
    if run_dir is not None and "{run_dir}" in rendered:
        raise CloneGuardError("internal: {run_dir} survived substitution (D3)")
    return rendered


def substitute_entry_for_manual_run(entry: dict, run_dir, extra_ctx=None) -> dict:
    """Copy of ``entry`` with command/result_file/preflight/env rendered
    for manual execution under ``run_dir`` (D3). The stored original is
    not mutated."""
    if not isinstance(entry, dict):
        raise CloneGuardError(f"entry is not a dict ({type(entry).__name__})")
    new = dict(entry)
    for field in ("command", "result_file", "preflight"):
        if isinstance(new.get(field), str):
            new[field] = substitute_queue_template(new[field], run_dir, extra_ctx)
    if isinstance(new.get("env"), dict):
        env = dict(new["env"])
        for key, value in env.items():
            if isinstance(value, str):
                env[key] = substitute_queue_template(value, run_dir, extra_ctx)
        new["env"] = env
    return new


# --------------------------------------------------------------------------
# D4: exact-id SCORE selection (no suffix guessing)
# --------------------------------------------------------------------------

def is_score_entry(entry: dict) -> bool:
    """True when ``entry`` structurally is a scoring entry: its command
    runs ``preserve_score.sh`` or is a ``run.sh score`` step. Identity is
    decided by what the entry *does*, never by an id suffix (D4)."""
    if not isinstance(entry, dict):
        return False
    toks = _tokens(entry.get("command") or "")
    if any(_basename(t) == "preserve_score.sh" for t in toks):
        return True
    for idx, tok in enumerate(toks):
        if _basename(tok) == "run.sh" and idx + 1 < len(toks):
            return toks[idx + 1] == "score"
    return False


def score_entry_selector(queue, prefix=None, *, exact_ids=None) -> list[dict]:
    """Select SCORE entries from ``queue`` by exact id, not suffix (D4).

    With ``exact_ids``: entries whose id is exactly in that list
    (queue order preserved). Otherwise: SCORE entries (see
    :func:`is_score_entry`) whose id equals ``prefix`` or starts with
    ``prefix + "-"`` (a trailing ``-`` on ``prefix`` is ignored); an
    empty prefix selects every scoring entry. This finds
    ``SA-...-R4DONOR`` (a preserve_score entry whose id ends in the arm
    name) which an ``endswith("SCORE")`` filter missed, and it does not
    drag in GEN entries that merely share the prefix.
    """
    entries = [e for e in (queue or [])
               if isinstance(e, dict) and isinstance(e.get("id"), str)]
    if exact_ids is not None:
        wanted = [str(x) for x in exact_ids]
        return [e for e in entries if e["id"] in wanted]
    p = str(prefix or "").rstrip("-")
    out = []
    for e in entries:
        if is_score_entry(e) and (not p or e["id"] == p or e["id"].startswith(p + "-")):
            out.append(e)
    return out


def score_entry_ids(queue, prefix=None, *, exact_ids=None) -> list[str]:
    """Ids of :func:`score_entry_selector`, in queue order."""
    return [e["id"] for e in score_entry_selector(queue, prefix, exact_ids=exact_ids)]


# --------------------------------------------------------------------------
# Pre-queue verification (D1 + D2): checkpoint identity vs bundle sources
# --------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _encoder_hash_from_sources(sources) -> str | None:
    if not isinstance(sources, dict):
        return None
    for key in ("upbn/encoder.py", "encoder.py"):
        value = sources.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


def _sources_of(data) -> dict | None:
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("sources"), dict):
        return data["sources"]
    config = data.get("config")
    if isinstance(config, dict) and isinstance(config.get("sources"), dict):
        return config["sources"]
    return None


def training_encoder_sha256(checkpoint_path) -> tuple[str | None, str]:
    """Training-time ``upbn/encoder.py`` hash recorded for a checkpoint.

    Tries, in order: the checkpoint sidecar ``checkpoint_NNNNNN.json``
    beside the ``.pt``, the training ``config.json`` beside the
    checkpoint, then ``config.json`` in the parent directory -- each
    may carry ``sources`` (or ``config.sources``) exactly as
    ``acquire3.py`` records it inside the checkpoint. Only when no
    sidecar carries sources does it fall back to a guarded ``torch.load``
    (lazy import; ``weights_only=True`` first, then ``False`` -- load
    only checkpoints you produced/trust). Returns ``(hash|None, origin)``;
    ``None`` means NOT_RECORDED: the eval contract will fail closed.
    """
    p = Path(checkpoint_path)
    candidates: list[tuple[Path, str]] = []
    if p.suffix == ".pt":
        candidates.append((p.with_suffix(".json"), "checkpoint sidecar"))
    candidates.append((p.parent / "config.json", "train config.json beside checkpoint"))
    candidates.append((p.parent.parent / "config.json", "config.json in parent dir"))
    for candidate, label in candidates:
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            found = _encoder_hash_from_sources(_sources_of(data))
            if found:
                return found, f"{label}: {candidate}"
    try:
        import torch  # lazy: pure helpers must import without torch
    except Exception as exc:
        return None, (f"no sidecar sources; torch unavailable for guarded "
                      f"load ({type(exc).__name__}: {exc}); NOT_RECORDED")
    last_error: Exception | None = None
    for weights_only in (True, False):
        try:
            ck = torch.load(str(p), map_location="cpu", weights_only=weights_only)
            break
        except Exception as exc:  # guarded: fall through to the next mode / None
            last_error = exc
            ck = None
    else:
        ck = None
    if isinstance(ck, dict):
        found = _encoder_hash_from_sources(_sources_of(ck))
        if found:
            return found, f"torch.load(weights_only={weights_only}) ck['config']['sources']"
    detail = f"{type(last_error).__name__}: {last_error}" if last_error else "no config.sources in checkpoint"
    return None, f"no sidecar sources; guarded torch load found none ({detail}); NOT_RECORDED"


def bundle_encoder_sha256(rev=None, *, bundle_dir=None, bundle_encoder_path=None,
                          expected_encoder_sha256=None, repo_dir=None) -> tuple[str | None, str]:
    """``upbn/encoder.py`` hash of the selected eval bundle. No torch.

    Resolution order: explicit ``expected_encoder_sha256``;
    ``bundle_encoder_path`` file; ``<bundle_dir>/upbn/encoder.py``;
    ``git show <rev>:upbn/encoder.py`` in ``repo_dir``. Returns
    ``(hash|None, origin)``. The git-show path proves the revision's
    content; the worker's materialised-bundle check
    (``run_generate.sh bundle_content_valid``) remains the runtime gate.
    """
    if expected_encoder_sha256:
        return str(expected_encoder_sha256).strip().lower(), "expected_encoder_sha256 argument"
    if bundle_encoder_path:
        target = Path(bundle_encoder_path)
        if target.is_file():
            return _sha256_file(target), f"bundle encoder file: {target}"
        return None, f"bundle encoder file not found: {target}"
    if bundle_dir:
        target = Path(bundle_dir) / "upbn" / "encoder.py"
        if target.is_file():
            return _sha256_file(target), f"bundle dir: {target}"
        return None, f"bundle encoder not found: {target}"
    if rev and repo_dir:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "show", f"{rev}:upbn/encoder.py"],
                capture_output=True, timeout=60, check=False)
        except Exception as exc:
            return None, f"git show {rev}:upbn/encoder.py failed to run ({type(exc).__name__}: {exc})"
        if proc.returncode == 0 and proc.stdout:
            return _sha256_bytes(proc.stdout), f"git show {rev}:upbn/encoder.py in {repo_dir}"
        err = proc.stderr.decode("utf-8", "replace").strip()[:200]
        return None, f"git show {rev}:upbn/encoder.py in {repo_dir} rc={proc.returncode}: {err}"
    return None, ("unresolvable: supply bundle_dir=, bundle_encoder_path=, "
                  "expected_encoder_sha256=, or repo_dir= (with a rev)")


def _expand_home(path, home) -> str:
    text = str(path)
    home_text = str(Path(home).expanduser()) if home else str(Path.home())
    if text.startswith("$HOME/"):
        return home_text + text[len("$HOME"):]
    if text == "$HOME":
        return home_text
    return str(Path(text).expanduser()) if text.startswith("~/") else text


def _same_path(a, b, home) -> bool:
    na = os.path.normpath(_expand_home(a, home))
    nb = os.path.normpath(_expand_home(b, home))
    if na == nb:
        return True
    if os.path.isabs(na) and os.path.isabs(nb):
        return os.path.realpath(na) == os.path.realpath(nb)
    return False


def _repo_dir_from_run_sh(run_sh_token) -> Path | None:
    try:
        candidate = Path(run_sh_token).resolve().parents[2]
    except Exception:
        return None
    return candidate if (candidate / "upbn" / "encoder.py").is_file() else None


def verify_entry_before_queue(entry: dict, checkpoint_path, *, bundle_dir=None,
                              bundle_encoder_path=None,
                              expected_encoder_sha256=None, repo_dir=None,
                              home=None) -> dict:
    """Pre-queue gate for a generation entry (D1 + D2). Fail-closed.

    Checks, collecting every error before raising
    :class:`CloneGuardError` (returns a report dict when clean):

    1. ``checkpoint_path`` exists (``$HOME`` expanded against ``home``);
    2. the checkpoint the *entry command* names (parsed via
       :func:`bundle_revs_from_entry`) is that same path -- a clone
       whose substitution did not land is refused here, on the Mac,
       instead of measuring the parent on the worker;
    3. env vs positional bundle revs do not conflict
       (:func:`resolve_bundle`; positional-wins is made explicit);
    4. the checkpoint's training-time encoder hash (sidecar/config.json,
       else guarded torch load) equals the selected bundle's
       ``upbn/encoder.py`` hash (bundle file / expected hash / git show).

    Non-generation entries (train/smoke/score/other) get only the
    checks that apply; a generation entry whose checkpoint arg is
    unparsable is an error, not a skip. Status/id validity stays with
    ``entry_preflight`` -- this gate is about *what will be measured,
    under which bundle*.
    """
    if not isinstance(entry, dict):
        raise CloneGuardError(f"entry is not a dict ({type(entry).__name__})")
    errors: list[str] = []
    eid = entry.get("id")
    ck_text = _expand_home(checkpoint_path, home)
    ck = Path(ck_text)
    if not ck.is_file():
        errors.append(f"checkpoint does not exist: {ck_text}")
    info = bundle_revs_from_entry(entry)
    is_gen = info["kind"] in _GEN_STEPS or info["kind"] == "run_generate"
    resolved_rev = None
    try:
        resolved_rev = resolve_bundle(info["env_rev"], info["positional_rev"])
    except CloneGuardError as exc:
        if info["env_rev"] and info["positional_rev"]:
            errors.append(str(exc))
            resolved_rev = info["positional_rev"]  # what run.sh would actually use
        elif is_gen:
            # No rev in either slot: run.sh defaults to its own commit,
            # unverifiable here without more input -- fail closed unless
            # the caller pinned the bundle hash directly.
            if not (expected_encoder_sha256 or bundle_dir or bundle_encoder_path):
                errors.append(
                    f"{exc}; gen entry {eid!r} carries no explicit bundle rev "
                    f"and no bundle hash was supplied to verify against")
    if is_gen:
        entry_ck = info.get("checkpoint")
        if not entry_ck:
            errors.append(
                f"entry {eid!r} is a generation entry but its checkpoint "
                f"argument is not parsable from the command; refusing to "
                f"verify an entry whose measured checkpoint is unknown")
        elif not _same_path(entry_ck, ck_text, home):
            errors.append(
                f"entry checkpoint mismatch (D1): command measures "
                f"{_expand_home(entry_ck, home)!r} but checkpoint_path is "
                f"{ck_text!r}; the clone substitution did not land (or "
                f"wrong file supplied)")
    training_hash, training_origin = (None, "not checked (checkpoint missing)")
    bundle_hash, bundle_origin = (None, "not checked")
    if ck.is_file():
        training_hash, training_origin = training_encoder_sha256(ck)
        if not training_hash:
            errors.append(
                f"training-time encoder hash NOT_RECORDED for {ck_text}: "
                f"{training_origin}; the eval contract fails closed on "
                f"exactly this -- supply a checkpoint whose run recorded "
                f"config.sources (or its train config.json beside it)")
        repo = Path(repo_dir) if repo_dir else _repo_dir_from_run_sh(info.get("run_sh"))
        bundle_hash, bundle_origin = bundle_encoder_sha256(
            resolved_rev, bundle_dir=bundle_dir,
            bundle_encoder_path=bundle_encoder_path,
            expected_encoder_sha256=expected_encoder_sha256,
            repo_dir=repo)
        if not bundle_hash:
            errors.append(
                f"bundle encoder hash unresolvable for rev={resolved_rev!r}: "
                f"{bundle_origin}")
        elif training_hash:
            recorded = training_hash.lower()
            actual = bundle_hash.lower()
            matches = recorded == actual or (
                len(recorded) < 64 and actual.startswith(recorded))
            if not matches:
                errors.append(
                    f"eval-bundle mismatch (D2): checkpoint trained with "
                    f"upbn/encoder.py {recorded[:16]}... ({training_origin}) "
                    f"but selected bundle rev={resolved_rev!r} carries "
                    f"{actual[:16]}... ({bundle_origin}); generation would "
                    f"die CONTRACT_VIOLATION after queueing -- queue it "
                    f"under the training-time bundle")
    if errors:
        raise CloneGuardError(
            f"entry verification failed for {eid!r} ({len(errors)} error(s)):\n"
            + "\n".join(f"- {e}" for e in errors))
    return {
        "ok": True,
        "id": eid,
        "checkpoint": ck_text,
        "entry_checkpoint": _expand_home(info["checkpoint"], home) if info.get("checkpoint") else None,
        "bundle_rev": resolved_rev,
        "env_rev": info["env_rev"],
        "positional_rev": info["positional_rev"],
        "training_encoder_sha256": training_hash,
        "training_sources_origin": training_origin,
        "bundle_encoder_sha256": bundle_hash,
        "bundle_origin": bundle_origin,
    }


# --------------------------------------------------------------------------
# D5: COMPLETE producer artifacts vs wrapper verdict
# --------------------------------------------------------------------------

def producer_allows_dependent(producer: dict, result: dict | None = None,
                              allow_dependency_status=None) -> tuple[bool, str]:
    """May a dependent SCORE run behind ``producer``? (D5)

    The worker's legacy status can read INCONCLUSIVE for a producer
    whose artifacts are COMPLETE on disk (wrapper/producer taxonomy
    mismatch -- the 2026-12-27 interp GENs: rc 0, 100 wavs, all
    contract checks PASS, yet SCORE stayed blocked). Artifacts are
    authoritative over the wrapper label, but only when they are
    *verified* complete: raw status COMPLETE, rc 0 (when recorded),
    and ``artifact_state == READY`` or ``verified is True``. Anything
    less fails closed. Returns ``(allowed, reason)`` -- advisory for
    entry builders until the worker itself is redeployed; it never
    upgrades FAILED/killed/stale producers.
    """
    if not isinstance(producer, dict):
        return False, f"producer is not a dict ({type(producer).__name__})"
    status = producer.get("status")
    if allow_dependency_status is not None and status in set(allow_dependency_status):
        return True, f"producer status {status!r} is in allow_dependency_status"
    if status == "PASS":
        return True, "producer status PASS"
    raw = str(producer.get("raw_status")
              or (result or {}).get("status") or "").upper()
    rc = producer.get("returncode")
    if rc not in (0, None):
        return False, f"producer returncode={rc!r} (raw_status={raw!r}): not complete"
    if raw != "COMPLETE":
        return False, (f"producer not COMPLETE on disk: status={status!r} "
                       f"raw_status={raw!r} artifact_state={producer.get('artifact_state')!r}")
    if producer.get("artifact_state") == "READY" or producer.get("verified") is True:
        return True, (f"producer COMPLETE on disk (raw_status COMPLETE, "
                      f"artifact_state={producer.get('artifact_state')!r}, "
                      f"verified={producer.get('verified')!r}) despite "
                      f"status={status!r}: wrapper taxonomy mismatch, "
                      f"artifacts authoritative (D5)")
    return False, (f"raw_status COMPLETE but artifacts unverified: "
                   f"artifact_state={producer.get('artifact_state')!r} "
                   f"verified={producer.get('verified')!r}; fail-closed (D5)")
