#!/usr/bin/env python3
"""Safe rendering of queue-entry commands (the worker's single .format pass).

The queue worker interpolates every string field of an entry with
``value.format(**ctx)`` (``standalone/queue_worker.py`` ``interpolate``),
where ctx has exactly the keys root/evac/coord/runtime/run_dir/python/
pocket/training/metadata/host. A literal ``{...}`` in a shell snippet (e.g.
an inline ``python3 -c 'json.dump({"status": ...})'`` results writer) is
therefore parsed as a format field: an unknown name raises KeyError and the
worker dies as WORKER_EXCEPTION before anything runs (2026-12-16 D1
incident; 2026-12-26 Tamil SCORE incident, where the builder's own
``.format`` additionally ate one escaping level). Literal braces in the
*stored* command must be doubled (``{{`` / ``}}``); a builder template that
itself calls ``.format(...)`` needs one more level in its source
(``{{{{`` in the builder -> ``{{`` stored -> ``{`` in the shell command).

This module mirrors that single pass exactly, with validation instead of a
bare KeyError:

- ``render_command(template, run_dir, extra_ctx=None)`` validates that
  every single-brace field in ``template`` is supplied by the render ctx
  (``run_dir`` plus ``extra_ctx``), then returns
  ``template.format(**ctx)`` -- byte-identical to the worker's pass.
  Unbalanced braces, unknown/positional fields and attribute/index access
  raise ``ValueError`` (never ``KeyError``/``IndexError``). Because the
  field subset is checked before formatting, no placeholder can survive
  the pass: ``str.format`` either substitutes every field or raises.
- ``validate_command(cmd, allowed=None)`` returns the list of problems
  with a *stored* command against the full worker ctx (empty = the worker
  pass will succeed). Builders/preflight can call it without rendering.
- ``escape_literal(text)`` converts a shell-literal snippet to stored
  form by doubling every brace. Compose in builders as
  ``escape_literal(snippet) + " {run_dir}/results.json"`` (applying it
  twice, or quadruple-bracing in an f-string/``.format`` template, when
  the builder itself formats).

Pure stdlib; safe to import on the development machine and on workers.
"""
import string

WORKER_CTX_FIELDS = frozenset(
    {"root", "evac", "coord", "runtime", "run_dir", "python",
     "pocket", "training", "metadata", "host"})

__all__ = ["WORKER_CTX_FIELDS", "escape_literal", "validate_command",
           "render_command"]


def escape_literal(text):
    """Shell-literal -> stored form: double every brace so the worker's
    single ``.format`` pass reproduces ``text`` byte-for-byte."""
    return text.replace("{", "{{").replace("}", "}}")


def _problems(template, allowed):
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        return [f"unbalanced braces ({exc}); double literal braces "
                f"as {{{{...}}}} for the worker format pass"]
    problems = []
    for _literal, field, spec, _conv in parsed:
        if field is None:
            continue
        base = field.split(".")[0].split("[")[0]
        if field == "" or base == "" or base.isdigit():
            problems.append(
                f"positional format field {{{field}}} has no worker ctx "
                f"entry; use a named {{{{run_dir}}}}-style field or double "
                f"literal braces")
        elif base not in allowed:
            problems.append(
                f"unknown format field {field!r} not in ctx "
                f"{sorted(allowed)}; a literal {{{field}}} here dies as "
                f"KeyError/WORKER_EXCEPTION in the worker -- escape it "
                f"as {{{{{field}}}}} (escape_literal) or supply the field")
        elif field != base:
            problems.append(
                f"format field {field!r} uses attribute/index access; "
                f"only bare field names ({sorted(allowed)}) are allowed")
        if spec and ("{" in spec or "}" in spec):
            problems.append(
                f"format field {field!r} has a nested format spec "
                f"{spec!r}; the worker ctx pass does not support nesting")
    return problems


def validate_command(cmd, allowed=None):
    """Problems with a stored command under the worker's format pass.
    ``allowed`` defaults to the full worker ctx; empty list = valid."""
    if not isinstance(cmd, str):
        return [f"command is not a string ({type(cmd).__name__})"]
    allowed_set = WORKER_CTX_FIELDS if allowed is None else set(allowed)
    problems = _problems(cmd, allowed_set)
    if problems:
        return problems
    try:  # catch invalid format specs/conversions ({run_dir:d}, {run_dir!z}) the field scan cannot see
        cmd.format(**{k: "" for k in allowed_set})
    except Exception as exc:  # noqa: BLE001 - any format-pass failure is a dispatch failure
        return [f"worker format pass would fail: {type(exc).__name__}: {exc}"]
    return []


def render_command(template, run_dir, extra_ctx=None):
    """Render a stored command exactly as the worker does, safely.

    ``ctx`` is ``{"run_dir": str(run_dir)}`` updated with ``extra_ctx``.
    Raises ``ValueError`` listing every problem (unbalanced braces,
    unknown/positional/attribute fields) instead of leaking the worker's
    bare ``KeyError``."""
    if not isinstance(template, str):
        raise ValueError(f"template is not a string ({type(template).__name__})")
    ctx = {"run_dir": str(run_dir)}
    if extra_ctx:
        ctx.update(extra_ctx)
    problems = _problems(template, frozenset(ctx))
    if problems:
        raise ValueError("invalid command template: " + "; ".join(problems))
    try:
        return template.format(**ctx)
    except (KeyError, IndexError, AttributeError, ValueError) as exc:
        raise ValueError(
            f"worker format pass failed: {type(exc).__name__}: {exc}") from exc
