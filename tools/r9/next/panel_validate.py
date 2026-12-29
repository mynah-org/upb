#!/usr/bin/env python3
"""Fail-closed validator for generation panels (PANEL.jsonl).

Usage: panel_validate.py PANEL.jsonl [--gen-dir DIR] [--gen-dir-warn-only]

Exit 0 only when the panel is clean; exit 2 with every violation listed
(row by row) otherwise. Checks:

- required fields per row: ``filename``, ``audio``, ``ipa``, ``language``
  (the eval identity fields: filename keys the wavs, ipa is the target
  text, language groups the rows -- ``scripts/eval_upb_native.py``
  ``choose_rows``/``assign_prompts``);
- prompt admissibility mirroring the pinned eval semantics in
  ``scripts/eval_upb_native.py`` ``select_prompt`` (lines 99-116 in the
  repo copy): ``prompt_audio`` present; ``realpath(prompt_audio) !=
  realpath(audio)`` (else ``prompt_is_target_recording``); a
  ``self_prompt`` + ``split`` row must not overlap in time
  (``target_start_s >= prompt_s``, both present); ``prompt_ipa`` (when
  present) stripped must differ from ``ipa`` stripped (else
  ``prompt_shares_target_text``);
- ``prompt_source_filename`` (when present) must differ from ``filename``
  (builder provenance of the independent prompt donor; the 2026-12-26
  Tamil self-prompt defect);
- ``filename`` unique across the panel;
- ``audio`` exists on disk, and ``prompt_audio`` exists (mirroring eval's
  post-assignment existence check, ``eval_upb_native.py`` line 546);
- ``--gen-dir DIR``: a pre-existing ``DIR/results.json`` is failed-attempt
  residue that must never be readable as a current result -- a violation
  by default, downgraded to a warning with ``--gen-dir-warn-only``.

Deliberately stricter than ``select_prompt`` (fail-closed): ``prompt_ipa``
equality is flagged even for a valid self-split (``select_prompt``
returns ``self_split`` before the prompt_ipa check), and ``prompt_audio``
is required on every row (``assign_prompts`` could synthesize a
``speaker_mate`` prompt, but a panel silently relying on synthesis hides
exactly the missing-prompt defect class this gate exists to catch).

Pure stdlib. ``validate_panel(path, gen_dir=None, gen_dir_strict=True)``
returns ``(violations, warnings, n_rows)``; ``main(argv)`` is the CLI.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REQUIRED_FIELDS = ("filename", "audio", "ipa", "language")


def _label(row, lineno):
    fn = row.get("filename") if isinstance(row, dict) else None
    return f"row {lineno}" + (f" ({fn!r})" if fn else "")


def validate_panel(panel_path, gen_dir=None, gen_dir_strict=True):
    """-> (violations, warnings, n_rows). Fail-closed: an unreadable or
    malformed panel is a violation, never a silent pass."""
    violations, warnings = [], []
    try:
        lines = Path(panel_path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [f"panel unreadable: {panel_path}: {type(exc).__name__}: {exc}"], warnings, 0
    rows = []
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            violations.append(f"row {lineno}: malformed JSON ({exc})")
            continue
        if not isinstance(row, dict):
            violations.append(f"row {lineno}: not a JSON object")
            continue
        rows.append((lineno, row))
    if not rows and not violations:
        violations.append("panel has no rows")

    seen_filenames = {}
    for lineno, row in rows:
        label = _label(row, lineno)
        for field in REQUIRED_FIELDS:
            value = row.get(field)
            if value is None or (isinstance(value, str) and not value.strip()):
                violations.append(f"{label}: missing required field {field!r}")
        filename = row.get("filename")
        if filename:
            if filename in seen_filenames:
                violations.append(
                    f"{label}: duplicate filename (first seen at row "
                    f"{seen_filenames[filename]}); wav paths would collide")
            else:
                seen_filenames[filename] = lineno

        audio = row.get("audio")
        prompt = row.get("prompt_audio")
        if not prompt:
            violations.append(
                f"{label}: missing prompt_audio (no_prompt_audio); row has "
                f"no admissible own prompt")
        elif audio and os.path.realpath(str(prompt)) == os.path.realpath(str(audio)):
            violations.append(
                f"{label}: prompt_is_target_recording: realpath(prompt_audio) "
                f"== realpath(audio) ({os.path.realpath(str(audio))})")

        if row.get("prompt_ipa") is not None and row.get("ipa") is not None:
            if str(row["prompt_ipa"]).strip() == str(row["ipa"]).strip():
                violations.append(
                    f"{label}: prompt_shares_target_text: prompt_ipa == ipa")
        if row.get("prompt_source_filename") is not None and filename:
            if str(row["prompt_source_filename"]) == str(filename):
                violations.append(
                    f"{label}: prompt_source_filename == filename "
                    f"({filename!r}); prompt donor is the target row itself")

        split = row.get("split") or {}
        if row.get("self_prompt") and split:
            ps, ts = split.get("prompt_s"), split.get("target_start_s")
            try:
                overlap = ps is None or ts is None or float(ts) < float(ps)
            except (TypeError, ValueError):
                overlap = True
            if overlap:
                violations.append(
                    f"{label}: self_prompt_overlaps_target: split "
                    f"prompt_s={ps!r} target_start_s={ts!r}")

        if audio and not Path(str(audio)).is_file():
            violations.append(f"{label}: audio not found: {audio}")
        if prompt and not Path(str(prompt)).is_file():
            violations.append(f"{label}: prompt_audio not found: {prompt}")

    if gen_dir:
        stale = Path(gen_dir) / "results.json"
        if stale.is_file():
            msg = (f"gen-dir {gen_dir}: stale results.json present "
                   f"({stale}); failed-attempt residue must not be readable "
                   f"as a current result")
            (violations if gen_dir_strict else warnings).append(msg)
    return violations, warnings, len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("panel", help="panel PANEL.jsonl to validate")
    ap.add_argument("--gen-dir", help="generation output dir to check for "
                                      "stale results.json residue")
    ap.add_argument("--gen-dir-warn-only", action="store_true",
                    help="downgrade stale gen-dir results.json to a warning")
    args = ap.parse_args(argv)
    violations, warnings, n_rows = validate_panel(
        args.panel, gen_dir=args.gen_dir,
        gen_dir_strict=not args.gen_dir_warn_only)
    for w in warnings:
        print(f"WARNING: {w}")
    for v in violations:
        print(f"VIOLATION: {v}")
    if violations:
        print(f"FAIL: {len(violations)} violation(s), {len(warnings)} "
              f"warning(s), {n_rows} row(s) in {args.panel}")
        return 2
    print(f"OK: {n_rows} row(s) admissible in {args.panel}"
          + (f" ({len(warnings)} warning(s))" if warnings else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
