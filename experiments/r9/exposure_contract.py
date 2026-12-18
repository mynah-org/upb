#!/usr/bin/env python3
"""Fail-closed EFFECTIVE-EXPOSURE contract for acquisition training entries/runs.

Problem (two measured production defects this tool exists to make impossible
to miss again):

- SEQ46-01 (``docs/SUPERVISED_TRACK.md`` section 46 addendum; ledger
  SEQ46-01): every section-37-family entry built a mixed-language replay
  manifest but never passed ``--replay-languages``, so the trainer default
  (``en,it,hi,xh,yo,sw,cs`` in ``upbn/acquire3.py``) silently excluded the
  manifest's DE slice (724 rows) from training and anchoring. Caught only
  retrospectively from a finished run's ``train/config.json``
  (``replay_rows_by_language`` had zero ``de``).
- SEQ46-02 (ledger SEQ46-02): one worker's deployed ``standalone/run_train.sh``
  hard-coded the replay manifest to ``r9pool7s``, ignoring the entry's
  ``UPB_REPLAY_MANIFEST`` env var, so queued entries with a custom replay
  manifest silently trained on the wrong pool on that worker only.

This tool turns both into gates that fail closed (nonzero exit + structured
JSON verdict) BEFORE training (pre-train, from a queue entry) and AFTER
training (post-train, from a completed run directory), plus a retrospective
scanner that finds the SEQ46-01 signature in existing runs.

Why a new tool instead of extending the existing exposure auditors:
``experiments/prosody/exposure_replay.py`` (and its underlying
``experiments/r9/next/exposure_audit2.py``) answer a different question --
how many *segment* hits a manifest holds and what exposure a run would be
expected / bounded / realised to produce. They take caller-supplied
``--config``/``--donor``/``--replay`` files, never resolve a queue entry's
env + flags against the trainer's *current* defaults, never compare a
manifest's languages against the resolved ``--replay-languages``, never
inspect the deployed launcher script, and never emit a pass/fail gate.
The contract here is a cross-file reconciliation (entry <-> trainer default
<-> manifests <-> deployed launcher <-> finished-run config), so it is a
new, small, pure-stdlib tool that shares only the manifests' conventions
(``language`` field, ``duration`` seconds, config key names) with them.

Checks
------
PRE-TRAIN (``--entry ENTRIES.json``; a single entry dict, a list, or
``{"entries": [...]}``; non-training entries are reported SKIP):

- ``trainer_default_resolved`` -- the trainer's ``--replay-languages``
  default is PARSED from the acquire3 source (``--acquire3``; default: this
  repo's ``upbn/acquire3.py``), never hard-coded here. Unparseable and no
  entry flag -> FAIL.
- ``launcher_arg_override`` -- a launcher (``run.sh train`` /
  ``run_train.sh``) entry that also passes a launcher-set flag
  (``--replay-manifest``/``--donor-manifest``/``--donor-language``) ->
  FAIL (``standalone/guards.sh`` refuses those at runtime; resolution
  would be ambiguous).
- ``replay_manifest_exists`` -- resolved replay manifest (entry env
  ``UPB_REPLAY_MANIFEST``, else ``--stage``/``--replay-default`` launcher
  default) exists; sha256 + per-language row/second counts recorded.
  Rows without a ``language`` field -> FAIL (the trainer's filter would
  drop them silently). No env and no stage/default supplied -> UNKNOWN
  (fail-closed overall).
- ``replay_languages_covers_manifest`` -- resolved replay languages
  (entry ``--replay-languages`` if present, else the parsed trainer
  default) must be a superset of the manifest's languages, OR every
  excluded language must be explicitly declared allowed-excluded in the
  entry (``exposure_allow_excluded_languages: [...]`` or
  ``exposure_contract.allow_excluded_languages: [...]`` or env
  ``UPB_EXPOSURE_ALLOW_EXCLUDED=a,b``; ``--allow-excluded`` on this CLI
  also counts and is recorded). Declared-and-absent -> verdict
  PASS_WITH_EXCLUSIONS (exit 0) with the exclusion recorded. Entry flags
  are resolved with argparse abbreviation semantics against acquire3's
  option strings (parsed from source, unioned with a canonical fallback
  list): an unambiguous abbreviation such as ``--replay-lang en`` resolves
  to ``--replay-languages`` exactly as the trainer would, and an ambiguous
  abbreviation FAILs (``flag_abbreviation_ambiguous``).
- ``replay_effective_rows_positive`` -- covered replay rows (manifest
  languages intersect resolved replay languages) must be > 0: an empty
  manifest, or one whose every language is excluded/undeclared, FAILs
  pre-train unless ``--allow-zero-replay`` is explicitly given (WARN,
  recorded).
- ``replay_cap_preserves_coverage`` -- when the entry passes
  ``--max-replay-rows`` (> 0; 0/absent is uncapped in the trainer), the
  trainer's cap is simulated exactly (``sha256(filename)`` order,
  ``upbn/acquire3.py``; stratified per-language quota otherwise): a cap
  that drops a covered language, or zeroes the pool (stratified quota 0),
  FAILs pre-train instead of wasting the run.
- ``donor_manifest_exists`` / ``donor_language_match`` -- resolved donor
  manifest exists, and every row's language equals the resolved donor
  language (env ``UPB_DONOR_LANGUAGE``, else entry ``--donor-language``,
  else ``kab`` only for the launcher default donor). A mixed-language
  donor manifest FAILs: the trainer silently drops the other languages.
- ``run_train_env_honouring`` / ``run_train_hash`` -- for launcher
  entries: the deployed ``run_train.sh`` (``--run-train-script``,
  repeatable; default this repo's) is parsed for anchored ``REPLAY=``
  assignments (comments and ``echo`` lines do not count; bash
  last-assignment-wins, so the *effective* last assignment must honour
  ``UPB_REPLAY_MANIFEST`` -- an honour line overridden later, or a
  hard-coded literal assignment, FAILs, the SEQ46-02 shape). Its sha256
  must equal a pinned expected hash (gate mode is REQUIRED:
  ``--expected-run-train-sha256 HEX`` or ``PATH=HEX``, repeatable, or
  ``--run-train-sha256-map MAP.json``; no matching entry -- including a
  supplied map whose key spelling misses -- FAILs, listing the received
  keys). The only opt-out is the explicit recorded
  ``--allow-unpinned-run-train`` (WARN).

POST-TRAIN (``--run-dir DIR`` where DIR is an arm dir, its ``train/``
subdir, or a ``config.json`` path):

- ``replay_manifest_coverage`` -- ``replay_rows_by_language`` keys cover
  every language in the replay manifest actually recorded (or overridden
  with ``--replay-manifest``), minus declared exclusions
  (``--allow-excluded``).
- ``sampled_languages_match`` -- ``replay_rows_by_language`` keys equal
  ``replay_languages`` (from config) ∩ manifest languages, minus declared
  exclusions. If config ``max_replay_rows`` caps below the intersection
  pool, a missing language degrades to WARN (the cap explains a subset);
  an unexpected extra language always FAILs.
- ``replay_rows_positive`` / ``donor_rows_positive`` /
  ``donor_seconds_positive`` -- pool sizes recorded and > 0
  (``--allow-zero-donor`` / ``--allow-zero-replay`` downgrade to WARN for
  declared replay-only intents).
- ``parent_sha_recorded`` / ``donor_manifest_sha_recorded`` /
  ``replay_manifest_sha_recorded`` -- config records the parent, donor
  manifest and replay manifest sha256; when the manifest file is
  readable its recomputed sha must match the recorded one.
- ``replay_manifest_rows_wellformed`` /
  ``replay_rows_by_language_positive`` -- the recorded replay manifest
  holds no ``<missing>``-language rows and every sampled-language count
  is > 0. ``donor_language_match`` also FAILs a mixed-language donor
  manifest (exclusivity, not mere presence of the donor language).
- ``during_telemetry_languages`` (ADVISORY) -- ``train_telemetry.jsonl``
  records only sampler pass counts. Stratified runs carry
  ``replay:<lang>`` keys, which this check verifies against the expected
  set (FAIL on mismatch). Non-stratified runs carry only a bare
  ``replay`` key -- no per-language field exists, so this check is
  UNKNOWN and the verdict relies on the post-train config checks above,
  exactly as the task specifies. UNKNOWN here never fails the verdict;
  FAIL here always does.

SCAN (``--scan-root ROOT [--arm-glob PAT] [--max-arms N] [--out CSV]``):
each ``<ARM>/train/config.json`` under ROOT (arm name = the arm dir) is
checked for the SEQ46-01 signature -- manifest languages (counted from
the manifest path recorded in config, resolved on this machine) not a
subset of ``replay_rows_by_language`` keys. CSV columns:
``arm,config_path,replay_manifest,manifest_exists,manifest_sha256_recorded,
manifest_sha256_actual,manifest_languages,config_replay_languages,
replay_rows_by_language,replay_rows,donor_rows,donor_seconds,
missing_languages,extra_languages,status`` with status one of
``SEQ46_01_SIGNATURE``, ``SHA_MISMATCH`` (recorded != actual sha256 when
both are present; outranks ``OK``), ``GARBAGE_ROWS`` (``<missing>`` rows
or non-positive sampled counts), ``UNEXPECTED_LANGUAGES``, ``OK``,
``UNRESOLVABLE_MANIFEST``, ``UNREADABLE_MANIFEST``,
``UNREADABLE_CONFIG``, ``NO_REPLAY_FIELDS``. ``OK`` requires coverage,
sha match (when both present) and positive counts. The scanner is a
report by default: it exits 0 when the scan completed (signatures are
rows in the CSV, for the coordinator's retrospective audit). With
``--fail-on-signature`` it exits 1 when any row is
``SEQ46_01_SIGNATURE`` (CI gate use). Per-arm manifest read failures are
isolated to that arm's row. Sorted arm order;
``--arm-glob``/``--max-arms`` bound the sweep.

Verdicts (pre/post): ``PASS`` / ``PASS_WITH_EXCLUSIONS`` (exit 0), ``FAIL``
(exit 1; any FAIL check, or any UNKNOWN in a non-advisory required check --
fail closed). Usage / unreadable input files exit 2 with a structured
error. Output is one JSON object (schema ``upb-exposure-contract/1``) on
stdout, optionally also written to ``--out``.

Limits: this tool checks the *effective pool* a run declares/samples from
(manifest languages vs sampled-language keys), not per-row realised draws
(that is ``exposure_replay.py``'s EXPECTED/BOUND/REALISED job, with its
own honesty labels). Audio-cache row drops inside the trainer can in
principle empty a language's pool slice; the post-train sampled check
then FAILs and the operator declares the exclusion explicitly -- that is
the fail-closed intent, not a silent pass. Paths recorded for a worker
(``/home/<user>/...``) are remapped onto ``--home`` when the as-written
path does not exist here. Known limits (2026-12-18 review): entry token
scanning is whole-command (shell ``;`` segments are not separated, so a
flag after ``;`` in a synthetic entry would be attributed to the trainer
invocation); only ``run_train.sh`` itself -- not the sourced
``env.sh``/``guards.sh`` or ``experiments/nc1/run.sh`` forwarding layer --
is inside the hash/honouring boundary; relative manifest paths resolve
against the checker's cwd; for direct acquire3 entries the donor language
is taken from the ``--donor-language`` flag only (the trainer's required
flag), never from ``UPB_DONOR_LANGUAGE``; an empty
``--replay-languages ""`` resolves to no languages here (safe-direction
divergence: the trainer's ``filtered()`` treats an empty set as keep-all);
post-train exclusions must be repeated via the post CLI
``--allow-excluded`` (the entry declaration does not carry over); only the
three recognised train shapes (``run.sh train``, ``run_train.sh``,
``acquire3.py``) are gated -- ``run.sh smoke`` and indirect/variable-mediated
invocations are SKIP/other and unchecked, so a mixed file can PASS with an
unchecked smoke/indirect entry (smoke weights are discarded, but there is no
early warning); launcher assignment parsing is file-order last-assignment-
wins and does not evaluate bash conditionals.

Usage (verified):
  python3 experiments/r9/exposure_contract.py --entry ENTRIES.json \
      --acquire3 upbn/acquire3.py --run-train-script standalone/run_train.sh \
      --expected-run-train-sha256 84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6 \
      [--stage "$UPB_STAGE"] [--allow-excluded de] [--allow-zero-replay] \
      [--allow-unpinned-run-train]
  # exit 0 = PASS / PASS_WITH_EXCLUSIONS, 1 = FAIL, 2 = unreadable input.
  # The pinned launcher hash is REQUIRED in gate mode unless the explicit
  # --allow-unpinned-run-train opt-out is given.
  python3 experiments/r9/exposure_contract.py --run-dir ~/upb-runtime/exp/nc1/ARM
  python3 experiments/r9/exposure_contract.py --scan-root ~/upb-runtime/exp/nc1 \
      --arm-glob 'SEQ*' --max-arms 16 --out /tmp/exposure_scan.csv

Pure stdlib. No trainer changes, no GPU, read-only on scanned roots.
"""

from __future__ import annotations

import argparse
import ast
import csv
import fnmatch
import hashlib
import io
import json
import re
import shlex
import sys
from pathlib import Path

SCHEMA = "upb-exposure-contract/1"


def _repo_root():
    """Repo root by marker search (robust when this file is copied to /tmp
    on a worker for a read-only scan: a fixed parents[N] would crash)."""
    here = Path(__file__).resolve()
    for anc in (here.parent, *here.parents):
        if (anc / "standalone" / "run_train.sh").is_file() and (anc / "upbn" / "acquire3.py").is_file():
            return anc
    return here.parent


REPO_ROOT = _repo_root()
DEFAULT_ACQUIRE3 = REPO_ROOT / "upbn" / "acquire3.py"
DEFAULT_RUN_TRAIN = REPO_ROOT / "standalone" / "run_train.sh"
LAUNCHER_SET_FLAGS = ("--replay-manifest", "--donor-manifest", "--donor-language",
                      "--donor-dev-manifest", "--replay-dev-manifest", "--parent",
                      "--model-dir", "--pocket-root", "--out")

_ENV_RE = re.compile(r"^([A-Z_][A-Z0-9_]*)=(.*)$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# REPLAY=${UPB_REPLAY_MANIFEST:-<default>}  (env honoured, default may be r9pool7s).
# Legacy mention pattern, retained only for reference; the gate parses anchored
# assignments via _replay_assignments (comments/echoes do not count).
_HONOUR_RE = re.compile(r"REPLAY\s*=.*(?:\$\{\s*UPB_REPLAY_MANIFEST|\$UPB_REPLAY_MANIFEST\b)")
_HONOUR_VALUE_RE = re.compile(r"\$\{\s*UPB_REPLAY_MANIFEST|\$UPB_REPLAY_MANIFEST\b")
# Anchored REPLAY= assignment at line start (or after a ';' segment start),
# optionally via export. Deliberately NOT a bare substring search: an
# `echo REPLAY=...` line or a comment must never count as an assignment.
_REPLAY_ASSIGN_RE = re.compile(r"(?:^|;)\s*(?:export\s+)?REPLAY\s*=\s*([^\n;]*)")
# Trainer default, anchored to the add_argument call so a comment mentioning
# --replay-languages cannot poison the parse (2026-12-18 review P23); the
# [^)]* span also covers a multi-line call.
_REPLAY_DEFAULT_RES = (
    re.compile(r"""add_argument\(\s*["']--replay-languages["'][^)]*?default\s*=\s*"([^"]*)\""""),
    re.compile(r"""add_argument\(\s*["']--replay-languages["'][^)]*?default\s*=\s*'([^']*)'"""),
)
_ADD_ARGUMENT_OPTION_RE = re.compile(r"""add_argument\(\s*["'](--[a-z0-9][a-z0-9-]*)["']""")
# Canonical acquire3 long options (current upbn/acquire3.py), used as a union
# fallback so abbreviation resolution stays fail-closed even when the supplied
# acquire3 source parse yields a minimal option set (e.g. a test fake).
_FALLBACK_ACQUIRE3_OPTIONS = (
    "--parent", "--parent-weights", "--model-dir", "--pocket-root",
    "--donor-manifest", "--donor-dev-manifest", "--donor-language",
    "--allow-existing-language", "--init-language-from", "--replay-manifest",
    "--replay-dev-manifest", "--replay-languages", "--exclude-donor-segments",
    "--atomic-add-donor-segments", "--max-donor-rows", "--max-replay-rows",
    "--max-dev-rows", "--replay-stratified", "--out", "--scope",
    "--selective-layers", "--selective-modules", "--freeze-modules",
    "--steps", "--batch-size", "--donor-share", "--contrast-batch",
    "--twin-pairs", "--twin-weight", "--twin-margin", "--twin-frame-frac",
    "--twin-detach", "--twin-keep-weight",
    "--retain-pairs", "--retain-weight", "--retain-frame-frac",
    "--anchor-z-weight", "--anchor-eos-weight", "--anchor-vel-weight",
    "--anchor-vel-null-prob", "--history-noise", "--flow-batch-multiplier",
    "--text-dropout", "--voice-dropout", "--donor-voice-dropout",
    "--lr-backbone", "--lr-encoder", "--lr-min-ratio", "--warmup",
    "--weight-decay", "--clip", "--ema-decay", "--eos-weight", "--eval-every",
    "--save-every", "--seed", "--eval-seed", "--max-seconds", "--prompt-seconds",
    "--device", "--resume", "--stop-at", "--no-initial-save", "--recipe",
    "--help",
)


def sha256_file(path, _chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_chunk), b""):
            h.update(block)
    return h.hexdigest()


def _tokens(command):
    try:
        return shlex.split(command or "")
    except ValueError:
        return (command or "").split()


def _env_prefix(tokens):
    env, rest = {}, []
    seq = list(tokens)
    if seq and seq[0] == "env":
        seq = seq[1:]
    for t in seq:
        m = _ENV_RE.match(t) if not rest else None
        if m:
            env[m.group(1)] = m.group(2)
        else:
            rest.append(t)
    return env, rest


def acquire3_options(acquire3_path=None):
    """Long-option universe for argparse abbreviation resolution: options parsed
    from the acquire3 source (``add_argument("--...")``), unioned with the
    canonical fallback list and ``--help``. The union keeps resolution
    fail-closed for minimal sources (test fakes) where a prefix such as
    ``--replay`` would otherwise look unambiguous."""
    opts = set(_FALLBACK_ACQUIRE3_OPTIONS)
    opts.add("--help")
    try:
        text = Path(acquire3_path).read_text(encoding="utf-8") if acquire3_path else ""
    except Exception:
        text = ""
    for m in _ADD_ARGUMENT_OPTION_RE.finditer(text or ""):
        opts.add(m.group(1))
    return sorted(opts)


def _resolve_long_flag(flag, options):
    """Argparse prefix resolution for one ``--flag`` token (no ``=value``).

    Returns ``(canonical_or_None, candidates)``: exact match wins; otherwise
    the sorted options having ``flag`` as a proper prefix. ``canonical`` is
    that sole candidate, or None when zero (unknown) or >1 (ambiguous)."""
    if not options or flag in options:
        return flag, [flag] if options else []
    cands = sorted(o for o in options if o.startswith(flag))
    return (cands[0] if len(cands) == 1 else None), cands


def _arg_values(tokens, name, options=None):
    """All values for --name / --name=value, in order (argparse: last wins).

    With ``options`` supplied, tokens are resolved through argparse
    abbreviation semantics first (``--replay-lang en`` counts as
    ``--replay-languages``); ambiguous tokens resolve to nothing here and are
    reported separately by ``_ambiguous_abbreviations``."""
    vals = []
    for i, t in enumerate(tokens):
        if not isinstance(t, str) or not t.startswith("--"):
            continue
        flag, eq, inline = t.partition("=")
        if options:
            canon, _cands = _resolve_long_flag(flag, options)
            if canon != name:
                continue
        elif flag != name:
            continue
        if eq:
            vals.append(inline)
        elif i + 1 < len(tokens):
            vals.append(tokens[i + 1])
    return vals


def _arg_last(tokens, name, options=None):
    vals = _arg_values(tokens, name, options)
    return vals[-1] if vals else None


def _flag_present(tokens, name, options=None):
    """True when a token resolves to ``name`` (store_true style flags)."""
    for t in tokens:
        if not isinstance(t, str) or not t.startswith("--"):
            continue
        flag = t.partition("=")[0]
        if options:
            canon, _ = _resolve_long_flag(flag, options)
            if canon == name:
                return True
        elif flag == name:
            return True
    return False


def _flag_form(tokens, name, options=None):
    """The literal flag token (before ``=``) of the LAST occurrence resolving
    to ``name`` -- e.g. ``--replay-lang`` for an abbreviated spelling."""
    found = None
    for t in tokens:
        if not isinstance(t, str) or not t.startswith("--"):
            continue
        flag = t.partition("=")[0]
        if options:
            canon, _ = _resolve_long_flag(flag, options)
            if canon == name:
                found = flag
        elif flag == name:
            found = flag
    return found


def _ambiguous_abbreviations(tokens, options):
    """Long tokens that are ambiguous prefixes of >= 2 known options."""
    out = []
    if not options:
        return out
    seen = set()
    for t in tokens:
        if not isinstance(t, str) or not t.startswith("--") or len(t) <= 2:
            continue
        flag = t.partition("=")[0]
        if flag in options or flag in seen:
            continue
        _canon, cands = _resolve_long_flag(flag, options)
        if len(cands) > 1:
            seen.add(flag)
            out.append({"token": flag, "candidates": cands})
    return out


def _resolved_abbreviations(tokens, options):
    """Long tokens resolved to a canonical option via a proper prefix."""
    out = []
    if not options:
        return out
    seen = set()
    for t in tokens:
        if not isinstance(t, str) or not t.startswith("--") or len(t) <= 2:
            continue
        flag = t.partition("=")[0]
        if flag in options or flag in seen:
            continue
        canon, cands = _resolve_long_flag(flag, options)
        if canon is not None and len(cands) == 1:
            seen.add(flag)
            out.append({"token": flag, "resolved": canon})
    return out


def _strip_bash_comment(rhs):
    """Drop a trailing ``#`` comment that bash would treat as a comment
    (unquoted ``#`` at start or preceded by whitespace)."""
    in_single = in_double = False
    i = 0
    while i < len(rhs):
        ch = rhs[i]
        if ch == "\\" and not in_single and i + 1 < len(rhs):
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (
                i == 0 or rhs[i - 1] in " \t"):
            return rhs[:i].rstrip()
        i += 1
    return rhs


def _replay_assignments(text):
    """Parse anchored ``REPLAY=`` assignments in script order.

    Comment-only lines are skipped, ``echo`` lines never match (the regex is
    anchored at line/segment start), and a trailing comment on the assignment
    line itself is stripped before testing for an env reference -- so a
    mention in a comment or echo cannot masquerade as honouring the env.
    Returns [{line, rhs, honours_env}]."""
    out = []
    for lineno, ln in enumerate((text or "").splitlines(), start=1):
        if ln.lstrip().startswith("#"):
            continue
        for m in _REPLAY_ASSIGN_RE.finditer(ln):
            rhs = _strip_bash_comment(m.group(1).strip())
            out.append({"line": lineno, "rhs": rhs[:200],
                        "honours_env": bool(_HONOUR_VALUE_RE.search(rhs))})
    return out


def _manifest_cap_simulation(path, covered_languages, max_replay_rows, stratified):
    """Exact trainer cap simulation over the filtered replay pool.

    Mirrors ``upbn/acquire3.py``: rows ordered by ``sha256(filename)``;
    stratified keeps a per-language quota of
    ``max_replay_rows // n_distinct_pool_languages``, otherwise the first
    ``max_replay_rows`` rows. Read-only; only (language) of covered rows is
    retained, as counts summary -- per-row data never leaves this helper."""
    covered = set(covered_languages)
    keyed = []
    with open(path, "rb") as f:
        for raw in f:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            lang = str(row.get("language")) if row.get("language") is not None else None
            if lang is None or lang not in covered:
                continue
            key = hashlib.sha256(str(row.get("filename", "")).encode()).hexdigest()
            keyed.append((key, lang))
    keyed.sort(key=lambda kv: kv[0])
    quota = None
    if stratified:
        distinct = len({lang for _k, lang in keyed})
        quota = int(max_replay_rows) // max(distinct, 1)
        seen, kept = {}, []
        for _k, lang in keyed:
            if seen.get(lang, 0) < quota:
                seen[lang] = seen.get(lang, 0) + 1
                kept.append(lang)
    else:
        kept = [lang for _k, lang in keyed[:int(max_replay_rows)]]
    return {"pool_rows": len(keyed), "capped_rows": len(kept),
            "capped_languages": sorted(set(kept)),
            "stratified_quota": quota}


def parse_lang_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            out.extend(parse_lang_list(v))
        return out
    return [x.strip() for x in str(value).split(",") if x.strip()]


def parse_trainer_replay_default(acquire3_path):
    """Parse the --replay-languages default out of acquire3 source. Raises ValueError.

    AST-based (2026-12-18 review P23): a comment mentioning
    ``add_argument("--replay-languages", default=...)`` cannot poison the
    parse, and a multi-line call parses as well as a single-line one. The
    anchored regexes are only a fallback when the source does not parse as
    Python at all."""
    text = Path(acquire3_path).read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "--replay-languages"):
                continue
            for kw in node.keywords:
                if (kw.arg == "default" and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)):
                    return {"value": kw.value.value,
                            "languages": parse_lang_list(kw.value.value),
                            "source": str(acquire3_path)}
        raise ValueError(f"no --replay-languages default found in {acquire3_path}")
    for rx in _REPLAY_DEFAULT_RES:
        m = rx.search(text)
        if m:
            return {"value": m.group(1), "languages": parse_lang_list(m.group(1)),
                    "source": str(acquire3_path)}
    raise ValueError(f"no --replay-languages default found in {acquire3_path}")


def manifest_language_counts(path):
    """Stream a JSONL manifest: per-language rows/seconds + sha256. Read-only."""
    rows_by_lang, secs_by_lang = {}, {}
    n_rows = n_missing_lang = n_with_secs = 0
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for raw in f:
            h.update(raw)
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            n_rows += 1
            try:
                row = json.loads(line)
            except Exception:
                row = {}
            if not isinstance(row, dict) or row.get("language") is None:
                lang = "<missing>"
                n_missing_lang += 1
            else:
                lang = str(row.get("language"))
            rows_by_lang[lang] = rows_by_lang.get(lang, 0) + 1
            secs = row.get("duration") if isinstance(row, dict) else None
            if secs is None and isinstance(row, dict):
                secs = row.get("seconds")
            if isinstance(secs, (int, float)) and not isinstance(secs, bool):
                secs_by_lang[lang] = secs_by_lang.get(lang, 0.0) + float(secs)
                n_with_secs += 1
    return {"path": str(path), "sha256": h.hexdigest(), "n_rows": n_rows,
            "rows_by_language": dict(sorted(rows_by_lang.items())),
            "seconds_by_language": {k: round(v, 3) for k, v in sorted(secs_by_lang.items())},
            "n_rows_with_seconds": n_with_secs,
            "n_missing_language": n_missing_lang}


def _path_candidates(raw, home):
    if raw is None:
        return []
    home_path = Path(home).expanduser() if home else Path.home()
    p = str(raw).replace("{run_dir}", "").strip().strip("\"'")
    variants = []
    if p.startswith("$HOME/"):
        variants.append(home_path / p[len("$HOME/"):])
    elif p == "$HOME":
        variants.append(home_path)
    elif p.startswith("~/"):
        variants.append(home_path / p[2:])
    elif p.startswith("~"):
        variants.append(Path(p).expanduser())
    variants.append(Path(p).expanduser())
    # Worker-recorded absolute paths (/home/<user>/...) remapped onto --home.
    parts = Path(p).parts
    if len(parts) >= 4 and parts[0] == "/" and parts[1] == "home":
        variants.append(home_path.joinpath(*parts[3:]))
    seen, out = set(), []
    for v in variants:
        if str(v) not in seen:
            seen.add(str(v))
            out.append(v)
    return out


def resolve_path(raw, home="~"):
    """First existing candidate, else the first candidate (for reporting)."""
    cands = _path_candidates(raw, home)
    for c in cands:
        if c.is_file():
            return c, True
    return (cands[0] if cands else None), False


def entry_kind(entry):
    env, tok = _env_prefix(_tokens(entry.get("command", "") if isinstance(entry, dict) else ""))
    joined = " ".join(tok)
    if "run_train.sh" in joined:
        return "launcher-run_train", env, tok
    if "run.sh" in joined and " train " in f" {joined} ":
        return "launcher-run_sh", env, tok
    if "acquire3.py" in joined:
        return "direct-acquire3", env, tok
    return "other", env, tok


def is_train_entry(entry):
    return entry_kind(entry)[0] != "other"


def declared_exclusions(entry, env, cli_allow=()):
    """lang -> source label, from every supported declaration site."""
    out = {}
    for lang in parse_lang_list(list(cli_allow) if cli_allow else []):
        out.setdefault(lang, "--allow-excluded (CLI)")
    for lang in parse_lang_list(env.get("UPB_EXPOSURE_ALLOW_EXCLUDED")):
        out.setdefault(lang, "env UPB_EXPOSURE_ALLOW_EXCLUDED")
    if isinstance(entry, dict):
        for lang in parse_lang_list(entry.get("exposure_allow_excluded_languages")):
            out.setdefault(lang, "entry exposure_allow_excluded_languages")
        nested = entry.get("exposure_contract")
        if isinstance(nested, dict):
            for lang in parse_lang_list(nested.get("allow_excluded_languages")):
                out.setdefault(lang, "entry exposure_contract.allow_excluded_languages")
    return out


def _check(name, status, detail, data=None, advisory=False):
    c = {"check": name, "status": status, "detail": detail}
    if data is not None:
        c["data"] = data
    if advisory:
        c["advisory"] = True
    return c


def _overall(checks, excluded_effective=()):
    if any(c["status"] == "FAIL" for c in checks):
        return "FAIL"
    if any(c["status"] == "UNKNOWN" and not c.get("advisory") for c in checks):
        return "FAIL"
    if excluded_effective:
        return "PASS_WITH_EXCLUSIONS"
    return "PASS"


def _expected_sha_match(script, expected):
    """Resolve the expected sha for ``script``.

    Returns ``(want_or_None, received_keys, matched_key_or_None)`` where
    expected is a bare hex str (key ``'*'``) or a dict path->hex whose keys
    are tried as exact script path, basename, then ``'*'``."""
    if not expected:
        return None, [], None
    if isinstance(expected, str):
        return expected.lower(), ["*"], "*"
    received = sorted(str(k) for k in expected.keys())
    for key in (str(script), Path(script).name, "*"):
        if key in expected:
            return str(expected[key]).lower(), received, key
    return None, received, None


def _expected_sha_for(script, expected):
    """expected: str hex | dict path->hex (keys: exact path, basename, '*')."""
    want, _received, _matched = _expected_sha_match(script, expected)
    return want


def check_run_train_script(script, expected=None, *, allow_unpinned=False):
    """Env-honouring + hash checks for one deployed run_train.sh. Returns check list.

    Gate mode (default): an expected sha256 is REQUIRED -- missing entirely,
    or a supplied map whose key spelling matches neither the script path as
    passed, its basename, nor ``'*'``, FAILs (the miss case lists the
    received keys). ``allow_unpinned=True`` is the explicit recorded opt-out
    (missing hash downgrades to WARN; a *mismatching* pinned hash still
    FAILs). Env honouring is judged on the effective (last, anchored,
    non-comment) ``REPLAY=`` assignment only."""
    checks = []
    p = Path(script)
    if not p.is_file():
        checks.append(_check("run_train_env_honouring", "FAIL",
                             f"launcher script not readable: {script}"))
        checks.append(_check("run_train_hash", "FAIL",
                             f"launcher script not readable: {script}"))
        return checks
    text = p.read_text(encoding="utf-8", errors="replace")
    assignments = _replay_assignments(text)
    actual = sha256_file(p)
    if not assignments:
        checks.append(_check("run_train_env_honouring", "FAIL",
                             "no anchored REPLAY assignment found (fail-closed; "
                             "comments/echoes do not count; other assignment "
                             "forms need review)",
                             {"script": str(script), "assignments": []}))
    else:
        effective = assignments[-1]
        data = {"script": str(script), "assignments": assignments,
                "effective_assignment": effective}
        if effective["honours_env"]:
            checks.append(_check("run_train_env_honouring", "PASS",
                                 "effective (last) REPLAY assignment honours "
                                 "UPB_REPLAY_MANIFEST", data))
        else:
            overridden = any(a["honours_env"] for a in assignments[:-1])
            detail = ("effective (last) REPLAY assignment does not honour "
                      "UPB_REPLAY_MANIFEST (SEQ46-02 shape): "
                      f"REPLAY={effective['rhs']}")
            if overridden:
                detail += ("; an earlier honouring assignment is overridden "
                           "by this later hard assignment (bash "
                           "last-assignment-wins)")
            checks.append(_check("run_train_env_honouring", "FAIL", detail, data))
    want, received_keys, matched_key = _expected_sha_match(script, expected)
    hash_data = {"script": str(script), "sha256": actual,
                 "received_expected_keys": received_keys,
                 "matched_expected_key": matched_key}
    if not expected:
        if allow_unpinned:
            checks.append(_check("run_train_hash", "WARN",
                                 "no expected sha256 supplied; accepted only via "
                                 "explicit --allow-unpinned-run-train opt-out",
                                 hash_data))
        else:
            checks.append(_check("run_train_hash", "FAIL",
                                 "no expected sha256 supplied; a pinned launcher "
                                 "hash is REQUIRED in gate mode (pass "
                                 "--expected-run-train-sha256/--run-train-sha256-map, "
                                 "or the explicit --allow-unpinned-run-train opt-out)",
                                 hash_data))
    elif want is None:
        checks.append(_check("run_train_hash", "FAIL",
                             f"expected-hash map has no entry matching launcher "
                             f"script {script!r} (tried exact path, basename, '*'); "
                             f"received keys: {received_keys}",
                             hash_data))
    elif not _HEX64_RE.match(want or ""):
        hash_data["expected"] = want
        checks.append(_check("run_train_hash", "FAIL",
                             f"expected sha256 is not 64 hex chars: {want!r}",
                             hash_data))
    elif actual == want:
        hash_data["expected"] = want
        checks.append(_check("run_train_hash", "PASS",
                             "launcher sha256 matches expected", hash_data))
    else:
        hash_data["expected"] = want
        checks.append(_check("run_train_hash", "FAIL",
                             f"launcher sha256 {actual[:12]}... != expected {want[:12]}... "
                             "(asymmetric deployment, SEQ46-02 class)",
                             hash_data))
    return checks


def check_pre_train(entry, *, home="~", acquire3_path=None, stage_dir=None,
                    replay_default=None, run_train_scripts=(), expected_run_train_sha256=None,
                    allow_excluded=(), allow_zero_replay=False,
                    allow_unpinned_run_train=False):
    kind, env, tok = entry_kind(entry)
    checks = []
    ctx = {"entry_id": entry.get("id") if isinstance(entry, dict) else None, "launcher": kind}
    if kind == "other":
        checks.append(_check("entry_kind", "FAIL", "not a training entry (no run.sh train / "
                                                    "run_train.sh / acquire3.py in command)"))
        verdict = _overall(checks)
        return {"mode": "pre-train", "verdict": verdict, "ok": verdict != "FAIL",
                "schema": SCHEMA, "context": ctx, "checks": checks,
                "excluded_languages": [], "excluded_sources": {}}

    declared = declared_exclusions(entry, env, allow_excluded)

    # --- trainer default (parsed, never hard-coded) ---
    acq = Path(acquire3_path) if acquire3_path else DEFAULT_ACQUIRE3
    options = acquire3_options(acq)
    entry_langs_raw = _arg_last(tok, "--replay-languages", options)
    default_info, default_error = None, None
    try:
        default_info = parse_trainer_replay_default(acq)
    except Exception as exc:  # unreadable/unparseable source
        default_error = f"{type(exc).__name__}: {exc}"
    if entry_langs_raw is not None:
        resolved_langs = parse_lang_list(entry_langs_raw)
        _form = _flag_form(tok, "--replay-languages", options)
        lang_source = ("entry --replay-languages" if _form == "--replay-languages"
                       else f"entry --replay-languages (via abbreviation {_form})")
        if default_info:
            checks.append(_check("trainer_default_resolved", "PASS",
                                 "entry overrides --replay-languages; trainer default parsed for the record",
                                 {"default": default_info["value"], "acquire3": str(acq)}))
        else:
            checks.append(_check("trainer_default_resolved", "WARN",
                                 f"trainer default unparseable ({default_error}); entry flag used",
                                 {"acquire3": str(acq)}))
    elif default_info:
        resolved_langs = default_info["languages"]
        lang_source = f"trainer default parsed from {acq}"
        checks.append(_check("trainer_default_resolved", "PASS",
                             f"trainer --replay-languages default = {default_info['value']!r}",
                             {"default": default_info["value"], "acquire3": str(acq)}))
    else:
        resolved_langs = []
        lang_source = "unresolved"
        checks.append(_check("trainer_default_resolved", "FAIL",
                             f"no entry --replay-languages and trainer default unparseable: {default_error}",
                             {"acquire3": str(acq)}))
    ctx.update({"replay_languages_resolved": resolved_langs, "replay_languages_source": lang_source,
                "trainer_default": default_info["value"] if default_info else None})
    # --- argparse abbreviation resolution (2026-12-18 review finding 3) ---
    ctx["flag_abbreviations_resolved"] = _resolved_abbreviations(tok, options)
    ambiguous = _ambiguous_abbreviations(tok, options)
    if ambiguous:
        checks.append(_check("flag_abbreviation_ambiguous", "FAIL",
                             "entry flag token(s) are ambiguous abbreviations of "
                             "multiple trainer options (argparse would refuse "
                             f"them): {ambiguous}",
                             {"ambiguous": ambiguous}))

    is_launcher = kind.startswith("launcher")
    # --- launcher-set flags must not be overridden by the entry ---
    if is_launcher:
        overridden = [f for f in LAUNCHER_SET_FLAGS if _arg_values(tok, f, options)]
        if overridden:
            checks.append(_check("launcher_arg_override", "FAIL",
                                 f"entry passes launcher-set flag(s) {overridden}; "
                                 "standalone/guards.sh refuses these at runtime (resolution ambiguous)"))
    ctx["declared_excluded"] = declared

    # --- replay manifest resolution ---
    replay_raw = None
    if is_launcher:
        replay_raw = env.get("UPB_REPLAY_MANIFEST")
        replay_source = "env UPB_REPLAY_MANIFEST"
        if replay_raw is None:
            if replay_default:
                replay_raw, replay_source = str(replay_default), "--replay-default (launcher default)"
            elif stage_dir:
                replay_raw = str(Path(stage_dir) / "data" / "r9pool7s" / "train.jsonl")
                replay_source = "--stage launcher default ($UPB_STAGE/data/r9pool7s/train.jsonl)"
    else:
        replay_raw = _arg_last(tok, "--replay-manifest", options)
        replay_source = "entry --replay-manifest"
    ctx["replay_manifest_source"] = replay_source if replay_raw else "unresolved"
    manifest_counts = None
    replay_resolved_path = None
    if replay_raw is None:
        checks.append(_check("replay_manifest_exists", "UNKNOWN",
                             "no UPB_REPLAY_MANIFEST in entry and no --stage/--replay-default "
                             "supplied; launcher default unverifiable here (fail-closed)"))
    else:
        rpath, exists = resolve_path(replay_raw, home)
        ctx["replay_manifest"] = str(rpath) if rpath else replay_raw
        ctx["replay_manifest_as_written"] = replay_raw
        if not exists:
            checks.append(_check("replay_manifest_exists", "FAIL",
                                 f"replay manifest not found: {replay_raw} (resolved: {rpath})"))
        else:
            replay_resolved_path = rpath
            manifest_counts = manifest_language_counts(rpath)
            ctx["replay_manifest_sha256"] = manifest_counts["sha256"]
            ctx["replay_manifest_counts"] = manifest_counts
            if manifest_counts["n_missing_language"]:
                checks.append(_check("replay_manifest_exists", "FAIL",
                                     f"{manifest_counts['n_missing_language']} replay row(s) without a "
                                     "language field would be silently dropped by the trainer filter",
                                     manifest_counts))
            else:
                checks.append(_check("replay_manifest_exists", "PASS",
                                     f"replay manifest {manifest_counts['n_rows']} rows, "
                                     f"sha256 {manifest_counts['sha256'][:12]}...",
                                     manifest_counts))

    # --- coverage: resolved languages superset of manifest, or declared ---
    excluded_effective = []
    if manifest_counts is None:
        checks.append(_check("replay_languages_covers_manifest", "UNKNOWN",
                             "manifest languages unknown (see replay_manifest_exists)"))
    else:
        manifest_langs = set(manifest_counts["rows_by_language"]) - {"<missing>"}
        resolved_set = set(resolved_langs)
        missing = sorted(manifest_langs - resolved_set)
        undeclared = [lg for lg in missing if lg not in declared]
        excluded_effective = [lg for lg in missing if lg in declared]
        data = {"manifest_languages": sorted(manifest_langs),
                "resolved_replay_languages": sorted(resolved_set),
                "missing_languages": missing,
                "undeclared_missing_languages": undeclared,
                "excluded_languages": excluded_effective}
        if undeclared:
            checks.append(_check("replay_languages_covers_manifest", "FAIL",
                                 "manifest language(s) "
                                 f"{undeclared} are NOT in resolved replay_languages "
                                 f"({lang_source}); those rows would never be trained on "
                                 "(SEQ46-01 shape). Pass --replay-languages explicitly or "
                                 "declare the exclusion in the entry.", data))
        elif missing:
            checks.append(_check("replay_languages_covers_manifest", "PASS",
                                 f"language(s) {missing} excluded by DECLARED intent "
                                 f"({ {lg: declared[lg] for lg in missing} }); recorded, not silent",
                                 data))
        else:
            checks.append(_check("replay_languages_covers_manifest", "PASS",
                                 "resolved replay_languages cover every manifest language", data))

    # --- effective-zero replay + cap simulation (2026-12-18 review) ---
    max_replay_raw = _arg_last(tok, "--max-replay-rows", options)
    replay_stratified = _flag_present(tok, "--replay-stratified", options)
    ctx.update({"max_replay_rows": max_replay_raw, "replay_stratified": replay_stratified,
                "allow_zero_replay": bool(allow_zero_replay)})
    if manifest_counts is None:
        checks.append(_check("replay_effective_rows_positive", "UNKNOWN",
                             "covered replay rows unknown (see replay_manifest_exists)"))
        checks.append(_check("replay_cap_preserves_coverage", "UNKNOWN",
                             "--max-replay-rows effect unknown (see replay_manifest_exists)"))
    else:
        _covered_langs = sorted((set(manifest_counts["rows_by_language"])
                                 & set(resolved_langs)) - {"<missing>"})
        _covered_rows = sum(manifest_counts["rows_by_language"].get(lg, 0)
                            for lg in _covered_langs)
        _ez_data = {"covered_replay_rows": _covered_rows,
                    "covered_languages": _covered_langs,
                    "manifest_languages": sorted(
                        set(manifest_counts["rows_by_language"]) - {"<missing>"}),
                    "resolved_replay_languages": sorted(set(resolved_langs)),
                    "excluded_languages": excluded_effective,
                    "allow_zero_replay": bool(allow_zero_replay)}
        if _covered_rows > 0:
            checks.append(_check("replay_effective_rows_positive", "PASS",
                                 f"effective (covered) replay rows = {_covered_rows} > 0",
                                 _ez_data))
        elif allow_zero_replay:
            checks.append(_check("replay_effective_rows_positive", "WARN",
                                 "effective (covered) replay rows = 0 accepted only "
                                 "because --allow-zero-replay was explicitly given",
                                 _ez_data))
        else:
            checks.append(_check("replay_effective_rows_positive", "FAIL",
                                 "effective (covered) replay rows = 0 (empty manifest "
                                 "or every manifest language excluded); nothing would "
                                 "be replayed -- pass --allow-zero-replay explicitly "
                                 "for a declared replay-only/zero intent",
                                 _ez_data))
        # --- cap: does --max-replay-rows change effective coverage? ---
        if max_replay_raw is None:
            checks.append(_check("replay_cap_preserves_coverage", "PASS",
                                 "no --max-replay-rows cap in entry (trainer uncapped)",
                                 {"max_replay_rows": 0, "replay_stratified": replay_stratified,
                                  "covered_pool_rows": _covered_rows}))
        else:
            try:
                max_replay_rows = int(str(max_replay_raw).strip())
            except (TypeError, ValueError):
                checks.append(_check("replay_cap_preserves_coverage", "FAIL",
                                     f"--max-replay-rows value {max_replay_raw!r} is not an "
                                     "integer (trainer argparse type=int would refuse it)",
                                     {"max_replay_rows_raw": max_replay_raw}))
                max_replay_rows = None
            if max_replay_rows is not None and max_replay_rows == 0:
                checks.append(_check("replay_cap_preserves_coverage", "PASS",
                                     "--max-replay-rows 0 means uncapped in the trainer",
                                     {"max_replay_rows": 0,
                                      "replay_stratified": replay_stratified,
                                      "covered_pool_rows": _covered_rows}))
            elif max_replay_rows is not None and max_replay_rows < 0:
                checks.append(_check("replay_cap_preserves_coverage", "FAIL",
                                     f"--max-replay-rows {max_replay_rows} is negative",
                                     {"max_replay_rows": max_replay_rows}))
            elif max_replay_rows is not None:
                sim = _manifest_cap_simulation(replay_resolved_path, _covered_langs,
                                               max_replay_rows, replay_stratified)
                dropped = sorted(set(_covered_langs) - set(sim["capped_languages"]))
                cap_data = {"max_replay_rows": max_replay_rows,
                            "replay_stratified": replay_stratified,
                            "stratified_quota": sim["stratified_quota"],
                            "covered_pool_rows": sim["pool_rows"],
                            "capped_rows": sim["capped_rows"],
                            "capped_languages": sim["capped_languages"],
                            "dropped_languages": dropped,
                            "covered_languages": _covered_langs}
                if dropped:
                    _strat_note = (f", stratified quota {sim['stratified_quota']}"
                                   if replay_stratified else "")
                    checks.append(_check("replay_cap_preserves_coverage", "FAIL",
                                         f"--max-replay-rows {max_replay_rows} cap simulation "
                                         f"(sha256(filename) order{_strat_note}) "
                                         f"drops covered language(s) {dropped}; those rows would "
                                         "never be trained on (post-train coverage would FAIL "
                                         "after GPU spend)", cap_data))
                else:
                    checks.append(_check("replay_cap_preserves_coverage", "PASS",
                                         f"--max-replay-rows {max_replay_rows} cap preserves "
                                         "every covered language", cap_data))

    # --- donor manifest + language ---
    donor_raw = env.get("UPB_DONOR_MANIFEST") if is_launcher else _arg_last(tok, "--donor-manifest", options)
    donor_source = "env UPB_DONOR_MANIFEST" if is_launcher else "entry --donor-manifest"
    donor_is_default = False
    if donor_raw is None and is_launcher and stage_dir:
        donor_raw = str(Path(stage_dir) / "run" / "kab1b" / "kab_train.jsonl")
        donor_source = "--stage launcher default donor"
        donor_is_default = True
    donor_lang_flag = _arg_last(tok, "--donor-language", options)
    if is_launcher:
        donor_lang = donor_lang_flag or env.get("UPB_DONOR_LANGUAGE") \
            or ("kab" if donor_is_default else None)
        donor_lang_source = ("entry --donor-language" if donor_lang_flag
                             else "env UPB_DONOR_LANGUAGE" if env.get("UPB_DONOR_LANGUAGE")
                             else "launcher default kab" if donor_is_default else "unresolved")
    else:
        # Direct acquire3: the trainer takes donor language ONLY from its
        # required --donor-language flag; UPB_DONOR_LANGUAGE is a launcher
        # env and is ignored there (review probe P19).
        donor_lang = donor_lang_flag or ("kab" if donor_is_default else None)
        donor_lang_source = ("entry --donor-language" if donor_lang_flag
                             else "launcher default kab" if donor_is_default
                             else "unresolved (UPB_DONOR_LANGUAGE env ignored for "
                                  "direct entries; --donor-language flag required)")
        if donor_lang_flag and _flag_form(tok, "--donor-language", options) != "--donor-language":
            donor_lang_source = (f"entry --donor-language (via abbreviation "
                                 f"{_flag_form(tok, '--donor-language', options)})")
    ctx.update({"donor_manifest_as_written": donor_raw, "donor_manifest_source": donor_source,
                "donor_language": donor_lang, "donor_language_source": donor_lang_source})
    donor_counts = None
    if donor_raw is None:
        checks.append(_check("donor_manifest_exists", "UNKNOWN",
                             "no donor manifest resolvable (no env/flag and no --stage); "
                             "unverifiable here (fail-closed)"))
    else:
        dpath, dexists = resolve_path(donor_raw, home)
        ctx["donor_manifest"] = str(dpath) if dpath else donor_raw
        if not dexists:
            checks.append(_check("donor_manifest_exists", "FAIL",
                                 f"donor manifest not found: {donor_raw} (resolved: {dpath})"))
        else:
            donor_counts = manifest_language_counts(dpath)
            ctx["donor_manifest_sha256"] = donor_counts["sha256"]
            if donor_counts["n_missing_language"]:
                checks.append(_check("donor_manifest_exists", "FAIL",
                                     f"{donor_counts['n_missing_language']} donor row(s) without a language field",
                                     donor_counts))
            else:
                checks.append(_check("donor_manifest_exists", "PASS",
                                     f"donor manifest {donor_counts['n_rows']} rows, "
                                     f"sha256 {donor_counts['sha256'][:12]}...", donor_counts))
    if donor_counts is None:
        checks.append(_check("donor_language_match", "UNKNOWN",
                             "donor languages unknown (see donor_manifest_exists)"))
    elif donor_lang is None:
        checks.append(_check("donor_language_match", "UNKNOWN",
                             f"donor language unresolved ({donor_lang_source})"))
    else:
        donor_langs = {k: v for k, v in donor_counts["rows_by_language"].items() if k != "<missing>"}
        bad = {k: v for k, v in donor_langs.items() if k != donor_lang}
        if bad:
            checks.append(_check("donor_language_match", "FAIL",
                                 f"donor manifest language(s) {bad} != donor_language "
                                 f"{donor_lang!r} ({donor_lang_source}); the trainer would "
                                 "silently drop those rows",
                                 {"donor_language": donor_lang, "rows_by_language": donor_langs}))
        elif donor_langs.get(donor_lang, 0) == 0:
            checks.append(_check("donor_language_match", "FAIL",
                                 f"donor manifest has zero rows of donor_language {donor_lang!r}",
                                 {"donor_language": donor_lang, "rows_by_language": donor_langs}))
        else:
            checks.append(_check("donor_language_match", "PASS",
                                 f"every donor row is language {donor_lang!r} ({donor_lang_source})",
                                 {"donor_language": donor_lang, "rows_by_language": donor_langs}))

    # --- deployed launcher script ---
    if is_launcher:
        scripts = [str(s) for s in run_train_scripts] or [str(DEFAULT_RUN_TRAIN)]
        ctx["run_train_scripts"] = scripts
        for s in scripts:
            checks.extend(check_run_train_script(
                s, expected_run_train_sha256,
                allow_unpinned=allow_unpinned_run_train))

    verdict = _overall(checks, excluded_effective)
    return {"mode": "pre-train", "verdict": verdict, "ok": verdict != "FAIL",
            "schema": SCHEMA, "context": ctx, "checks": checks,
            "excluded_languages": excluded_effective,
            "excluded_sources": {lg: declared.get(lg) for lg in excluded_effective}}


def check_pre_train_entries(entries, **kwargs):
    results = []
    for e in entries or []:
        if not isinstance(e, dict):
            results.append({"mode": "pre-train", "verdict": "FAIL", "ok": False, "schema": SCHEMA,
                            "context": {"entry_id": None}, "excluded_languages": [],
                            "checks": [_check("entry_shape", "FAIL", "entry is not a JSON object")]})
            continue
        if not is_train_entry(e):
            results.append({"mode": "pre-train", "verdict": "SKIP", "ok": True, "schema": SCHEMA,
                            "context": {"entry_id": e.get("id"), "launcher": entry_kind(e)[0]},
                            "checks": [], "excluded_languages": []})
            continue
        results.append(check_pre_train(e, **kwargs))
    verdicts = {r["verdict"] for r in results}
    if not results or verdicts == {"SKIP"}:
        overall = "FAIL"
    elif "FAIL" in verdicts:
        overall = "FAIL"
    elif "PASS_WITH_EXCLUSIONS" in verdicts:
        overall = "PASS_WITH_EXCLUSIONS"
    else:
        overall = "PASS"
    return {"mode": "pre-train", "verdict": overall, "ok": overall != "FAIL", "schema": SCHEMA,
            "entries": results, "n_entries": len(results),
            "detail": "no training entries in input" if overall == "FAIL" and not results else None}


# ---------------------------------------------------------------- post-train

def _find_config(run_dir):
    p = Path(run_dir)
    cands = []
    if p.is_file():
        cands = [p]
    else:
        cands = [p / "config.json", p / "train" / "config.json"]
    for c in cands:
        if c.is_file():
            return c
    return cands[0] if cands else p / "config.json"


def _train_dir_of(config_path):
    p = Path(config_path)
    return p.parent if p.parent.name == "train" else p.parent


def _recorded_manifest_sha(config, manifest_key):
    """(recorded_sha, recorded_path) for a manifest arg from manifests_sha256."""
    recorded = config.get("manifests_sha256") or {}
    want = str(config.get(manifest_key) or "")
    if want and want in recorded:
        return str(recorded[want]), want
    base = Path(want).name
    hits = [(k, v) for k, v in recorded.items() if Path(str(k)).name == base]
    if len(hits) == 1:
        return str(hits[0][1]), str(hits[0][0])
    return None, want


def _during_telemetry_check(train_dir, expected_langs, excluded):
    path = Path(train_dir) / "train_telemetry.jsonl"
    if not path.is_file():
        return _check("during_telemetry_languages", "UNKNOWN",
                      "no train_telemetry.jsonl; per-step sampled languages are not "
                      "recorded -- relying on the post-train config checks",
                      {"path": str(path)}, advisory=True)
    keys, passes = set(), {}
    n_lines = 0
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rp = rec.get("replay_passes") if isinstance(rec, dict) else None
            if isinstance(rp, dict):
                for k, v in rp.items():
                    keys.add(str(k))
                    if isinstance(v, (int, float)):
                        passes[str(k)] = max(passes.get(str(k), 0), v)
    except OSError as exc:
        return _check("during_telemetry_languages", "UNKNOWN",
                      f"telemetry unreadable ({exc}); relying on post-train config checks",
                      {"path": str(path)}, advisory=True)
    lang_keys = {k[len("replay:"):] for k in keys if k.startswith("replay:")}
    if not lang_keys:
        return _check("during_telemetry_languages", "UNKNOWN",
                      "telemetry carries no per-language sampler keys (non-stratified "
                      f"run; keys={sorted(keys)} over {n_lines} records) -- no per-step "
                      "language field exists; relying on the post-train config checks",
                      {"path": str(path), "sampler_keys": sorted(keys), "n_records": n_lines},
                      advisory=True)
    expected = set(expected_langs) - set(excluded)
    missing = sorted(expected - lang_keys)
    extra = sorted(lang_keys - expected - set(excluded))
    data = {"path": str(path), "n_records": n_lines,
            "replay_lang_keys": sorted(lang_keys), "expected_languages": sorted(expected),
            "missing_languages": missing, "extra_languages": extra}
    if missing or extra:
        return _check("during_telemetry_languages", "FAIL",
                      f"stratified telemetry sampler languages differ from expected: "
                      f"missing={missing} extra={extra}", data, advisory=True)
    return _check("during_telemetry_languages", "PASS",
                  "stratified telemetry shows a sampler pass for every expected language",
                  data, advisory=True)


def check_post_train(run_dir, *, home="~", replay_manifest=None, allow_excluded=(),
                     allow_zero_donor=False, allow_zero_replay=False):
    checks = []
    ctx = {"run_dir": str(run_dir)}
    config_path = _find_config(run_dir)
    ctx["config_path"] = str(config_path)
    if not Path(config_path).is_file():
        checks.append(_check("config_present", "FAIL",
                             f"no train/config.json under {run_dir} (looked for {config_path})"))
        return {"mode": "post-train", "verdict": "FAIL", "ok": False, "schema": SCHEMA,
                "context": ctx, "checks": checks, "excluded_languages": [], "excluded_sources": {}}
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except Exception as exc:
        checks.append(_check("config_present", "FAIL", f"config.json unreadable: {exc}"))
        return {"mode": "post-train", "verdict": "FAIL", "ok": False, "schema": SCHEMA,
                "context": ctx, "checks": checks, "excluded_languages": [], "excluded_sources": {}}
    if not isinstance(config, dict):
        checks.append(_check("config_present", "FAIL", "config.json is not a JSON object"))
        return {"mode": "post-train", "verdict": "FAIL", "ok": False, "schema": SCHEMA,
                "context": ctx, "checks": checks, "excluded_languages": [], "excluded_sources": {}}
    checks.append(_check("config_present", "PASS", f"config.json read ({config_path})"))

    declared = {lg: "--allow-excluded (CLI)" for lg in parse_lang_list(list(allow_excluded))}
    replay_langs = parse_lang_list(config.get("replay_languages"))
    by_lang = config.get("replay_rows_by_language")
    ctx.update({"replay_languages_config": replay_langs,
                "replay_rows_by_language": by_lang if isinstance(by_lang, dict) else None,
                "replay_rows": config.get("replay_rows"), "donor_rows": config.get("donor_rows"),
                "donor_seconds": config.get("donor_seconds"),
                "donor_language": config.get("donor_language")})

    # --- replay manifest (recorded path, or --replay-manifest override) ---
    manifest_raw = replay_manifest or config.get("replay_manifest")
    manifest_counts = None
    manifest_path = None
    if not manifest_raw:
        checks.append(_check("replay_manifest_coverage", "UNKNOWN",
                             "config records no replay_manifest and no --replay-manifest given"))
    else:
        manifest_path, exists = resolve_path(manifest_raw, home)
        ctx["replay_manifest"] = str(manifest_path) if manifest_path else manifest_raw
        ctx["replay_manifest_as_written"] = manifest_raw
        ctx["replay_manifest_override"] = bool(replay_manifest)
        if not exists:
            checks.append(_check("replay_manifest_coverage", "UNKNOWN",
                                 f"replay manifest not readable here: {manifest_raw} "
                                 f"(resolved: {manifest_path}); coverage unverifiable (fail-closed)"))
        else:
            manifest_counts = manifest_language_counts(manifest_path)
            ctx["replay_manifest_sha256_actual"] = manifest_counts["sha256"]
    manifest_langs = (set(manifest_counts["rows_by_language"]) - {"<missing>"}
                      if manifest_counts else set())
    if manifest_counts is not None:
        if manifest_counts["n_missing_language"]:
            checks.append(_check("replay_manifest_rows_wellformed", "FAIL",
                                 f"{manifest_counts['n_missing_language']} replay row(s) "
                                 "without a language field in the recorded manifest; the "
                                 "trainer filter would silently drop them",
                                 {"n_missing_language": manifest_counts["n_missing_language"],
                                  "n_rows": manifest_counts["n_rows"]}))
        else:
            checks.append(_check("replay_manifest_rows_wellformed", "PASS",
                                 "every replay manifest row carries a language field",
                                 {"n_rows": manifest_counts["n_rows"]}))

    if not isinstance(by_lang, dict) or not by_lang:
        checks.append(_check("replay_manifest_coverage", "FAIL",
                             "config replay_rows_by_language missing/empty; sampled languages unverifiable",
                             {"replay_rows_by_language": by_lang}))
        by_lang_keys = set()
    else:
        by_lang_keys = {str(k) for k in by_lang}
        if manifest_counts is not None:
            missing = sorted(manifest_langs - by_lang_keys)
            undeclared = [lg for lg in missing if lg not in declared]
            excluded_effective = [lg for lg in missing if lg in declared]
            data = {"manifest_languages": sorted(manifest_langs),
                    "replay_rows_by_language_keys": sorted(by_lang_keys),
                    "missing_languages": missing, "undeclared_missing": undeclared,
                    "excluded_languages": excluded_effective}
            if undeclared:
                checks.append(_check("replay_manifest_coverage", "FAIL",
                                     f"manifest language(s) {undeclared} absent from "
                                     "replay_rows_by_language (SEQ46-01 signature)", data))
            elif missing:
                checks.append(_check("replay_manifest_coverage", "PASS",
                                     f"language(s) {missing} absent by DECLARED exclusion "
                                     f"({ {lg: declared[lg] for lg in missing} }); recorded, not silent", data))
            else:
                checks.append(_check("replay_manifest_coverage", "PASS",
                                     "replay_rows_by_language covers every manifest language", data))
            ctx["manifest_languages"] = sorted(manifest_langs)
        else:
            excluded_effective = []

    # --- sampled languages == replay_languages(config) ∩ manifest ---
    if manifest_counts is not None and isinstance(by_lang, dict) and by_lang:
        expected = (set(replay_langs) & manifest_langs) - set(declared)
        # Declared exclusions only excuse a language that is in the manifest.
        expected_effective_excl = sorted((manifest_langs - by_lang_keys) & set(declared))
        missing = sorted(expected - by_lang_keys)
        extra = sorted(by_lang_keys - expected - set(declared))
        # Declared-but-not-absent languages are already covered above; here a
        # declared language present in by_lang is an "extra" only if outside ∩.
        max_replay = config.get("max_replay_rows")
        pool_in_inter = sum(manifest_counts["rows_by_language"].get(lg, 0)
                            for lg in (set(replay_langs) & manifest_langs))
        capped = isinstance(max_replay, (int, float)) and 0 < max_replay < pool_in_inter
        data = {"expected_sampled_languages": sorted(expected),
                "replay_rows_by_language_keys": sorted(by_lang_keys),
                "missing_languages": missing, "extra_languages": extra,
                "max_replay_rows": max_replay, "pool_rows_in_intersection": pool_in_inter,
                "cap_explains_subset": bool(capped and missing)}
        if extra:
            checks.append(_check("sampled_languages_match", "FAIL",
                                 f"sampled language(s) {extra} outside "
                                 "replay_languages ∩ manifest (config/manifest disagree)", data))
        elif missing and capped:
            checks.append(_check("sampled_languages_match", "WARN",
                                 f"language(s) {missing} unsampled under max_replay_rows="
                                 f"{max_replay} cap over {pool_in_inter} pool rows; "
                                 "cap recorded as the explanation (coverage check above still applies)", data))
        elif missing:
            checks.append(_check("sampled_languages_match", "FAIL",
                                 f"language(s) {missing} in replay_languages ∩ manifest but "
                                 "absent from replay_rows_by_language", data))
        else:
            checks.append(_check("sampled_languages_match", "PASS",
                                 "replay_rows_by_language keys == replay_languages ∩ manifest "
                                 "(minus declared exclusions)", data))
        excluded_effective = sorted(set(excluded_effective) | set(expected_effective_excl))
    else:
        excluded_effective = []
        checks.append(_check("sampled_languages_match", "UNKNOWN",
                             "cannot recompute expected sampled set (manifest or "
                             "replay_rows_by_language unavailable)"))

    # --- row-count sanity + positivity ---
    if isinstance(by_lang, dict) and by_lang and isinstance(config.get("replay_rows"), (int, float)):
        total = sum(v for v in by_lang.values() if isinstance(v, (int, float)))
        if total != config.get("replay_rows"):
            checks.append(_check("replay_rows_by_language_sum", "FAIL",
                                 f"sum(replay_rows_by_language)={total} != replay_rows={config.get('replay_rows')}"))
        else:
            checks.append(_check("replay_rows_by_language_sum", "PASS",
                                 f"sum(replay_rows_by_language) == replay_rows == {total}"))
    else:
        checks.append(_check("replay_rows_by_language_sum", "UNKNOWN",
                             "replay_rows / replay_rows_by_language not both present"))
    if isinstance(by_lang, dict) and by_lang:
        bad_counts = {str(k): v for k, v in by_lang.items()
                      if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0}
        if bad_counts:
            checks.append(_check("replay_rows_by_language_positive", "FAIL",
                                 f"replay_rows_by_language holds non-positive count(s) "
                                 f"{bad_counts}; key presence alone is not exposure "
                                 "(the trainer derives keys from languages present)",
                                 {"non_positive_counts": bad_counts}))
        else:
            checks.append(_check("replay_rows_by_language_positive", "PASS",
                                 "every replay_rows_by_language count is > 0"))
    else:
        checks.append(_check("replay_rows_by_language_positive", "UNKNOWN",
                             "replay_rows_by_language unavailable"))

    def _positive(name, key, allow_zero, label):
        v = config.get(key)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return _check(name, "FAIL", f"config {key} missing/not numeric: {v!r}")
        if v > 0:
            return _check(name, "PASS", f"{key}={v} > 0")
        if allow_zero:
            return _check(name, "WARN", f"{key}=0 accepted only because the matching "
                                        f"--allow-zero-* flag was given ({label})", {key: v})
        return _check(name, "FAIL", f"{key}=0 ({label}); a recorded zero pool means "
                                    "nothing was effectively exposed", {key: v})

    checks.append(_positive("replay_rows_positive", "replay_rows", allow_zero_replay, "replay-only intent"))
    checks.append(_positive("donor_rows_positive", "donor_rows", allow_zero_donor, "replay-only intent"))
    checks.append(_positive("donor_seconds_positive", "donor_seconds", allow_zero_donor, "replay-only intent"))

    # --- parent / manifest sha recording ---
    parent = config.get("parent")
    parent_sha = None
    if isinstance(parent, dict):
        parent_sha = parent.get("sha256") or parent.get("sha")
    elif config.get("parent_sha256"):
        parent_sha = config.get("parent_sha256")
    elif isinstance(config.get("resumes"), list) and config["resumes"]:
        parent_sha = (config["resumes"][-1] or {}).get("sha256")
    ctx["parent_sha256_recorded"] = parent_sha
    if parent_sha and _HEX64_RE.match(str(parent_sha)):
        checks.append(_check("parent_sha_recorded", "PASS",
                             "parent checkpoint sha256 recorded", {"sha256": str(parent_sha)[:12] + "..."}))
    else:
        checks.append(_check("parent_sha_recorded", "FAIL",
                             f"parent sha256 not recorded in config (parent={parent!r:.200})"))

    for name, key, counts in (("donor_manifest_sha_recorded", "donor_manifest", None),
                              ("replay_manifest_sha_recorded", "replay_manifest", manifest_counts)):
        recorded_sha, recorded_path = _recorded_manifest_sha(config, key)
        raw = config.get(key)
        if counts is None and raw:  # donor: count on demand only for the sha match
            dpath, dexists = resolve_path(raw, home)
            if dexists:
                counts = manifest_language_counts(dpath)
        if not recorded_sha:
            checks.append(_check(name, "FAIL",
                                 f"config manifests_sha256 has no entry for {key}={raw!r}"))
            continue
        data = {"recorded_path": recorded_path, "recorded_sha256": recorded_sha[:12] + "..."}
        if not _HEX64_RE.match(str(recorded_sha)):
            checks.append(_check(name, "FAIL", f"recorded sha256 malformed: {recorded_sha!r}", data))
        elif counts is not None:
            data["actual_sha256"] = counts["sha256"][:12] + "..."
            if counts["sha256"] == recorded_sha:
                checks.append(_check(name, "PASS", "recorded sha256 matches the manifest on disk", data))
            else:
                checks.append(_check(name, "FAIL",
                                     "recorded sha256 != manifest on disk sha256 "
                                     "(the manifest that ran is not the manifest on disk)", data))
        else:
            data["note"] = "manifest not readable here; recorded presence only, match unverified"
            checks.append(_check(name, "WARN", "recorded sha256 present; file match unverified here", data))

    # --- donor language present in donor manifest (post-training view) ---
    donor_lang = config.get("donor_language")
    donor_raw = config.get("donor_manifest")
    if donor_raw and donor_lang:
        dpath, dexists = resolve_path(donor_raw, home)
        if dexists:
            dcounts = manifest_language_counts(dpath)
            n = dcounts["rows_by_language"].get(str(donor_lang), 0)
            other = {k: v for k, v in dcounts["rows_by_language"].items()
                     if k != str(donor_lang) and k != "<missing>"}
            ddata = {"donor_language": str(donor_lang), "rows_by_language": dcounts["rows_by_language"],
                     "n_missing_language": dcounts["n_missing_language"]}
            if n == 0:
                checks.append(_check("donor_language_match", "FAIL",
                                     f"donor manifest holds zero rows of donor_language {donor_lang!r}",
                                     ddata))
            elif other or dcounts["n_missing_language"]:
                checks.append(_check("donor_language_match", "FAIL",
                                     f"donor manifest is mixed: {other} besides "
                                     f"donor_language {donor_lang!r} "
                                     f"({dcounts['n_missing_language']} <missing>-language rows); "
                                     "the trainer silently drops those rows (exclusivity, "
                                     "not mere presence)", ddata))
            else:
                checks.append(_check("donor_language_match", "PASS",
                                     f"donor manifest holds {n} rows, every row is "
                                     f"donor_language {donor_lang!r}", ddata))
        else:
            checks.append(_check("donor_language_match", "UNKNOWN",
                                 f"donor manifest not readable here: {donor_raw}"))

    # --- during (advisory) ---
    checks.append(_during_telemetry_check(_train_dir_of(config_path),
                                          set(replay_langs) & manifest_langs if manifest_counts else set(),
                                          set(declared)))

    verdict = _overall(checks, excluded_effective)
    return {"mode": "post-train", "verdict": verdict, "ok": verdict != "FAIL", "schema": SCHEMA,
            "context": ctx, "checks": checks, "excluded_languages": sorted(excluded_effective),
            "excluded_sources": {lg: declared.get(lg) for lg in sorted(excluded_effective)}}


# ------------------------------------------------------------------- scanner

SCAN_COLUMNS = ["arm", "config_path", "replay_manifest", "manifest_exists",
                "manifest_sha256_recorded", "manifest_sha256_actual",
                "manifest_languages", "config_replay_languages",
                "replay_rows_by_language", "replay_rows", "donor_rows",
                "donor_seconds", "missing_languages", "extra_languages", "status"]


def _scan_candidates(root):
    root = Path(root)
    out = []
    for cfg in sorted(root.rglob("config.json")):
        parent = cfg.parent
        if parent.name == "train":
            arm = parent.parent.name
        else:
            arm = parent.name
        out.append((arm, cfg))
    return out


def scan_root(root, *, home="~", arm_glob=None, max_arms=None):
    rows = []
    for arm, cfg_path in _scan_candidates(root):
        if arm_glob and not fnmatch.fnmatch(arm, arm_glob):
            continue
        if max_arms is not None and len(rows) >= int(max_arms):
            break
        row = {c: "" for c in SCAN_COLUMNS}
        row["arm"] = arm
        row["config_path"] = str(cfg_path)
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("config is not a JSON object")
        except Exception:
            row["status"] = "UNREADABLE_CONFIG"
            rows.append(row)
            continue
        by_lang = config.get("replay_rows_by_language")
        row["config_replay_languages"] = ";".join(sorted(parse_lang_list(config.get("replay_languages"))))
        row["replay_rows"] = "" if config.get("replay_rows") is None else str(config.get("replay_rows"))
        row["donor_rows"] = "" if config.get("donor_rows") is None else str(config.get("donor_rows"))
        row["donor_seconds"] = "" if config.get("donor_seconds") is None else str(config.get("donor_seconds"))
        if not isinstance(by_lang, dict):
            row["status"] = "NO_REPLAY_FIELDS"
            rows.append(row)
            continue
        row["replay_rows_by_language"] = ";".join(
            f"{k}:{by_lang[k]}" for k in sorted(str(k) for k in by_lang))
        recorded_sha, _ = _recorded_manifest_sha(config, "replay_manifest")
        row["manifest_sha256_recorded"] = recorded_sha or ""
        raw = config.get("replay_manifest")
        row["replay_manifest"] = str(raw or "")
        if not raw:
            row["status"] = "UNRESOLVABLE_MANIFEST"
            rows.append(row)
            continue
        mpath, exists = resolve_path(raw, home)
        row["manifest_exists"] = "yes" if exists else "no"
        if not exists:
            row["status"] = "UNRESOLVABLE_MANIFEST"
            rows.append(row)
            continue
        try:
            counts = manifest_language_counts(mpath)
        except Exception:
            row["status"] = "UNREADABLE_MANIFEST"
            rows.append(row)
            continue
        row["manifest_sha256_actual"] = counts["sha256"]
        manifest_langs = sorted(set(counts["rows_by_language"]) - {"<missing>"})
        row["manifest_languages"] = ";".join(manifest_langs)
        by_keys = {str(k) for k in by_lang}
        missing = sorted(set(manifest_langs) - by_keys)
        extra = sorted(by_keys - set(manifest_langs))
        row["missing_languages"] = ";".join(missing)
        row["extra_languages"] = ";".join(extra)
        sha_mismatch = bool(recorded_sha and counts["sha256"] != str(recorded_sha))
        garbage = (
            counts["n_missing_language"] > 0
            or "<missing>" in by_keys
            or any(not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0
                   for v in by_lang.values()))
        if missing:
            row["status"] = "SEQ46_01_SIGNATURE"
        elif sha_mismatch:
            row["status"] = "SHA_MISMATCH"
        elif garbage:
            row["status"] = "GARBAGE_ROWS"
        elif extra:
            row["status"] = "UNEXPECTED_LANGUAGES"
        else:
            row["status"] = "OK"
        rows.append(row)
    return rows


def scan_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SCAN_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in SCAN_COLUMNS})
    return buf.getvalue()


# ------------------------------------------------------------------------ CLI

def _parse_expected(items, map_path):
    expected = {}
    for it in items or []:
        if "=" in it and not _HEX64_RE.match(it.split("=", 1)[1].strip().lower()):
            k, v = it.split("=", 1)
            expected[k.strip()] = v.strip().lower()
        elif "=" in it and _HEX64_RE.match(it.split("=", 1)[1].strip().lower()):
            k, v = it.split("=", 1)
            expected[k.strip()] = v.strip().lower()
        else:
            expected["*"] = it.strip().lower()
    if map_path:
        data = json.loads(Path(map_path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("--run-train-sha256-map must be a JSON object {path: sha256}")
        for k, v in data.items():
            expected[str(k)] = str(v).lower()
    return expected or None


def _load_entries(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("entries"), list):
        return data["entries"]
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError("entries file must be a list, a single entry object, or {\"entries\": [...]}")


def build_parser():
    p = argparse.ArgumentParser(
        description="Fail-closed effective-exposure contract (pre-train / post-train / scan).")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--entry", metavar="ENTRIES.json", help="pre-train check on queue entry file")
    mode.add_argument("--run-dir", metavar="DIR", help="post-train check on a completed run dir")
    mode.add_argument("--scan-root", metavar="DIR", help="retrospective SEQ46-01 scanner over a worker exp/nc1 root")
    p.add_argument("--home", default="~", help="home used to resolve $HOME / /home/<user> paths (default ~)")
    p.add_argument("--acquire3", default=None, help="acquire3.py source to parse the trainer default from")
    p.add_argument("--stage", default=None, help="UPB_STAGE dir for launcher-default donor/replay paths")
    p.add_argument("--replay-default", default=None, help="launcher-default replay manifest path")
    p.add_argument("--replay-manifest", default=None, help="post-train: manifest to compare coverage against")
    p.add_argument("--run-train-script", action="append", default=[],
                   help="deployed run_train.sh to inspect (repeatable; default: repo standalone/run_train.sh)")
    p.add_argument("--expected-run-train-sha256", action="append", default=[],
                   help="expected launcher sha256: HEX64 or PATH=HEX64 (repeatable)")
    p.add_argument("--run-train-sha256-map", default=None, help="JSON {path: sha256} expected-hash map")
    p.add_argument("--allow-unpinned-run-train", action="store_true",
                   help="pre-train: explicit recorded opt-out from the REQUIRED pinned "
                        "launcher hash (missing hash downgrades to WARN; a mismatching "
                        "pinned hash still FAILs)")
    p.add_argument("--allow-excluded", action="append", default=[],
                   help="declared excluded replay language(s), comma-separated (repeatable)")
    p.add_argument("--allow-zero-donor", action="store_true", help="post-train: accept donor_rows/donor_seconds == 0")
    p.add_argument("--allow-zero-replay", action="store_true",
                   help="pre-train: accept zero covered replay rows (empty/all-excluded manifest); "
                        "post-train: accept replay_rows == 0")
    p.add_argument("--fail-on-signature", action="store_true",
                   help="scan: exit 1 when any row status is SEQ46_01_SIGNATURE (CI gate use; "
                        "default scan exit remains 0)")
    p.add_argument("--arm-glob", default=None, help="scan: fnmatch pattern on arm names")
    p.add_argument("--max-arms", type=int, default=None, help="scan: bound the sweep to the first N arms (sorted)")
    p.add_argument("--out", default=None, help="also write the JSON verdict (or CSV in scan mode) to this file")
    return p


def main(argv=None):
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        if args.scan_root:
            if not Path(args.scan_root).is_dir():
                print(json.dumps({"verdict": "ERROR", "detail": f"scan root not a directory: {args.scan_root}"}))
                return 2
            rows = scan_root(args.scan_root, home=args.home, arm_glob=args.arm_glob,
                             max_arms=args.max_arms)
            text = scan_csv(rows)
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
            if args.fail_on_signature and any(r.get("status") == "SEQ46_01_SIGNATURE" for r in rows):
                return 1
            return 0
        if args.entry:
            entries = _load_entries(args.entry)
            expected = _parse_expected(args.expected_run_train_sha256, args.run_train_sha256_map)
            report = check_pre_train_entries(
                entries, home=args.home, acquire3_path=args.acquire3, stage_dir=args.stage,
                replay_default=args.replay_default,
                run_train_scripts=tuple(args.run_train_script),
                expected_run_train_sha256=expected, allow_excluded=tuple(args.allow_excluded),
                allow_zero_replay=args.allow_zero_replay,
                allow_unpinned_run_train=args.allow_unpinned_run_train)
        else:
            report = check_post_train(
                args.run_dir, home=args.home, replay_manifest=args.replay_manifest,
                allow_excluded=tuple(args.allow_excluded),
                allow_zero_donor=args.allow_zero_donor, allow_zero_replay=args.allow_zero_replay)
    except Exception as exc:
        print(json.dumps({"verdict": "ERROR", "schema": SCHEMA,
                          "detail": f"{type(exc).__name__}: {exc}"}, indent=1))
        return 2
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
