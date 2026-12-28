#!/usr/bin/env python3
"""Preflight validation for standalone queue entries (fail-closed, pre-enqueue).

Consolidates the invariants that hand-cloned queue entries have repeatedly
violated in production (each guarded here has a regression test):

- ``status`` must be present and ``PENDING`` (the worker only dispatches
  explicit PENDING entries; cloned completed entries silently never run);
- entry ids unique within the batch and against the existing queue;
- no duplicate ``--seed`` values in a generation command (the evaluator
  appends seeds: a duplicated token silently doubles records);
- expected record/wav cardinality in ``expect`` must match the panel
  manifest rows x distinct seeds for the templates where both are derivable
  (``run_generate.sh`` direct entries and ``run.sh gen`` entries);
- generation output paths unique across batch + queue (wav-name collisions
  across prompt conditions are the panel-level version of this);
- arm/weights coherence: EMA weights iff the arm name ends ``-EMA``
  (``run.sh`` refuses the mismatch at runtime — preflight catches it here);
- scoring condition coherence: a ``preserve_score.sh`` entry's condition
  (``UPB_PRESERVE_CONDITION`` or the ``upb_true_cfg2`` default) must equal
  the condition its generation entry actually produced (from its cfg);
- GEN<->SCORE correspondence: every SCORE ``depends`` target exists and its
  ``ARM@GENPATH`` argument equals the generation entry's output directory;
- panel manifests (when resolvable) must have unique ``filename`` values
  (the evaluator keys wav paths by filename);
- command/result_file strings must survive the worker's ``str.format(**ctx)``
  interpolation: only the ctx field names the worker provides
  (root/evac/coord/runtime/run_dir/python/pocket/training/metadata/host) may
  appear unescaped — a literal ``{...}`` dict in an inline ``python3 -c``
  otherwise dies as WORKER_EXCEPTION before anything runs (2026-12-16 D1
  incident; literal braces must be doubled);
- eval-bundle rev conflict (``clone_guard.py``): when a ``run.sh``
  gen/read/preserve/gen-lang command carries BOTH ``UPB_EVAL_UPBN_REV``
  env and a positional REV they must name the same commit -- ``run.sh``
  lets the positional win silently, so a half-updated clone queues the
  wrong bundle and fails CONTRACT_VIOLATION only after queueing
  (2026-12-27 Gate1 R1, D2 class);
- effective-exposure contract (OPTIONAL, only when an ``exposure`` context
  is passed to ``preflight()`` or any exposure CLI flag is given): training
  entries are also checked by ``experiments/r9/exposure_contract.py`` --
  replay/donor manifest existence + languages vs the resolved
  ``--replay-languages`` (entry flag, abbreviations resolved as argparse
  would, or the trainer default parsed from acquire3 source; SEQ46-01),
  effective-zero/capped replay, and the deployed ``run_train.sh`` honouring
  ``UPB_REPLAY_MANIFEST`` with a REQUIRED pinned sha256 (SEQ46-02).
  Fail-closed: when a context is supplied, EVERY non-PASS exposure check
  (FAIL, UNKNOWN or WARN) becomes a preflight error, and an empty/invalid
  context is an error rather than a silent skip. The exact context object
  production must pass is::

      exposure = {
          "acquire3": "<path to upbn/acquire3.py>",
          "run_train_script": "<path>",            # and/or repeatable
          "run_train_scripts": ["<path>", ...],    # deployed run_train.sh copies
          "expected_run_train_sha256": "<hex64>" | {"<path|basename|*>": "<hex64>"},
          "stage_dir": "<UPB_STAGE>",               # launcher defaults for
          "replay_default": "<path>",               # env-less launcher entries
          "allow_excluded": ["de"],                 # optional declarations
          "allow_zero_replay": False,               # explicit zero-replay intent
          "allow_unpinned_run_train": False,        # explicit recorded opt-out
      }

  (``stage`` is accepted as an alias for ``stage_dir``.) Via the CLI, supply
  ``--acquire3/--run-train-script/--expected-run-train-sha256/--stage/
  --replay-default/--allow-excluded/--allow-zero-replay/
  --allow-unpinned-run-train`` (scripts and hashes repeatable). Without a
  context nothing changes in ``ok`` semantics (the standalone tool remains
  the gate), but train entries now draw a warning that the exposure
  contract was not run.

Pure stdlib. ``preflight(entries, queue_entries=(), home="~")`` returns
``{"ok": bool, "errors": [...], "warnings": [...], "checked": n}``; the CLI
reads an entries JSON list and an optional queue JSON and exits 1 on any
error. Underivable checks (manifest not resolvable from this machine,
``run.sh preserve`` internal panel/seeds) degrade to warnings naming the
missing derivation — never to silent passes when the data is present.

Usage: entry_preflight.py ENTRIES.json [--queue QUEUE.json] [--home DIR]
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

_SEED_RE = re.compile(r"^--seed(=.*)?$")
_CFG_RE = re.compile(r"^--cfg(=.*)?$")
_ENV_RE = re.compile(r"^([A-Z_][A-Z0-9_]*)=(.*)$")


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def _env_prefix(tokens):
    env, rest = {}, []
    for t in tokens:
        m = _ENV_RE.match(t) if not rest else None
        if m and "=" in t:
            env[m.group(1)] = m.group(2)
        else:
            rest.append(t)
    return env, rest


def _seed_values(tokens):
    vals = []
    for i, t in enumerate(tokens):
        if t == "--seed" and i + 1 < len(tokens):
            vals.append(tokens[i + 1])
        elif t.startswith("--seed="):
            vals.append(t.split("=", 1)[1])
    return vals


def _arg_value(tokens, name):
    for i, t in enumerate(tokens):
        if t == name and i + 1 < len(tokens):
            return tokens[i + 1]
        if t.startswith(name + "="):
            return t.split("=", 1)[1]
    return None


def _find(tokens, needle):
    for i, t in enumerate(tokens):
        if needle in t:
            return i
    return -1


def _resolve(path, home):
    if path is None:
        return None
    p = path.replace("$HOME", str(Path(home).expanduser()))
    p = p.replace("{run_dir}", "")
    return Path(p) if p.startswith("/") else None


def _template(tokens):
    joined = " ".join(tokens)
    if "run_generate.sh" in joined:
        return "run_generate"
    if "run.sh" in joined and " preserve " in f" {joined} ":
        return "run_preserve"
    if "run.sh" in joined and " gen " in f" {joined} ":
        return "run_gen"
    if "preserve_score.sh" in joined:
        return "score"
    if "cfg_tomography.py" in joined:
        return "tomo"
    if "split_loss_eval.py" in joined:
        return "splitloss"
    if "run.sh" in joined and " smoke " in f" {joined} ":
        return "smoke"
    if "run.sh" in joined and " train " in f" {joined} ":
        return "train"
    return "other"


def _gen_output_dir(entry, home):
    """Output directory a generation entry writes, or None if underivable."""
    env, tok = _env_prefix(_tokens(entry.get("command", "")))
    kind = _template(tok)
    if kind == "run_generate":
        i = _find(tok, "run_generate.sh")
        if 0 <= i < len(tok) - 1:
            return tok[i + 1]
    elif kind == "run_gen":
        # run.sh gen RESULT ARM CKPT PANELNAME PANELPATH REV
        i = _find(tok, "run.sh")
        seg = tok[i + 1:] if i >= 0 else []
        if "gen" in seg and seg.index("gen") + 4 < len(seg):
            gi = seg.index("gen")
            return f"$HOME/upb-runtime/exp/nc1/{seg[gi + 2]}/gen_{seg[gi + 4]}"
    elif kind == "run_preserve":
        i = _find(tok, "run.sh")
        seg = tok[i + 1:] if i >= 0 else []
        if "preserve" in seg and seg.index("preserve") + 2 < len(seg):
            return f"$HOME/upb-runtime/exp/nc1/{seg[seg.index('preserve') + 2]}/gen_pv"
    elif kind == "tomo":
        v = _arg_value(tok, "--out-dir")
        if v:
            return v
    elif kind == "splitloss":
        v = _arg_value(tok, "--out")
        if v:
            return f"file:{v}"
    return None


def _gen_arm(entry):
    env, tok = _env_prefix(_tokens(entry.get("command", "")))
    kind = _template(tok)
    joined = " ".join(tok)
    if kind in ("run_gen", "run_preserve", "smoke", "train"):
        i = _find(tok, "run.sh")
        seg = tok[i + 1:] if i >= 0 else []
        for step in ("gen", "preserve", "smoke", "train"):
            if step in seg and seg.index(step) + 2 < len(seg):
                return seg[seg.index(step) + 2]
    if kind == "run_generate":
        out = _gen_output_dir(entry, "~")
        if out:
            return Path(out).parent.name
    if kind == "score":
        for t in tok:
            if "@" in t and "preserve_score" not in t:
                return t.split("@", 1)[0]
    return None


def _gen_cfg(entry):
    env, tok = _env_prefix(_tokens(entry.get("command", "")))
    kind = _template(tok)
    if kind == "run_generate":
        i = _find(tok, "run_generate.sh")
        seg = tok[i + 1:] if i >= 0 else []
        if len(seg) >= 4:
            try:
                return float(seg[3])
            except ValueError:
                return None
    v = _arg_value(tok, "--cfg")
    return float(v) if v is not None else None


def _condition_for_cfg(cfg):
    if cfg is None:
        return "upb_true_cfg2"
    if cfg >= 9000:
        return f"upb_true_cfg{int(cfg)}"
    return "upb_true_cfg%g" % cfg


def _panel_manifest(entry, home):
    env, tok = _env_prefix(_tokens(entry.get("command", "")))
    kind = _template(tok)
    if kind == "run_generate":
        i = _find(tok, "run_generate.sh")
        seg = tok[i + 1:] if i >= 0 else []
        if len(seg) >= 3:
            return _resolve(seg[2], home)
    elif kind == "run_gen":
        i = _find(tok, "run.sh")
        seg = tok[i + 1:] if i >= 0 else []
        if "gen" in seg and seg.index("gen") + 5 < len(seg):
            return _resolve(seg[seg.index("gen") + 5], home)
    return None


_CLONE_GUARD = None
_CLONE_GUARD_TRIED = False


def _load_clone_guard():
    """Load the sibling clone_guard.py by path (entries.py/add_entries.py
    load this module by path too, so a plain import is not reliable).
    Returns None when the sibling is absent (stripped deployment); the
    caller then warns instead of silently skipping the check."""
    global _CLONE_GUARD, _CLONE_GUARD_TRIED
    if _CLONE_GUARD_TRIED:
        return _CLONE_GUARD
    _CLONE_GUARD_TRIED = True
    try:
        import importlib.util
        cand = Path(__file__).resolve().parent / "clone_guard.py"
        if not cand.is_file():
            return None
        spec = importlib.util.spec_from_file_location("clone_guard", str(cand))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CLONE_GUARD = mod
    except Exception:
        _CLONE_GUARD = None
    return _CLONE_GUARD


_EXPOSURE_CONTRACT = None


def _load_exposure_contract():
    """Load experiments/r9/exposure_contract.py by path (sibling pattern)."""
    global _EXPOSURE_CONTRACT
    if _EXPOSURE_CONTRACT is None:
        import importlib.util
        here = Path(__file__).resolve()
        cand = here.parent.parent / "r9" / "exposure_contract.py"
        spec = importlib.util.spec_from_file_location("upb_exposure_contract", str(cand))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXPOSURE_CONTRACT = mod
    return _EXPOSURE_CONTRACT


def _exposure_preflight(entry, eid, home, exposure):
    """Effective-exposure contract for one entry (additive; SEQ46-01/02).

    Returns (errors, warnings) in this module's shape. Non-training entries
    are skipped. The caller explicitly requested the context, so everything
    fails closed (2026-12-18 review finding 1):

    - an empty or non-dict context is an error, never a silent skip;
    - loader/run failures are errors;
    - EVERY non-PASS check (FAIL, UNKNOWN and WARN alike) is an error --
      UNKNOWN means an input could not be resolved here, and WARN means a
      recorded opt-out/soft condition; neither may pass silently in the
      wiring even though the standalone verdict treats WARN as non-failing;
    - a FAIL verdict with (defensively) no mapped check still errors.

    Context keys (see module docstring for the exact production object):
    ``acquire3``, ``run_train_script``/``run_train_scripts``,
    ``expected_run_train_sha256``, ``stage_dir`` (alias ``stage``),
    ``replay_default``, ``allow_excluded``, ``allow_zero_replay``,
    ``allow_unpinned_run_train``."""
    if not isinstance(exposure, dict) or not exposure:
        return ([{"id": eid, "check": "exposure_contract",
                  "detail": "exposure context requested but empty/invalid: supply a "
                            "non-empty context dict with acquire3, run_train_script(s), "
                            "expected_run_train_sha256 and stage_dir/replay_default as "
                            "needed (fail-closed; no silent skip)"}], [])
    try:
        ec = _load_exposure_contract()
    except Exception as ex:
        return ([{"id": eid, "check": "exposure_contract",
                  "detail": f"exposure_contract module unloadable: {type(ex).__name__}: {ex}"}], [])
    if not ec.is_train_entry(entry):
        return [], []
    scripts = []
    if exposure.get("run_train_script"):
        scripts.append(exposure["run_train_script"])
    _extra = exposure.get("run_train_scripts") or ()
    if isinstance(_extra, (str, Path)):
        _extra = (_extra,)
    scripts.extend(_extra)
    scripts = tuple(dict.fromkeys(str(s) for s in scripts))
    _allow_excluded = exposure.get("allow_excluded") or ()
    if isinstance(_allow_excluded, str):
        _allow_excluded = (_allow_excluded,)
    try:
        rep = ec.check_pre_train(
            entry, home=home, acquire3_path=exposure.get("acquire3"),
            stage_dir=exposure.get("stage_dir") or exposure.get("stage"),
            replay_default=exposure.get("replay_default"),
            run_train_scripts=scripts,
            expected_run_train_sha256=exposure.get("expected_run_train_sha256"),
            allow_excluded=tuple(_allow_excluded),
            allow_zero_replay=bool(exposure.get("allow_zero_replay")),
            allow_unpinned_run_train=bool(exposure.get("allow_unpinned_run_train")))
    except Exception as ex:
        return ([{"id": eid, "check": "exposure_contract",
                  "detail": f"exposure contract raised {type(ex).__name__}: {ex}"}], [])
    errors = [{"id": eid, "check": "exposure_contract",
               "detail": f"{c.get('check')}: [{c.get('status')}] {c.get('detail')}"}
              for c in rep.get("checks", []) if c.get("status") != "PASS"]
    if rep.get("verdict") == "FAIL" and not errors:
        errors.append({"id": eid, "check": "exposure_contract",
                       "detail": f"exposure verdict FAIL with no mapped non-PASS check "
                                 f"(checks={rep.get('checks')})"})
    warnings = []
    if rep.get("verdict") == "PASS_WITH_EXCLUSIONS":
        warnings.append({"id": eid, "check": "exposure_contract",
                         "detail": f"declared replay-language exclusion(s) recorded: "
                                   f"{rep.get('excluded_languages')} "
                                   f"(sources: {rep.get('excluded_sources')})"})
    return errors, warnings


def _is_train_command(tokens):
    """Train-entry shapes recognised by the exposure contract, without loading
    it (used only for the no-context warning)."""
    joined = " ".join(tokens)
    return ("run_train.sh" in joined
            or ("run.sh" in joined and " train " in f" {joined} ")
            or "acquire3.py" in joined)


def _manifest_stats(path):
    names, rows = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows += 1
            try:
                names.append(str(json.loads(line).get("filename")))
            except Exception:
                names.append(None)
    return rows, names


def preflight(entries, queue_entries=(), home="~", exposure=None):
    errors, warnings = [], []
    entries = list(entries or [])
    queue = list(queue_entries or [])
    by_id = {}
    for e in queue + entries:
        if isinstance(e, dict) and e.get("id"):
            by_id.setdefault(str(e["id"]), e)

    seen_ids = set()
    out_paths = {}
    for e in queue:
        if isinstance(e, dict):
            p = _gen_output_dir(e, home)
            if p:
                out_paths.setdefault(p, e.get("id"))

    for e in entries:
        if not isinstance(e, dict) or not e.get("id"):
            errors.append({"id": None, "check": "shape", "detail": "entry without id"})
            continue
        eid = str(e["id"])
        if e.get("status") != "PENDING":
            errors.append({"id": eid, "check": "status",
                           "detail": f"status={e.get('status')!r}, expected 'PENDING' (worker only dispatches explicit PENDING)"})
        if eid in seen_ids or eid in {str(q.get("id")) for q in queue if isinstance(q, dict)}:
            errors.append({"id": eid, "check": "id_unique", "detail": "duplicate entry id in batch or queue"})
        seen_ids.add(eid)

        # Worker interpolation dry-run: queue_worker does value.format(**ctx)
        # over the whole entry; unknown fields or unbalanced braces fail there
        # as WORKER_EXCEPTION with an empty run dir. Catch them here.
        import string as _string
        _ctx_fields = {"root", "evac", "coord", "runtime", "run_dir", "python",
                       "pocket", "training", "metadata", "host"}
        for _field_name, _text in (("command", e.get("command") or ""),
                                   ("result_file", e.get("result_file") or "")):
            if not isinstance(_text, str) or not _text:
                continue
            try:
                _parsed = list(_string.Formatter().parse(_text))
            except ValueError as _ex:
                errors.append({"id": eid, "check": "format_braces",
                               "detail": f"{_field_name}: unbalanced braces ({_ex}); double literal braces for the worker format pass"})
                continue
            _used = {fn.split(".")[0].split("[")[0] for _, fn, _, _ in _parsed if fn}
            _unknown = sorted(_used - _ctx_fields)
            if _unknown:
                errors.append({"id": eid, "check": "format_braces",
                               "detail": f"{_field_name}: format fields {sorted(_used)} not in worker ctx {_ctx_fields}; unknown { _unknown} — escape literal braces as {{{{...}}}}"})

        env, tok = _env_prefix(_tokens(e.get("command", "")))
        seeds = _seed_values(tok)
        if _template(tok) == "run_generate":
            # run_generate.sh itself passes --seed 11 before EVAL_ARGS; the
            # evaluator appends, so an EVAL_ARGS --seed 11 duplicates records.
            seeds = ["11"] + seeds
        if len(seeds) != len(set(seeds)):
            errors.append({"id": eid, "check": "seed_unique",
                           "detail": f"duplicate --seed values {seeds}: the evaluator appends seeds, silently duplicating every record"})
        elif len(set(seeds)) > 1:
            warnings.append({"id": eid, "check": "seed_unique",
                             "detail": f"multiple distinct seeds {sorted(set(seeds))}: records multiply accordingly"})

        arm = _gen_arm(e)
        weights_ema = env.get("UPB_GEN_WEIGHTS") == "ema" or "--weights" in tok and "ema" in tok
        # The -EMA arm-name rule is run.sh's (direct run_generate.sh entries
        # are exempt and ran fine with non-EMA arm dirs in production).
        if arm and _template(tok) in ("run_gen", "run_preserve"):
            if weights_ema and not arm.endswith("-EMA"):
                errors.append({"id": eid, "check": "arm_weights",
                               "detail": f"EMA weights requested but arm {arm!r} does not end -EMA (run.sh refuses)"})
            if not weights_ema and arm.endswith("-EMA"):
                errors.append({"id": eid, "check": "arm_weights",
                               "detail": f"arm {arm!r} ends -EMA but no EMA weights requested"})

        # Bundle-rev conflict (clone_guard, D2): run.sh gen/read/preserve/
        # gen-lang take the eval-bundle revision from BOTH the
        # UPB_EVAL_UPBN_REV env and a positional REV, and the positional
        # silently wins (run.sh overwrites the env). A cloned entry with
        # only one slot updated queues the wrong bundle and dies
        # CONTRACT_VIOLATION only after expensive queueing (2026-12-27
        # Gate1 R1). Purely syntactic: both slots present must agree.
        _cg = _load_clone_guard()
        if _cg is None:
            warnings.append({"id": eid, "check": "bundle_rev_conflict",
                             "detail": "clone_guard.py not found beside entry_preflight.py; "
                                       "bundle conflict check not run"})
        else:
            try:
                _revs = _cg.bundle_revs_from_entry(e)
                if _revs.get("env_rev") and _revs.get("positional_rev"):
                    try:
                        _cg.resolve_bundle(_revs["env_rev"], _revs["positional_rev"])
                    except _cg.CloneGuardError as _ex:
                        errors.append({"id": eid, "check": "bundle_rev_conflict",
                                       "detail": str(_ex)})
            except Exception as _ex:  # underivable shape: warn, never silent
                warnings.append({"id": eid, "check": "bundle_rev_conflict",
                                 "detail": f"bundle revs underivable for this entry shape "
                                           f"({type(_ex).__name__}: {_ex}); conflict unchecked"})

        outdir = _gen_output_dir(e, home)
        if outdir:
            if outdir in out_paths and out_paths[outdir] != eid:
                errors.append({"id": eid, "check": "output_unique",
                               "detail": f"output dir {outdir} also used by {out_paths[outdir]}"})
            out_paths[outdir] = eid

        # Effective-exposure contract (only when a context was supplied;
        # additive -- existing callers without one see no behaviour change in
        # `ok`, but a train entry without a context is visibly unchecked).
        if exposure is not None:
            exp_errors, exp_warnings = _exposure_preflight(e, eid, home, exposure)
            errors.extend(exp_errors)
            warnings.extend(exp_warnings)
        elif _is_train_command(tok):
            warnings.append({"id": eid, "check": "exposure_contract",
                             "detail": "exposure contract not run: no context supplied; "
                                       "train entry is unchecked for SEQ46-01/02 (pass "
                                       "exposure={...} or the pf CLI --acquire3/"
                                       "--run-train-script/--expected-run-train-sha256/"
                                       "--stage flags to gate it)"})

        # Panel cardinality + filename uniqueness (when derivable/resolvable)
        kind = _template(tok)
        if kind in ("run_generate", "run_gen"):
            man = _panel_manifest(e, home)
            expect = e.get("expect") or {}
            want_records = None
            for st in expect.get("stages", []) if isinstance(expect, dict) else []:
                if isinstance(st, dict) and "records" in st:
                    want_records = st["records"]
            if man is not None and Path(man).is_file():
                rows, names = _manifest_stats(man)
                if len(names) != len(set(names)):
                    errors.append({"id": eid, "check": "panel_filenames_unique",
                                   "detail": f"panel {man} has duplicate filenames (wav paths would collide)"})
                distinct_seeds = set(seeds)
                if kind == "run_generate" and not distinct_seeds:
                    distinct_seeds = {"11"}  # run_generate.sh hardcodes --seed 11
                derived = rows * max(1, len(distinct_seeds))
                if want_records is not None and derived != want_records:
                    errors.append({"id": eid, "check": "cardinality",
                                     "detail": f"expect records={want_records} but panel rows x distinct seeds = {rows} x {len(distinct_seeds)} = {derived}"})
            elif want_records is not None:
                warnings.append({"id": eid, "check": "cardinality",
                                 "detail": "panel manifest not resolvable here; cardinality unverified"})

        # SCORE correspondence + condition
        if kind == "score":
            deps = e.get("depends") or []
            gen = by_id.get(str(deps[0])) if deps else None
            if not deps:
                errors.append({"id": eid, "check": "gen_score_correspondence",
                               "detail": "score entry without depends"})
            elif gen is None:
                errors.append({"id": eid, "check": "gen_score_correspondence",
                               "detail": f"depends target {deps[0]!r} not in batch or queue"})
            else:
                gen_out = _gen_output_dir(gen, home)
                joined = " ".join(tok)
                m = re.search(r"@(\S+)", joined)
                score_path = m.group(1) if m else None
                if gen_out and score_path and score_path != gen_out:
                    errors.append({"id": eid, "check": "gen_score_correspondence",
                                   "detail": f"score path {score_path} != generation output {gen_out} of {deps[0]}"})
                cfg = _gen_cfg(gen)
                want_cond = _condition_for_cfg(cfg)
                got_cond = env.get("UPB_PRESERVE_CONDITION", "upb_true_cfg2")
                if got_cond != want_cond:
                    errors.append({"id": eid, "check": "scoring_condition",
                                     "detail": f"preserve condition {got_cond!r} but generation cfg={cfg} produces {want_cond!r}"})

    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "checked": len(entries)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    entries_path = argv[0] if argv else None
    queue_path, home = None, "~"
    exposure = None
    rest = argv[1:]
    def _ensure_exposure():
        nonlocal exposure
        if exposure is None:
            exposure = {}
        return exposure

    i = 0
    while i < len(rest):
        if rest[i] == "--queue" and i + 1 < len(rest):
            queue_path = rest[i + 1]; i += 2
        elif rest[i] == "--home" and i + 1 < len(rest):
            home = rest[i + 1]; i += 2
        elif rest[i] == "--allow-zero-replay":
            _ensure_exposure()["allow_zero_replay"] = True; i += 1
        elif rest[i] == "--allow-unpinned-run-train":
            _ensure_exposure()["allow_unpinned_run_train"] = True; i += 1
        elif rest[i] in ("--acquire3", "--run-train-script", "--expected-run-train-sha256",
                         "--stage", "--replay-default", "--allow-excluded",
                         "--run-train-sha256-map") and i + 1 < len(rest):
            exp = _ensure_exposure()
            if rest[i] == "--acquire3":
                exp["acquire3"] = rest[i + 1]
            elif rest[i] == "--run-train-script":
                # Repeatable (review: previously only the last was kept).
                exp.setdefault("run_train_scripts", []).append(rest[i + 1])
            elif rest[i] == "--stage":
                exp["stage_dir"] = rest[i + 1]
            elif rest[i] == "--replay-default":
                exp["replay_default"] = rest[i + 1]
            elif rest[i] == "--allow-excluded":
                exp.setdefault("allow_excluded", []).append(rest[i + 1])
            elif rest[i] == "--run-train-sha256-map":
                try:
                    _map = json.loads(Path(rest[i + 1]).read_text(encoding="utf-8"))
                except Exception as _ex:
                    print(f"entry_preflight: unreadable --run-train-sha256-map "
                          f"{rest[i + 1]!r}: {_ex}", file=sys.stderr)
                    return 2
                if not isinstance(_map, dict):
                    print("entry_preflight: --run-train-sha256-map must be a JSON "
                          "object {path: sha256}", file=sys.stderr)
                    return 2
                exp_map = exp.setdefault("expected_run_train_sha256", {})
                if isinstance(exp_map, str):
                    exp_map = {"*": exp_map}
                    exp["expected_run_train_sha256"] = exp_map
                for _k, _v in _map.items():
                    exp_map[str(_k)] = str(_v).lower()
            else:
                exp_map = exp.setdefault("expected_run_train_sha256", {})
                if isinstance(exp_map, str):
                    exp_map = {"*": exp_map}
                    exp["expected_run_train_sha256"] = exp_map
                val = rest[i + 1]
                if "=" in val:
                    k, v = val.split("=", 1)
                    exp_map[k] = v.lower()
                else:
                    exp_map["*"] = val.lower()
            i += 2
        else:
            print(f"entry_preflight: bad argument {rest[i]!r}", file=sys.stderr)
            return 2
    if entries_path is None:
        print("usage: entry_preflight.py ENTRIES.json [--queue QUEUE.json] [--home DIR]\n"
              "  exposure gate (any of these supplies the context): "
              "[--acquire3 ACQUIRE3.py] [--stage UPB_STAGE] [--replay-default PATH]\n"
              "  [--run-train-script run_train.sh ...] "
              "[--expected-run-train-sha256 HEX|PATH=HEX ...] "
              "[--run-train-sha256-map MAP.json]\n"
              "  [--allow-excluded LANG ...] [--allow-zero-replay] "
              "[--allow-unpinned-run-train]", file=sys.stderr)
        return 2
    entries = json.load(open(entries_path, encoding="utf-8"))
    queue = json.load(open(queue_path, encoding="utf-8")) if queue_path else []
    if isinstance(queue, dict):
        queue = queue.get("entries", [])
    report = preflight(entries, queue, home=home, exposure=exposure)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
