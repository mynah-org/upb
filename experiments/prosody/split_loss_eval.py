#!/usr/bin/env python3
"""Teacher-forced split validation losses (Neon Q6 discriminator for B1).

Post-hoc diagnostic on SAVED checkpoints: mean flow-matching loss and EOS loss,
reported separately, on three frozen slices -- donor-train, donor-dev, and a
per-language parent holdout (grouped by the manifest ``language`` field) -- so
that three mechanisms separate without any trainer/predictor change
(`reviews/20261215_research/NEON_B1_PREREG_REVIEW_20261215.md` Q6, lines
103-112; adopted in `NEON_B1_RECONCILIATION_20261215.md`):

* donor-train flow loss DOWN while donor-dev flow loss UP  => donor memorisation;
* donor-train AND donor-dev flow losses both DOWN (while generated PER rises,
  measured elsewhere) => generation-time / EOS / CFG / gain drift pattern;
* per-language parent loss UP in one arm but flat in another => replay
  composition did / did not protect retention (the single-checkpoint classifier
  below reports the parent-loss sign per checkpoint; the replay-protection
  READING is the contrast between arms).

This module imports WITHOUT torch. All pure helpers (slice loading/selection,
loss-record aggregation, delta computation, verdict classification, CLI
validation) are torch-free and unit-tested with a faked loss function injected
into the aggregation layer (`evaluate_rows` / `evaluate_groups`). Torch is
imported only inside `_run_gpu`, which reuses the REAL training loss code path.

Reused symbols (read in the source; line numbers at implementation time)
------------------------------------------------------------------------
Loss path (the real one, no re-implementation):
  * ``upbn.objective3.native_loss3`` (objective3.py:102) -- returns per-term
    metrics ``flow`` / ``eos`` / ``flow_diag`` / ``flow_distill`` separately
    (objective3.py:141-144); EOS via ``upbn.objective3._eos_loss``
    (objective3.py:93-99) inside it; ``assemble`` is a required keyword.
    ``native_loss3`` accepts ``text_dropout=0.0, voice_dropout=0.0``: both
    default to 0.0 (objective3.py:102) and the ``> 0`` branches at lines
    120/124 then keep every row (no RNG draw for dropout). This matches
    acquire3's training-time dev reporting: ``eval_terms`` calls
    ``native_loss3(..., fbm=4, eos_weight=...)`` with the dropout defaults
    (acquire3.py:274) in eval mode (acquire3.py:269).
  * ``upbn.objective3.fix_flow_weight`` (objective3.py:59) after loading,
    exactly as acquire3.py:461.
  * ``upbn.objective3.rng_snapshot`` / ``rng_restore`` (objective3.py:74-82)
    and ``upbn.train.flow_rng_state`` / ``set_flow_rng_state``
    (train.py:288-297), mirroring ``eval_terms`` RNG discipline
    (acquire3.py:267, 279-280).

Model / encoder construction (minimal copy of acquire3's eval construction):
  * ``upbn.train.make_model(model_dir, pocket_root, batch_size, device)``
    (train.py:320-333; acquire3.py:455).
  * ``upbn.train.CHECKPOINT_SCHEMA`` check (train.py:47; acquire3.py:437-438)
    and ``upbn.train.sha256`` base-model check (train.py:50-55;
    acquire3.py:456-458).
  * ``weights_of`` semantics copied from the closure in ``acquire3.main``
    (acquire3.py:424-433): raw = ``ck["model"]``/``ck["cpe"]``; ema overlays
    ``ck["ema"]`` entries ``"<group>.<name>"`` onto model/cpe state dicts
    (same pattern as the cpe-only overlay in
    ``experiments/r9/next/encoder_context_probe.py:216-221``). ``weights_of``
    is a closure inside ``main`` so it cannot be imported; it is replicated
    here with one stricter rule (unknown EMA group fails closed instead of
    silently landing on the cpe dict).
  * ``upbn.acquire3.fresh_encoder`` (acquire3.py:369-374) =
    ``build_encoder(deepcopy(cpe_config), state)``; used as acquire3.py:462
    and encoder_context_probe.py:222.
  * ``model.load_state_dict(state, strict=True)`` (acquire3.py:460).

Batch-construction mirror points (acquire3.main, in order)
-----------------------------------------------------------
  1. CPE import paths: ``sys.path.insert(0, CPE_ROOT/"bin")`` and
     ``CPE_ROOT`` then ``from train_cpe_distill import assign_independent_prompts,
     cache_audio_rows, read_manifest`` (acquire3.py:421-422; ``T.CPE_ROOT``
     from train.py:38-42). The GPU path re-reads slices with the real
     ``read_manifest(path, 0, [])`` (runtime/cpe/bin/train_cpe_distill.py:100).
  2. Language filtering semantics mirrored by the pure ``select_rows``:
     donor filter ``str(r.get("language")) == lang`` (acquire3.py:465-466)
     and ``upbn.train.filtered`` (train.py:111-112).
  3. Deterministic cap: ``sha256(str(r["filename"]).encode()).hexdigest()``
     sort then take N (acquire3.py:473-475), applied BEFORE prompt assignment
     (acquire3.py:493). Deviation: acquire3 caps donor-TRAIN by hash but takes
     donor-DEV as a head slice (``donor_dev_raw[:max_dev_rows or 200]``,
     acquire3.py:556). This tool applies the hash cap uniformly to every
     frozen slice, as specified for the discriminator.
  4. ``assign_independent_prompts(rows, rows, seed)`` per slice
     (train_cpe_distill.py:120-138; acquire3.py:493-496 uses seed, seed+1,
     seed+2, seed+3 across its four pools; here slices in CLI order, then
     parent languages in sorted order, get seed+0, seed+1, ...).
  5. Prompt==target guard via ``os.path.realpath`` (acquire3.py:497-499).
  6. Audio cache: ``partial(cache_audio_rows, mimi=mimi,
     tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=...,
     device=device, max_s=max_seconds, prompt_s=prompt_seconds)``
     (acquire3.py:553-558; train_cpe_distill.py:162-179), with
     ``from pocket_tts.data.audio_utils import convert_audio``
     (acquire3.py:551) imported AFTER ``make_model`` inserted pocket_root on
     sys.path (train.py:321).
  7. Per-item text pack (acquire3.py:562-570): ``enc.featurize_texts([ipa],
     [language], device="cpu", unknown_language="error")`` then trim to
     ``lengths[0]`` into ``{"features", "seg_ids", "lang_id"}``. Because the
     language is "error" (not "null"), evaluating a checkpoint whose encoder
     does not know a slice language FAILS CLOSED. Deviation, stated plainly:
     acquire3's step-0 baseline instead calls ``enc.add_language(...)``
     (acquire3.py:501-508) before evaluating; reproducing that init choice
     (init_from / profile) is out of scope here. A usable parent baseline is
     therefore a checkpoint whose encoder already knows every slice language
     (e.g. step 0 of the same run, saved after add_language), and deltas are
     computed against a previous run's output JSON via --parent-results.
  8. Batch + loss call: ``upbn.train.collate(chunk, device)``
     (train.py:180-201) then ``native_loss3(model, enc, batch,
     assemble=T.assemble, text_dropout=0.0, voice_dropout=0.0, fbm=<fbm>,
     eos_weight=<eos_weight>)`` under ``torch.no_grad()`` with model/encoder
     in eval mode and a seeded RNG reset per group -- the ``eval_terms``
     pattern (acquire3.py:262-281, call at :274; training call at
     acquire3.py:753-756 passes dropout/fbm from flags instead). ``fbm``
     defaults to 4 to match ``eval_terms`` dev reporting (acquire3.py:274),
     NOT the training default 1 (acquire3.py:113): headline losses are
     comparable to the run's progress.jsonl dev losses only under the same
     fbm/eos_weight, which the caller must match to the run config.
  9. Aggregation mirrors ``eval_terms``: per-term sums weighted by ROWS per
     batch (acquire3.py:275-277), divided by total rows. Frame/token totals
     are recorded alongside but do not reweight the headline means.

Verdict classifier (explicit numeric rules, on deltas vs a parent baseline)
---------------------------------------------------------------------------
Inputs per slice s in {train, dev, parent}: ``delta_flow[s]``,
``delta_eos[s]`` (candidate - parent), ``base_flow[s]`` (parent loss), and row
counts. Parent = macro mean over per-language means (equal language weight).
Band: a delta is DOWN if ``delta < -eps``, UP if ``delta > +eps``, else FLAT,
with ``eps = max(abs_eps=0.005, rel_eps * |base|)``, ``rel_eps=0.05`` by
default. These constants are stated, not calibrated (see unverified below).
Guard: if any of train/dev/parent row counts is < ``min_rows=20``, any delta
or base is missing/non-finite, verdict is INCONCLUSIVE. Otherwise, on FLOW
signs (train T, dev D, parent P), in precedence order:
  1. T=down, D=up                     -> DONOR_MEMORISATION
  2. T=down, D=down                   -> GENERATION_DRIFT_PATTERN
     (consistent with Neon Q6 only together with external PER-up evidence;
     the loss pattern alone does not prove generation-time drift)
  3. P=up                               -> PARENT_RETENTION_LOSS
     (replay did not protect; contrast with a P=flat arm = replay difference)
  4. T=down, D=flat, P=flat           -> RETENTION_PRESERVED_ACQUISITION
  5. otherwise                        -> NO_CLEAR_PATTERN
EOS signs are reported in evidence/flags and never override the flow verdict.

CLI
---
  split_loss_eval.py --checkpoint CKPT --weights raw|ema \\
    --model-dir MD --pocket-root PR \\
    --slices train=DONOR_TRAIN.jsonl --slices dev=DONOR_DEV.jsonl \\
    --per-language-parent PARENT.jsonl --out OUT.json \\
    [--max-rows N] [--batch-size B] [--parent-results PARENT_OUT.json] [...]

``--slices`` is repeatable (comma-separated NAME=PATH items in one occurrence
are also accepted; paths must not contain commas). Slice names ``train`` and
``dev`` are required only when --parent-results is given (verdict inputs).
``--max-rows`` caps each named slice and EACH parent language separately
(0 = all rows, mirroring acquire3's max_*_rows default 0). Extra flags
--model-dir/--pocket-root are required by ``make_model`` (acquire3.py:66-67)
and --seed/--eval-seed/--eos-weight/--fbm/--max-seconds/--prompt-seconds/
--device mirror acquire3 defaults (acquire3.py:94,126,129-133). Missing
files and empty slices fail closed BEFORE any torch import and before any
output is written.

Unverified without a worker smoke (GPU path)
--------------------------------------------
* That ``make_model`` + strict load + ``fix_flow_weight`` + ``fresh_encoder``
  reproduce acquire3's eval-time model on a real checkpoint/worker
  (path layout, CPE_ROOT, pocket_tts import, encoder arm).
* That ``batch_size`` passed to ``make_model`` (acquire3 passes its training
  batch size, acquire3.py:455) is harmless at a different eval chunk size.
* The classifier constants (rel_eps=0.05, abs_eps=0.005, min_rows=20) and the
  macro-parent choice against real slice noise; slices ~100-200 rows are the
  intended size (Neon Q6).
* Numerical agreement with a run's progress.jsonl dev losses under matched
  fbm/eos_weight/seed (eval RNG draws are paired only if slice order,
  grouping and batching are identical between the two runs compared).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

SCHEMA = "upb-split-loss-eval/1"

# Verdict thresholds (stated in the module docstring; not calibrated).
REL_EPS = 0.05
ABS_EPS = 0.005
MIN_VERDICT_ROWS = 20

_SLICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


# --------------------------------------------------------------------------
# Pure helpers (no torch)
# --------------------------------------------------------------------------

def file_sha256(path) -> str:
    """Hex SHA-256 of a file (same chunking as upbn.train.sha256, train.py:50)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json_atomic(path, obj) -> None:
    """Atomic JSON write (tmp + os.replace, as acquire3.write_json:208-214).
    ``allow_nan=False`` fails closed instead of emitting non-standard JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_manifest_rows(path) -> list[dict]:
    """Load a manifest JSONL, mirroring train_cpe_distill.read_manifest
    (train_cpe_distill.py:100-117): blank lines skipped, duplicate
    ``filename`` rows dropped keeping the first. Fail-closed deviations from
    the original (which IndexErrors/KeyErrors): malformed JSON, a non-object
    row, or a missing/blank ``filename`` raises ValueError naming the line --
    ``filename`` is required because it is both the dedup key and the
    deterministic-order hash key (acquire3.py:473)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"manifest not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc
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
        if "filename" not in r or not str(r["filename"]).strip():
            raise ValueError(f"{path}: line {i + 1} has no non-empty 'filename'")
        if r["filename"] in seen:
            continue
        seen.add(r["filename"])
        rows.append(r)
    return rows


def order_key(row: dict) -> str:
    """Deterministic row order from acquire3.py:473."""
    return hashlib.sha256(str(row["filename"]).encode()).hexdigest()


def _check_cap(max_rows: int) -> None:
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
        raise ValueError(f"max_rows must be a non-negative int (0 = all rows), got {max_rows!r}")


def select_rows(rows: list[dict], *, language: str | None = None, max_rows: int = 0) -> list[dict]:
    """Filter (optional exact ``language``, semantics of acquire3.py:465 /
    train.py:111-112), order by filename hash, cap at ``max_rows`` (0 = all).
    Returns a new list; the input order is not mutated. Empty result fails
    closed (an empty frozen slice must never silently vanish)."""
    _check_cap(max_rows)
    if language is not None:
        rows = [r for r in rows if str(r.get("language")) == language]
    ordered = sorted(rows, key=order_key)
    if max_rows:
        ordered = ordered[:max_rows]
    if not ordered:
        where = f" for language {language!r}" if language is not None else ""
        raise ValueError(f"empty slice after selection{where} ({len(rows)} rows available)")
    return ordered


def group_by_language(rows: list[dict]) -> dict[str, list[dict]]:
    """Group manifest rows by their ``language`` field (sorted keys).
    A row with a missing/blank language fails closed: the per-language parent
    reading is meaningless if a row cannot be attributed."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        lang = r.get("language")
        if lang is None or not str(lang).strip():
            raise ValueError(f"parent row {r.get('filename')!r} has no 'language' field")
        groups.setdefault(str(lang), []).append(r)
    if not groups:
        raise ValueError("empty parent slice: no rows to group by language")
    return {k: groups[k] for k in sorted(groups)}


def select_parent_groups(rows: list[dict], *, max_rows: int = 0) -> dict[str, list[dict]]:
    """Per-language frozen parent selection: group by ``language``, then apply
    the filename-hash order + per-language cap inside each group."""
    _check_cap(max_rows)
    return {lang: select_rows(grp, max_rows=max_rows) for lang, grp in group_by_language(rows).items()}


def parse_slice_specs(specs) -> list[tuple[str, Path]]:
    """Parse repeatable ``--slices NAME=MANIFEST.jsonl`` items. One occurrence
    may carry comma-separated items. Duplicate names, malformed items and
    illegal names fail closed."""
    if not specs:
        raise ValueError("at least one --slices NAME=MANIFEST argument is required")
    out: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for spec in specs:
        for item in str(spec).split(","):
            item = item.strip()
            if not item:
                continue
            name, sep, path = item.partition("=")
            name, path = name.strip(), path.strip()
            if not sep or not name or not path:
                raise ValueError(f"malformed slice spec {item!r}: expected NAME=MANIFEST.jsonl")
            if not _SLICE_NAME_RE.match(name):
                raise ValueError(f"illegal slice name {name!r}: must match {_SLICE_NAME_RE.pattern}")
            if name in seen:
                raise ValueError(f"duplicate slice name {name!r}")
            seen.add(name)
            out.append((name, Path(path)))
    if not out:
        raise ValueError("at least one --slices NAME=MANIFEST argument is required")
    return out


def parse_slice_language_specs(specs, slice_names) -> dict[str, str]:
    """Parse repeatable ``--slice-language NAME=LANG`` filters (mirrors the
    donor-language filter at acquire3.py:465-466). Unknown slice names and
    duplicates fail closed."""
    if not specs:
        return {}
    known = set(slice_names)
    out: dict[str, str] = {}
    for spec in specs:
        name, sep, lang = str(spec).partition("=")
        name, lang = name.strip(), lang.strip()
        if not sep or not name or not lang:
            raise ValueError(f"malformed slice-language spec {spec!r}: expected NAME=LANG")
        if name not in known:
            raise ValueError(f"--slice-language refers to unknown slice {name!r} (slices: {sorted(known)})")
        if name in out:
            raise ValueError(f"duplicate --slice-language for slice {name!r}")
        out[name] = lang
    return out


def _finite_number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return v


def _count(value, what: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{what} must be >= {minimum}, got {value}")
    return value


def aggregate_records(records: list[dict]) -> dict:
    """Aggregate per-batch loss records with ROW-weighted means (mirroring
    eval_terms, acquire3.py:275-277). Each record needs finite ``flow`` /
    ``eos`` and ``rows`` > 0; ``frames``/``tokens`` default to 0 and are
    summed; ``flow_diag``/``flow_distill`` are averaged only if present and
    non-None on EVERY record, else reported as None (a batch may legitimately
    skip the distill term, objective3.py:143)."""
    if not records:
        raise ValueError("cannot aggregate an empty loss-record list")
    tot_rows = tot_frames = tot_tokens = 0
    sums = {"flow": 0.0, "eos": 0.0, "flow_diag": 0.0, "flow_distill": 0.0}
    diag_ok = distill_ok = True
    for i, rec in enumerate(records):
        flow = _finite_number(rec.get("flow"), f"record {i} flow")
        eos = _finite_number(rec.get("eos"), f"record {i} eos")
        n = _count(rec.get("rows"), f"record {i} rows", minimum=1)
        frames = _count(rec.get("frames", 0), f"record {i} frames", minimum=0)
        tokens = _count(rec.get("tokens", 0), f"record {i} tokens", minimum=0)
        sums["flow"] += flow * n
        sums["eos"] += eos * n
        tot_rows += n
        tot_frames += frames
        tot_tokens += tokens
        for key, flag in (("flow_diag", "diag"), ("flow_distill", "distill")):
            v = rec.get(key)
            if v is None:
                if flag == "diag":
                    diag_ok = False
                else:
                    distill_ok = False
            else:
                sums[key] += _finite_number(v, f"record {i} {key}") * n
    return {
        "flow": sums["flow"] / tot_rows,
        "eos": sums["eos"] / tot_rows,
        "flow_diag": sums["flow_diag"] / tot_rows if diag_ok else None,
        "flow_distill": sums["flow_distill"] / tot_rows if distill_ok else None,
        "rows": tot_rows,
        "frames": tot_frames,
        "tokens": tot_tokens,
        "batches": len(records),
    }


def _records_for_rows(rows: list[dict], batch_loss_fn, batch_size: int) -> list[dict]:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if not rows:
        raise ValueError("cannot evaluate an empty row group")
    records = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        metrics = batch_loss_fn(chunk)
        if not isinstance(metrics, dict):
            raise ValueError(f"loss function must return a metrics dict, got {type(metrics).__name__}")
        rec = {
            "flow": metrics.get("flow"),
            "eos": metrics.get("eos"),
            "flow_diag": metrics.get("flow_diag"),
            "flow_distill": metrics.get("flow_distill"),
            "rows": len(chunk),
            "frames": metrics.get("frames", 0),
            "tokens": metrics.get("tokens", 0),
        }
        records.append(rec)
    return records


def evaluate_rows(rows: list[dict], batch_loss_fn, *, batch_size: int = 8) -> dict:
    """Evaluate one row group through an injected batch loss function and
    aggregate. ``batch_loss_fn(chunk_rows) -> {"flow":..., "eos":...,
    "frames": int (optional), "tokens": int (optional), ...}``. On a worker
    this wraps ``native_loss3``; in pure tests it is faked -- no torch needed."""
    return aggregate_records(_records_for_rows(rows, batch_loss_fn, batch_size))


def evaluate_groups(groups: dict[str, list[dict]], batch_loss_fn, *, batch_size: int = 8) -> dict[str, dict]:
    """Evaluate named row groups (e.g. per-language parent groups) in the
    given order and aggregate each. Grouping first matters: a batch-level
    loss cannot be split per language after the fact."""
    if not groups:
        raise ValueError("cannot evaluate an empty groups mapping")
    return {name: evaluate_rows(rows, batch_loss_fn, batch_size=batch_size) for name, rows in groups.items()}


def parent_macro(per_language: dict[str, dict]) -> dict:
    """Macro parent aggregate: unweighted mean of the per-language means
    (equal language weight), with row/frame/token totals summed. The macro
    (not the row-pooled mean) is what the verdict classifier reads, so a
    large language cannot hide a small language's retention loss."""
    if not per_language:
        raise ValueError("cannot macro-average an empty per-language mapping")
    langs = sorted(per_language)
    flows = [_finite_number(per_language[l].get("flow"), f"parent[{l}] flow") for l in langs]
    eoses = [_finite_number(per_language[l].get("eos"), f"parent[{l}] eos") for l in langs]
    diags = [per_language[l].get("flow_diag") for l in langs]
    return {
        "flow": sum(flows) / len(flows),
        "eos": sum(eoses) / len(eoses),
        "flow_diag": (sum(_finite_number(d, "parent flow_diag") for d in diags) / len(diags))
                     if all(d is not None for d in diags) else None,
        "rows": sum(_count(per_language[l].get("rows"), f"parent[{l}] rows", minimum=1) for l in langs),
        "frames": sum(per_language[l].get("frames", 0) for l in langs),
        "tokens": sum(per_language[l].get("tokens", 0) for l in langs),
        "languages": len(langs),
    }


def _slice_agg(result: dict, where: str, name: str) -> dict:
    try:
        agg = result["slices"][name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{where} result has no slices[{name!r}] (verdict slices must be named 'train' and 'dev')") from exc
    if not isinstance(agg, dict):
        raise ValueError(f"{where} slices[{name!r}] is not an object")
    return agg


def _delta_entry(cand: dict, parent: dict, where: str) -> dict:
    return {
        "delta_flow": _finite_number(cand.get("flow"), f"{where} candidate flow")
                      - _finite_number(parent.get("flow"), f"{where} parent flow"),
        "delta_eos": _finite_number(cand.get("eos"), f"{where} candidate eos")
                     - _finite_number(parent.get("eos"), f"{where} parent eos"),
        "base_flow": _finite_number(parent.get("flow"), f"{where} parent flow"),
        "base_eos": _finite_number(parent.get("eos"), f"{where} parent eos"),
        "rows": _count(cand.get("rows"), f"{where} candidate rows", minimum=1),
    }


def _check_same_rows(cand: dict, parent: dict, where: str) -> None:
    if cand.get("rows") != parent.get("rows"):
        raise ValueError(f"{where}: candidate/parent row counts differ "
                         f"({cand.get('rows')} vs {parent.get('rows')}); deltas require identical slices")


def compute_deltas(candidate: dict, parent: dict) -> dict:
    """Candidate-minus-parent loss deltas from two split-loss result dicts
    (each ``{"slices": {...}, "per_language_parent": {...}}``, as written by
    this tool). Slice names ``train``/``dev`` and the parent language set must
    match exactly, and paired row counts must be identical -- otherwise the
    delta would confound slice composition with the checkpoint change."""
    if not isinstance(candidate, dict) or not isinstance(parent, dict):
        raise ValueError("candidate and parent results must be objects")
    out: dict = {}
    for name in ("train", "dev"):
        c, p = _slice_agg(candidate, "candidate", name), _slice_agg(parent, "parent", name)
        _check_same_rows(c, p, f"slice {name!r}")
        out[name] = _delta_entry(c, p, f"slice {name!r}")
    for label, result in (("candidate", candidate), ("parent", parent)):
        if not isinstance(result.get("per_language_parent"), dict) or not result["per_language_parent"]:
            raise ValueError(f"{label} result has no per_language_parent mapping")
    clangs = sorted(candidate["per_language_parent"])
    plangs = sorted(parent["per_language_parent"])
    if clangs != plangs:
        raise ValueError(f"parent language sets differ: candidate {clangs} vs parent {plangs}")
    per_lang = {}
    for lang in clangs:
        c, p = candidate["per_language_parent"][lang], parent["per_language_parent"][lang]
        _check_same_rows(c, p, f"parent language {lang!r}")
        per_lang[lang] = _delta_entry(c, p, f"parent language {lang!r}")
    cm, pm = parent_macro(candidate["per_language_parent"]), parent_macro(parent["per_language_parent"])
    macro_entry = _delta_entry(cm, pm, "parent macro")
    macro_entry["rows"] = cm["rows"]
    out["parent"] = macro_entry
    out["per_language_parent"] = per_lang
    out["counts"] = {"train": out["train"]["rows"], "dev": out["dev"]["rows"], "parent": cm["rows"]}
    return out


def _sign(delta, base, rel_eps: float, abs_eps: float) -> str:
    band = max(abs_eps, rel_eps * abs(base))
    if delta < -band:
        return "down"
    if delta > band:
        return "up"
    return "flat"


def classify_deltas(deltas: dict, *, rel_eps: float = REL_EPS, abs_eps: float = ABS_EPS,
                    min_rows: int = MIN_VERDICT_ROWS) -> dict:
    """Neon Q6 three-way reading on (train, dev, parent) deltas vs parent.
    Rules and precedence are stated in the module docstring. Returns
    ``{"verdict", "flow_classes", "eos_classes", "flags", "reason"}``;
    INCONCLUSIVE (fail-closed) whenever a slice is below ``min_rows`` or any
    input is missing/non-finite."""
    def inconclusive(reason: str) -> dict:
        return {"verdict": "INCONCLUSIVE", "flow_classes": {}, "eos_classes": {}, "flags": {}, "reason": reason}

    if rel_eps < 0 or abs_eps < 0 or min_rows < 1:
        return inconclusive("invalid classifier thresholds")
    try:
        counts = deltas["counts"]
        entries = {s: deltas[s] for s in ("train", "dev", "parent")}
        for s, e in entries.items():
            for k in ("delta_flow", "delta_eos", "base_flow", "base_eos"):
                _finite_number(e.get(k), f"{s}.{k}")
        for s in ("train", "dev", "parent"):
            if _count(counts.get(s), f"counts.{s}", minimum=0) < min_rows:
                return inconclusive(f"slice {s!r} has {counts.get(s)} rows < min_rows={min_rows}")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return inconclusive(f"missing or non-finite delta input: {exc}")

    flow = {s: _sign(entries[s]["delta_flow"], entries[s]["base_flow"], rel_eps, abs_eps) for s in entries}
    eos = {s: _sign(entries[s]["delta_eos"], entries[s]["base_eos"], rel_eps, abs_eps) for s in entries}
    flags = {
        "donor_memorisation_pattern": flow["train"] == "down" and flow["dev"] == "up",
        "both_flow_down_pattern": flow["train"] == "down" and flow["dev"] == "down",
        "parent_retention_loss": flow["parent"] == "up",
        "parent_retention_preserved": flow["parent"] == "flat",
        "eos_dev_up": eos["dev"] == "up",
        "eos_parent_up": eos["parent"] == "up",
    }
    if flags["donor_memorisation_pattern"]:
        verdict, reason = "DONOR_MEMORISATION", "train flow DOWN while dev flow UP vs parent"
    elif flags["both_flow_down_pattern"]:
        verdict, reason = "GENERATION_DRIFT_PATTERN", "train and dev flow both DOWN vs parent; generation-time drift requires external PER-up evidence"
    elif flow["parent"] == "up":
        verdict, reason = "PARENT_RETENTION_LOSS", "parent flow UP vs parent checkpoint (replay did not protect retention)"
    elif flow["train"] == "down" and flow["dev"] == "flat" and flow["parent"] == "flat":
        verdict, reason = "RETENTION_PRESERVED_ACQUISITION", "train flow DOWN, dev flow flat, parent flow flat"
    else:
        verdict, reason = "NO_CLEAR_PATTERN", "flow signs match none of the three Neon patterns"
    return {"verdict": verdict, "flow_classes": flow, "eos_classes": eos, "flags": flags, "reason": reason}


# --------------------------------------------------------------------------
# CLI (argparse only at import time; validation is pure)
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Teacher-forced split validation losses (flow/EOS separately) of a saved "
                    "checkpoint on donor-train, donor-dev and per-language parent slices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--weights", choices=("raw", "ema"), default="ema",
                   help="which checkpoint weights to evaluate (acquire3 --parent-weights semantics)")
    p.add_argument("--slices", action="append", required=True, metavar="NAME=MANIFEST.jsonl",
                   help="frozen slice manifest; repeatable (comma-separated items also accepted). "
                        "Name required slices 'train' and 'dev' for the verdict")
    p.add_argument("--slice-language", action="append", default=[], metavar="NAME=LANG",
                   help="optional exact language filter for a named slice (acquire3 donor filter)")
    p.add_argument("--per-language-parent", type=Path, required=True,
                   help="parent manifest; grouped by the 'language' field")
    p.add_argument("--parent-results", type=Path, default=None,
                   help="previous output JSON of this tool for the parent/baseline checkpoint; "
                        "enables deltas + verdict in the output")
    p.add_argument("--model-dir", type=Path, required=True, help="base model dir (acquire3 --model-dir)")
    p.add_argument("--pocket-root", type=Path, required=True, help="pocket-tts root (acquire3 --pocket-root)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-rows", type=int, default=0,
                   help="cap per slice and per parent language by filename hash; 0 = all rows")
    p.add_argument("--batch-size", type=int, default=8, help="eval chunk size (acquire3 default 8)")
    p.add_argument("--seed", type=int, default=20261209, help="base seed for assign_independent_prompts")
    p.add_argument("--eval-seed", type=int, default=424242, help="base seed reset per evaluated group")
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--fbm", type=int, default=4,
                   help="flow batch multiplier; 4 matches acquire3 eval_terms dev reporting")
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    return p


def _preflight(parser: argparse.ArgumentParser, a) -> tuple[list[tuple[str, Path]], dict[str, str], dict]:
    """Pure, fail-closed validation BEFORE any torch import: numeric ranges,
    file existence, slice-spec parsing, non-empty selections, parent
    grouping, and parent-results shape. Returns (slices, slice_languages,
    selection_counts)."""
    def fail(msg: str):
        parser.error(msg)

    if a.max_rows < 0:
        fail("--max-rows must be >= 0 (0 = all rows)")
    if a.batch_size < 1:
        fail("--batch-size must be >= 1")
    if a.fbm < 1:
        fail("--fbm must be >= 1")
    if not (math.isfinite(a.eos_weight) and a.eos_weight >= 0):
        fail("--eos-weight must be a finite number >= 0")
    if not (math.isfinite(a.max_seconds) and a.max_seconds > 0):
        fail("--max-seconds must be a finite number > 0")
    if not (math.isfinite(a.prompt_seconds) and a.prompt_seconds > 0):
        fail("--prompt-seconds must be a finite number > 0")
    if not a.checkpoint.is_file():
        fail(f"checkpoint not found: {a.checkpoint}")
    if not a.model_dir.is_dir():
        fail(f"model dir not found: {a.model_dir}")
    if not a.pocket_root.is_dir():
        fail(f"pocket root not found: {a.pocket_root}")
    if not a.per_language_parent.is_file():
        fail(f"per-language parent manifest not found: {a.per_language_parent}")
    if a.out.is_dir():
        fail(f"--out is a directory: {a.out}")
    try:
        slices = parse_slice_specs(a.slices)
        slice_langs = parse_slice_language_specs(a.slice_language, [n for n, _ in slices])
    except ValueError as exc:
        fail(str(exc))
    counts: dict = {}
    try:
        for name, path in slices:
            if not path.is_file():
                fail(f"slice manifest not found: {path}")
            rows = load_manifest_rows(path)
            selected = select_rows(rows, language=slice_langs.get(name), max_rows=a.max_rows)
            counts[name] = {"available": len(rows), "selected": len(selected)}
        parent_rows = load_manifest_rows(a.per_language_parent)
        groups = select_parent_groups(parent_rows, max_rows=a.max_rows)
        counts["__parent__"] = {"available": len(parent_rows),
                                "languages": {lang: len(g) for lang, g in groups.items()}}
    except ValueError as exc:
        fail(str(exc))
    if a.parent_results is not None:
        if not a.parent_results.is_file():
            fail(f"parent-results not found: {a.parent_results}")
        try:
            parent_res = json.loads(a.parent_results.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"cannot read parent-results {a.parent_results}: {exc}")
        if not isinstance(parent_res, dict) or parent_res.get("schema") != SCHEMA:
            fail(f"parent-results {a.parent_results} is not a {SCHEMA} output")
        for name in ("train", "dev"):
            if name not in (parent_res.get("slices") or {}):
                fail(f"parent-results has no {name!r} slice (verdict slices must be named 'train' and 'dev')")
        if not isinstance(parent_res.get("per_language_parent"), dict) or not parent_res["per_language_parent"]:
            fail("parent-results has no per_language_parent mapping")
    return slices, slice_langs, counts


# --------------------------------------------------------------------------
# GPU runner (torch imported inside functions only)
# --------------------------------------------------------------------------

def _weights_of(ck: dict, which: str) -> tuple[dict, dict]:
    """Replicates acquire3.main's weights_of closure (acquire3.py:424-433).
    Stricter: an EMA key whose group is neither 'model' nor 'cpe' fails
    closed instead of silently targeting the cpe dict (acquire3.py:431)."""
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if which == "ema":
        if not ck.get("ema"):
            raise SystemExit("--weights ema: the checkpoint has no EMA")
        for k, t in ck["ema"].items():
            if "." not in k:
                raise SystemExit(f"malformed EMA key {k!r}: expected <group>.<name>")
            group, name = k.split(".", 1)
            if group == "model":
                tgt = model_state
            elif group == "cpe":
                tgt = cpe_state
            else:
                raise SystemExit(f"unknown EMA group in key {k!r}: expected 'model' or 'cpe'")
            if name not in tgt:
                raise SystemExit(f"EMA key {k!r} has no counterpart in the {group} state dict")
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    return model_state, cpe_state


def _run_gpu(a, slices, slice_langs) -> dict:
    """Evaluate one checkpoint on all slices. Torch and the upbn stack are
    imported here only (the module must import without torch). Construction
    mirrors acquire3.main / eval_terms point by point (see module docstring)."""
    import torch

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from upbn import train as T          # noqa: E402
    from upbn import objective3 as O     # noqa: E402
    from upbn.acquire3 import fresh_encoder  # noqa: E402

    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest  # noqa: E402

    device = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if ck.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{a.checkpoint} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    model_state, cpe_state = _weights_of(ck, a.weights)
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha = T.sha256(a.model_dir / "model.safetensors")
    expected_sha = (ck.get("config") or {}).get("model_sha256")
    if expected_sha is None:
        raise SystemExit("checkpoint config has no model_sha256; refusing to guess the base model")
    if model_sha != expected_sha:
        raise SystemExit("the base model is not the checkpoint's base model")
    model.load_state_dict(model_state, strict=True)
    O.fix_flow_weight(model)                       # after the load (acquire3.py:461)
    enc = fresh_encoder(ck["cpe_config"], cpe_state).to(device)
    step = ck.get("step")
    del ck, model_state, cpe_state

    from pocket_tts.data.audio_utils import convert_audio  # noqa: E402  (after make_model inserted pocket_root)
    from functools import partial
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer,
                    convert_audio=convert_audio, device=device,
                    max_s=a.max_seconds, prompt_s=a.prompt_seconds)

    def prepare(raw_rows, seed):
        """assign_independent_prompts + prompt==target guard + cache + pack.
        Mirrors acquire3.py:493-499, 553-558 and pack_of at 562-570."""
        rows, dropped_prompt = assign_independent_prompts(list(raw_rows), list(raw_rows), seed)
        if not rows:
            raise SystemExit("empty slice after assign_independent_prompts (no row has an independent prompt)")
        for r in rows:
            if os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"])):
                raise SystemExit(f"prompt equals target recording: {r['filename']}")
        items, dropped_long = cache(rows)
        if not items:
            raise SystemExit("empty slice after cache_audio_rows (all rows dropped as too long)")
        feat: dict[str, int] = {}
        for it in items:
            pk = enc.featurize_texts([it["ipa"]], [it.get("language")],
                                     device=torch.device("cpu"), unknown_language="error")
            n = int(pk["lengths"][0])
            for k, v in pk.get("stats", {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    feat[k] = feat.get(k, 0) + int(v)
            it["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n],
                          "lang_id": int(pk["lang_ids"][0])}
        return items, {"dropped_prompt": dropped_prompt, "dropped_long": dropped_long, "featurization": feat}

    @torch.no_grad()
    def evaluate_items(items, seed):
        """eval_terms pattern (acquire3.py:262-281): seeded reset, eval mode,
        RNG snapshot/restore, native_loss3 at dropout 0. Returns the pure
        aggregate plus diagnostics; dropout counters must be zero."""
        state, flow_rng = O.rng_snapshot(device), T.flow_rng_state(model)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model.eval(); enc.eval()

        def batch_loss(chunk):
            batch = T.collate(chunk, device)
            _, m = O.native_loss3(model, enc, batch, assemble=T.assemble,
                                  text_dropout=0.0, voice_dropout=0.0,
                                  fbm=a.fbm, eos_weight=a.eos_weight)
            if m.get("dropped_text") or m.get("dropped_voice"):
                raise RuntimeError("dropout counters non-zero at dropout=0; loss path changed under us")
            return {
                "flow": m["flow"], "eos": m["eos"],
                "flow_diag": m.get("flow_diag"), "flow_distill": m.get("flow_distill"),
                "frames": int(batch["mask"].sum()),
                "tokens": sum(int(x["pack"]["features"].shape[0]) for x in chunk),
            }

        try:
            agg = evaluate_rows(items, batch_loss, batch_size=a.batch_size)
        finally:
            O.rng_restore(state)
            T.set_flow_rng_state(model, flow_rng)
        return agg

    result_slices: dict = {}
    group_index = 0
    for name, path in slices:
        raw = read_manifest(path, 0, [])
        selected = select_rows(raw, language=slice_langs.get(name), max_rows=a.max_rows)
        items, diag = prepare(selected, a.seed + group_index)
        agg = evaluate_items(items, a.eval_seed + group_index)
        group_index += 1
        result_slices[name] = {**agg, "manifest": str(path), "manifest_sha256": file_sha256(path),
                               "rows_available": len(raw), "rows_selected": len(selected),
                               "cached_rows": len(items), **diag}
    parent_raw = read_manifest(a.per_language_parent, 0, [])
    parent_groups = select_parent_groups(parent_raw, max_rows=a.max_rows)
    per_language: dict = {}
    for lang in sorted(parent_groups):
        selected = parent_groups[lang]
        items, diag = prepare(selected, a.seed + group_index)
        agg = evaluate_items(items, a.eval_seed + group_index)
        group_index += 1
        per_language[lang] = {**agg, "cached_rows": len(items), **diag}
    return {
        "schema": SCHEMA,
        "checkpoint": str(a.checkpoint),
        "checkpoint_sha256": file_sha256(a.checkpoint),
        "weights": a.weights,
        "step": step,
        "slices": result_slices,
        "per_language_parent": per_language,
        "parent_macro": parent_macro(per_language),
        "parent_manifest": str(a.per_language_parent),
        "parent_manifest_sha256": file_sha256(a.per_language_parent),
        "config": {"batch_size": a.batch_size, "fbm": a.fbm, "eos_weight": a.eos_weight,
                   "text_dropout": 0.0, "voice_dropout": 0.0, "eval_seed": a.eval_seed,
                   "seed": a.seed, "max_rows": a.max_rows, "max_seconds": a.max_seconds,
                   "prompt_seconds": a.prompt_seconds, "device": a.device,
                   "slice_languages": dict(slice_langs)},
    }


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    slices, slice_langs, counts = _preflight(parser, a)
    parent_res = None
    if a.parent_results is not None:
        parent_res = json.loads(a.parent_results.read_text(encoding="utf-8"))
    try:
        result = _run_gpu(a, slices, slice_langs)
    except SystemExit:
        raise
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"split-loss eval failed: {exc}") from exc
    result["selection"] = counts
    if parent_res is not None:
        try:
            deltas = compute_deltas(result, parent_res)
        except ValueError as exc:
            parser.error(f"cannot compute deltas vs --parent-results: {exc}")
        result["deltas_vs_parent_results"] = deltas
        result["verdict"] = classify_deltas(deltas)
    else:
        result["verdict"] = {"verdict": "INCONCLUSIVE", "flow_classes": {}, "eos_classes": {},
                             "flags": {}, "reason": "no --parent-results baseline supplied; "
                                                     "run this tool on the parent checkpoint and pass its output"}
    write_json_atomic(a.out, result)
    print(json.dumps({"out": str(a.out), "checkpoint": str(a.checkpoint), "weights": a.weights,
                      "verdict": result["verdict"]["verdict"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
