#!/usr/bin/env python3
"""Offline realised-exposure auditor for acquisition runs (pure stdlib CPU tool).

Problem
-------
After an acquisition run it is easy to say how much donor data a segment was
*annotated* in, and how much it was *expected* to be sampled under uniform
sampling. What was actually drawn, epoch by epoch, is only knowable if the
trainer recorded counters: ``upbn/acquire3.py`` draws rows from shuffled
epoch pools (``draw()``) and stores the sampler state in the checkpoint,
but keeps no per-row/per-segment draw counters in the files a reader
normally has. This tool is honest about that boundary. Every exposure
number it emits carries exactly one label:

    EXPECTED  model-based expectation under the config's draw counts
              (also the label of the manifest denominators/bases);
    BOUND     deterministic bound following from sampler state
              (completed passes + position within the current pass);
    REALISED  copied from a trainer counter dump supplied via --realised
              (the only path that may emit this label);
    UNKNOWN   not knowable from the supplied inputs (value null).

A run WITHOUT --realised never emits the REALISED label anywhere in its
output. Manifest totals (rows, segment hits in the supplied files) are
exact counts of those files and are emitted under the EXPECTED-labelled
``manifest`` block as the denominators of the expectation -- they assert
what the files contain, not what any run sampled.

Segment counting is NOT reimplemented. This tool imports
``experiments/r9/next/exposure_audit2.py`` by file path and uses its
``keys()`` (encoder segments via upbn.phonetics_v2: stress-free base
segment keys), its ``PHONE_FIELDS`` (every phone field of a row is
scanned: ipa, phonemes, ipa_g2p, prompt_ipa, phones, ipa_alt), its
``scan_row()`` (primary segment hits plus equivalent-spelling hits for
canonical ˤ segments) and its ``kept_rows()`` (the trainer's exclusion
rule), under exactly exposure_audit2's conventions: segments are the
encoder's, spellings are counted under their own names, and a hit in any
phone field counts.

Algorithm
---------
1. Pools. Each --donor NAME=FILE / --replay NAME=FILE manifest is read
   (blank lines ignored; non-JSON/non-object lines counted as skipped).
   When --config records them, the trainer's own pool filters are applied
   offline: donor rows to ``donor_language``, donor rows holding an
   excluded segment dropped (``exclude_donor_segments``, via
   exposure_audit2.kept_rows), replay rows to ``replay_languages``. Audio
   cache drops, --max-*-rows caps and prompt assignment happen inside the
   trainer and cannot be reproduced offline; the pool here is therefore
   the manifest pool, and pool-size differences versus the trainer are
   part of the UNKNOWN gap. Named corpora are reported separately and
   combined into the donor / replay pools.
2. Expected draws (from --config, acquire3 semantics):
       donor_rows_per_step   = int(round(batch_size * donor_share))
       replay_rows_per_step  = batch_size - donor_rows_per_step
       contrast_rows_per_step = contrast_batch if (twin_weight > 0 and
                               donor_share > 0) else 0
       expected_draws(pool)  = steps * rows_per_step(pool)
   (dataset_profile.expected_exposure uses the same steps*batch*share
   product for tokens; here draws are ROWS, and segment expectation is
   manifest_hits * expected_draws / pool_rows -- the row-sampling form,
   which is what acquire3's sampler actually does.) With --progress, the
   same expectation is also computed at the last completed step recorded.
   Missing config fields make the affected expectation UNKNOWN.
3. Bounds (only with --sampler-state). The checkpoint's ``acq_sampler``
   is ``{pool: [order, pos, passes]}``. ``draw()`` reshuffles the whole
   pool and increments ``passes`` when a pass is exhausted, then takes
   rows sequentially, so at save time: if pos == len(order) the current
   pass is complete (completed = passes, partial = 0); otherwise
   completed = passes - 1 full passes and ``pos`` distinct pool rows of
   the current, partially drawn pass have been seen. Within a full pass
   every row is drawn exactly once, so a segment with H manifest hits in
   the pool contributes exactly ``completed * H`` hits from full passes.
   The partial pass contributes between the sum of the smallest ``pos``
   per-row hit counts and the sum of the largest ``pos`` per-row hit
   counts in the pool (the drawn subset is distinct rows; which rows
   they are is NOT assumed, even though ``order`` is present, because
   pool indices refer to the trainer's internal post-cache row order, not
   to this tool's manifest row order). Bound = [completed*H + min_partial,
   completed*H + max_partial]. Every bounds entry carries
   ``bound_kind: "epoch_bounds_from_checkpoint_state"``. These bounds are
   derived from checkpoint sampler state -- they are NEVER realised
   counts, even when the interval collapses to a single value.
   Replay-stratified runs store
   ``replay_languages`` + ``replay:<lang>`` states instead of ``replay``;
   bounds are then computed per language sub-pool and summed.
4. Contrast pool. The contrast pass draws donor rows whose IPA carries a
   twin-pair marked segment. Offline this pool is MODELLED from the
   config's ``twin_pairs`` (marked segments): donor rows whose ``ipa``
   encoder keys intersect the marked set. It is reported as its own pool
   (expected draws exact from config; hits EXPECTED under the modelled
   pool, flagged ``pool_modelled: true``). Without twin_pairs the
   contrast hits are UNKNOWN. This modelling does not reproduce
   acquire.twin_text's editability rules beyond marked-segment presence.
5. Realised (only with --realised). Accepted kinds, validated strictly;
   anything else (including a bare {segment: count} object with no kind)
   is REFUSED, exit 3, no report written:
       {"kind": "upb-exposure-realised-segments/1", "pool": "donor",
        "counts": {"zˤ": 123, ...}}
       {"kind": "upb-exposure-realised-rows/1", "pool": "donor",
        "row_counts": {"<filename-or-index>": 4, ...}}
       {"kind": "upb-exposure-realised-rows/1", "pool": "donor",
        "row_counts": [4, 0, ...]}        # aligned to the pool's used rows
   ``pool`` names one CLI pool (``donor``/``replay``/``contrast``) or a
   named corpus; absent pool means the dump applies to the pooled
   donor+replay view only (segment kind) and is refused for the list
   form. Segment counts are copied verbatim (label REALISED) for segments
   in the manifest universe; counts for segments absent from the universe
   are kept under ``realised_extra_segments`` and never alter manifest
   numbers. Row counts are converted to segment counts by weighting each
   used row's per-segment hits. ESS approximation (only from per-row
   counts): with c_i the draw count of pool row i, the effective sample
   size is the participation ratio ESS = (sum c)^2 / sum c^2 over pool
   rows -- the effective number of distinct rows the draws behave like;
   under the epoch sampler rows are drawn without replacement within an
   epoch and a fresh shuffle across epochs, so repeated epochs re-draw
   every row and ESS grows slower than the draw total when counts skew.
   A repeat histogram {draws_per_row: n_rows} is emitted alongside.
   Segment-only dumps yield ESS UNKNOWN (no per-row information).

Cropping uncertainty: acquire3 caches audio with a maximum duration
(``--max-seconds``, recorded as ``max_seconds`` in the trainer config, plus
``prompt_seconds``), so a long row's tail may never reach the model even
when the row is drawn. When the supplied config carries ``max_seconds``
(or ``prompt_seconds``), the report flags ``cropping_uncertainty`` (top
level and per pool): EXPECTED and BOUND segment hits then assume
full-row exposure and can overstate the exposure of segments concentrated
in cropped tails. The flag is absent/false when the config has no such
field; no per-segment cropping correction is attempted offline because
segment timing within each recording is not in the manifests.

Sampler-state extraction (run on a worker, where torch and the checkpoint
live)::
    python3 -c "import torch,json,sys; ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False); json.dump(ck['acq_sampler'], open(sys.argv[2],'w'))" CKPT.pt sampler_state.json

Inputs: --config train/config.json (the acquire3 config object; top-level
fields win, falling back to its ``options`` sub-object), --progress
progress.jsonl (optional; last/max ``step`` = completed steps),
--donor/--replay NAME=FILE manifests, --sampler-state FILE, --realised
FILE. Output JSON schema ``upb-exposure-replay/1`` (sorted keys) plus
optional --md table. Exit codes: 0 = report written; 2 = usage/unreadable
input; 3 = --realised refused (bad/missing kind or pool).

Limits: EXPECTED assumes the config's steps actually ran and pools match
the trainer's; BOUND assumes the supplied state is the checkpoint's at the
claimed step and pool rows are the manifest rows minus the documented
offline filters; nothing here measures demonstrated competence, acoustic
exposure, or generation quality. Per-language/per-speaker shares are
manifest shares (rows/hits carrying the field), not sampled shares.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA = "upb-exposure-replay/1"
BOUND_KIND = "epoch_bounds_from_checkpoint_state"
KIND_SEGMENTS = "upb-exposure-realised-segments/1"
KIND_ROWS = "upb-exposure-realised-rows/1"

_HERE = Path(__file__).resolve()


def _exposure_audit2_candidates():
    yield _HERE.parents[2] / "experiments" / "r9" / "next" / "exposure_audit2.py"
    yield _HERE.parent / ".." / "r9" / "next" / "exposure_audit2.py"
    yield Path.cwd() / "experiments" / "r9" / "next" / "exposure_audit2.py"


_EA_CACHE = None


def load_exposure_audit2(path=None):
    """Import experiments/r9/next/exposure_audit2.py by file path (sibling pattern)."""
    global _EA_CACHE
    if path is None and _EA_CACHE is not None:
        return _EA_CACHE
    import os
    cands = []
    if path:
        cands.append(Path(path))
    env = os.environ.get("UPB_EXPOSURE_AUDIT2_PATH")
    if env:
        cands.append(Path(env))
    cands.extend(_exposure_audit2_candidates())
    for p in cands:
        if p.is_file():
            spec = importlib.util.spec_from_file_location("upb_exposure_audit2_for_exposure_replay", str(p))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot build an import spec for {p}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            for attr in ("keys", "scan_row", "kept_rows"):
                if not callable(getattr(mod, attr, None)):
                    raise RuntimeError(f"{p}: exposure_audit2 has no callable {attr}()")
            if path is None:
                _EA_CACHE = mod
            return mod
    raise RuntimeError("exposure_audit2.py not found (looked in: "
                       + ", ".join(str(c) for c in cands)
                       + "); set UPB_EXPOSURE_AUDIT2_PATH")


# --------------------------------------------------------------------------- small helpers

def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _num(x):
    return float(x) if _is_number(x) else None


def _int_or_none(x):
    return int(x) if isinstance(x, int) and not isinstance(x, bool) else None


def _round6(x):
    return None if x is None else round(float(x), 6)


def _error_str(e):
    s = str(e)
    return s if s else repr(e)


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_text(path, text):
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def labelled(value, label):
    return {"value": value, "label": label}


UNKNOWN = "UNKNOWN"


# --------------------------------------------------------------------------- config / progress

def config_field(config, name):
    """Top-level config field wins; fall back to the nested options object."""
    if not isinstance(config, dict):
        return None
    if config.get(name) is not None:
        return config[name]
    options = config.get("options")
    if isinstance(options, dict):
        return options.get(name)
    return None


def as_str_list(value):
    if value is None:
        return None
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    return None


def draw_schedule(config):
    """Per-step row draws + total steps, acquire3 semantics. Nones where unknown."""
    steps = _int_or_none(config_field(config, "steps"))
    batch = _int_or_none(config_field(config, "batch_size"))
    share = _num(config_field(config, "donor_share"))
    contrast_batch = _int_or_none(config_field(config, "contrast_batch"))
    twin_weight = _num(config_field(config, "twin_weight"))
    out = {"steps": steps, "batch_size": batch, "donor_share": share,
           "donor_rows_per_step": None, "replay_rows_per_step": None,
           "contrast_rows_per_step": None}
    if batch is not None and share is not None:
        n_donor = int(round(batch * share))          # acquire3: int(round(batch_size*donor_share))
        out["donor_rows_per_step"] = n_donor
        out["replay_rows_per_step"] = batch - n_donor
    if contrast_batch is not None and twin_weight is not None and share is not None:
        out["contrast_rows_per_step"] = contrast_batch if (twin_weight > 0 and share > 0) else 0
    return out


def expected_draws(schedule, pool, steps_override=None):
    steps = steps_override if steps_override is not None else schedule.get("steps")
    per = schedule.get(f"{pool}_rows_per_step")
    if steps is None or per is None:
        return None
    return int(steps) * int(per)


def load_progress_steps(path):
    """Max step recorded in progress.jsonl (or None). Malformed lines are skipped."""
    steps = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and _int_or_none(rec.get("step")) is not None:
                steps.append(rec["step"])
    return max(steps) if steps else None


# --------------------------------------------------------------------------- manifests / pools

def load_manifest_rows(path):
    rows, skipped = [], {"blank_lines": 0, "invalid_json_lines": 0, "non_object_lines": 0}
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if not line.strip():
                skipped["blank_lines"] += 1
                continue
            try:
                row = json.loads(line)
            except ValueError:
                skipped["invalid_json_lines"] += 1
                continue
            if not isinstance(row, dict):
                skipped["non_object_lines"] += 1
                continue
            rows.append(row)
    return rows, skipped


def speaker_value(row):
    v = row.get("speaker")
    if isinstance(v, str) and v.strip():
        return v.strip()
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    return None


def language_value(row):
    v = row.get("language")
    return v.strip() if isinstance(v, str) and v.strip() else None


def row_segment_hits(row, universe, ea):
    """Primary segment hits of one row via exposure_audit2.scan_row (all phone fields)."""
    hits = ea.scan_row(row, list(universe), {})
    per_seg = {s: int(hits.get(s, 0)) for s in universe if hits.get(s, 0)}
    variants = {k: int(v) for k, v in sorted(hits.items()) if k not in universe and v}
    return per_seg, variants


def segment_universe(rows, ea):
    segs = set()
    for row in rows:
        for field in ea.PHONE_FIELDS:
            if row.get(field):
                segs.update(ea.keys(str(row[field])))
    return sorted(segs)


class Pool:
    """One exposure pool: used rows (after offline filters) + per-row segment hits."""

    def __init__(self, name, kind, rows, ea, modelled=False):
        self.name = name
        self.kind = kind
        self.rows = rows
        self.modelled = modelled
        self.universe = segment_universe(rows, ea) if rows else []
        self.per_row = []          # list[dict[segment, int]] aligned to self.rows
        self.variant_hits = Counter()
        for row in rows:
            per_seg, variants = row_segment_hits(row, self.universe, ea)
            self.per_row.append(per_seg)
            self.variant_hits.update(variants)
        self.manifest_hits = Counter()
        for per_seg in self.per_row:
            self.manifest_hits.update(per_seg)

    @property
    def pool_rows(self):
        return len(self.rows)

    def hits_by(self, field_fn):
        """{field_value: total segment hits} over rows carrying the field."""
        out = Counter()
        missing_rows = 0
        for row, per_seg in zip(self.rows, self.per_row):
            key = field_fn(row)
            if key is None:
                missing_rows += 1
                continue
            out[key] += sum(per_seg.values())
        return {k: int(out[k]) for k in sorted(out)}, missing_rows

    def rows_by(self, field_fn):
        out = Counter()
        missing = 0
        for row in self.rows:
            key = field_fn(row)
            if key is None:
                missing += 1
            else:
                out[key] += 1
        return {k: int(out[k]) for k in sorted(out)}, missing


def build_pools(config, donor_specs, replay_specs, ea):
    """Returns (corpora_info, pools dict kind->Pool). Filters follow the trainer (docstring)."""
    donor_language = config_field(config, "donor_language")
    replay_langs = as_str_list(config_field(config, "replay_languages"))
    excluded = as_str_list(config_field(config, "exclude_donor_segments")) or []
    corpora = {}
    donor_rows_all, replay_rows_all = [], []
    for kind, specs, acc in (("donor", donor_specs, donor_rows_all),
                             ("replay", replay_specs, replay_rows_all)):
        for name, path in specs:
            rows, skipped = load_manifest_rows(path)
            info = {"kind": kind, "name": name, "path": str(path), "rows_in_file": len(rows),
                    "skipped": skipped, "filters_applied": []}
            used = rows
            if kind == "donor" and isinstance(donor_language, str) and donor_language:
                used = [r for r in used if language_value(r) == donor_language]
                info["filters_applied"].append(f"language == {donor_language}")
            if kind == "replay" and replay_langs:
                keep = set(replay_langs)
                used = [r for r in used if language_value(r) in keep]
                info["filters_applied"].append(f"language in {sorted(keep)}")
            if kind == "donor" and excluded:
                used, dropped = ea.kept_rows(used, list(excluded))
                info["filters_applied"].append(f"exclude_donor_segments {sorted(excluded)} (dropped {dropped} rows)")
            info["rows_used_offline"] = len(used)
            corpora[name] = info
            acc.extend(used)
    pools = {}
    if donor_specs:
        pools["donor"] = Pool("donor", "donor", donor_rows_all, ea)
    if replay_specs:
        pools["replay"] = Pool("replay", "replay", replay_rows_all, ea)
    # Modelled contrast pool: donor rows carrying a twin-pair marked segment in `ipa`.
    twin_pairs = config_field(config, "twin_pairs")
    marked = []
    if isinstance(twin_pairs, dict):
        marked = sorted(str(k) for k in twin_pairs)
    elif isinstance(twin_pairs, str):
        marked = sorted({p.split(":", 1)[0].strip() for p in twin_pairs.split(",") if p.strip()})
    if pools.get("donor") is not None and marked:
        wanted = set(marked)
        contrast_rows = [r for r in pools["donor"].rows
                         if wanted & set(ea.keys(str(r.get("ipa") or "")))]
        pools["contrast"] = Pool("contrast", "contrast", contrast_rows, ea, modelled=True)
        pools["contrast"].marked_segments_model = marked
    return corpora, pools


# --------------------------------------------------------------------------- bounds / ESS

def epoch_completed_partial(passes, pos, pool_size):
    """(completed_full_passes, partial_draws) from a draw() sampler state triple."""
    if passes == 0:
        return 0, 0
    if pos >= pool_size:
        return passes, 0
    return max(passes - 1, 0), pos


def segment_bound(per_row_counts, passes, pos, pool_size):
    """[floor, ceil] segment hits given completed passes + partial distinct draws."""
    total_hits = sum(per_row_counts)
    completed, partial = epoch_completed_partial(passes, pos, pool_size)
    ordered = sorted(per_row_counts)
    prefix = [0]
    for v in ordered:
        prefix.append(prefix[-1] + v)
    min_partial = prefix[partial]
    max_partial = total_hits - prefix[len(ordered) - partial]
    return [completed * total_hits + min_partial, completed * total_hits + max_partial]


def ess_and_histogram(row_counts):
    """Participation-ratio ESS and repeat histogram over per-row draw counts."""
    counts = [int(c) for c in row_counts]
    total = sum(counts)
    denom = sum(c * c for c in counts)
    ess = (total * total / denom) if denom > 0 else None
    hist = Counter(counts)
    return ess, {str(k): hist[k] for k in sorted(hist)}


# --------------------------------------------------------------------------- realised dumps

def _validate_count_map(obj, what):
    if not isinstance(obj, dict):
        raise ValueError(f"realised {what} is not an object of segment/row -> count")
    out = {}
    for k, v in obj.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"realised count for {k!r} must be an int >= 0, got {v!r}")
        out[str(k)] = v
    return out


def load_realised(path, pool_names):
    """Validate and load a trainer counter dump. Raises ValueError = REFUSED (exit 3)."""
    data = _load_json(path)
    if not isinstance(data, dict):
        raise ValueError("realised file is not a JSON object; refused")
    kind = data.get("kind")
    if kind not in (KIND_SEGMENTS, KIND_ROWS):
        raise ValueError(
            f"realised file kind {kind!r} refused; expected {KIND_SEGMENTS!r} or {KIND_ROWS!r} "
            "(a bare {segment: count} object without a kind is not accepted)")
    pool = data.get("pool")
    if pool is not None and str(pool) not in pool_names and str(pool) not in ("donor", "replay", "contrast", "pooled"):
        raise ValueError(f"realised pool {pool!r} refused; known pools: {sorted(set(pool_names) | {'donor', 'replay', 'contrast', 'pooled'})}")
    if kind == KIND_SEGMENTS:
        counts = data.get("counts") or data.get("segment_counts")
        return {"kind": kind, "pool": str(pool) if pool else None,
                "segment_counts": _validate_count_map(counts, "counts")}
    row_counts = data.get("row_counts")
    if isinstance(row_counts, list):
        if pool is None:
            raise ValueError("realised row_counts list form refused without a pool (alignment is undefined)")
        vals = []
        for v in row_counts:
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"realised row count {v!r} must be an int >= 0")
            vals.append(v)
        return {"kind": kind, "pool": str(pool), "row_counts_list": vals}
    if isinstance(row_counts, dict):
        return {"kind": kind, "pool": str(pool) if pool else None,
                "row_counts": _validate_count_map(row_counts, "row_counts")}
    if isinstance(data.get("counts"), dict):
        return {"kind": kind, "pool": str(pool) if pool else None,
                "row_counts": _validate_count_map(data["counts"], "counts")}
    raise ValueError("realised rows file has no usable row_counts (list or object); refused")


def apply_realised(pools, realised, warnings, alias=None):
    """Map a validated dump onto pools. Returns {pool_name: {segments, row_counts|None, ess, histogram}}.

    ``alias`` maps named corpora to their pool kind, so a dump addressed to a
    corpus name (e.g. pool="FR") applies to that corpus's pool.
    """
    out = {}
    target = realised.get("pool")
    if target is not None and target not in pools and alias and target in alias:
        target = alias[target]
    if realised["kind"] == KIND_SEGMENTS:
        seg_counts = realised["segment_counts"]
        if target is None:
            out["pooled"] = {"segments": dict(seg_counts), "row_counts": None, "ess": None, "histogram": None}
        else:
            out[target] = {"segments": dict(seg_counts), "row_counts": None, "ess": None, "histogram": None}
        return out
    # rows kind
    for pool_name, pool in pools.items():
        if target is not None and pool_name != target:
            continue
        counts = {}
        if "row_counts_list" in realised:
            vals = realised["row_counts_list"]
            if len(vals) != pool.pool_rows:
                warnings.append(f"realised row_counts list length {len(vals)} != pool {pool_name!r} rows "
                                f"{pool.pool_rows}; list ignored")
                continue
            counts = {str(i): v for i, v in enumerate(vals)}
        else:
            raw = realised.get("row_counts") or {}
            by_key = {}
            for i, row in enumerate(pool.rows):
                fn = row.get("filename")
                by_key[str(i)] = i
                if isinstance(fn, str) and fn:
                    by_key[fn] = i
            for key, v in raw.items():
                k = key.split(":", 1)[-1] if ":" in key and key.split(":", 1)[0] == pool_name else key
                if k in by_key:
                    counts[str(by_key[k])] = v
                else:
                    warnings.append(f"realised row key {key!r} matches no used row of pool {pool_name!r}; ignored")
        row_counts_list = [int(counts.get(str(i), 0)) for i in range(pool.pool_rows)]
        seg_counts = Counter()
        for c, per_seg in zip(row_counts_list, pool.per_row):
            if c:
                for seg, n in per_seg.items():
                    seg_counts[seg] += c * n
        ess, hist = ess_and_histogram(row_counts_list)
        out[pool_name] = {"segments": dict(seg_counts), "row_counts": row_counts_list,
                          "ess": ess, "histogram": hist}
    if not out:
        warnings.append("realised rows dump matched no pool; no segment counts taken from it")
    return out


# --------------------------------------------------------------------------- report assembly

def sampler_bounds_for_pool(pool, sampler_state, config, warnings):
    """Per-segment [floor, ceil] or None, from acq_sampler-style state."""
    if not isinstance(sampler_state, dict) or pool is None:
        return None
    state = sampler_state.get(pool.kind)
    if pool.kind == "replay" and state is None and config_field(config, "replay_stratified"):
        # Stratified: replay_languages order + replay:<lang> states, summed per language.
        langs_state = sampler_state.get("replay_languages")
        if not (isinstance(langs_state, (list, tuple)) and len(langs_state) == 3):
            return None
        order_idx, _pos, _passes = langs_state
        lang_names = config_field(config, "_replay_langs_sorted") or []
        total_lo, total_hi = Counter(), Counter()
        ok = True
        for li in order_idx:
            lang = lang_names[li] if isinstance(li, int) and 0 <= li < len(lang_names) else None
            st = sampler_state.get(f"replay:{lang}") if lang else None
            if not (isinstance(st, (list, tuple)) and len(st) == 3):
                ok = False
                break
            sub_rows = [(r, p) for r, p in zip(pool.rows, pool.per_row) if language_value(r) == lang]
            _order, pos, passes = st
            for seg in pool.universe:
                per_row = [p.get(seg, 0) for _r, p in sub_rows]
                bound = segment_bound(per_row, int(passes), int(pos), len(sub_rows))
                total_lo[seg] += bound[0]
                total_hi[seg] += bound[1]
        if not ok:
            return None
        return {seg: [total_lo.get(seg, 0), total_hi.get(seg, 0)] for seg in pool.universe}
    if not (isinstance(state, (list, tuple)) and len(state) == 3):
        return None
    _order, pos, passes = state
    if pool.pool_rows == 0:
        return None
    return {seg: segment_bound([p.get(seg, 0) for p in pool.per_row], int(passes), int(pos), pool.pool_rows)
            for seg in pool.universe}


def cropping_uncertainty(config):
    """Flag when the config caps audio duration (acquire3 --max-seconds).

    acquire3 records every CLI option in its config (max_seconds,
    prompt_seconds) and caches rows truncated to max_seconds, so a drawn
    long row may expose only its prefix. Offline segment timing is unknown,
    hence a flag, not a correction.
    """
    fields = {}
    for name in ("max_seconds", "prompt_seconds"):
        value = config_field(config, name)
        if value is not None:
            fields[name] = value
    return {
        "present": bool(fields),
        "fields": fields,
        "note": ("config caps cached audio duration; segments in cropped tails may not be "
                 "exposed even when their row is drawn -- EXPECTED/BOUND assume full rows"
                 if fields else
                 "no max_seconds/prompt_seconds field in the supplied config; cropping "
                 "uncertainty not flagged (field absent, not verified absent in the run)"),
    }


def pool_report(pool, schedule, completed_steps, sampler_state, config, realised_for_pool, warnings):
    draws = expected_draws(schedule, pool.kind)
    draws_at_progress = expected_draws(schedule, pool.kind, completed_steps) if completed_steps is not None else None
    bounds = sampler_bounds_for_pool(pool, sampler_state, config, warnings)
    lang_hits, lang_missing = pool.hits_by(language_value)
    spk_hits, spk_missing = pool.hits_by(speaker_value)
    lang_rows, _ = pool.rows_by(language_value)
    spk_rows, _ = pool.rows_by(speaker_value)
    segments = []
    for seg in pool.universe:
        hits = int(pool.manifest_hits.get(seg, 0))
        expected = _round6(hits * draws / pool.pool_rows) if (draws is not None and pool.pool_rows) else None
        entry = {
            "segment": seg,
            "manifest_hits": labelled(hits, "EXPECTED"),
            "expected_hits": labelled(expected, "EXPECTED" if expected is not None else UNKNOWN),
        }
        if draws_at_progress is not None and pool.pool_rows:
            entry["expected_hits_at_progress"] = labelled(
                _round6(hits * draws_at_progress / pool.pool_rows), "EXPECTED")
        bound_entry = labelled(bounds.get(seg) if bounds else None,
                               "BOUND" if bounds else UNKNOWN)
        bound_entry["bound_kind"] = BOUND_KIND   # derived from checkpoint state; never a realised count
        entry["bounds"] = bound_entry
        if realised_for_pool is not None and seg in realised_for_pool.get("segments", {}):
            entry["realised_hits"] = labelled(int(realised_for_pool["segments"][seg]), "REALISED")
        else:
            entry["realised_hits"] = labelled(None, UNKNOWN)
        segments.append(entry)
    report = {
        "pool": pool.kind,
        "pool_rows": pool.pool_rows,
        "cropping_uncertainty": cropping_uncertainty(config),
        "modelled_pool": bool(pool.modelled),
        "expected_draws": labelled(draws, "EXPECTED" if draws is not None else UNKNOWN),
        "variant_hits_by_kind": {k: int(v) for k, v in sorted(pool.variant_hits.items())},
        "manifest": {
            "label": "EXPECTED",
            "meaning": "exact counts of the supplied, offline-filtered manifest pool (denominators of the expectation)",
            "total_segment_hits": int(sum(pool.manifest_hits.values())),
            "rows_by_language": lang_rows,
            "hits_by_language": lang_hits,
            "rows_without_language": pool.pool_rows - sum(lang_rows.values()),
            "rows_by_speaker": spk_rows,
            "hits_by_speaker": spk_hits,
            "rows_without_speaker": pool.pool_rows - sum(spk_rows.values()),
        },
        "segments": segments,
    }
    if pool.modelled:
        report["marked_segments_model"] = getattr(pool, "marked_segments_model", [])
    if realised_for_pool is not None:
        report["trainer_counter"] = {
            "ess_rows": labelled(_round6(realised_for_pool["ess"]) if realised_for_pool.get("ess") is not None else None,
                                 "REALISED" if realised_for_pool.get("ess") is not None else UNKNOWN),
            "ess_formula": "(sum c_i)^2 / sum c_i^2 over pool rows (participation ratio); "
                           "rows drawn without replacement within an epoch, reshuffled across epochs",
            "repeat_histogram": labelled(realised_for_pool.get("histogram"),
                                         "REALISED" if realised_for_pool.get("histogram") is not None else UNKNOWN),
            "extra_segments_not_in_manifest": {
                s: int(n) for s, n in sorted(realised_for_pool.get("segments", {}).items())
                if s not in pool.manifest_hits},
        }
    return report


def build_report(*, config, completed_steps, corpora, pools, sampler_state, realised_applied, warnings):
    schedule = draw_schedule(config)
    # Sorted replay languages for stratified sampler bounds (trainer order).
    replay_pool = pools.get("replay")
    replay_langs_sorted = (sorted({language_value(r) for r in replay_pool.rows if language_value(r)})
                           if replay_pool is not None else [])
    cfg2 = dict(config) if isinstance(config, dict) else {}
    cfg2["_replay_langs_sorted"] = replay_langs_sorted
    pool_reports = []
    for kind in ("donor", "replay", "contrast"):
        pool = pools.get(kind)
        if pool is None:
            continue
        pool_reports.append(pool_report(pool, schedule, completed_steps, sampler_state, cfg2,
                                        realised_applied.get(kind), warnings))
    pooled_entry = None
    if realised_applied.get("pooled") is not None:
        pooled_entry = {"label": "REALISED",
                        "segments": {k: int(v) for k, v in sorted(realised_applied["pooled"]["segments"].items())},
                        "scope": "pooled donor+replay (dump carried no pool); not split into pools"}
    return {
        "schema": SCHEMA,
        "config_summary": {
            "steps": schedule["steps"], "batch_size": schedule["batch_size"],
            "donor_share": schedule["donor_share"],
            "donor_rows_per_step": schedule["donor_rows_per_step"],
            "replay_rows_per_step": schedule["replay_rows_per_step"],
            "contrast_rows_per_step": schedule["contrast_rows_per_step"],
            "contrast_batch": _int_or_none(config_field(config, "contrast_batch")),
            "twin_weight": _num(config_field(config, "twin_weight")),
            "completed_steps_from_progress": completed_steps,
            "replay_stratified": bool(config_field(config, "replay_stratified")),
            "max_seconds": config_field(config, "max_seconds"),
            "prompt_seconds": config_field(config, "prompt_seconds"),
        },
        "cropping_uncertainty": cropping_uncertainty(config),
        "corpora": {k: corpora[k] for k in sorted(corpora)},
        "pools": pool_reports,
        "pooled_trainer_counter": pooled_entry,
        "has_trainer_counter": pooled_entry is not None or bool(realised_applied),
        "warnings": sorted(set(warnings)),
        "notes": [
            "EXPECTED = steps x per-step rows draws, hits scaled by manifest_hits/pool_rows (row sampling).",
            "BOUND = completed sampler passes plus partial-pass distinct-row extremes "
            "(bound_kind epoch_bounds_from_checkpoint_state); derived from checkpoint state, "
            "never trainer counters, even when the interval collapses.",
            "Trainer-counter values appear only when --realised was supplied and validated.",
        ],
    }


def render_markdown(report):
    lines = ["# Exposure / replay audit (offline)", "",
             "Labels: EXPECTED (model) · BOUND (sampler state) · trainer-counter (only with --realised) · UNKNOWN.", ""]
    cfg = report.get("config_summary") or {}
    lines.append(f"steps={cfg.get('steps')} batch={cfg.get('batch_size')} donor_share={cfg.get('donor_share')} "
                 f"completed_steps_from_progress={cfg.get('completed_steps_from_progress')}")
    lines.append("")
    for pool in report.get("pools") or []:
        lines.append(f"## {pool.get('pool')} pool ({pool.get('pool_rows')} rows"
                     f"{', modelled contrast pool' if pool.get('modelled_pool') else ''})")
        lines.append("")
        lines.append("| segment | manifest hits | expected hits | bound [lo, hi] | trainer-counter hits |")
        lines.append("|---|---|---|---|---|")
        for seg in pool.get("segments") or []:
            bound = seg.get("bounds", {})
            bound_s = f"[{bound['value'][0]}, {bound['value'][1]}]" if bound.get("value") else "UNKNOWN"
            real = seg.get("realised_hits", {})
            real_s = str(real.get("value")) if real.get("value") is not None else "UNKNOWN"
            lines.append(f"| {seg.get('segment')} | {seg.get('manifest_hits', {}).get('value')} | "
                         f"{seg.get('expected_hits', {}).get('value')} | {bound_s} | {real_s} |")
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI

def _parse_named_specs(specs, flag):
    out = []
    for s in specs or []:
        if "=" not in s:
            raise ValueError(f"{flag} spec {s!r} is not NAME=FILE")
        name, path = s.split("=", 1)
        if not name or not path:
            raise ValueError(f"{flag} spec {s!r} is not NAME=FILE")
        out.append((name, path))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"{flag}: duplicate corpus name")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline exposure auditor: EXPECTED draws, sampler BOUNDs, "
                    "and trainer-counter REALISED counts only from a validated --realised dump.")
    parser.add_argument("out", nargs="?", help="output JSON path")
    parser.add_argument("--out", dest="out_option", default=None, help="output JSON path (alternative)")
    parser.add_argument("--config", default=None, help="acquire3 train/config.json (optional)")
    parser.add_argument("--progress", default=None, help="progress.jsonl (optional)")
    parser.add_argument("--donor", action="append", nargs="+", default=[],
                        help="donor manifest NAME=FILE (repeatable)")
    parser.add_argument("--replay", action="append", nargs="+", default=[],
                        help="replay manifest NAME=FILE (repeatable)")
    parser.add_argument("--sampler-state", default=None,
                        help="JSON with acq_sampler extracted from a checkpoint (see docstring)")
    parser.add_argument("--realised", default=None,
                        help="trainer counter dump upb-exposure-realised-segments/1 or -rows/1 (optional)")
    parser.add_argument("--md", default=None, help="also write a Markdown table to this path")
    args = parser.parse_args(argv)

    out = args.out_option or args.out
    if args.out and args.out_option and args.out != args.out_option:
        print("error: output given both positionally and with --out, and they differ", file=sys.stderr)
        return 2
    if not out:
        print("error: no output JSON path (positional OUT.json or --out)", file=sys.stderr)
        return 2

    def _flatten(groups):
        return [s for g in groups or [] for s in (g if isinstance(g, list) else [g])]

    warnings = []
    try:
        ea = load_exposure_audit2()
        config = {}
        if args.config:
            config = _load_json(args.config)
            if not isinstance(config, dict):
                raise ValueError(f"{args.config}: config is not a JSON object")
        completed_steps = load_progress_steps(args.progress) if args.progress else None
        donor_specs = _parse_named_specs(_flatten(args.donor), "--donor")
        replay_specs = _parse_named_specs(_flatten(args.replay), "--replay")
        if not donor_specs and not replay_specs:
            raise ValueError("no manifest given (--donor/--replay NAME=FILE)")
        sampler_state = _load_json(args.sampler_state) if args.sampler_state else None
        if sampler_state is not None and not isinstance(sampler_state, dict):
            raise ValueError(f"{args.sampler_state}: sampler state is not a JSON object")
        corpora, pools = build_pools(config, donor_specs, replay_specs, ea)
        realised_applied = {}
        if args.realised:
            pool_names = set(pools) | {n for n, _ in donor_specs + replay_specs}
            realised = load_realised(args.realised, pool_names)
            alias = {name: info["kind"] for name, info in corpora.items()}
            realised_applied = apply_realised(pools, realised, warnings, alias=alias)
    except ValueError as e:
        # A refused --realised dump (kind/pool validation) exits 3; other bad inputs exit 2.
        msg = _error_str(e)
        if args.realised and ("realised" in msg or "kind" in msg):
            print(f"error: {msg}", file=sys.stderr)
            return 3
        print(f"error: {msg}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as e:
        print(f"error: {_error_str(e)}", file=sys.stderr)
        return 2

    report = build_report(config=config, completed_steps=completed_steps, corpora=corpora,
                          pools=pools, sampler_state=sampler_state,
                          realised_applied=realised_applied, warnings=warnings)
    report["inputs"] = {
        "config": str(args.config) if args.config else None,
        "progress": str(args.progress) if args.progress else None,
        "sampler_state": str(args.sampler_state) if args.sampler_state else None,
        "realised": str(args.realised) if args.realised else None,
    }
    _write_text(out, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    if args.md:
        _write_text(args.md, render_markdown(report))
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
