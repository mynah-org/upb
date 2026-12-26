#!/usr/bin/env python3
"""Capability-based replay pool allocator (pure stdlib CPU tool).

Problem
-------
Acquisition runs protect previously acquired capabilities only through the
rows in the replay pool. The measured failure (REPLAY_DESIGN §2): a replay
pool with zero rows of a language gives that language zero expected replay
draws, and retention degrades dose-dependently with no protection at all --
a failure the pool-validity gate (experiments/r9/exposure_contract.py) cannot
see, because it checks languages present vs sampled, never capability
protection. This tool inverts exposure_replay's EXPECTED formulas: given
candidate rows, a vulnerability/minima table with provenance, and speaker/
context constraints, it greedily selects a replay pool whose *expected*
draws per critical capability meet declared minima under the trainer's
fixed draws budget, or refuses fail-closed with a deficit report.

Sampler law (assumed, mirrors upbn/acquire3.py draw_replay row-uniform mode
and exposure_replay.draw_schedule):
    donor_rows_per_step  = int(round(batch_size * donor_share))
    replay_rows_per_step = batch_size - donor_rows_per_step
    D (replay draws)     = steps * replay_rows_per_step     (6000 for the
                            KAEJ recipe: 1000 steps, batch 8, share .25)
    E[draws_c] = D * holders_c(P) / |P|   (draws carrying >= 1 hit of c)
    E[hits_c]  = D * sum_hits_c(P) / |P|  (exposure_replay EXPECTED form)
Row hits are primary encoder-segment hits via
experiments/r9/next/exposure_audit2.py scan_row over all phone fields
(variant spellings counted under their own names, as in exposure_replay --
only primary hits count here). Duration does not enter the draws law
(row-uniform sampling); it is carried verbatim in pool rows only.

Algorithm (REPLAY_DESIGN §3.4 greedy skeleton):
    repeat: add the candidate row with the largest reduction in total
    shortfall (ties: smallest candidate index, deterministic); stop when
    every minimum is met, the row cap is reached, or no row improves.
Scalarisation (implementation choice within the §3.3 objective family):
coverage shortfall is the vulnerability-weighted sum of *normalised*
shortfalls v_c * max(0, m_c - E[draws_c]) / m_c (+ hits analogue, context
deficits normalised at weight 1.0). Allocation is phased -- phase A
minimises coverage shortfall, phase B repairs the per-language speaker
constraint (a §3.3 subject-to, not an objective term) with least coverage
damage, phases alternating -- because a unified one-step gain lets the
speaker-entry cost of a new language outweigh a low-vulnerability
capability only that language carries and stalls coverage (observed in
simulation, reviews/20261227_macwindow/ALLOCATOR_SIMULATIONS.md).
Two documented deviations
from a literal §3.3 reading: (1) SUM m_c > D is reported as a budget
warning, not an automatic refusal -- capabilities co-occur on rows, so
overlapping minima can be jointly feasible (refusal follows the actual
greedy result, fail-closed); (2) each row costs 1 (lambda = 0 limit of
§3.3: pure constraint satisfaction). Context class of a (row, capability)
hit is the row's explicit "context"/"context_class" field when present,
else the word-position bucket (sole/initial/medial/final) of the first
occurrence in the row's primary phone field -- a declared proxy, since
manifests carry no context annotation (REPLAY_DESIGN §1.5).

Inputs: --candidates MANIFEST.jsonl (repeatable; rows need filename/audio/
language/speaker/duration + phone fields per exposure_audit2.PHONE_FIELDS),
--config train/config.json (steps/batch_size/donor_share required;
replay_languages filters candidates offline as the trainer does;
max_replay_rows caps the pool when > 0 / present), --vulnerability V.json
{capability: {vuln, min_draws, min_hits?, source}} with a mandatory
non-empty provenance `source` per entry, --constraints C.json
{speaker_min_per_language (default 4), context_classes_min (default 2),
max_pool_rows} -- defaults echoed in the report; the effective row cap is
the min of the positive caps from constraints and config.
Outputs: --out-pool POOL.jsonl (feasible only; verbatim selected rows in
original candidate order, sorted-key JSON, deterministic) and a report
JSON, schema upb-replay-allocation/1 (assumed m_c table with sources,
EXPECTED-labelled expected draws/hits per capability, minima satisfaction,
per-language rows/draws/speakers, greedy trace, sha256 of candidates and
pool). Exit codes: 0 = feasible, pool written; 1 = infeasible (minima,
speaker or context unsatisfiable within the cap, unknown capability, or
empty candidate set) -- report still written with feasible:false and
deficits, NO pool written; 2 = usage/unreadable input (including missing
vulnerability provenance) -- nothing written.

Limits: all exposure numbers are EXPECTED under the row-uniform model --
not realised draws, not retention evidence. Minima m_c are assumed inputs
with stated provenance, never measured truths (REPLAY_DESIGN §3.3). Until
the §5 acceptance checks (b)-(d) pass on real pools this tool's output is
PROVISIONAL (docs/REVIEW_POLICY.md).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "upb-replay-allocation/1"
_HERE = Path(__file__).resolve()

# --------------------------------------------------------------------------- sibling loaders

def _sibling_candidates(filename, subdir):
    yield _HERE.parent / filename
    yield _HERE.parents[2] / "experiments" / subdir / filename
    yield Path.cwd() / "experiments" / subdir / filename


def _load_sibling(filename, subdir):
    import os
    env = os.environ.get(f"UPB_{filename.split('.')[0].upper()}_PATH")
    cands = ([Path(env)] if env else []) + list(_sibling_candidates(filename, subdir))
    for p in cands:
        if p.is_file():
            spec = importlib.util.spec_from_file_location(
                f"upb_sibling_{filename[:-3]}_for_replay_allocator", str(p))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot build an import spec for {p}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError(f"{filename} not found (looked in: " + ", ".join(str(c) for c in cands) + ")")


def load_exposure_audit2(path=None):
    """Import experiments/r9/next/exposure_audit2.py by file path (sibling pattern)."""
    mod = _load_sibling("exposure_audit2.py", "r9/next") if path is None else None
    if path is not None:
        spec = importlib.util.spec_from_file_location("upb_sibling_exposure_audit2_for_replay_allocator", str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot build an import spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    for attr in ("keys", "scan_row", "PHONE_FIELDS"):
        if not callable(getattr(mod, attr, None)) and attr != "PHONE_FIELDS":
            raise RuntimeError(f"exposure_audit2 has no callable {attr}()")
    if not getattr(mod, "PHONE_FIELDS", None):
        raise RuntimeError("exposure_audit2 has no PHONE_FIELDS")
    return mod


def load_exposure_replay(path=None):
    """Import experiments/prosody/exposure_replay.py by file path for the shared formulas."""
    mod = _load_sibling("exposure_replay.py", "prosody") if path is None else None
    if path is not None:
        spec = importlib.util.spec_from_file_location("upb_sibling_exposure_replay_for_replay_allocator", str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot build an import spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    for attr in ("config_field", "draw_schedule", "as_str_list", "speaker_value",
                 "language_value", "load_manifest_rows", "labelled"):
        if not callable(getattr(mod, attr, None)):
            raise RuntimeError(f"exposure_replay has no callable {attr}()")
    return mod


# --------------------------------------------------------------------------- small helpers

def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _num(x):
    return float(x) if _is_number(x) else None


def _int_or_none(x):
    return int(x) if isinstance(x, int) and not isinstance(x, bool) else None


def _round6(x):
    return None if x is None else round(float(x), 6)


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_text(path, text):
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- vulnerability / constraints

def load_vulnerability(path):
    """{capability: {vuln, min_draws, min_hits?, source}}; provenance is mandatory (fail closed)."""
    data = _load_json(path)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: vulnerability file is not a non-empty JSON object")
    out = {}
    for cap in sorted(data):
        ent = data[cap]
        if not isinstance(cap, str) or not cap.strip():
            raise ValueError(f"{path}: capability name {cap!r} is not a non-empty string")
        if not isinstance(ent, dict):
            raise ValueError(f"vulnerability {cap!r}: entry is not an object")
        source = ent.get("source")
        if not (isinstance(source, str) and source.strip()):
            raise ValueError(
                f"vulnerability {cap!r}: missing provenance 'source' (every assumed minimum "
                "must state where it comes from); refusing to allocate")
        vuln = _num(ent.get("vuln"))
        if vuln is None or vuln < 0:
            raise ValueError(f"vulnerability {cap!r}: 'vuln' must be a finite number >= 0, got {ent.get('vuln')!r}")
        min_draws = _num(ent.get("min_draws"))
        if min_draws is None or min_draws < 0:
            raise ValueError(f"vulnerability {cap!r}: 'min_draws' must be a finite number >= 0, got {ent.get('min_draws')!r}")
        min_hits = ent.get("min_hits")
        min_hits = _num(min_hits) if min_hits is not None else None
        if min_hits is not None and min_hits < 0:
            raise ValueError(f"vulnerability {cap!r}: 'min_hits' must be >= 0")
        ctx_override = ent.get("context_classes_min")
        if ctx_override is not None:
            ctx_override = _int_or_none(ctx_override)
            if ctx_override is None or ctx_override < 0:
                raise ValueError(f"vulnerability {cap!r}: 'context_classes_min' "
                                 f"must be an int >= 0, got {ent.get('context_classes_min')!r}")
        out[cap] = {"vuln": float(vuln), "min_draws": float(min_draws),
                    "min_hits": min_hits, "source": source.strip(),
                    "context_classes_min": ctx_override}
    return out


def load_constraints(path):
    """{speaker_min_per_language=4, context_classes_min=2, max_pool_rows=None}; defaults when absent."""
    data = _load_json(path) if path else {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: constraints file is not a JSON object")
    out = {}
    for key, default in (("speaker_min_per_language", 4), ("context_classes_min", 2)):
        v = data.get(key, default)
        v = _int_or_none(v)
        if v is None or v < 0:
            raise ValueError(f"constraints {key!r} must be an int >= 0, got {data.get(key)!r}")
        out[key] = v
    mx = data.get("max_pool_rows")
    if mx is not None:
        mx = _int_or_none(mx)
        if mx is None or mx < 0:
            raise ValueError(f"constraints 'max_pool_rows' must be an int >= 0, got {data.get('max_pool_rows')!r}")
    out["max_pool_rows"] = mx if mx else None   # 0/absent = no constraint from this source
    return out


def effective_pool_cap(constraints, config, er, n_candidates):
    """Min of the positive caps (constraints.max_pool_rows, config.max_replay_rows); else all candidates."""
    sources = []
    caps = []
    if constraints.get("max_pool_rows"):
        caps.append(int(constraints["max_pool_rows"]))
        sources.append(f"constraints.max_pool_rows={int(constraints['max_pool_rows'])}")
    cfg_max = _int_or_none(er.config_field(config, "max_replay_rows"))
    if cfg_max:
        caps.append(int(cfg_max))
        sources.append(f"config.max_replay_rows={int(cfg_max)}")
    cap = min(caps) if caps else n_candidates
    return cap, sources, cfg_max


# --------------------------------------------------------------------------- row hits / contexts

def primary_phone_text(row, ea):
    for field in ea.PHONE_FIELDS:
        if row.get(field):
            return str(row[field])
    return ""


def row_word_keys(row, ea):
    text = primary_phone_text(row, ea)
    if not text:
        return []
    return [ea.keys(w) for w in text.split()]


def context_class(row, cap, ea, word_keys=None):
    """Explicit context field wins; else word-position bucket of cap's first occurrence."""
    for field in ("context", "context_class"):
        v = row.get(field)
        if isinstance(v, str) and v.strip():
            return v.strip()
    if word_keys is None:
        word_keys = row_word_keys(row, ea)
    for ks in word_keys:
        if cap in ks:
            if len(ks) == 1:
                return "sole"
            i = ks.index(cap)
            if i == 0:
                return "word_initial"
            if i == len(ks) - 1:
                return "word_final"
            return "word_medial"
    return "unknown"


def context_classes(row, cap, ea):
    """All context classes of `cap` in a row, across EVERY phone field and
    every occurrence (hits come from ea.scan_row over all PHONE_FIELDS, so
    contexts must too). Explicit context field wins ({value}). The sentinel
    "unknown" is never returned: a hit with no determinable class contributes
    no class and can never satisfy context_classes_min (Neon fix 2026-12-27).
    """
    for field in ("context", "context_class"):
        v = row.get(field)
        if isinstance(v, str) and v.strip():
            return {v.strip()}
    out = set()
    for field in ea.PHONE_FIELDS:
        text = row.get(field)
        if not text:
            continue
        for w in str(text).split():
            ks = ea.keys(w)
            if cap not in ks:
                continue
            if len(ks) == 1:
                out.add("sole")
                continue
            for i, k in enumerate(ks):
                if k != cap:
                    continue
                if i == 0:
                    out.add("word_initial")
                elif i == len(ks) - 1:
                    out.add("word_final")
                else:
                    out.add("word_medial")
    return out


def precompute_rows(rows, caps, ea):
    """Per-row primary hits and context classes for the critical capabilities only."""
    cap_list = list(caps)
    hits_list, ctx_list = [], []
    for row in rows:
        hits = ea.scan_row(row, cap_list, {})
        per_row = {c: int(hits[c]) for c in cap_list if hits.get(c)}
        hits_list.append(per_row)
        if per_row:
            ctx_list.append({c: frozenset(context_classes(row, c, ea))
                             for c in per_row})
        else:
            ctx_list.append({})
    return hits_list, ctx_list


# --------------------------------------------------------------------------- pool evaluation (exact)

def _expected(total, n, draws):
    return (draws * total / n) if n else 0.0


def evaluate_pool(selected, rows, hits_list, ctx_list, vulnerability, draws,
                  speaker_min, context_min, er):
    """Exact EXPECTED evaluation of one pool (set of candidate indices).

    Returns per-capability expectations/shortfalls/satisfaction, per-language
    rows/speakers, and the feasibility verdict over draws minima, hits minima,
    context-class minima and per-language speaker minima. `selected` order is
    irrelevant; sums are exact counts over the set.
    """
    sel = sorted(selected)
    n = len(sel)
    caps = sorted(vulnerability)
    holders = {c: 0 for c in caps}
    hit_sums = {c: 0 for c in caps}
    ctxs = {c: set() for c in caps}
    lang_rows = Counter()
    lang_speakers = defaultdict(set)
    rows_without_language = 0
    rows_without_speaker = 0
    for i in sel:
        row = rows[i]
        lang = er.language_value(row)
        spk = er.speaker_value(row)
        if lang is None:
            rows_without_language += 1
        else:
            lang_rows[lang] += 1
            if spk is not None:
                lang_speakers[lang].add(spk)
        if spk is None:
            rows_without_speaker += 1
        for c, k in hits_list[i].items():
            holders[c] += 1
            hit_sums[c] += k
            ctxs[c] |= {x for x in ctx_list[i][c] if x != "unknown"}
    per_cap = []
    deficits = []
    for c in caps:
        ent = vulnerability[c]
        md = ent["min_draws"]
        mh = ent["min_hits"]
        ed = _expected(holders[c], n, draws)
        eh = _expected(hit_sums[c], n, draws)
        active = md > 0 or (mh is not None and mh > 0)
        draws_ok = ed >= md - 1e-9
        hits_ok = True if mh is None else eh >= mh - 1e-9
        ctx_needed = _ctx_needed(ent, active, context_min)
        ctx_ok = len(ctxs[c]) >= ctx_needed
        satisfied = draws_ok and hits_ok and ctx_ok
        if not draws_ok:
            deficits.append(f"{c}: expected_draws {_round6(ed)} < min_draws {_round6(md)}")
        if not hits_ok:
            deficits.append(f"{c}: expected_hits {_round6(eh)} < min_hits {_round6(mh)}")
        if not ctx_ok:
            deficits.append(f"{c}: context classes {sorted(ctxs[c])} < context_classes_min {ctx_needed}")
        per_cap.append({
            "capability": c, "vuln": ent["vuln"], "min_draws": md, "min_hits": mh,
            "source": ent["source"], "holders_in_pool": holders[c],
            "hits_in_pool": hit_sums[c], "expected_draws": ed, "expected_hits": eh,
            "shortfall_draws": max(0.0, md - ed),
            "shortfall_hits": None if mh is None else max(0.0, mh - eh),
            "draws_satisfied": draws_ok, "hits_satisfied": hits_ok,
            "context_classes_in_pool": sorted(ctxs[c]),
            "context_classes_required": ctx_needed, "context_satisfied": ctx_ok,
            "satisfied": satisfied,
        })
    per_lang = {}
    speaker_ok_all = True
    for lang in sorted(lang_rows):
        spks = sorted(lang_speakers.get(lang, set()))
        ok = len(spks) >= speaker_min
        speaker_ok_all = speaker_ok_all and ok
        if not ok:
            deficits.append(f"language {lang}: {len(spks)} distinct speakers < speaker_min_per_language {speaker_min}")
        per_lang[lang] = {"rows": lang_rows[lang], "speakers": spks,
                          "speaker_count": len(spks), "speaker_min_satisfied": ok,
                          "expected_draws": _expected(lang_rows[lang], n, draws)}
    return {
        "pool_rows": n, "per_capability": per_cap, "per_language": per_lang,
        "rows_without_language": rows_without_language,
        "rows_without_speaker": rows_without_speaker,
        "speaker_constraints_satisfied": speaker_ok_all,
        "feasible": all(p["satisfied"] for p in per_cap) and speaker_ok_all,
        "deficits": deficits,
        "holders": holders, "hit_sums": hit_sums,
    }


# --------------------------------------------------------------------------- greedy allocation

def _ctx_needed(ent, active, context_min):
    """Per-capability context override wins over the global constraint."""
    ov = ent.get("context_classes_min")
    if ov is not None:
        return int(ov)
    return context_min if active else 0


def _cap_shortfall(c, n_, holders_, hits_, ctx_set, vulnerability, draws, context_min):
    ent = vulnerability[c]
    total = 0.0
    md = ent["min_draws"]
    if md > 0:
        ed = (draws * holders_ / n_) if n_ else 0.0
        total += ent["vuln"] * max(0.0, md - ed) / md
    mh = ent["min_hits"]
    if mh:
        eh = (draws * hits_ / n_) if n_ else 0.0
        total += ent["vuln"] * max(0.0, mh - eh) / mh
    needed = _ctx_needed(ent, bool(md > 0 or mh), context_min)
    if needed > 0:
        total += max(0, needed - len(ctx_set)) / needed
    return total


def allocate(rows, hits_list, ctx_list, vulnerability, draws, speaker_min,
             context_min, cap_max, er):
    """Phased greedy vulnerability-weighted set-cover under the row-uniform law.

    Phase A repeatedly adds the row with the largest draws/hits/context
    shortfall reduction (ties: smallest candidate index) until that
    shortfall is zero or no row improves it. Phase B repairs per-language
    speaker minima (a §3.3 constraint, not an objective term) with the
    least coverage damage, then phase A resumes because B's additions
    dilute A's expectations; phases alternate until the exact evaluation
    passes or no progress is possible within the cap. Only capabilities
    touched by a candidate, currently short, or at risk of dilution can
    change shortfall, so gains are scored over that affected set; the
    verdict itself always comes from evaluate_pool on the final set.
    Returns selection order, trace, exact evaluation, unknown capabilities.
    """
    caps = sorted(vulnerability)
    langs = [er.language_value(r) for r in rows]
    spks = [er.speaker_value(r) for r in rows]
    holders_all = {c: 0 for c in caps}
    for per_row in hits_list:
        for c in per_row:
            holders_all[c] += 1
    unknown = sorted(c for c in caps
                     if holders_all[c] == 0
                     and (vulnerability[c]["min_draws"] > 0 or vulnerability[c]["min_hits"]))
    selected, trace = [], []
    if rows and not unknown:
        in_pool = [False] * len(rows)
        H = {c: 0 for c in caps}
        S = {c: 0 for c in caps}
        ctxs = {c: set() for c in caps}
        spk_by_lang = defaultdict(set)
        langs_in_pool = set()
        state = {"n": 0}

        def _caches():
            # Per-state shortfalls: old[c] at the current pool, dil[c] for
            # affected caps under pure dilution (n -> n+1, no new hit). A
            # candidate's coverage gain is the shared base delta over
            # affected caps plus, per touched cap, dilution->holding.
            n = state["n"]
            nn = n + 1
            old_all, dil_all, base = {}, {}, set()
            for c in caps:
                old_all[c] = _cap_shortfall(c, n, H[c], S[c], ctxs[c], vulnerability, draws, context_min)
                ent = vulnerability[c]
                md, mh = ent["min_draws"], ent["min_hits"]
                affected = False
                if md > 0:
                    ed_cur = (draws * H[c] / n) if n else 0.0
                    if ed_cur < md - 1e-12 or (draws * H[c] / nn) < md - 1e-12:
                        affected = True
                if mh:
                    eh_cur = (draws * S[c] / n) if n else 0.0
                    if eh_cur < mh - 1e-12 or (draws * S[c] / nn) < mh - 1e-12:
                        affected = True
                if affected:
                    base.add(c)
                    dil_all[c] = _cap_shortfall(c, nn, H[c], S[c], ctxs[c], vulnerability, draws, context_min)
            base_delta = sum(old_all[c] - dil_all[c] for c in base)
            return old_all, dil_all, base, base_delta

        def _gain_a(i, caches):
            old_all, dil_all, base, base_delta = caches
            nn = state["n"] + 1
            gain = base_delta
            for c, k in hits_list[i].items():
                ctx2 = ctxs[c] | {x for x in ctx_list[i][c] if x != "unknown"}
                new_t = _cap_shortfall(c, nn, H[c] + 1, S[c] + k, ctx2,
                                       vulnerability, draws, context_min)
                gain += (dil_all[c] - new_t) if c in base else (old_all[c] - new_t)
            return gain

        def _apply(i, gain):
            in_pool[i] = True
            selected.append(i)
            state["n"] += 1
            for c, k in hits_list[i].items():
                H[c] += 1
                S[c] += k
                ctxs[c] |= {x for x in ctx_list[i][c] if x != "unknown"}
            if langs[i] is not None:
                langs_in_pool.add(langs[i])
                if spks[i] is not None:
                    spk_by_lang[langs[i]].add(spks[i])
            fn = rows[i].get("filename")
            trace.append({"candidate_index": i,
                          "filename": fn if isinstance(fn, str) else None,
                          "gain": _round6(gain)})

        def _shortfall_a():
            n = state["n"]
            return sum(_cap_shortfall(c, n, H[c], S[c], ctxs[c], vulnerability, draws, context_min)
                       for c in caps)

        def _speakers_ok():
            return speaker_min <= 0 or all(
                len(spk_by_lang.get(lg, ())) >= speaker_min for lg in langs_in_pool)

        # Phased greedy (module docstring): a unified one-step gain lets the
        # speaker-entry cost of a new language outweigh a low-vulnerability
        # capability only that language carries, stalling coverage before
        # the language is ever entered (simulation finding, 2026-12-27).
        while len(selected) < cap_max:
            while len(selected) < cap_max:      # phase A: coverage
                caches = _caches()
                best_gain, best_idx = 1e-12, None
                for i in range(len(rows)):
                    if in_pool[i]:
                        continue
                    g = _gain_a(i, caches)
                    if g > best_gain:
                        best_gain, best_idx = g, i
                if best_idx is None:
                    # Dilution stall (Neon 2026-12-27): E[draws_c]=D*H[c]/n is
                    # a ratio — adding a row dilutes untouched caps, so the
                    # one-step net gain can go <=0 while a multi-row block is
                    # still feasible. Forced step: take the row with the best
                    # coverage gain at FIXED pool size n (dilution ignored),
                    # flag it in the trace, and let feasibility be judged
                    # exactly at the end; Phase B pruning still applies.
                    if _shortfall_a() <= 1e-12:
                        break
                    n_now = state["n"]
                    f_best_gain, f_best_idx = 1e-12, None
                    for i in range(len(rows)):
                        if in_pool[i]:
                            continue
                        g = 0.0
                        for c, k in hits_list[i].items():
                            ctx2 = ctxs[c] | {x for x in ctx_list[i][c]
                                              if x != "unknown"}
                            g += (_cap_shortfall(c, n_now, H[c], S[c], ctxs[c],
                                                 vulnerability, draws, context_min)
                                  - _cap_shortfall(c, n_now, H[c] + 1, S[c] + k,
                                                   ctx2, vulnerability, draws,
                                                   context_min))
                        if g > f_best_gain:
                            f_best_gain, f_best_idx = g, i
                    if f_best_idx is None:
                        break
                    _apply(f_best_idx, f_best_gain)
                    trace[-1]["forced_dilution_step"] = True
                    continue
                _apply(best_idx, best_gain)
            # Phase B runs even if A shortfall remains (e.g. an unsatisfiable
            # context class): speaker repair must not be masked by it, or a
            # single impossible context class strands every entered language
            # below speaker_min (real-manifest audit finding, 2026-12-26).
            b_added = False                     # phase B: speaker repair
            while len(selected) < cap_max and not _speakers_ok():
                caches = _caches()
                best_gain, best_idx = None, None
                for i in range(len(rows)):
                    if in_pool[i] or langs[i] is None or spks[i] is None:
                        continue
                    lg = langs[i]
                    if lg not in langs_in_pool or len(spk_by_lang.get(lg, ())) >= speaker_min:
                        continue
                    if spks[i] in spk_by_lang.get(lg, ()):
                        continue
                    g = _gain_a(i, caches)
                    if best_gain is None or g > best_gain:
                        best_gain, best_idx = g, i
                if best_idx is None:
                    break
                _apply(best_idx, best_gain)
                b_added = True
            if _shortfall_a() <= 1e-12 and _speakers_ok():
                break
            if not b_added:
                break
            # B additions diluted A expectations: loop back to phase A.
    ev = evaluate_pool(selected, rows, hits_list, ctx_list, vulnerability, draws,
                       speaker_min, context_min, er)
    deficits = list(ev["deficits"])
    for c in unknown:
        deficits.append(f"{c}: unknown capability (0 holders among {len(rows)} filtered candidates)")
    if not rows:
        deficits.append("candidate set empty after replay_languages filter")
    feasible = bool(ev["feasible"] and not unknown and rows)
    return {"selected_order": selected, "trace": trace, "evaluation": ev,
            "feasible": feasible, "unknown_capabilities": unknown,
            "holders_in_candidates": holders_all, "deficits": deficits}


# --------------------------------------------------------------------------- report assembly

def build_report(*, feasible, deficits, alloc, vulnerability, candidates_info, config,
                 schedule, draws, replay_langs, cfg_max, constraints, cap, cap_sources,
                 pool_written, pool_sha256, inputs, er):
    ev = alloc["evaluation"]
    warnings = []
    sum_min = sum(ent["min_draws"] for ent in vulnerability.values())
    exceeds = sum_min > draws
    if exceeds:
        warnings.append(
            f"sum of min_draws ({_round6(sum_min)}) exceeds total replay draws D={draws}; "
            "joint feasibility depends on capability overlap on rows (checked exactly by the greedy result)")
    if er.config_field(config, "replay_stratified"):
        warnings.append("config records replay_stratified=true (allocator refuses such configs in main)")
    warnings.append("NOT enforced by this allocator (curriculum §2.2.5 promises them; "
                    "LAN-stage work): duration-quantile and EOS-bearing-row constraints")
    if ev["rows_without_language"]:
        warnings.append(f"{ev['rows_without_language']} pool rows carry no language")
    if ev["rows_without_speaker"]:
        warnings.append(f"{ev['rows_without_speaker']} pool rows carry no speaker")
    capabilities = []
    for p in ev["per_capability"]:
        capabilities.append({
            "capability": p["capability"], "vuln": p["vuln"],
            "min_draws": p["min_draws"], "min_hits": p["min_hits"], "source": p["source"],
            "holders_in_candidates": alloc["holders_in_candidates"][p["capability"]],
            "holders_in_pool": p["holders_in_pool"], "hits_in_pool": p["hits_in_pool"],
            "expected_draws": er.labelled(_round6(p["expected_draws"]), "EXPECTED"),
            "expected_hits": er.labelled(_round6(p["expected_hits"]), "EXPECTED"),
            "shortfall_draws": _round6(p["shortfall_draws"]),
            "shortfall_hits": _round6(p["shortfall_hits"]),
            "draws_satisfied": p["draws_satisfied"], "hits_satisfied": p["hits_satisfied"],
            "context_classes_in_pool": p["context_classes_in_pool"],
            "context_classes_required": p["context_classes_required"],
            "context_satisfied": p["context_satisfied"], "satisfied": p["satisfied"],
        })
    per_language = {}
    for lang in sorted(ev["per_language"]):
        lp = ev["per_language"][lang]
        per_language[lang] = {
            "rows": lp["rows"],
            "expected_draws": er.labelled(_round6(lp["expected_draws"]), "EXPECTED"),
            "speakers": lp["speakers"], "speaker_count": lp["speaker_count"],
            "speaker_min_satisfied": lp["speaker_min_satisfied"],
        }
    return {
        "schema": SCHEMA,
        "feasible": feasible,
        "deficits": deficits,
        "config_summary": {
            "steps": schedule["steps"], "batch_size": schedule["batch_size"],
            "donor_share": schedule["donor_share"],
            "donor_rows_per_step": schedule["donor_rows_per_step"],
            "replay_rows_per_step": schedule["replay_rows_per_step"],
            "replay_draws_total": draws, "replay_languages": replay_langs,
            "replay_stratified": bool(er.config_field(config, "replay_stratified")),
            "max_replay_rows_config": cfg_max,
        },
        "constraints": {
            "constraints_not_enforced": ["duration_quantiles", "eos_bearing_rows"],
            "speaker_min_per_language": constraints["speaker_min_per_language"],
            "context_classes_min": constraints["context_classes_min"],
            "max_pool_rows_constraint": constraints.get("max_pool_rows"),
            "max_pool_rows_effective": cap,
            "max_pool_rows_sources": cap_sources,
        },
        "assumed_minima": {c: {"vuln": vulnerability[c]["vuln"],
                               "min_draws": vulnerability[c]["min_draws"],
                               "min_hits": vulnerability[c]["min_hits"],
                               "source": vulnerability[c]["source"]}
                           for c in sorted(vulnerability)},
        "sum_min_draws": _round6(sum_min),
        "draws_budget": draws,
        "sum_min_draws_exceeds_budget": exceeds,
        "unknown_capabilities": alloc["unknown_capabilities"],
        "candidates": candidates_info,
        "pool": {"pool_rows": ev["pool_rows"], "pool_written": pool_written,
                 "pool_sha256": pool_sha256,
                 "selection_order": "verbatim rows in original candidate order"},
        "greedy_trace": [{"order": k + 1, **t} for k, t in enumerate(alloc["trace"])],
        "capabilities": capabilities,
        "per_language": per_language,
        "rows_without_language": ev["rows_without_language"],
        "rows_without_speaker": ev["rows_without_speaker"],
        "warnings": sorted(set(warnings)),
        "inputs": inputs,
        "notes": [
            "EXPECTED = row-uniform model: E[draws_c] = D * holders_c / pool_rows, "
            "E[hits_c] = D * hits_c / pool_rows (exposure_replay form); not realised draws.",
            "assumed_minima are inputs with stated provenance, not measured truths; "
            "re-measure vulnerability per generation (REPLAY_DESIGN §3).",
            "Context classes are explicit row fields when present, else word-position buckets (declared proxy).",
        ],
    }


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Capability-based replay pool allocator: greedy vulnerability-weighted "
                    "selection under the row-uniform EXPECTED draws law; fail-closed.")
    parser.add_argument("--candidates", action="append", required=True,
                        help="candidate manifest MANIFEST.jsonl (repeatable)")
    parser.add_argument("--config", required=True,
                        help="acquire3 train/config.json (steps/batch_size/donor_share required)")
    parser.add_argument("--vulnerability", required=True,
                        help="V.json {capability: {vuln, min_draws, min_hits?, source}}")
    parser.add_argument("--constraints", default=None,
                        help="C.json {speaker_min_per_language, context_classes_min, max_pool_rows} (optional)")
    parser.add_argument("--out-pool", required=True, help="selected pool POOL.jsonl (written only when feasible)")
    parser.add_argument("--out-report", required=True, help="allocation report JSON (upb-replay-allocation/1)")
    args = parser.parse_args(argv)

    try:
        ea = load_exposure_audit2()
        er = load_exposure_replay()
        config = _load_json(args.config)
        if not isinstance(config, dict):
            raise ValueError(f"{args.config}: config is not a JSON object")
        schedule = er.draw_schedule(config)
        steps = _int_or_none(schedule["steps"])
        batch = _int_or_none(schedule["batch_size"])
        share = _num(schedule["donor_share"])
        if steps is None or batch is None or share is None:
            raise ValueError("config must carry steps, batch_size and donor_share "
                             "(top-level or under options) to fix the replay draws budget")
        if batch < 1 or steps < 0 or not 0.0 <= share <= 1.0:
            raise ValueError(f"config steps/batch_size/donor_share out of range: "
                             f"steps={steps} batch_size={batch} donor_share={share}")
        replay_per_step = schedule["replay_rows_per_step"]
        if replay_per_step is None:
            raise ValueError("cannot derive replay rows per step from config")
        draws = int(steps) * int(replay_per_step)
        if er.config_field(config, "replay_stratified"):
            raise ValueError("config records replay_stratified=true; this allocator "
                             "models the row-uniform law only — refusing (fail closed) "
                             "until stratified-quota math exists")
        vulnerability = load_vulnerability(args.vulnerability)
        constraints = load_constraints(args.constraints)
        replay_langs = er.as_str_list(er.config_field(config, "replay_languages"))
        keep_langs = set(replay_langs) if replay_langs else None
        rows_all, files_info = [], []
        skipped_tot = Counter()
        for path in args.candidates:
            frows, skipped = er.load_manifest_rows(path)
            used = [r for r in frows if er.language_value(r) in keep_langs] if keep_langs else list(frows)
            files_info.append({"path": str(path), "sha256": sha256_file(path),
                               "rows_in_file": len(frows), "rows_after_filter": len(used),
                               "skipped": skipped})
            skipped_tot.update(skipped)
            rows_all.extend(used)
        # Deduplicate identical candidate rows across manifests (same
        # filename/audio key); conflicting metadata under one key fails closed.
        dup_dropped = 0
        seen_keys, deduped = {}, []
        for r in rows_all:
            key = r.get("filename") or r.get("audio") or r.get("path")
            canon = json.dumps(r, ensure_ascii=False, sort_keys=True)
            if key is not None:
                if key in seen_keys:
                    if seen_keys[key] != canon:
                        raise ValueError(f"duplicate candidate key {key!r} with "
                                         "conflicting metadata; refusing")
                    dup_dropped += 1
                    continue
                seen_keys[key] = canon
            deduped.append(r)
        rows_all = deduped
        # Rows without language/speaker cannot satisfy speaker minima and
        # must not dodge them: exclude when speaker_min > 0 (fail-closed by
        # exclusion, counted in the report).
        missing_dropped = 0
        if constraints["speaker_min_per_language"] > 0:
            kept = []
            for r in rows_all:
                if er.language_value(r) is None or er.speaker_value(r) is None:
                    missing_dropped += 1
                else:
                    kept.append(r)
            rows_all = kept
        in_paths = {str(Path(p).resolve()) for p in
                    list(args.candidates) + [args.config, args.vulnerability] + ([args.constraints] if args.constraints else [])}
        for out_path in (args.out_pool, args.out_report):
            if str(Path(out_path).resolve()) in in_paths:
                raise ValueError(f"output path {out_path} would overwrite an input file; refusing")
        cap, cap_sources, cfg_max = effective_pool_cap(constraints, config, er, len(rows_all))
        caps = sorted(vulnerability)
        hits_list, ctx_list = precompute_rows(rows_all, caps, ea)
        alloc = allocate(rows_all, hits_list, ctx_list, vulnerability, draws,
                         constraints["speaker_min_per_language"],
                         constraints["context_classes_min"], cap, er)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    feasible = alloc["feasible"]
    pool_written, pool_sha256 = False, None
    if feasible:
        pool_text = "".join(
            json.dumps(rows_all[i], ensure_ascii=False, sort_keys=True) + "\n"
            for i in sorted(alloc["selected_order"]))
        pool_sha256 = hashlib.sha256(pool_text.encode("utf-8")).hexdigest()
        _write_text(args.out_pool, pool_text)
        pool_written = True
    candidates_info = {
        "files": files_info,
        "rows_in_files": sum(f["rows_in_file"] for f in files_info),
        "rows_after_filter": len(rows_all),
        "duplicates_dropped": dup_dropped,
        "dropped_missing_language_or_speaker": missing_dropped,
        "skipped": {k: int(skipped_tot.get(k, 0)) for k in sorted(skipped_tot)},
    }
    report = build_report(
        feasible=feasible, deficits=alloc["deficits"], alloc=alloc,
        vulnerability=vulnerability, candidates_info=candidates_info, config=config,
        schedule=schedule, draws=draws, replay_langs=replay_langs, cfg_max=cfg_max,
        constraints=constraints, cap=cap, cap_sources=cap_sources,
        pool_written=pool_written, pool_sha256=pool_sha256,
        inputs={"candidates": [str(p) for p in args.candidates], "config": str(args.config),
                "vulnerability": str(args.vulnerability),
                "constraints": str(args.constraints) if args.constraints else None},
        er=er)
    _write_text(args.out_report, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    if feasible:
        print(f"feasible: wrote {args.out_pool} ({report['pool']['pool_rows']} rows) and {args.out_report}")
        return 0
    print(f"infeasible: wrote {args.out_report} with {len(alloc['deficits'])} deficit(s); no pool written",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
