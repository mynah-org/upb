You are an independent ML/scientific co-reviewer (Neon High). Read-only review. Do NOT edit files, run commands, access credentials, or grant GO. First line of your reply MUST confirm: the END OF INPUT marker line at the end of this bundle, and the number of embedded files. Classify measured facts vs hypotheses. End with a clear verdict per item.

CONTEXT: UPB is a project building one shared universal phonetic backbone (Pocket-TTS-derived, flow-matching) acquired incrementally across languages. This Mac-only window produced: (1) a capability-driven curriculum design (marginal-value terms T1-T7 + fail-closed gates, Pareto selection, adaptive loop), (2) a replay allocator implementation + synthetic scaling simulations, (3) a residual-content head screen for EOS (frozen-backbone probes on hidden states vs acoustic latents, elapsed-matched controls), (4) an independent review of a budget-guard dedup proposal (verdict APPROVE WITH CHANGES C1-C5, excerpted).

QUESTIONS:
Q1 Curriculum: is the T1-T7 decomposition falsifiable and auditable, or does it hide scalarization? Are the veto gates (measurer absent, zero-replay archetype) the right ones? Is the stopping/saturation rule sound? What would you change?
Q2 Allocator+sims: the sims claim sublinear pool growth (slope 0.380) under assumed minima/holder rates. Which assumptions are load-bearing? Where does the greedy phased allocation break on real pools (correlated traits, frame-share vs row-uniform mismatch)? What LAN measurement falsifies the scalability claim?
Q3 Residual head: elapsed-matched (t, Lsym) evaluation + Z-ceiling baseline. Remaining leakage paths (internal plan vs realized content, text-length shortcuts, speaker)? Is G2a PT->AR / G2b TF->free-run the right generalization structure? Any cheaper decisive control?
Q4 Budget C1-C5 (epoch key unified, confirmed/reserved/stale split with append-only corrections, future-snapshot fail-closed, stale-once-per-sidecar, negative-duration fail-closed): sound? Missing cases?

Embedded files follow. END OF INPUT marker is the last line.

===== experiments/prosody/replay_allocator.py  [FILE 1 of 5] =====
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
        out[cap] = {"vuln": float(vuln), "min_draws": float(min_draws),
                    "min_hits": min_hits, "source": source.strip()}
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


def precompute_rows(rows, caps, ea):
    """Per-row primary hits and context classes for the critical capabilities only."""
    cap_list = list(caps)
    hits_list, ctx_list = [], []
    for row in rows:
        hits = ea.scan_row(row, cap_list, {})
        per_row = {c: int(hits[c]) for c in cap_list if hits.get(c)}
        hits_list.append(per_row)
        if per_row:
            wk = row_word_keys(row, ea)
            ctx_list.append({c: context_class(row, c, ea, wk) for c in per_row})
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
            ctxs[c].add(ctx_list[i][c])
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
        ctx_needed = context_min if active else 0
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
    if context_min > 0 and (md > 0 or mh):
        total += max(0, context_min - len(ctx_set)) / context_min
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
                ctx2 = ctxs[c] | {ctx_list[i][c]}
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
                ctxs[c].add(ctx_list[i][c])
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
                    break
                _apply(best_idx, best_gain)
            if _shortfall_a() > 1e-12:
                break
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
        warnings.append("config records replay_stratified=true; this allocator models the "
                        "row-uniform law, so EXPECTED draws differ under stratified sampling")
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


===== experiments/r9/next/residual_head_screen.py  [FILE 2 of 5] =====
#!/usr/bin/env python3
"""Residual-content aux-head screen (EOS_TAXONOMY.md §4.1 + §4.3 amendment).

Tests H_readout on FROZEN free-run captures: does a remaining-content
signal exist in the child's free-run states beyond elapsed time and
acoustic-end cues?

Targets per frame (from oracle `end_frame_by_phone`, recognizer frames
converted to codec frames by //4, mirroring m3_complete_head.py):
  remaining      = #phones whose end codec frame >= t
  remaining_frac = remaining / Lsym      (Lsym = n_phones of the item)
  complete       = 1 if remaining == 0 else 0
Primary contrast (heads TRAINED on it, rem==1 frames excluded):
  complete (0-left) vs >=2-left.
Active-speech contrast (reported, not a gate): 1-2-left vs >=6-left
(both classes are pre-content-end, so post-speech silence is excluded
by construction).

Evaluation is ELAPSED-MATCHED per the §4.3 amendment: pairs only within
(t, Lsym_bin) strata, so a pure clock scores ~0.50. A t-only matched
AUC and the global AUC are reported as sensitivities.

Baselines on every table: clock f(t); clock f(t,Lsym) (static
text-expected-duration proxy, ridge on [t, Lsym, t/Lsym]); VAD-energy
proxy f(Z-energy, t, Lsym) if Z is present (else documented skip);
the raw EOS logit if traces carry it; Z-only ridge/MLP as the
acoustic-ceiling baseline (NOT H_readout confirmation — a plan head
must LIFT OVER the Z ceiling, §4.3.2); a shuffled-target ridge
negative. Genuine plan-readout candidates are the L12 / L20 /
L12+L20 / EOS-tap (z_pre_eos, the exact EOS-head input) heads.

Gates (pre-registered in EOS_TAXONOMY §4.1 as amended §4.3):
  G1 (‡ proposed): best plan head elapsed-matched AUC >= 0.80 with
     utterance-bootstrap lo95 >= 0.75 AND >= best baseline + 0.15
     (best baseline includes the Z ceiling).
  G2a: PT-fit -> AR free-run transfer, carried-arm matched AUC >= 0.75.
  G2b: TF-fit -> free-run, same threshold, DIAGNOSTIC ONLY.
A screen pass is not a serving/controller claim.

Split: speaker-disjoint BY CONSTRUCTION over ALL identity fields the
manifest carries (speaker AND prompt_speaker AND voice — the
m3_complete_head.py:207 gap was keying on speaker only), plus
normalized text when verifiable; disjointness is then re-verified and
recorded (`split_mode` in the output JSON). No hyperparameters are
tuned on the test speakers (fixed ridge lambda / MLP recipe); any
future tuning must be nested inside train speakers (§4.3.4).

Inputs (FREECAP layout, mirroring m3_complete_head.py loading):
  <freecap>/tf/probe/item_*.npz   (Z [steps,batch,d], L12/L20
                                   [steps,batch,d], z_pre_eos [steps,d],
                                   step tags *_steps when present)
  <freecap>/ev/eval_manifest.jsonl, <freecap>/ev/eos_traces.jsonl
  oracle JSON with rows[].nat_align.end_frame_by_phone
numpy only. Fails closed (SystemExit, clear cause) on missing
taps/labels/manifest/traces, count mismatches, or an unverifiable
split. This script reads captures only — it generates nothing.

usage:
  residual_head_screen.py --freecap PT_DIR --oracle ORACLE_PT.json \
      --out OUT.json [--freecap-ar AR_DIR --oracle-ar ORACLE_AR.json] \
      [--freecap-tf TF_DIR --oracle-tf ORACLE_TF.json] \
      [--seed 0] [--n-bootstrap 200] [--ridge-lam 10] \
      [--mlp-hidden 32] [--mlp-epochs 30]
  residual_head_screen.py --freecap PT_DIR --out CENSUS.json \
      --taps-census-only
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCHEMA = "upb-residual-head-screen/1"
IDENTITY_FIELDS = ("speaker", "prompt_speaker", "voice", "prompt_voice")
# canonical tap name -> keys in item["taps"] (loader maps the npz key
# z_pre_eos to canonical "EOS", the EOS-head input)
TAP_KEYS = {
    "Z": ("Z",),
    "L12": ("L12",),
    "L20": ("L20",),
    "L12+L20": ("L12", "L20"),
    "EOS": ("EOS",),
}
PLAN_TAPS = ("L12", "L20", "L12+L20", "EOS")
ALL_TAPS = ("Z", "L12", "L20", "L12+L20", "EOS")
G1_AUC_MIN, G1_LO95_MIN, G1_MARGIN = 0.80, 0.75, 0.15
G2_AUC_MIN = 0.75
CODEC_DIV = 4  # recognizer 50 Hz frames -> codec 12.5 fps (m3_complete_head)


def fail(msg):
    raise SystemExit(f"residual_head_screen: FAIL-CLOSED: {msg}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- AUC --
def auc_q(pos, neg):
    """Rank AUC with tie-averaged ranks (sibling form)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    rs = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            rs[i:j + 1] = rs[i:j + 1].mean()
        i = j + 1
    ranks[order] = rs
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _finite(scores, mask):
    s = np.asarray(scores, dtype=np.float64)[mask]
    return s[np.isfinite(s)]


def global_auc(scores, pos_mask, neg_mask):
    return auc_q(_finite(scores, pos_mask), _finite(scores, neg_mask))


def group_frames(pos_mask, neg_mask, strata):
    """Frame-index groups sharing a stratum key (pos|neg frames only)."""
    groups = defaultdict(list)
    idx = np.where(np.asarray(pos_mask) | np.asarray(neg_mask))[0]
    for i in idx:
        groups[strata[i]].append(int(i))
    return [np.asarray(v, dtype=np.int64) for v in groups.values()]


def matched_auc(scores, pos_mask, groups):
    """Pair-weighted mean of within-stratum AUCs.

    A pair contributes only inside its stratum, so a score that is a
    pure function of the stratum variables (e.g. a clock inside
    (t, Lsym) strata) scores 0.50 by construction.
    Returns (auc|None, n_pairs, n_strata_used, n_pos_used, n_neg_used).
    """
    scores = np.asarray(scores, dtype=np.float64)
    aucs, wts, n_pairs, n_pos, n_neg, used = [], [], 0, 0, 0, 0
    for idx in groups:
        p = idx[pos_mask[idx]]
        n = idx[~pos_mask[idx]]
        ps = scores[p][np.isfinite(scores[p])]
        ns = scores[n][np.isfinite(scores[n])]
        if not len(ps) or not len(ns):
            continue
        a = auc_q(ps, ns)
        if a is None:
            continue
        aucs.append(a)
        w = len(ps) * len(ns)
        wts.append(w)
        n_pairs += int(w)
        n_pos += len(ps)
        n_neg += len(ns)
        used += 1
    if not aucs:
        return None, 0, 0, 0, 0
    return float(np.average(aucs, weights=wts)), n_pairs, used, n_pos, n_neg


# -------------------------------------------------------------- models --
class Ridge:
    """Standardized ridge regression to a 0/1 (or fraction) target."""

    def __init__(self, lam=10.0):
        self.lam = float(lam)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = X.mean(0)
        sd = X.std(0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Xn = (X - self.mu_) / self.sd_
        self.ym_ = float(y.mean())
        d = X.shape[1]
        A = Xn.T @ Xn + self.lam * np.eye(d)
        b = Xn.T @ (y - self.ym_)
        try:
            self.w_ = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            self.w_ = np.linalg.lstsq(A, b, rcond=None)[0]
        return self

    def predict(self, X):
        Xn = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        return self.ym_ + Xn @ self.w_


class NumpyMLP:
    """Small 1-hidden-layer MLP, numpy minibatch Adam, fixed seed."""

    def __init__(self, hidden=32, epochs=30, lr=1e-3, batch=512,
                 weight_decay=1e-4, seed=0):
        self.hidden, self.epochs, self.lr = int(hidden), int(epochs), float(lr)
        self.batch, self.wd, self.seed = int(batch), float(weight_decay), int(seed)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_ = np.where(self.sd_ > 1e-12, self.sd_, 1.0)
        Xn = np.clip((X - self.mu_) / self.sd_, -10, 10).astype(np.float32)
        yt = y.astype(np.float32)
        rng = np.random.default_rng(self.seed)
        din = Xn.shape[1]
        p = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        params = {
            "W1": (rng.normal(0, np.sqrt(2.0 / din), (din, self.hidden))
                   .astype(np.float32)),
            "b1": np.zeros(self.hidden, dtype=np.float32),
            "W2": (rng.normal(0, np.sqrt(2.0 / self.hidden),
                              (self.hidden, 1)).astype(np.float32)),
            "b2": np.array([np.log(p / (1 - p))], dtype=np.float32),
        }
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        n = len(Xn)
        for _ep in range(self.epochs):
            perm = rng.permutation(n)
            for s0 in range(0, n, self.batch):
                idx = perm[s0:s0 + self.batch]
                xb, yb = Xn[idx], yt[idx]
                h_pre = xb @ params["W1"] + params["b1"]
                h = np.maximum(h_pre, 0)
                out = (h @ params["W2"] + params["b2"]).ravel()
                err = out - yb
                g_out = (2.0 / len(idx)) * err[:, None].astype(np.float32)
                grads = {
                    "W2": h.T @ g_out + self.wd * params["W2"],
                    "b2": g_out.sum(0),
                    "W1": None, "b1": None,
                }
                gh = (g_out @ params["W2"].T) * (h_pre > 0)
                grads["W1"] = xb.T @ gh + self.wd * params["W1"]
                grads["b1"] = gh.sum(0)
                step += 1
                for k in params:
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                    mh = m[k] / (1 - 0.9 ** step)
                    vh = v[k] / (1 - 0.999 ** step)
                    params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        self.params_ = params
        return self

    def predict(self, X):
        Xn = np.clip((np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_,
                     -10, 10).astype(np.float32)
        h = np.maximum(Xn @ self.params_["W1"] + self.params_["b1"], 0)
        return (h @ self.params_["W2"] + self.params_["b2"]).ravel().astype(np.float64)


# --------------------------------------------------------------- panel --
def load_panel(freecap_dir, oracle_path, label):
    """Load one FREECAP-style panel (mirrors m3_complete_head.py order:
    sorted tf/probe/item_*.npz zipped positionally with
    ev/eos_traces.jsonl rows, manifest keyed by filename, oracle rows
    keyed by filename). Step-tagged taps are intersected on their
    *_steps tags (freecap_eval.load_free form); untagged taps fall
    back to positional truncation. Counts must match exactly.
    """
    freecap_dir, oracle_path = str(freecap_dir), str(oracle_path)
    man_p = os.path.join(freecap_dir, "ev", "eval_manifest.jsonl")
    tr_p = os.path.join(freecap_dir, "ev", "eos_traces.jsonl")
    if not os.path.isfile(man_p):
        fail(f"[{label}] manifest missing: {man_p}")
    if not os.path.isfile(tr_p):
        fail(f"[{label}] eos_traces missing (npz->filename map): {tr_p}")
    if not os.path.isfile(oracle_path):
        fail(f"[{label}] oracle JSON missing: {oracle_path}")
    man = {}
    for line in open(man_p):
        if line.strip():
            r = json.loads(line)
            if r.get("filename"):
                man[r["filename"]] = r
    traces = [json.loads(l) for l in open(tr_p) if l.strip()]
    npzs = sorted(glob.glob(os.path.join(freecap_dir, "tf", "probe", "item_*.npz")))
    if not npzs:
        fail(f"[{label}] no captures: {freecap_dir}/tf/probe/item_*.npz")
    if len(npzs) != len(traces):
        fail(f"[{label}] npz/traces count mismatch: {len(npzs)} npz vs "
             f"{len(traces)} trace rows (alignment unverifiable)")
    oracle = json.load(open(oracle_path))
    orows = oracle["rows"] if isinstance(oracle, dict) else oracle
    if not isinstance(orows, list) or not orows:
        fail(f"[{label}] oracle JSON has no rows list: {oracle_path}")
    orow = {r["filename"]: r for r in orows if r.get("filename")}

    items, excluded = [], []
    census_keys, census_shapes = Counter(), {}
    eos_len_mismatch = 0
    for i, p in enumerate(npzs):
        fn = traces[i].get("filename")
        dz = np.load(p)
        for k in dz.files:
            census_keys[k] += 1
            census_shapes.setdefault(k, list(dz[k].shape))
        if fn is None:
            excluded.append({"npz": os.path.basename(p), "reason": "trace row has no filename"})
            continue
        row = man.get(fn)
        if row is None:
            excluded.append({"filename": fn, "reason": "not in eval_manifest"})
            continue
        o = orow.get(fn)
        if o is None:
            excluded.append({"filename": fn, "reason": "not in oracle JSON"})
            continue
        align = o.get("nat_align") or {}
        ends_raw = align.get("end_frame_by_phone") or o.get("end_frame_by_phone") or {}
        if not ends_raw:
            excluded.append({"filename": fn, "reason": "no end_frame_by_phone in oracle row"})
            continue
        try:
            ends_rec = {int(k): int(v) for k, v in ends_raw.items()}
        except (TypeError, ValueError):
            excluded.append({"filename": fn, "reason": "end_frame_by_phone not int->int"})
            continue
        # common capture steps across present taps
        step_sets = {}
        for key in ("z_pre_eos", "Z", "L12", "L20"):
            sk = "z_steps" if key == "z_pre_eos" else f"{key}_steps"
            if key in dz.files and sk in dz.files:
                step_sets[key] = [int(s) for s in dz[sk]]
        present_keys = [k for k in ("z_pre_eos", "Z", "L12", "L20")
                        if k in dz.files]
        mixed_steps = bool(step_sets) and any(
            (("z_steps" if k == "z_pre_eos" else f"{k}_steps") not in dz.files)
            for k in present_keys)
        if mixed_steps:
            excluded.append({"filename": fn,
                             "reason": "mixed step-tagged/untagged taps; "
                                       "positional alignment unverifiable"})
            continue
        if step_sets:
            common = set.intersection(*[set(v) for v in step_sets.values()])
            common = sorted(common)
            if not common:
                excluded.append({"filename": fn, "reason": "no common capture steps across taps"})
                continue
        else:
            lens = [len(dz[k]) for k in ("z_pre_eos", "Z", "L12", "L20") if k in dz.files]
            if not lens:
                excluded.append({"filename": fn, "reason": "npz has none of Z/z_pre_eos/L12/L20"})
                continue
            common = list(range(min(lens)))
        T = len(common)
        if T < 4:
            excluded.append({"filename": fn, "reason": f"only {T} common frames"})
            continue
        taps = {}
        for canon, npz_key in (("Z", "Z"), ("L12", "L12"), ("L20", "L20"),
                               ("EOS", "z_pre_eos")):
            if npz_key not in dz.files:
                continue
            if npz_key in step_sets:
                pos = {s: j for j, s in enumerate(step_sets[npz_key])}
                rows = [pos[s] for s in common]
            else:
                rows = common
            arr = dz[npz_key]
            sel = arr[rows].astype(np.float32)
            if sel.ndim == 3:
                sel = sel[:, 0, :]
            elif sel.ndim != 2:
                fail(f"[{label}] {fn} tap {npz_key} ndim {sel.ndim} shape {arr.shape}")
            taps[canon] = sel
        if not taps:
            excluded.append({"filename": fn, "reason": "no usable taps after step intersection"})
            continue
        # targets from oracle alignment spans
        ends_codec = np.array(sorted(int(v) // CODEC_DIV for v in ends_rec.values()),
                              dtype=np.int64)
        t_arr = np.arange(T, dtype=np.int64)
        remaining = (len(ends_codec)
                     - np.searchsorted(ends_codec, t_arr, side="left")).astype(np.int64)
        lsym = int(align.get("n_phones") or len(ends_rec))
        lsym = max(lsym, len(ends_rec))
        if align.get("reached_idx") is not None and lsym:
            coverage = (int(align["reached_idx"]) + 1) / lsym
        else:
            coverage = len(ends_rec) / lsym if lsym else 0.0
        eos_raw = traces[i].get("eos")
        eos = None
        if isinstance(eos_raw, list) and eos_raw:
            eos = np.full(T, np.nan, dtype=np.float64)
            m = min(T, len(eos_raw))
            eos[:m] = np.asarray(eos_raw[:m], dtype=np.float64)
            if len(eos_raw) != T:
                eos_len_mismatch += 1
        spk = {f: (str(row[f]) if row.get(f) not in (None, "") else None)
               for f in IDENTITY_FIELDS}
        text = " ".join(str(row.get("text") or row.get("ipa") or "").split()).lower()
        items.append({
            "filename": fn, "speaker_fields": spk, "text": text,
            "taps": taps, "eos": eos, "remaining": remaining,
            "frac": remaining / max(lsym, 1), "lsym": lsym,
            "coverage": float(coverage), "T": T, "t": t_arr,
        })
    if not items:
        fail(f"[{label}] zero usable items (excluded={len(excluded)}); "
             f"first exclusions: {excluded[:3]}")
    panel = {
        "label": label, "dir": freecap_dir, "oracle": oracle_path,
        "items": items, "excluded": excluded,
        "n_npz": len(npzs), "n_traces": len(traces),
        "npz_key_counts": dict(census_keys), "npz_example_shapes": census_shapes,
        "eos_len_mismatch_items": eos_len_mismatch,
        "hashes": {"oracle": sha256_file(oracle_path), "manifest": sha256_file(man_p),
                   "traces": sha256_file(tr_p)},
    }
    return panel


def panel_tap_census(panel):
    """Universal taps (present in every item) and per-tap item counts."""
    counts = Counter()
    for it in panel["items"]:
        for tap in ALL_TAPS:
            if all(k in it["taps"] for k in TAP_KEYS[tap]):
                counts[tap] += 1
    n = len(panel["items"])
    return {
        "n_items": n,
        "item_counts": {tap: int(counts.get(tap, 0)) for tap in ALL_TAPS},
        "universal": [tap for tap in ALL_TAPS if counts.get(tap, 0) == n],
        "npz_key_counts": panel["npz_key_counts"],
        "npz_example_shapes": panel["npz_example_shapes"],
    }


# ---------------------------------------------------------------- split --
def build_disjoint_split(items, allow_weak=False):
    """Deterministic speaker+text component split.

    Union-find over items sharing ANY present identity-field value
    (speaker, prompt_speaker, voice, prompt_voice) or the same
    normalized text (when text is verifiable). Whole components go
    to one side, greedily balancing item counts. Disjointness on
    every field is re-verified before returning.
    """
    n = len(items)
    fields = [f for f in IDENTITY_FIELDS
              if any(it["speaker_fields"].get(f) for it in items)]
    n_text = sum(1 for it in items if it["text"])
    text_verifiable = n_text >= max(2, n // 2)
    if not fields and not allow_weak:
        fail("manifest carries no speaker/prompt_speaker/voice field on any "
             "item; speaker-disjoint split unverifiable (refusing — pass "
             "--allow-weak-split only for a knowingly weaker item split)")
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    def union_by(keyfn):
        seen = {}
        for i, it in enumerate(items):
            k = keyfn(it)
            if k is None:
                continue
            if k in seen:
                union(seen[k], i)
            else:
                seen[k] = i

    for f in fields:
        union_by(lambda it, f=f: it["speaker_fields"].get(f))
    if text_verifiable:
        union_by(lambda it: it["text"] or None)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    comp_list = sorted(comps.values(),
                       key=lambda idxs: (-len(idxs), items[idxs[0]]["filename"]))
    train_idx, test_idx = [], []
    for idxs in comp_list:
        if len(train_idx) <= len(test_idx):
            train_idx.extend(idxs)
        else:
            test_idx.extend(idxs)
    if len(train_idx) < 2 or len(test_idx) < 2:
        fail(f"split degenerate: train={len(train_idx)} test={len(test_idx)} "
             f"items from {len(comp_list)} component(s)")
    def values(idxs, f):
        return {items[i]["speaker_fields"].get(f) for i in idxs} - {None}
    for f in fields:
        overlap = values(train_idx, f) & values(test_idx, f)
        if overlap:
            fail(f"split NOT {f}-disjoint despite construction: {sorted(overlap)[:5]}")
    tr_texts = {items[i]["text"] for i in train_idx if items[i]["text"]}
    te_texts = {items[i]["text"] for i in test_idx if items[i]["text"]}
    text_overlap = sorted(tr_texts & te_texts)
    train_items = [items[i] for i in sorted(train_idx)]
    test_items = [items[i] for i in sorted(test_idx)]
    if fields:
        mode = ("component-disjoint on " + "+".join(fields)
                + ("+text" if text_verifiable else " (text unverifiable)")
                + f"; n_components={len(comp_list)}")
    else:
        mode = ("WEAK item split (no identity fields; --allow-weak-split); "
                "speaker-disjointness NOT claimed")
    info = {
        "split_mode": mode,
        "identity_fields": fields,
        "text_verifiable": bool(text_verifiable),
        "text_disjoint": (not text_overlap) if text_verifiable else None,
        "text_overlap_n": len(text_overlap),
        "text_overlap_examples": text_overlap[:10],
        "n_components": len(comp_list),
        "train_items": len(train_items), "test_items": len(test_items),
        "train_frames": int(sum(it["T"] for it in train_items)),
        "test_frames": int(sum(it["T"] for it in test_items)),
        "train_values": {f: sorted(values(train_idx, f)) for f in fields},
        "test_values": {f: sorted(values(test_idx, f)) for f in fields},
    }
    return train_items, test_items, info


# -------------------------------------------------------------- stacking --
def tap_matrix(items, tap):
    parts = []
    for it in items:
        parts.append(np.concatenate([it["taps"][k] for k in TAP_KEYS[tap]], axis=1))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0))


def stack_frames(items):
    """Per-frame arrays concatenated in item order (must match tap_matrix)."""
    def cat(key):
        return np.concatenate([it[key] for it in items]) if items else np.zeros(0)
    rem = cat("remaining").astype(np.int64)
    t = cat("t").astype(np.int64)
    lsym = np.concatenate([np.full(it["T"], it["lsym"], dtype=np.int64)
                           for it in items]) if items else np.zeros(0, dtype=np.int64)
    item_local = np.concatenate([np.full(it["T"], j, dtype=np.int64)
                                 for j, it in enumerate(items)]) \
        if items else np.zeros(0, dtype=np.int64)
    cov = np.concatenate([np.full(it["T"], it["coverage"]) for it in items]) \
        if items else np.zeros(0)
    return {"rem": rem, "frac": cat("frac"), "t": t, "lsym": lsym,
            "item": item_local, "coverage": cov}


def lsym_bins(items):
    """Item index -> Lsym bin. Exact values if <=5 distinct, else
    quantile bins over items (edges from Lsym only, no labels)."""
    vals = np.array([it["lsym"] for it in items], dtype=np.float64)
    uniq = sorted(set(vals.tolist()))
    if len(uniq) <= 5:
        edges = uniq
        return {j: uniq.index(v) for j, v in enumerate(vals)}, \
            {"mode": "exact_lsym", "values": [int(u) for u in uniq]}
    qs = np.unique(np.quantile(vals, [0.2, 0.4, 0.6, 0.8]))
    edges = [float(q) for q in qs]
    assign = {}
    for j, v in enumerate(vals):
        assign[j] = int(np.sum(v > np.asarray(edges))) if edges else 0
    return assign, {"mode": "quantile5", "inner_edges": edges}


def add_bin_frame(data, items):
    assign, info = lsym_bins(items)
    data = dict(data)
    data["bin"] = np.array([assign[int(i)] for i in data["item"]], dtype=np.int64)
    return data, info


# ------------------------------------------------------------------ fit --
def arm_seed(cfg_seed, tap, kind):
    return int(cfg_seed * 1000003 + zlib.crc32(f"{tap}|{kind}".encode()) % 100000)


def fit_head(items, tap, kind, cfg, target="binary", shuffle_rng=None):
    """Fit one head on `items`. Returns (model, dim) or (None, reason)."""
    X = tap_matrix(items, tap)
    if X.shape[0] == 0 or X.shape[1] == 0:
        return None, f"tap {tap} absent/empty"
    data = stack_frames(items)
    if target == "binary":
        keep = data["rem"] != 1  # primary contrast excludes rem==1
        y = (data["rem"][keep] == 0).astype(np.float64)
        Xk = X[keep]
        if len(set(y.tolist())) < 2:
            return None, "binary target single-class on train frames"
    else:
        keep = np.ones(len(data["rem"]), dtype=bool)
        y = data["frac"].astype(np.float64)
        Xk = X
    if shuffle_rng is not None:
        y = y[shuffle_rng.permutation(len(y))]
    if kind == "ridge":
        model = Ridge(lam=cfg["ridge_lam"]).fit(Xk, y)
    elif kind == "mlp":
        model = NumpyMLP(hidden=cfg["mlp_hidden"], epochs=cfg["mlp_epochs"],
                         seed=arm_seed(cfg["seed"], tap, kind)).fit(Xk, y)
    else:
        fail(f"unknown head kind {kind!r}")
    return model, int(X.shape[1])


def predict_items(model, items, tap):
    return model.predict(tap_matrix(items, tap))


# ------------------------------------------------------------ evaluation --
def _contrast_masks(data):
    rem = data["rem"]
    return {
        "primary_0_vs_ge2": (rem == 0, rem >= 2),
        "active_1to2_vs_ge6": ((rem >= 1) & (rem <= 2), rem >= 6),
    }


def evaluate_scores(scores_by_arm, data, frame_idx=None):
    """Per-arm global/matched AUCs for both contrasts.

    `data` columns are already restricted to the evaluated frames when
    frame_idx is given (bootstrap resamples pass restricted arrays and
    restricted scores directly, frame_idx unused there).
    """
    rem, t, binn = data["rem"], data["t"], data["bin"]
    strata_tl = list(zip(t.tolist(), binn.tolist()))
    strata_t = t.tolist()
    out = {}
    for arm, scores in scores_by_arm.items():
        entry = {}
        for cname, (pos, neg) in _contrast_masks(data).items():
            g_tl_m = matched_auc(scores, pos, group_frames(pos, neg, strata_tl))
            g_t_m = matched_auc(scores, pos, group_frames(pos, neg, strata_t))
            entry[cname] = {
                "auc_global": global_auc(scores, pos, neg),
                "auc_matched_t_lsym": g_tl_m[0],
                "matched_t_lsym_n_pairs": g_tl_m[1],
                "matched_t_lsym_n_strata": g_tl_m[2],
                "matched_t_lsym_n_pos": g_tl_m[3],
                "matched_t_lsym_n_neg": g_tl_m[4],
                "auc_matched_t_only": g_t_m[0],
                "matched_t_only_n_pairs": g_t_m[1],
                "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            }
        out[arm] = entry
    return out


def bootstrap_cis(scores_by_arm, data, items, cfg):
    """Utterance-level (item cluster) bootstrap CIs over test items."""
    n_boot = int(cfg["n_bootstrap"])
    result = {arm: {"primary_0_vs_ge2": {}, "active_1to2_vs_ge6": {}}
              for arm in scores_by_arm}
    if n_boot <= 0:
        return result
    rng = np.random.default_rng(int(cfg["seed"]) + 777)
    by_item = [np.where(data["item"] == j)[0] for j in range(len(items))]
    samples = {arm: {"primary_0_vs_ge2": {"auc_matched_t_lsym": [],
                                          "auc_global": []},
                     "active_1to2_vs_ge6": {"auc_matched_t_lsym": []}}
               for arm in scores_by_arm}
    keys = ["rem", "frac", "t", "lsym", "item", "coverage", "bin"]
    for _ in range(n_boot):
        draws = rng.integers(0, len(items), len(items))
        fidx = np.concatenate([by_item[d] for d in draws])
        sub = {k: data[k][fidx] for k in keys}
        sub_scores = {a: s[fidx] for a, s in scores_by_arm.items()}
        ev = evaluate_scores(sub_scores, sub)
        for arm in scores_by_arm:
            samples[arm]["primary_0_vs_ge2"]["auc_matched_t_lsym"].append(
                ev[arm]["primary_0_vs_ge2"]["auc_matched_t_lsym"])
            samples[arm]["primary_0_vs_ge2"]["auc_global"].append(
                ev[arm]["primary_0_vs_ge2"]["auc_global"])
            samples[arm]["active_1to2_vs_ge6"]["auc_matched_t_lsym"].append(
                ev[arm]["active_1to2_vs_ge6"]["auc_matched_t_lsym"])
    for arm in scores_by_arm:
        for cname, metrics in samples[arm].items():
            for metric, vals in metrics.items():
                good = [v for v in vals if v is not None]
                if good:
                    result[arm][cname][metric + "_ci95"] = [
                        float(np.quantile(good, 0.025)),
                        float(np.quantile(good, 0.975))]
                    result[arm][cname][metric + "_lo95"] = float(
                        np.quantile(good, 0.025))
                else:
                    result[arm][cname][metric + "_ci95"] = [None, None]
                    result[arm][cname][metric + "_lo95"] = None
    return result


def clock_features(data):
    t = data["t"].astype(np.float64)
    lsym = np.maximum(data["lsym"].astype(np.float64), 1.0)
    return np.column_stack([t, lsym, t / lsym])


def z_energy(items):
    """Per-frame ||Z_t|| (conditional row already taken at load)."""
    if not items or "Z" not in items[0]["taps"]:
        return None
    return np.concatenate([np.linalg.norm(it["taps"]["Z"].astype(np.float64),
                                           axis=1) for it in items])


def fit_baselines(train_items, test_items, cfg, z_available):
    """Clock / VAD fitted baselines + raw scores on test items.
    Returns (scores_by_arm, dims_by_arm, skipped_reasons)."""
    scores, dims, skipped = {}, {}, {}
    tr, te = stack_frames(train_items), None
    # clock f(t) raw
    te_data = stack_frames(test_items)
    scores["clock_t_raw"] = te_data["t"].astype(np.float64)
    dims["clock_t_raw"] = 1
    ytr = (tr["rem"][tr["rem"] != 1] == 0).astype(np.float64)
    m = Ridge(lam=cfg["ridge_lam"]).fit(
        clock_features(tr)[tr["rem"] != 1], ytr)
    scores["clock_t_lsym"] = m.predict(clock_features(te_data))
    dims["clock_t_lsym"] = 3
    if z_available:
        etr = z_energy(train_items)
        vad_tr = np.column_stack([etr, tr["t"], tr["lsym"]])
        mv = Ridge(lam=cfg["ridge_lam"]).fit(vad_tr[tr["rem"] != 1], ytr)
        vad_te = np.column_stack([z_energy(test_items), te_data["t"],
                                  te_data["lsym"]])
        scores["vad_energy_clock"] = mv.predict(vad_te)
        dims["vad_energy_clock"] = 3
    else:
        skipped["vad_energy_clock"] = "Z absent; no energy proxy computable from npz"
    if test_items and all(it["eos"] is not None for it in test_items):
        scores["eos_logit_raw"] = np.concatenate([it["eos"] for it in test_items])
        dims["eos_logit_raw"] = 1
    else:
        skipped["eos_logit_raw"] = ("eos traces missing/short on >=1 test item; "
                                    "see panel eos_len_mismatch_items")
    return scores, dims, skipped


def universal_taps(items):
    out = []
    for tap in ALL_TAPS:
        if items and all(all(k in it["taps"] for k in TAP_KEYS[tap])
                         for it in items):
            out.append(tap)
    return out


def fit_all_heads(train_items, taps, cfg):
    models, skipped = {}, {}
    for tap in taps:
        for kind in ("ridge", "mlp"):
            arm = f"{tap}|{kind}"
            model, info = fit_head(train_items, tap, kind, cfg)
            if model is None:
                skipped[arm] = info
            else:
                models[arm] = (model, tap, info)
    return models, skipped


def score_all_heads(models, test_items):
    scores, dims = {}, {}
    for arm, (model, tap, dim) in models.items():
        scores[arm] = predict_items(model, test_items, tap)
        dims[arm] = dim
    return scores, dims


def evaluate_panel(train_items, test_items, cfg, taps,
                   extra_baselines=True, shuffle_tap=None):
    """Fit on train_items, evaluate on test_items. Returns block dict."""
    models, skipped = fit_all_heads(train_items, taps, cfg)
    if not models:
        fail(f"no head could be fitted on taps={taps}: {skipped}")
    scores, dims = score_all_heads(models, test_items)
    if extra_baselines:
        bscores, bdims, bskip = fit_baselines(
            train_items, test_items, cfg, z_available=("Z" in taps))
        scores.update(bscores)
        dims.update(bdims)
        skipped.update(bskip)
    if shuffle_tap is not None and shuffle_tap in taps:
        rng = np.random.default_rng(int(cfg["seed"]) + 999)
        smodel, sdim = fit_head(train_items, shuffle_tap, "ridge", cfg,
                                shuffle_rng=rng)
        if smodel is not None:
            arm = f"shuffled|{shuffle_tap}|ridge"
            scores[arm] = predict_items(smodel, test_items, shuffle_tap)
            dims[arm] = sdim
    data_raw = stack_frames(test_items)
    data, bin_info = add_bin_frame(data_raw, test_items)
    metrics = evaluate_scores(scores, data)
    cis = bootstrap_cis(scores, data, test_items, cfg)
    for arm in metrics:
        for cname in metrics[arm]:
            metrics[arm][cname].update(cis.get(arm, {}).get(cname, {}))
        metrics[arm]["dim"] = dims.get(arm)
        metrics[arm]["kind"] = ("baseline" if arm in (
            "clock_t_raw", "clock_t_lsym", "vad_energy_clock", "eos_logit_raw")
            or arm.startswith("Z|") or arm.startswith("shuffled|")
            else "plan_head")
    return {"arms": metrics, "scores": scores, "data": data,
            "bin_info": bin_info, "skipped": skipped, "models": models}


def best_arm(block, tap_pred, contrast="primary_0_vs_ge2",
             metric="auc_matched_t_lsym"):
    best, best_val = None, None
    for arm, entry in block["arms"].items():
        tap = arm.split("|")[0]
        if not tap_pred(tap, arm):
            continue
        v = entry[contrast].get(metric)
        if v is not None and (best_val is None or v > best_val):
            best, best_val = arm, v
    return best, best_val


def regression_block(train_items, test_items, taps, cfg):
    out = {}
    data_raw = stack_frames(test_items)
    data, _ = add_bin_frame(data_raw, test_items)
    for tap in taps:
        model, dim = fit_head(train_items, tap, "ridge", cfg, target="frac")
        if model is None:
            out[tap] = {"skipped": dim}
            continue
        pred = predict_items(model, test_items, tap)
        y = data["frac"]
        r = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 0 and y.std() > 0 else None
        ev = evaluate_scores({f"{tap}|frac_ridge": -pred}, data)
        out[tap] = {
            "dim": dim, "pearson_r_pred_vs_remaining_frac": r,
            "mae": float(np.mean(np.abs(pred - y))),
            "neg_pred_primary": ev[f"{tap}|frac_ridge"]["primary_0_vs_ge2"],
        }
    return out


def coverage_sensitivity(block, best_plan_arm, best_base_arm):
    """Recompute primary metrics on coverage==1.0 test items only."""
    data, scores = block["data"], block["scores"]
    keep = data["coverage"] >= 0.999
    n_items = len(set(data["item"][keep].tolist())) if keep.any() else 0
    arms = [a for a in (best_plan_arm, best_base_arm) if a]
    if not arms or n_items < 2 or not keep.any():
        return {"note": "insufficient coverage-complete test items",
                "n_items": int(n_items)}
    sub = {k: v[keep] for k, v in data.items()}
    sub_scores = {a: scores[a][keep] for a in arms}
    ev = evaluate_scores(sub_scores, sub)
    return {"n_items": int(n_items), "n_frames": int(keep.sum()),
            "arms": {a: ev[a]["primary_0_vs_ge2"] for a in arms}}


def gate_g1(primary_block):
    plan_arm, plan_auc = best_arm(
        primary_block, lambda tap, arm: tap in PLAN_TAPS)
    def is_baseline(tap, arm):
        return arm in ("clock_t_raw", "clock_t_lsym", "vad_energy_clock",
                       "eos_logit_raw") or tap == "Z"
    base_arm, base_auc = best_arm(primary_block, is_baseline)
    reasons = []
    if plan_arm is None:
        reasons.append("no plan head (L12/L20/L12+L20/EOS) produced a matched AUC")
        return {"status": "FAIL", "pass": False, "best_plan_arm": None,
                "best_plan_auc_matched": None, "best_plan_lo95": None,
                "best_baseline_arm": base_arm, "best_baseline_auc_matched": base_auc,
                "margin_over_best_baseline": None, "reasons": reasons}
    entry = primary_block["arms"][plan_arm]["primary_0_vs_ge2"]
    lo = entry.get("auc_matched_t_lsym_lo95")
    margin = (plan_auc - base_auc) if (plan_auc is not None and base_auc is not None) else None
    if plan_auc is None or plan_auc < G1_AUC_MIN:
        reasons.append(f"best plan matched AUC {plan_auc} < {G1_AUC_MIN}")
    if lo is None or lo < G1_LO95_MIN:
        reasons.append(f"utterance-bootstrap lo95 {lo} < {G1_LO95_MIN} (or unavailable)")
    if margin is None or margin < G1_MARGIN:
        reasons.append(f"margin over best baseline {margin} < {G1_MARGIN} "
                       f"(best baseline {base_arm}={base_auc})")
    passed = not reasons
    if not passed and plan_auc is not None and base_auc is not None \
            and plan_auc <= base_auc + 0.03:
        reasons.append("FALSIFIER: best plan head <= best baseline + 0.03 — "
                       "H_readout dead for the tested taps/forms (do not "
                       "escalate readout capacity post-hoc)")
    return {"status": "PASS" if passed else "FAIL", "pass": bool(passed),
            "best_plan_arm": plan_arm,
            "best_plan_auc_matched": plan_auc, "best_plan_lo95": lo,
            "best_plan_ci95": entry.get("auc_matched_t_lsym_ci95"),
            "best_baseline_arm": base_arm,
            "best_baseline_auc_matched": base_auc,
            "margin_over_best_baseline": margin, "reasons": reasons}


def transfer_gate(block, carried_arm, label):
    if block is None:
        return {"status": "NOT_TESTED", "pass": None, "carried_arm": carried_arm,
                "reasons": [f"{label} panel not provided"]}
    entry = block["arms"].get(carried_arm) if carried_arm else None
    if entry is None:
        return {"status": "NOT_TESTED", "pass": None, "carried_arm": carried_arm,
                "carried_auc_matched": None,
                "reasons": [f"carried arm {carried_arm!r} unavailable on "
                            f"{label} panel (tap absent or fit failed); "
                            f"skipped={block['skipped']}"]}
    auc = entry["primary_0_vs_ge2"]["auc_matched_t_lsym"]
    passed = auc is not None and auc >= G2_AUC_MIN
    return {"status": "PASS" if passed else "FAIL", "pass": bool(passed),
            "carried_arm": carried_arm, "carried_auc_matched": auc,
            "carried_lo95": entry["primary_0_vs_ge2"].get(
                "auc_matched_t_lsym_lo95"),
            "reasons": [] if passed else
            [f"carried-arm {label} matched AUC {auc} < {G2_AUC_MIN}"]}


# ------------------------------------------------------------------ main --
def taps_census_only(freecap_dir, label):
    npzs = sorted(glob.glob(os.path.join(str(freecap_dir), "tf", "probe",
                                         "item_*.npz")))
    if not npzs:
        fail(f"[{label}] no captures: {freecap_dir}/tf/probe/item_*.npz")
    counts, shapes = Counter(), {}
    for p in npzs:
        dz = np.load(p)
        for k in dz.files:
            counts[k] += 1
            shapes.setdefault(k, list(dz[k].shape))
    return {"dir": str(freecap_dir), "n_npz": len(npzs),
            "key_counts": dict(counts), "example_shapes_first_seen": shapes,
            "has_Z": counts.get("Z", 0) == len(npzs),
            "has_L12": counts.get("L12", 0) == len(npzs),
            "has_L20": counts.get("L20", 0) == len(npzs),
            "has_z_pre_eos": counts.get("z_pre_eos", 0) == len(npzs)}


def panel_summary(panel):
    census = panel_tap_census(panel)
    return {
        "label": panel["label"], "dir": panel["dir"],
        "oracle": panel["oracle"], "hashes": panel["hashes"],
        "n_npz": panel["n_npz"], "n_traces": panel["n_traces"],
        "n_usable_items": len(panel["items"]),
        "n_frames_total": int(sum(it["T"] for it in panel["items"])),
        "n_excluded": len(panel["excluded"]),
        "excluded_examples": panel["excluded"][:20],
        "eos_len_mismatch_items": panel["eos_len_mismatch_items"],
        "tap_census": census,
        "coverage_counts": {
            "coverage_ge_0.999": int(sum(1 for it in panel["items"]
                                         if it["coverage"] >= 0.999)),
            "coverage_lt_0.999": int(sum(1 for it in panel["items"]
                                         if it["coverage"] < 0.999)),
        },
    }


def strip_block(block):
    """JSON-safe copy of an evaluation block (drop scores/models/data)."""
    if block is None:
        return None
    return {"arms": block["arms"], "bin_info": block["bin_info"],
            "skipped": block["skipped"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--freecap", required=True, help="primary FREECAP-style dir")
    ap.add_argument("--oracle", help="oracle JSON (required unless --taps-census-only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--freecap-ar", help="AR FREECAP-style dir (G2a)")
    ap.add_argument("--oracle-ar", help="AR oracle JSON (G2a)")
    ap.add_argument("--freecap-tf", help="TF captures dir (G2b diagnostic)")
    ap.add_argument("--oracle-tf", help="TF oracle JSON (G2b diagnostic)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--ridge-lam", type=float, default=10.0)
    ap.add_argument("--mlp-hidden", type=int, default=32)
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--allow-weak-split", action="store_true",
                    help="allow item split when no speaker fields exist (WEAK)")
    ap.add_argument("--allow-no-z", action="store_true",
                    help="allow missing Z (VAD/Z-ceiling baselines skipped)")
    ap.add_argument("--taps-census-only", action="store_true",
                    help="only census npz keys/shapes per panel, then exit")
    args = ap.parse_args(argv)
    cfg = {"seed": args.seed, "n_bootstrap": args.n_bootstrap,
           "ridge_lam": args.ridge_lam, "mlp_hidden": args.mlp_hidden,
           "mlp_epochs": args.mlp_epochs}
    if bool(args.freecap_ar) != bool(args.oracle_ar):
        fail("--freecap-ar and --oracle-ar must be given together")
    if bool(args.freecap_tf) != bool(args.oracle_tf):
        fail("--freecap-tf and --oracle-tf must be given together")

    if args.taps_census_only:
        panels = {"primary": taps_census_only(args.freecap, "primary")}
        if args.freecap_ar:
            panels["ar"] = taps_census_only(args.freecap_ar, "ar")
        if args.freecap_tf:
            panels["tf"] = taps_census_only(args.freecap_tf, "tf")
        out = {"schema": SCHEMA, "mode": "taps_census_only", "panels": panels,
               "note": "AR H-tap presence check (EOS_TAXONOMY §4.1/§5): "
                       "has_L12/has_L20/has_Z/has_z_pre_eos must hold on "
                       "every npz for the corresponding arm to be testable."}
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        print("WROTE", args.out)
        return 0

    if not args.oracle:
        fail("--oracle is required unless --taps-census-only")
    panel = load_panel(args.freecap, args.oracle, "primary")
    census = panel_tap_census(panel)
    universal = census["universal"]
    if "Z" not in universal and not args.allow_no_z:
        fail(f"Z tap not universal across primary items "
             f"(counts={census['item_counts']}); acoustic-ceiling/VAD "
             f"baselines uncomputable — refusing unless --allow-no-z. "
             f"Run --taps-census-only to inspect the capture format.")
    plan_universal = [t for t in universal if t in PLAN_TAPS]
    if not plan_universal:
        fail(f"no plan tap (L12/L20/L12+L20/EOS) universal across primary "
             f"items (counts={census['item_counts']}); screen impossible")
    train_items, test_items, split_info = build_disjoint_split(
        panel["items"], allow_weak=args.allow_weak_split)
    taps = [t for t in universal
            if t in universal_taps(train_items) and t in universal_taps(test_items)]
    if not any(t in PLAN_TAPS for t in taps):
        fail(f"no plan tap universal within both split sides (taps={taps})")
    shuffle_tap = ("L12+L20" if "L12+L20" in taps else plan_universal[0])
    primary = evaluate_panel(train_items, test_items, cfg, taps,
                             shuffle_tap=shuffle_tap)
    g1 = gate_g1(primary)
    carried_arm = g1["best_plan_arm"]
    base_arm_name, _ = best_arm(
        primary, lambda tap, arm: arm in (
            "clock_t_raw", "clock_t_lsym", "vad_energy_clock",
            "eos_logit_raw") or tap == "Z")
    panels_out = {"primary": panel_summary(panel)}
    gates = {"G1": g1}
    extra = {}

    if args.freecap_ar:
        ar_panel = load_panel(args.freecap_ar, args.oracle_ar, "ar(G2a)")
        panels_out["ar"] = panel_summary(ar_panel)
        inter = [t for t in taps if t in universal_taps(ar_panel["items"])]
        if inter and any(t in PLAN_TAPS for t in inter):
            blk = evaluate_panel(panel["items"], ar_panel["items"], cfg, inter,
                                 shuffle_tap=None)
            extra["G2a_pt_to_ar"] = strip_block(blk)
            gates["G2a"] = transfer_gate(blk, carried_arm, "AR")
        else:
            extra["G2a_pt_to_ar"] = None
            gates["G2a"] = transfer_gate(None, carried_arm, "AR")
            gates["G2a"]["reasons"] = [
                f"no plan tap common to PT and AR panels "
                f"(PT taps={taps}, AR census={panel_tap_census(ar_panel)['item_counts']})"]
    else:
        gates["G2a"] = transfer_gate(None, carried_arm, "AR")

    if args.freecap_tf:
        tf_panel = load_panel(args.freecap_tf, args.oracle_tf, "tf(G2b)")
        panels_out["tf"] = panel_summary(tf_panel)
        inter = [t for t in taps if t in universal_taps(tf_panel["items"])
                 and t in universal_taps(test_items)]
        if inter and any(t in PLAN_TAPS for t in inter):
            blk = evaluate_panel(tf_panel["items"], test_items, cfg, inter,
                                 shuffle_tap=None)
            extra["G2b_tf_to_free"] = strip_block(blk)
            gates["G2b"] = transfer_gate(blk, carried_arm, "TF->free")
            gates["G2b"]["status_scope"] = "DIAGNOSTIC ONLY (mechanistic), not generalization"
        else:
            gates["G2b"] = transfer_gate(None, carried_arm, "TF->free")
            gates["G2b"]["reasons"] = [
                f"no plan tap common to TF and free panels (free taps={taps})"]
    else:
        gates["G2b"] = transfer_gate(None, carried_arm, "TF->free")

    result = {
        "schema": SCHEMA,
        "config": {**cfg, "allow_weak_split": args.allow_weak_split,
                   "allow_no_z": args.allow_no_z},
        "panels": panels_out,
        "split": split_info,
        "targets": {
            "remaining": "#phones with end_codec_frame >= t (rec//4)",
            "remaining_frac": "remaining / Lsym (Lsym=n_phones)",
            "complete": "1 iff remaining==0",
            "primary_contrast": "0-left vs >=2-left (rem==1 excluded from training)",
            "active_contrast": "1-2-left vs >=6-left (pre-content-end only)",
            "matched_primary": "within (t, Lsym_bin) strata, pair-weighted",
            "lsym_bin_info_test": primary["bin_info"],
        },
        "primary_pt": strip_block(primary),
        "regression_remaining_frac_ridge": regression_block(
            train_items, test_items, taps, cfg),
        "coverage_sensitivity": coverage_sensitivity(
            primary, carried_arm, base_arm_name),
        "gates": gates,
        "transfer_detail": extra,
        "interpretation_limits": [
            "Screen only: a G1 pass licenses a future EOS-coupled preregistration, not a serving controller (EOS_TAXONOMY §4.1).",
            "Z-only heads are an acoustic ceiling baseline, NOT H_readout confirmation; G1 requires plan lift OVER the Z ceiling (§4.3.2).",
            "No hyperparameter tuning on test speakers; MLP/ridge recipes are fixed a priori. 'Best plan arm' is the max over the pre-registered tap set.",
            "0-left frames include post-speech silence; the active 1-2 vs >=6 contrast and the VAD-on-0-vs->=2 separation quantify that sliver (§4.3.3).",
            "Labels inherit recognizer alignment on generated audio; coverage<1 items are sensitivity-checked, and phones absent from ends are not counted in remaining.",
            "TF->free (G2b) is mechanistic-diagnostic only; PT->AR (G2a) is the generalization gate (§4.3.5).",
            "EOS-tap arm = z_pre_eos (exact EOS-head input); its negative brackets Fallback B (§4.3.2).",
        ],
        "input_paths": {"freecap": args.freecap, "oracle": args.oracle,
                        "freecap_ar": args.freecap_ar, "oracle_ar": args.oracle_ar,
                        "freecap_tf": args.freecap_tf, "oracle_tf": args.oracle_tf},
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, default=str)
    print(json.dumps({"G1": g1, "G2a": gates["G2a"], "G2b": gates["G2b"]},
                     indent=1, default=str))
    print("WROTE", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())


===== reviews/20261227_macwindow/CURRICULUM_DESIGN.md excerpts §1.7,§2.2-2.3,§3-intro,§4-§6  [FILE 3 of 5] =====
### 1.7 Selection rule (auditable, Pareto-first)

```
for each candidate x: emit row {T1..T7 with provenance, G-measurer,
  G-floor, G-data, verdict∈{SELECTABLE, BLOCKED_MEASURER,
  BLOCKED_DATA, BLOCKED_FLOOR_PER_ONLY}}
selection = Pareto frontier over (T2 novelty-distance, T4 per-axis
  transfer, T5 cost-class, T7 risk) among SELECTABLE rows only;
  dominated rows reported with dominator named, never dropped silently
tie-break (published weights, provenance = this section):
  prefer (i) trait on ≥3 hosts/places (SELECTION pair-coverage rule:
  one dominant host does not transfer — emphatic cliff PLAN §13.7–13.9),
  (ii) in-hull access (~100 steps) over new-axis (500–3000),
  (iii) CPU-unblockable measurer over NONE-with-no-recipe
blocked rows keep their T-table (they sequence the CPU builds, §2)
```

No weighted scalar is computed by this design. If a future
preregistration needs one for queueing, it must publish weights,
their source experiment, and the Pareto table it collapsed — the
transfer_matrix warnings (unmatched-subset bias, collinear hosts,
small-n instability, retention-blindness except explicit
`worst_backward_delta`) apply verbatim.

### 2.2 Steps (inputs → outputs, existing schemas only)

1. **Atlas update.** Inputs: new readout cells (`--cells` JSON/JSONL;
   required `checkpoint, segment, language, target_scored,
   target_hit, twin_scored, twin_marked`; optional `host, modifier,
   context, trait, kind/direction, calibrated, target_read,
   twin_read, twin_preserved_hit, n_speakers`, pass-through
   `prompt/donor_speaker_kind, donor_language`) + `--coverage`/
   `--profile`/`--exposure` joins (exposure `kind` mandatory;
   `realised` on EXPECTED block refused exit 2). Output: sorted
   byte-identical `upb-capability-atlas-row/1` JSONL + `--summary`
   (`upb-capability-atlas-summary/1`). Binding: marking-only counts
   never accepted as `target_hit` (joint `marked_and_identity` vs
   `judged_positive` recorded in `target_hit_definition`, never
   pooled); adapters (identity_calib apply, joint-table) are lossy —
   no twin/language/context ⇒ never MEASURED.
2. **Transfer re-read.** Inputs: atlas + optional `--retention`
   (`upb-retention-curves/1`), `--parent-checkpoint`, `--donor-floor`,
   `--twin-fa-max`. Output: `upb-transfer-matrix-row/1` + summary
   (`upb-transfer-summary/1`, axes never pooled) + anchors
   (`upb-transfer-anchor-scores/2`, matched-trait Pareto per
   checkpoint×axis). Forward MEASURED requires designated parent row
   (same trait+recipient, recall-bearing) else
   `INCONCLUSIVE_FORWARD(parent_missing)` /
   `DESCRIPTIVE_NO_PARENT`. Retention pivot rows carry
   `paired_delta_per/interval95/items_paired` with recall null
   (PER delta is not segment recall); non-OK arms emit one visible
   INCONCLUSIVE row, never vanish.
3. **Candidate scoring (§1).** Inputs: S + candidate registry
   (trait-first, SELECTION form). Output: per-term T1–T7 table +
   gate verdicts (G-measurer/floor/data). Scoring is CPU/std-lib;
   it trains nothing and measures no audio (atlas honesty limit,
   inherited). Parents for future forward rows are measured here:
   a candidate cell with no parent row gets a Stage-0 CPU parent
   measurement queued *before* its training (step 6), else its
   transfer reading is capped descriptive forever.
4. **Selection (§1.7).** Pareto frontier among SELECTABLE only;
   dominated/blocked rows retained with reasons. Output: ordered
   selection + preregistration pointer (hypothesis, matched control,
   acceptance with recall AND twin FA, failure interpretation,
   GPU-h estimate — written BEFORE the run, committed before queueing
   per AGENTS.md). One shared checkpoint promoted generation by
   generation; Track C zero-shot success is never a prerequisite for
   promoting a supervised improvement (AGENTS.md tracks rule).
5. **Replay allocation interface.** Inputs: `--candidates` manifests
   (rows with phone fields per exposure_audit2 `PHONE_FIELDS`,
   language, speaker, duration), `--config` (steps/batch/
   donor_share/max_replay_rows/replay_languages — same fields
   `exposure_replay` consumes), `--vulnerability V.json` (§2.1),
   `--constraints` (speaker_min_per_language, context_classes_min,
   max_pool_rows; defaults speakers ≥4, contexts ≥2, echoed).
   Sampler law (only law assumed): row-uniform
   `E[draws_c]=D·|{r∈P:h_r(c)>0}|/|P|`,
   `E[hits_c]=D·Σh_r(c)/|P|`, `D=steps×(batch−round(batch×share))`
   (6000 for KAEJ recipe); stratified variant replaces the first
   form, greedy skeleton unchanged. Objective (REPLAY_DESIGN §3.3):
   `min Σ v_c·shortfall_c + λ|P|` s.t. `E[draws_c]≥m_c ∀c∈C_critical`,
   speaker/context/EOS-tail constraints; `m_c = m_base·v_c/v_ref`
   (AR anchor: ~639 draws/1000 steps fully protective, 0 draws ⇒
   median +.062; B1 ~337 locates midpoint — until §4/§7 reads out,
   minima are hypotheses with provenance, emitted beside every pool).
   Output: pool manifest (rows verbatim, original order) + report
   `upb-replay-allocation/1` (assumed `m_c` table + sources,
   EXPECTED draws/hits per capability, shortfalls, `feasible`,
   sha256s). **Infeasible (Σm_c>D or unreachable at R_max) ⇒ refuse,
   report deficits per capability; never silently dilute minima.**
   Pool must then pass `exposure_contract` pre-train (incl. exact
   `--max-replay-rows` cap simulation) — validity gate, while the
   allocator's minima are the protection gate S72-07 proved missing.
   EOS/prosody is a constraint set (duration quantiles ≥ parent-pool,
   EOS-bearing rows per critical language), not a loss (S72-09: no
   threshold-delay headroom on PT/AR).
6. **Training + measurement (worker chain, never Mac).** Matched
   FS0-analog (donor-share 0) at matched steps/pool/seed/parent for
   every donor arm; saves at preregistered doses; generation →
   scoring → readout chained on a worker with SHA-256 per script
   (repo rule 10), readout on worker (never left for the Mac).
   Exposure audited by `exposure_replay` (`upb-exposure-replay/1`):
   EXPECTED (config draw counts) pre-registered, BOUND
   (`epoch_bounds_from_checkpoint_state` from `acq_sampler`:
   completed×manifest_hits + partial-pass min/max sums; NEVER
   realised even if interval collapses) post-train, REALISED only
   from a validated counter dump (kinds
   `upb-exposure-realised-segments/1` / `-rows/1`, else refused
   exit 3; without `--realised` the tool never emits REALISED).
   Cropping (`max_seconds`/`prompt_seconds`) raises
   `cropping_uncertainty` only — no frame correction (segment timing
   not in manifests). Cost joined by `acquisition_cost`
   (`upb-acquisition-cost/1`): first-candidate vs first-promotion-pass
   kept distinct; gate evaluation imported, not reimplemented.
7. **Loop back to step 1** with the new checkpoint's cells. Per-
   generation: vulnerability re-measured (input estimate, labelled
   as such, never a verdict); capability retirement to `m_min` only
   when MEASURED-retained across two successive generations AND
   survives probe-dose donor challenge (evidence-gated, reversible,
   recorded — pool is a derived artifact with receipt).

### 2.3 Stopping / saturation criteria

- **Candidate stop (dose):** PREREG_DRAFT §3 rules (copied forms,
  COMPOSITIONAL_DESIGN §4.2): STOP-advance (pass form @500 ⇒ generate
  1000, no extension); EXTEND only exception (AUC monotone 500→1000
  AND recall < PASS point ⇒ one extension to 2000, labelled);
  STOP-flat (ΔAUC ≤.05 twice + recall <.20 ⇒ close line);
  STOP-harm (retention/EOS breach @500 ⇒ no extension, no seed 2);
  STOP-FA (FA rises, AUC flat ⇒ FAIL form, close).
- **Atlas saturation (trait axis closed):** target cells
  MEASURED-acquired with twin FA controlled on ≥2 seeds/prompts →
  axis leaves candidate set; further work is repair/retention
  (Track S), not acquisition. One-seed/one-voice results stay
  PARTIAL (claim ceiling stated, never averaged away).
- **Budget saturation (pool):** allocator infeasible at authorised
  steps (Σm_c>D) ⇒ remedies are more steps, retirement evidence, or
  fewer simultaneous donors — a preregistration decision, never an
  allocator silent choice (REPLAY_DESIGN §3.5 limit 5). GPU-h ceiling
  (380, owner-set) is never edited by the loop.
- **Loop stop:** queue of SELECTABLE Pareto rows empty AND blocked
  rows' CPU unblocks exhausted/blocked-on-data with receipts ⇒ loop
  halts with blocker written in STATE.md (idle GPU with exact blocker
  is correct; idle without one is a defect).

## 3. Instantiation on current state (ranked, numbers quoted)

Ranking is by §1 terms; verdicts apply §1.4 gates fail-closed. **No
training candidate is selectable today** — the selectable-now items are
CPU instrument builds (0 GPU-h), which §2 sequences before any GPU.
Training a blocked candidate today buys INCONCLUSIVE by construction
(SELECTION §3.1/§3.2 language, adopted here). Value rank orders the
*unblock sequence*, not a queue exemption.

| rank | candidate | T1/T2 headline | measurer (G) | cost class | verdict |
|---|---|---|---|---|---|
| 1 | Amharic coronal ejectives tʼ/tsʼ (transfer leg) | new host-composition of ʼ axis; coverage-only today | NONE; floor .483 INVALID | new-axis screen 500–3000 steps (precedent) | **blocked-on-measurer** (training); CPU probe build selectable |
| 2 | ta retroflex joint probe (CPU instrument) | closes (d)→(e) gap on hull-present trait | marking VALIDATED, joint UNTESTED | 0 GPU-h (CPU) | **selectable now (CPU build)**; Tamil training blocked |
| 3 | yo tone F0 instrument (CPU build on hull speech) | hull trait, never jointly measured | H\|L .78 PARTIAL, M\|L .59 unusable; floor .446 | 0 GPU-h (CPU) | **selectable now (CPU build)**; tone claims blocked until built |
| 4 | Tamil retroflex training (ʈ ɖ ɭ ɻ) | place breadth beyond hi-labelled mass | joint UNTESTED; floor .479 INVALID; 0 emitted | in-hull? ~100-step access *if* measurable (precedent) | **blocked-on-measurer** (reopen gate stated) |
| 5 | Georgian completion legs (tʼ confirmatory + qʼ) | coronal/uvular hosts of trained ʼ trait | coronal codec lo .754 (below gates); qʼ NONE | repair-adjacent; screen precedent ~1000 steps | **blocked-on-measurer** (confirmatory); exploratory only |
| 6 | Kabyle completion (β ç ʝ + tˤː) — atlas-gap | spirant series + long×ˤ (hosts 0 in hull) | spirant PARTIAL/NV; geminate NONE | donor exists; ~1.1 GPU-h realised / ~4 h charged (SELECTION est.) | **blocked-on-measurer** (+ tarball-hash receipt gap) |

## 4. Scalability: why sublinear, and what falsifies sharing

REPLAY_DESIGN §3.5 gives the pool-side argument (binding here):
(1) rows are multi-capability — marginal rows/language decline as the
shared core saturates; (2) vulnerability-weighted floors — consolidated
capabilities cost only `m_min`, added language adds ≈|C_new|×m_min;
(3) evidence-gated retirement to `m_min`; (4) draws D, not rows, are the
budget (row-proportional shares at 100 languages recreate the zero-AR
failure generalized); (5) honest infeasibility limit. The curriculum
adds the acquisition-side half: **cost-to-criterion must fall for later
hosts of a carried trait** (COMPOSITIONAL H4). If H4 holds, each new
language mostly *accesses* carried traits (~100-step in-hull precedent)
and only its genuinely new modifier×host cells pay new-axis dose
(500–3000) — total steps grow with the number of *new cells*, which
saturates against the finite schema inventory (129 features,
schema_v3 lanes), not with language count. Pool rows, steps, and
unique donor minutes (the `acquisition_cost` vector) are then each
sublinear in languages; only the CPU measurer registry grows ~linearly
(one calibrated cell per new contrast), at 0 GPU-h.

**Exactly which measurement falsifies sharing** (COMPOSITIONAL_DESIGN
hypotheses, kept distinct — H1 memorisation / H2 trait across contexts /
H3 held-out-host composition / H4 reduced later cost):

- **H3 falsifier (primary):** LOHO-vel arm — trained places pass H1
  gate form in-arm, held-out kʼ realised as plain kʰ/k (or affricate
  template wins worst-neighbour margin ≤0) at matched dose -->
  modifier does not compose onto never-trained hosts; sharing is
  host memorisation. Prior MEASURED negative of the same form:
  held-out q 0.05 vs seen 0.78 realised as k (ATLAS §2, 1 parent/1
  seed/twin-term — plain test absent, so scope-limited). The §3.4
  IPA-toggle battery sharpens it: null identity toggle ⇒ prompt
  copying; wrong-modifier (`kʷ`/`kː`) retains ejective score ⇒
  any-modifier detector; distant-span insertion raises score ⇒ style
  leakage. Any one closes the composition claim for the tested form.
- **H4 falsifier (cost half):** H4a — parent vs LOHO-vel checkpoint
  both continued on kʼ-only slice @100/250/500: trait-carrying line
  fails to reach H1 criterion at a strictly earlier dose (paired CI
  on dose-to-criterion) ⇒ carrying the trait buys no cheapening;
  Σsteps then grows ~linearly in hosts and §3.5(2)'s absorption fails.
- **H2 falsifier (context half):** CTX arm primary-pass +
  held-out-context fail at parent level ⇒ context memorisation;
  context classes, not traits, become the scaling unit and `m_c`
  must be per-context (pool grows with contexts — still sublinear in
  languages only if contexts saturate, itself then to be measured).
- **Genealogy corroboration (never sufficient alone):** dose effect
  riding `inter` host-by-host with cross-host modifier-direction
  cosine flat (vs FS0) predicts memorisation; lane ablation without
  collapse ⇒ lane not causal site (COMPOSITIONAL §2.3). Geometry
  proposes, gated generation disposes.

A single H1-only success (trained hosts pass, held-out fails) is a
legitimate NEGATIVE for compositionality (tested form), not a screen
failure — and under this curriculum it *reprices every downstream
candidate*: T4 expected transfer collapses to in-exposure access,
T5 reverts to per-host new-axis dose, and the sublinear claim is
withdrawn until a trait passes H3 on ≥1 axis.

## 5. Falsifiers for the curriculum itself

The marginal-value selection (§1) + loop (§2) is wrong — as a
selection policy, distinct from any single acquisition failing — if
any of the following MEASURED outcomes occurs under matched controls:

1. **Value anti-predicts outcome.** Across ≥3 completed acquisitions,
   rank order by T-table (novelty×transfer per cost class, gates
   honoured) is inverted vs realised `first_candidate` step /
   `delta_vs_parent` Pareto position (anchors schema): high-T2
   candidates systematically need *more* steps than low-T2 controls
   at matched dose/seed/parent. (One inversion = revise weights'
   provenance; systematic inversion = rule falsified.)
2. **Gates cost more than they save.** Gate-blocked candidates,
   trained anyway under a separate preregistration as controls,
   return decidable MEASURED-acquired cells at rates matching
   gate-passed candidates (measurer/floor vetoes were noise): the
   fail-closed discipline, not the candidates, was the bottleneck.
   (Requires deliberate control arms; labelling rules unchanged.)
3. **Vulnerability terms mislead replay.** Pools built to §2.2.5
   minima show retention no better than row-proportional pools at
   matched D (backward `paired_delta_per` / `worst_backward_delta`
   not improved, FS0-paired): `v_c`/`m_c` calibration (AR anchor
   639-draw point) does not generalise; allocator premise falsified
   for tested form (cf. REPLAY_DESIGN §6.5: minima/retirement have no
   measured instances yet).
4. **Saturation never arrives.** New-language candidates keep paying
   new-axis dose (500–3000 steps to `first_candidate`) with no
   decline in `unique_donor_minutes`/`donor_passes` per added trait
   over successive generations, *while* H3/H4 pass in-arm: sharing is
   real at generation but the curriculum fails to harvest it
   (selection picks new-axis work when access work was available) —
   policy falsified even if mechanism holds.
5. **Coverage-only cells keep winning.** Candidates selected for
   coverage novelty repeatedly resolve to exposure-only /
   `INCONCLUSIVE_SAMPLE` (atlas grades never reach MEASURED-acquired)
   at higher rate than MEASURED-adjacent candidates: T2 weighting is
   backwards; coverage must be demoted below measurer-readiness.

Each falsifier names its instrument in advance (anchors Pareto,
`acquisition_cost` milestones, retention pivot, atlas grades) so the
curriculum cannot explain away its own failure post hoc. Falsification
closes the *policy form tested*; it does not retroactively invalidate
acquisitions already MEASURED under their own preregistered gates.

## 6. NOT verified

1. **No atlas/transfer JSONL was produced or inspected here** — tools
   read as source; populated per-checkpoint outputs' worker state is
   TODO-COORDINATOR (ATLAS §8.6: none found 2026-12-17; deployed
   symmetric claim unverified this session). All §3 grades rest on
   ATLAS/SELECTION records, not fresh tool runs.
2. **Allocator unbuilt/unvalidated.** `replay_allocator.py` is a spec
   (REPLAY_DESIGN §5); greedy (1−1/e) cited theory; `m_c`/`v_c`/
   `m_min`/retirement have no measured instances; frame-share of AR
   protection unknown (worker manifests absent locally); stratified
   quotas untested (KAEJ row-uniform). Until acceptance (a)–(d)
   passes, allocator output is PROVISIONAL.
3. **All cost figures are precedent estimates** (SELECTION screens,
   PREREG envelopes: ka ~0.25 GPU-h realised loop / ~2–3 h charged;
   Kabyle ~1.1/4 h; REPLAY 1000-step ≈0.6 GPU-h extrapolation) —
   `acquisition_cost` series for these candidates do not yet exist;
   queue wall-clock ≠ metered GPU-seconds.
4. **Measurer builds ranked selectable are unbuilt recipes:**
   ta joint identity (substrate marking numbers quoted, joint cell
   absent; recogniser reopen gate <.25/≥.85 unmet), yo F0 instrument
   (H\|L .78 / M\|L .59 quoted from STIT matrix via ATLAS — no fresh
   validation), am coronal probes (fidel table draft; eSpeak orders
   1↔6 freeze-blocker, PLAN §13.33), kab spirant portability +
   class-blind geminate instrument (design-only). Codec-tier passes
   unknown for all (§3.4 coronal lo .754 is the only measured codec
   failure quoted).
5. **Data receipts open:** FLEURS ka presence/hash/speaker clustering,
   kab tarball hash, ta pool licence/counts, am slice build on worker
   — all TODO-COORDINATOR (SELECTION §6). IPA routes for ka/am
   unreceipted (letter-route only, labelled non-MIT).
6. **Statistical ceilings inherited:** ka CI-lo legs unestablished
   (n=14–16, coverage .57, Manski Δ includes 0); single-seed/
   single-pseudo-speaker ka panels; H2 registered form NOT TESTED;
   Wilson iid understatement under clustering. Nothing here weakens
   or re-reads those verdicts.
7. **Curriculum falsifiers (§5) need ≥3 completed matched
   acquisitions** — none exist yet under this policy; §5 is a
   preregistration commitment, not a result. Budget/queue/worker
   state not inspected (zero-access design).

---
Deliverable: `reviews/20261227_macwindow/CURRICULUM_DESIGN.md`
Marginal value = auditable T1–T7 per-term table + fail-closed gates, Pareto-selected (no scalar), reusing atlas/transfer/exposure/cost schemas.
Loop: atlas update → scoring → selection → replay-minima allocation → matched training → bounded measurement → atlas update, with dose/saturation stops.
Instantiation: no training selectable today; CPU unblocks first (ta joint probe, yo tone instrument), then am coronal transfer; Tamil/Georgian-completion/Kabyle blocked on measurers.
Scaling holds iff H3 composition + H4 cheapening pass; LOHO-vel held-out-kʼ failure (or dose-to-criterion parity) falsifies sharing and reprices all downstream candidates.
Curriculum falsified if T-rank anti-predicts realised cost-to-criterion, gates prove costlier than controls, or vulnerability pools fail to beat row-proportional replay.





===== reviews/20261227_macwindow/BUDGET_REVIEW.md required-changes excerpt  [FILE 4 of 5] =====
## Verdict: APPROVE WITH CHANGES
Required changes C1–C5 (section 8) fix these at the keying level. Nothing found
dedup, and C1 restores live behaviour there. All other findings are
  (started, finished) pair is preserved verbatim. At most 2 retries.
  `interruptions` order is preserved. Keeper copies files verbatim
P13 (see C1: sum within file, max across files), otherwise it would merge
already. Append-only in `qrecover`/`qstale`; `started_at` is unique per cut
share of replicated attempts. Fix = C1.
have silently absorbed. C1 (sum within file) restores live visibility while
epoch keying in C1 removes the class.
the new `deduped_h` field (C2) makes that explicit. `entries` count is
fixed automatically by C1's unified key.
- **No-verdict crash paths (F11, LOW):** non-numeric ceiling/estimate
  strings raise in `float(argv[...])` (proposal `:122`) before any verdict
  `invalid_command_ceiling` path that carefully emits a FAILED verdict.
  verdict — fail-closed under the same caller convention.
  a corrupt epoch) suppresses the stale charge for that whole hour of real
  fixture value, so adopting C3 (fail closed when `taken > now + 300s`)
  Millisecond epoch (~1.7e12) → `fromtimestamp` overflow → caught by the
  Requires big skew to trigger on honest ledgers; C5 fails closed only
  `snapshot_at` is the *peer's* clock epoch compared against *local* `now`
  swings; C4 charges once per distinct sidecar. Note the existing field
  unreadable, `:145/:156`) — C2's numeric `stale_charge_h` must be computed
## 5. Confirmed vs reserved vs estimated: output extension design (F10, MED)
| `used_confirmed_h` | deduped Σ over attempts with a finished record (main `finished_at`, history finished, or cut `at`), at max duration |
| `used_reserved_h` | deduped Σ of the RUNNING-to-`open_end` component not already in confirmed (per attempt: gate hours − confirmed hours, §5.3) |
Identity (to rounding): `used_h = used_confirmed_h + used_reserved_h +
rather than assert after; `used_reserved_h ≥ 0` per attempt follows from
gate_h ≥ confirmed_h per file (§5.3). **Gate semantics unchanged**: `ok`
still tests total `used_h + estimate <= ceiling`. Confirmed-only gating
would be wrong — reserved and stale hours are real possible consumption.
snapshot 5h in peer, snapshot 1h stale → confirmed 3.0, reserved 2.0
### 5.3 Per-attempt classification under C1 keying
Across files: `confirmed(k) = max_f fin_f(k)`, `gate(k) = max_f gate_f(k)`,
`reserved(k) = gate(k) − confirmed(k)`. Cuts count as finished (terminated
An attempt RUNNING in all files: confirmed 0, reserved = gate. An `odd`
### 5.4 Monotonicity of the confirmed component, and the receipted-correction path
same queue-file set, `used_confirmed_h` never decreases — except via a
receipted correction (§5.4). Reserved and stale components carry no such
**Argument.** Confirmed hours per attempt are `max_f fin_f(k)`: a pure
(C1) moves are identity-preserving; under the proposal's namespaced keys
they are not — one more reason C1 is required before any monotonicity claim
proposal `:82-99`) and `qretry --override-verdict` (reason recorded in the
- New optional append-only file beside the ceiling file:
- Coordinator diff rule: a confirmed decrease between successive COMPLETE
  now measurable on the confirmed component alone). Crash windows in the
| F10 | `used_h` conflates confirmed+reserved+stale+margin | MED | diagnosability | §5 |
| F11 | argv parse traceback, no verdict file | LOW | operational | §3 |
- **C1 (required; fixes F1, F2, F3, F7, F8).** One attempt namespace.
  `(entry_id, started_epoch)` where `started_epoch =
  `key -> (gate=fin+run, confirmed=fin)`. In `main()` (`:160-168`):
  `seen[key] = (max gate, max confirmed)` across files; `used += Δgate`
  fixed; P13 (distinct same-second attempts in one file) preserved by the
- **C2 (required; F10).** Output extension per §5.2–5.3. Compute
  `used_confirmed_h = Σ seen confirmed`, `used_reserved_h = Σ (gate −
  confirmed)`, `stale_charge_h` = numeric Σ charged in the `:155-156`
- **C3 (required; F4).** After parsing `taken` (`:149`), if
  `tests/test_budget_fail_closed.py:16` to a fresh epoch in the same
  deployment commit, and add a future-snapshot refusal test (P5b shape).
- **C4 (required; F5).** Charge stale age once per distinct sidecar: track
- **C5 (required; F6).** At the three `max(...,0.0)` sites (`:55`, `:65`,
- **C7 (folded into C1).** `stamp()` UTC normalisation (`:31`):
  `return t.astimezone(dt.timezone.utc)` — belt-and-braces under epoch keys.
  non-numeric ceiling/estimate emits the same FAILED-verdict shape as
Deployment (for the coordinator, not this review): land C1–C5 in the
P13-same-start-distinct-in-file live used=3.0 | prop used=3.0   (main T..T+1h + history T..T+2h; correct today, preserve under C1)
Verdict APPROVE WITH CHANGES: core `(id, started_at)` + cross-file max is
deployment: C1 unified key with within-file sum / across-file max, C2
confirmed/reserved/stale/margin output split with append-only corrections
receipts, C3 future-snapshot fail-closed, C4 stale-once-per-sidecar, C5
negative-duration fail-closed. Torn reads, missing snapshots, three-way

===== ALLOCATOR_SIMULATIONS headline results  [FILE 5 of 5] =====
RESULTS_SHA256 924a388cc2d4b8649d619b67b37f950bb411d7b62cb24fdd82d9dcbc918f4cc0 (byte-identical reproduction verified by coordinator).
Allocator feasible at L=7/15/30/50/100 with pool rows 29/50/80/80/77 (log-log slope 0.380); proportional and uniform-per-language infeasible from L=15 (rare-trait starvation + 4000-row cap breach). At L=100 allocator: 19 languages in pool, min expected draws 311.7 (1.039x its minimum), median 545.5. Assumptions: D=6000 expected replay draws (row-uniform law, 1000 steps x 6 replay/step), capability minima summed 1950 (L7) to 3480 (L100), synthetic holder rates, speaker_min=4, context_min=2, cap 4000 rows. Symbolic simulation, explicitly NOT retention evidence.
# Replay allocator simulations — symbolic scaling study (2026-12-27)

**SYMBOLIC SIMULATION — NOT retention evidence.** Synthetic token rows, assumed
minima, and the row-uniform EXPECTED draws model only. Nothing here measures
speech, acoustic exposure, or capability retention; the design being exercised
is `reviews/20261226_macwindow/REPLAY_DESIGN.md` §§3–5, implemented in
`experiments/prosody/replay_allocator.py` (schema `upb-replay-allocation/1`).

**Verdict in one paragraph.** Under every declared assumption below, the
allocator meets all minima at every scale tested (7–100 languages) with pools
of 29–80 rows, while proportional replay (all candidate rows) and
uniform-per-language replay are both infeasible from 15 languages upward at
the same fixed 6000-draw budget — proportional also breaches the 4000-row
cap. The allocator's log–log pool-growth slope over its five feasible points
is **0.380** (sublinear in this synthetic family); the other two strategies
have a single feasible point (L=7), so no slope exists for them — their
failure mode is infeasibility (rare-trait starvation), not larger pools.
This supports the §3.5 sharing mechanism *as modelled*; it is not evidence
about real retention.

## Declared assumptions (complete list)

| # | Assumption | Value / rule |
|---|---|---|
| 1 | Replay draws budget D | 6000 at every L (steps=1000, batch=8, donor_share=0.25; the KAEJ law) |
| 2 | Pool row cap | 4000 rows (`--max-replay-rows` KAEJ value) |
| 3 | Speaker / context minima | ≥4 distinct speakers per represented language; ≥2 context classes per critical capability |
| 4 | Segment inventory | 24 core segments (all languages) + 29 trait segments; every token validated by `exposure_audit2.keys(tok) == [tok]` (0 dropped) |
| 5 | Capabilities per language | 24 core + 3 traits sampled per language (seeded); traits shared across languages (overlap = sharing factor, table below) |
| 6 | Vulnerability classes (SIM-ASSUMED) | core: v=0.3, m=15; traits by `Random(777)`: 12 consolidated (v=0.3, m=15), 9 medium (v=1.0, m=60), 8 high (v=3.0, m=300); `min_hits` unset |
| 7 | Holder rates per row | each core segment present w.p. 0.35, each carried trait w.p. 0.50; copies 1–2; +3 random core filler tokens; tokens shuffled, chunked into 2–4-token words as the row's `ipa` |
| 8 | Speakers | 16 per language, row speaker uniform choice |
| 9 | Candidate rows/language | `round(280·exp(N(0,0.45)))` clamped [60, 900] (observed min 103, median 286, max 848; 31,764 total at L=100) |
| 10 | Row durations | uniform 1.5–7.0 s, recorded in rows; **unused** by the draws law (row-uniform sampling) — frame-share effects are out of scope |
| 11 | Context classes | no explicit context field in synthetic rows → allocator's word-position proxy (sole/initial/medial/final) |
| 12 | Universes | nested: one seeded generation (`Random(20261227)`), universe L = first L languages |
| 13 | Critical set per universe | capabilities carried by ≥1 language in that universe (core always); a capability absent from all candidate rows is excluded here (the allocator's unknown-capability refusal is covered by unit tests, not by these universes) |

Strategy definitions (all scored by the same EXPECTED formulas via
`replay_allocator.evaluate_pool`; verdict = all minima met **and** pool ≤ cap):

- **(a) proportional** — pool = every candidate row (shares ∝ candidate rows/language).
- **(b) uniform** — equal rows per language: smallest k (speaker round-robin
  row selection per language) meeting all minima, searched k=1…kmax,
  kmax = min(4000//L, smallest language's row count, 400); if no k works,
  metrics are reported at kmax (best-effort) with verdict False.
- **(c) allocator** — `replay_allocator.allocate()` (phased greedy: coverage
  phase on draws/context shortfall, speaker-repair phase, alternating).

Metrics: *violations* = unsatisfied capabilities + speaker-violating
languages; *min_ratio* = worst capability's E[draws]/m_c; *med_ratio* =
median E[draws]/m_c over capabilities.

## Universe sizes (trait sharing saturates)

| L | candidate rows | distinct traits | capabilities | Σ m_c | languages per trait |
|---|---|---|---|---|---|
| 7 | 2,379 | 15 | 39 | 1,950 | 1.40 |
| 15 | 5,029 | 23 | 47 | 3,300 | 1.96 |
| 30 | 9,901 | 28 | 52 | 3,420 | 3.21 |

END OF INPUT