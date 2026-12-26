#!/usr/bin/env python3
"""Audit step 5: uniform-rows-per-language baseline pool at matched D.

usage: uniform_pool.py CANDIDATES CONFIG VULN CONSTRAINTS OUT_POOL OUT_REPORT

Pool definition (pre-registered in ALLOCATOR_AUDIT_PLAN.md): equal k rows per
language present in candidates and in config.replay_languages; within a
language, rows ordered by speaker round-robin (speakers sorted, rows within
a speaker sorted by filename), first k taken. Smallest feasible k wins
(sweep k=1,2,... while 11k <= effective cap); if none feasible, the largest
k evaluated is reported infeasible and no pool is written (exit 1).
Feasibility uses the allocator's exact evaluate_pool (minima + speaker +
context), so the baseline is judged by the same gate as the allocator pool.
"""
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "replay_allocator_for_uniform", ROOT / "experiments/prosody/replay_allocator.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)
ea = ra.load_exposure_audit2()
er = ra.load_exposure_replay()


def draws_of(config):
    steps = er.config_field(config, "steps")
    batch = er.config_field(config, "batch_size")
    share = er.config_field(config, "donor_share")
    return int(steps) * (int(batch) - round(int(batch) * float(share)))


def main(argv):
    cand_path, cfg_path, vuln_path, cons_path, pool_path, report_path = argv[1:7]
    config = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    vuln = ra.load_vulnerability(vuln_path)
    cons = ra.load_constraints(cons_path)
    rows = [json.loads(x) for x in Path(cand_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    draws = draws_of(config)
    cap_max, cap_sources, _ = ra.effective_pool_cap(cons, config, er, len(rows))
    langs_cfg = er.as_str_list(er.config_field(config, "replay_languages"))
    by_lang = defaultdict(list)
    for i, r in enumerate(rows):
        lang = er.language_value(r)
        if lang is not None and (not langs_cfg or lang in langs_cfg):
            by_lang[lang].append(i)
    ordered = {}
    for lang, idxs in by_lang.items():
        per_spk = defaultdict(list)
        for i in idxs:
            per_spk[er.speaker_value(rows[i])].append(i)
        for s in per_spk:
            per_spk[s].sort(key=lambda i: str(rows[i].get("filename", "")))
        seq, spks = [], sorted(per_spk, key=lambda s: str(s))
        while any(per_spk[s] for s in spks):
            for s in spks:
                if per_spk[s]:
                    seq.append(per_spk[s].pop(0))
        ordered[lang] = seq
    hits_list, ctx_list = ra.precompute_rows(rows, sorted(vuln), ea)
    nlang = len(ordered)
    best = None
    tried = []
    k = 1
    while nlang and k * nlang <= cap_max:
        if any(len(ordered[l]) < k for l in ordered):
            tried.append({"k": k, "feasible": False, "reason": "language with fewer rows than k"})
            break
        sel = sorted(i for l in ordered for i in ordered[l][:k])
        ev = ra.evaluate_pool(sel, rows, hits_list, ctx_list, vuln, draws,
                              cons["speaker_min_per_language"], cons["context_classes_min"], er)
        tried.append({"k": k, "pool_rows": len(sel), "feasible": ev["feasible"],
                      "deficits": ev["deficits"][:8]})
        best = (k, sel, ev)
        if ev["feasible"]:
            break
        k += 1
    feasible = bool(best and best[2]["feasible"])
    report = {
        "schema": "upb-uniform-baseline/1",
        "draws_D": draws,
        "cap_max": cap_max,
        "cap_sources": cap_sources,
        "languages": sorted(ordered),
        "chosen_k": best[0] if feasible else None,
        "pool_rows": len(best[1]) if best else 0,
        "feasible": feasible,
        "sweep": tried,
        "per_capability": best[2]["per_capability"] if best else [],
        "per_language": best[2]["per_language"] if best else {},
        "deficits": best[2]["deficits"] if best else ["no k evaluated"],
    }
    if feasible:
        with open(pool_path, "w", encoding="utf-8") as f:
            for i in best[1]:
                f.write(json.dumps(rows[i], ensure_ascii=False, sort_keys=True) + "\n")
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(f"uniform feasible={feasible} k={report['chosen_k']} rows={report['pool_rows']} D={draws}")
    return 0 if feasible else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
