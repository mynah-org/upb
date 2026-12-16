#!/usr/bin/env python3
"""Acoustic-integrity measurement for MP2/MP3 activation-patched generations (dgx2, CPU only).

Question (Neon Q4 criterion 3, reviews/20261216_eos28/NEON_RAW_20261216.txt):
does the patched output keep acoustic/alignment integrity (non-target PER near clean
baseline, target-segment alignment coverage >= 95%, no clipped medial segment), or is
the probe-score movement explained by seam degradation / shortening?

Method (same recogniser path as experiments/nc1/preserve_score.sh):
  prepare_recognition_input.py  (results.json + eval_manifest.jsonl -> recognition input)
  score_recognition.py          (wav2vec2-xlsr-53-espeak CTC, --device cpu, --max-real-per 0.40)
PREP/SCORE inputs are merged into one scorer input (conditions renamed per cell) so the
CTC model loads once. The scorer itself is unmodified. Reference IPA is neutralised by
stripping the emphatic glyph U+02E4 before scoring (the scorer's phone_string also drops
diacritics, so z and z<PHON> get the same base-phone reference).

Selection of patched generations: the cells actually probe-scored in
~/upb-runtime/readout-input-r0r5/mp23_analysis.json (per pair x layer x direction exactly
one wave, MP2 or MP3, has probe tokens). Every other D3-PATCH-MP* directory is inventoried
in the output JSON with its patch_run status (FAILED donor-frame refusals etc.) and excluded.

Run on the worker:
  cd ~/upb && . standalone/env.sh
  PYTHONPATH=$HOME/upb-runtime/stit/8b9631f/src:$HOME/upb $UPB_STAGE/cpu.sh measure_patch_integrity.py --work-dir WORK --out-json OUT.json [--only-pair PAIR]
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
NC1 = HOME / "upb-runtime/exp/nc1"
STAGE = HOME / "fable-upb-staging"
PREP = STAGE / "regression/upb_native/prepare_recognition_input.py"
SCORE = STAGE / "fable-experiments/bin/score_recognition.py"
CTC_ROOT = HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots"
CAPTURE_EVAL = NC1 / "D3-CAPTURE-K0L-ALL/evaluator"
MP23 = HOME / "upb-runtime/readout-input-r0r5/mp23_analysis.json"
EMPH = "ˤ"

sys.path.insert(0, str(STAGE / "fable-experiments"))
from upb_iface.ipa import phone_string  # noqa: E402
from upb_iface.metrics import align  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def quantile(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def spearman(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    n = len(pairs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def run_cpu(argv, log_path: Path):
    """Run a worker script through $UPB_STAGE/cpu.sh (env inherited)."""
    cpu_sh = os.environ.get("UPB_CPU_SH") or str(STAGE / "cpu.sh")
    with open(log_path, "w") as log:
        rc = subprocess.run([cpu_sh, *argv], stdout=log, stderr=subprocess.STDOUT)
    return rc.returncode


def target_phone_index(host_ipa: str, mod_ipa: str):
    """Index of the target phone in phone_string space, via the single inserted EMPH.

    Returns (index or None, detail). phone_string drops EMPH, so the target base phone
    is the last phone of phone_string(mod_ipa[:pos]) where pos is the inserted glyph.
    """
    sm = difflib.SequenceMatcher(a=host_ipa, b=mod_ipa, autojunk=False)
    inserts = [(i2, mod_ipa[j1:j2]) for tag, i1, i2, j1, j2 in sm.get_opcodes()
               if tag == "insert" and mod_ipa[j1:j2]]
    exact = [j1 for tag, i1, i2, j1, j2 in sm.get_opcodes()
             if tag == "insert" and mod_ipa[j1:j2] == EMPH for j1 in [j1]]
    if len(exact) != 1:
        return None, f"opcodes={sm.get_opcodes()} inserts={inserts}"
    pos = exact[0]
    phones = phone_string(mod_ipa[:pos])
    if not phones:
        return None, "empty prefix"
    return len(phones) - 1, f"inserted EMPH at raw pos {pos}, phone={phones[-1]!r}"


def decompose(ref, hyp):
    subs = dels = ins = 0
    aligned_at = {}
    k = -1
    for r, h in align(ref, hyp):
        if r is not None:
            k += 1
            aligned_at[k] = h
            if h is None:
                dels += 1
            elif r != h:
                subs += 1
        else:
            ins += 1
    return subs, dels, ins, aligned_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--only-pair", default=None, help="smoke-test restriction to one pair")
    args = ap.parse_args()
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    # --- recogniser snapshot: exactly one complete candidate (preserve_score.sh rule)
    cands = [d for d in sorted(CTC_ROOT.glob("*"))
             if d.is_dir() and (d / "preprocessor_config.json").is_file()
             and (d / "config.json").is_file() and (d / "vocab.json").is_file()
             and (d / "preprocessor_config.json").stat().st_size > 0]
    if len(cands) != 1:
        raise SystemExit(f"expected exactly one complete CTC snapshot, found {len(cands)}: {cands}")
    ctc = cands[0]
    for p in (PREP, SCORE):
        if not p.is_file():
            raise SystemExit(f"scorer tool missing: {p}")

    # --- inventory of all patch dirs
    inventory = []
    valid_patched = {}  # (wave,pair,layer,dir) -> info
    for d in sorted(NC1.glob("D3-PATCH-MP[23]-*")):
        parts = d.name.split("-")
        # D3-PATCH-MP2-<pair>-L<6|18><HM|MH>
        wave, pair, cell = parts[2], "-".join(parts[3:-1]), parts[-1]
        layer = int(cell[1:-2]); direction = cell[-2:]
        pr_path = d / "patch_run.json"
        pr = json.loads(pr_path.read_text()) if pr_path.is_file() else {}
        applied = [it for it in pr.get("items", []) if it.get("patch_status") == "applied"]
        res_path = d / "evaluator/results.patched.json"
        entry = {"dir": d.name, "wave": wave, "pair": pair, "layer": layer, "direction": direction,
                 "patch_run_status": pr.get("status"), "n_applied_items": len(applied),
                 "has_results_patched": res_path.is_file()}
        if pr.get("status") == "COMPLETE" and len(applied) == 1 and res_path.is_file():
            recs = json.loads(res_path.read_text())["records"]
            if len(recs) == 1:
                it = applied[0]
                entry["valid"] = True
                entry["frames_patch_run"] = it.get("frames")
                entry["frames_result"] = recs[0].get("frames")
                entry["filename"] = recs[0].get("filename")
                entry["target"] = (pr.get("direction") or {}).get("target")
                entry["donor"] = (pr.get("direction") or {}).get("donor")
                valid_patched[(wave, pair, layer, direction)] = {
                    "dir": d, "results": res_path, "record": recs[0], "patch_item": it,
                    "target": entry["target"], "donor": entry["donor"]}
            else:
                entry["valid"] = False; entry["reason"] = f"records={len(recs)}"
        else:
            entry["valid"] = False
            entry["reason"] = f"patch_run_status={pr.get('status')} applied={len(applied)} results_patched={res_path.is_file()}"
        inventory.append(entry)

    # --- authoritative cells from the probe-score readout (mp23)
    mp23 = json.loads(MP23.read_text())
    expected_cells = []  # dicts with pair/wave/layer/dir + mp23 entry
    for row in mp23["rows"]:
        if "error" in row:
            continue
        for key, val in row.items():
            if isinstance(val, dict) and "score" in val and "_" in key:
                wave, cell = key.split("_", 1)
                import re as _re
                m = _re.fullmatch(r"L(\d+)(MH|HM)", cell)
                if not m:
                    continue
                expected_cells.append({"pair": row["pair"], "wave": wave,
                                       "layer": int(m.group(1)), "direction": m.group(2),
                                       "mp23": val, "j_probe": row.get("j")})
    if args.only_pair:
        expected_cells = [c for c in expected_cells if c["pair"] == args.only_pair]
    expected_cells.sort(key=lambda c: (c["pair"], c["layer"], c["direction"]))

    missing, selected = [], []
    for c in expected_cells:
        k = (c["wave"], c["pair"], c["layer"], c["direction"])
        info = valid_patched.get(k)
        suffix = "__replace" if c["direction"] == "HM" else "__base"
        if info is None:
            missing.append({**{kk: c[kk] for kk in ("pair", "wave", "layer", "direction")},
                            "reason": "no COMPLETE valid patch dir for mp23 cell"})
            continue
        exp_target = "mod" if c["direction"] == "HM" else "host"
        exp_donor = "host" if c["direction"] == "HM" else "mod"
        checks = {
            "frames_match_mp23": info["patch_item"].get("frames") == c["mp23"].get("frames")
                                and info["record"].get("frames") == c["mp23"].get("frames"),
            "filename_suffix": str(info["record"].get("filename", "")).endswith(suffix),
            "direction": info["target"] == exp_target and info["donor"] == exp_donor,
            "alpha1": all(s.get("alpha") == 1.0 for s in info["patch_item"].get("sites", [])),
        }
        selected.append({**c, "info": info, "checks": checks})
        if not all(checks.values()):
            missing.append({**{kk: c[kk] for kk in ("pair", "wave", "layer", "direction")},
                            "reason": f"check failures: {checks}"})

    # --- clean capture records
    cap_results = json.loads((CAPTURE_EVAL / "results.json").read_text())
    clean_by_filename = {r["filename"]: r for r in cap_results["records"]}
    cap_manifest = {}
    for line in (CAPTURE_EVAL / "eval_manifest.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            cap_manifest[row["filename"]] = row
    pairs = sorted({c["pair"] for c in expected_cells})

    # --- prepare recognition inputs (preserve path, unchanged scripts)
    prep_dir = work / "prepared"; prep_dir.mkdir(exist_ok=True)
    rc = run_cpu([str(PREP), str(CAPTURE_EVAL / "results.json"), str(prep_dir / "clean.json")],
                 work / "prepare_clean.log")
    if rc != 0:
        raise SystemExit(f"prepare clean failed rc={rc} (see {work}/prepare_clean.log)")
    clean_prep = json.loads((prep_dir / "clean.json").read_text())
    clean_refs = [r for r in clean_prep["references"]
                  if r["filename"].rsplit("__", 1)[0] in pairs]
    clean_recs = {}
    for r in clean_prep["records"]:
        if r["filename"].rsplit("__", 1)[0] in pairs:
            clean_recs[r["filename"]] = r

    combined_records = []
    # clean counterparts, neutralised IPA, condition by role
    for fn, r in sorted(clean_recs.items()):
        role = "clean_replace" if fn.endswith("__replace") else "clean_base"
        combined_records.append({**r, "condition": role, "ipa": r["ipa"].replace(EMPH, "")})
    # patched records, condition = wave_layerdir (e.g. MP2_L6HM)
    for s in selected:
        key = (s["wave"], s["pair"], s["layer"], s["direction"])
        tag = f"{s['wave']}_L{s['layer']}{s['direction']}"
        inp = prep_dir / f"{tag}__{s['pair']}.json"
        rc = run_cpu([str(PREP), str(s["info"]["results"]), str(inp)],
                     work / f"prepare_{tag}_{s['pair']}.log")
        if rc != 0:
            raise SystemExit(f"prepare patched {key} failed rc={rc}")
        prep = json.loads(inp.read_text())
        assert len(prep["records"]) == 1
        combined_records.append({**prep["records"][0], "condition": tag,
                                 "ipa": prep["records"][0]["ipa"].replace(EMPH, "")})
    combined = {"schema": "upb-native-free-running-recognition-input/1",
                "source": "merged prepare_recognition_input outputs (clean capture + selected patched)",
                "references": clean_refs, "records": combined_records,
                "effective_config": clean_prep.get("effective_config")}
    combined_path = work / "combined_recognition_input.json"
    combined_path.write_text(json.dumps(combined, ensure_ascii=False, indent=1))

    # --- target phone index per pair (recogniser phone_string space)
    target_idx, target_detail = {}, {}
    for pair in pairs:
        host_ipa = cap_manifest[pair + "__base"]["ipa"]
        mod_ipa = cap_manifest[pair + "__replace"]["ipa"]
        idx, detail = target_phone_index(host_ipa, mod_ipa)
        target_idx[pair] = idx; target_detail[pair] = detail

    # --- score (same scorer, cpu, same gate as preserve_score.sh)
    score_out = work / "recognition.json"
    rc = run_cpu([str(SCORE), "--results", str(combined_path), "--ctc-model-dir", str(ctc),
                  "--out", str(score_out), "--device", "cpu", "--max-real-per", "0.40",
                  "--reference-condition", "clean_replace"],
                 work / "recognition.log")
    if rc not in (0, 3) or not score_out.is_file():
        raise SystemExit(f"scorer failed rc={rc} (see {work}/recognition.log)")
    scored = json.loads(score_out.read_text())

    def item_features(item):
        ref, hyp = item["ref"], item["hyp"]
        subs, dels, ins, aligned_at = decompose(ref, hyp)
        ref_len = item["ref_len"]
        return {
            "per": (item["edits"] / ref_len) if ref_len else None,
            "edits": item["edits"], "ref_len": ref_len, "hyp_len": len(hyp),
            "subs": subs, "dels": dels, "ins": ins,
            "coverage": ((ref_len - dels) / ref_len) if ref_len else None,
            "decoded_nonempty": len(hyp) > 0,
            "hyp": "".join(hyp), "ref": "".join(ref),
            "aligned_at": aligned_at,
        }

    by_key = {}
    for it in scored["items"]:
        by_key[(it["condition"], it["filename"], it["seed"])] = it

    rows = []
    for s in selected:
        pair, layer, direction, wave = s["pair"], s["layer"], s["direction"], s["wave"]
        suffix = "__replace" if direction == "HM" else "__base"
        counterpart = "clean_replace" if direction == "HM" else "clean_base"  # task: HM vs clean-mod, MH vs clean-host
        tag = f"{wave}_L{layer}{direction}"
        p_item = by_key.get((tag, pair + suffix, 11))
        c_item = by_key.get((counterpart, pair + suffix, 11))
        clean_rec = clean_by_filename[pair + suffix]
        ti = target_idx.get(pair)
        row = {"pair": pair, "wave": wave, "layer": layer, "direction": direction,
               "cell": f"L{layer}{direction}", "checks": s["checks"],
               "patched_dir": s["info"]["dir"].name,
               "patched_frames": s["info"]["record"].get("frames"),
               "patched_frames_patch_run": s["info"]["patch_item"].get("frames"),
               "clean_frames": clean_rec.get("frames"),
               "patched_hit_max": s["info"]["record"].get("hit_max_frames"),
               "clean_hit_max": clean_rec.get("hit_max_frames"),
               "patched_duration_s": s["info"]["record"].get("duration_s"),
               "clean_duration_s": clean_rec.get("duration_s"),
               "probe_score": s["mp23"].get("score"), "probe_retained": s["mp23"].get("retained"),
               "j_probe": s.get("j_probe"), "target_index_recogniser": ti,
               "target_detail": target_detail.get(pair)}
        row["frames_ratio"] = (row["patched_frames"] / row["clean_frames"]
                               if row["patched_frames"] and row["clean_frames"] else None)
        for pre, item, rec in (("patched", p_item, s["info"]["record"]), ("clean", c_item, clean_rec)):
            if item is None:
                row[pre] = None
                continue
            f = item_features(item)
            aligned = f["aligned_at"].get(ti) if ti is not None else None
            row[pre] = {kk: f[kk] for kk in ("per", "edits", "ref_len", "hyp_len", "subs", "dels", "ins",
                                             "coverage", "decoded_nonempty", "hyp", "ref")}
            row[pre].update({
                "frames_scorer": item.get("frames"), "hit_max_frames": item.get("hit_max_frames"),
                "target_aligned": (aligned is not None) if ti is not None else None,
                "target_hyp": aligned, "target_is_z": (aligned == "z") if ti is not None else None,
                "wav_file": rec.get("wav_file")})
        row["delta_per"] = (row["patched"]["per"] - row["clean"]["per"]
                            if row.get("patched") and row.get("clean") else None)
        row["delta_coverage"] = (row["patched"]["coverage"] - row["clean"]["coverage"]
                                 if row.get("patched") and row.get("clean") else None)
        row["delta_dels"] = (row["patched"]["dels"] - row["clean"]["dels"]
                             if row.get("patched") and row.get("clean") else None)
        rows.append(row)

    def agg(group):
        def med(path):
            return median([r[path] if "." not in path else
                           (r["patched"] if path.startswith("patched.") else r["clean"])[path.split(".", 1)[1]]
                           for r in group if r.get("patched") and r.get("clean")])
        def frac_target(pre):
            xs = [r[pre]["target_aligned"] for r in group if r.get(pre) and r[pre]["target_aligned"] is not None]
            return (sum(1 for x in xs if x) / len(xs)) if xs else None
        ratios = [r["frames_ratio"] for r in group]
        return {
            "n": len(group),
            "waves": dict(sorted({w: sum(1 for r in group if r["wave"] == w) for w in {r["wave"] for r in group}}.items())),
            "frames_ratio": {"median": median(ratios), "q25": quantile(ratios, 0.25),
                             "q75": quantile(ratios, 0.75), "min": min(ratios) if ratios else None,
                             "max": max(ratios) if ratios else None,
                             "frac_below_0.9": (sum(1 for x in ratios if x < 0.9) / len(ratios)) if ratios else None,
                             "frac_below_0.8": (sum(1 for x in ratios if x < 0.8) / len(ratios)) if ratios else None},
            "per_patched_median": med("patched.per"), "per_clean_median": med("clean.per"),
            "per_patched_corpus": (sum(r["patched"]["edits"] for r in group if r.get("patched")) /
                                   max(1, sum(r["patched"]["ref_len"] for r in group if r.get("patched")))),
            "per_clean_corpus": (sum(r["clean"]["edits"] for r in group if r.get("clean")) /
                                 max(1, sum(r["clean"]["ref_len"] for r in group if r.get("clean")))),
            "delta_per": {"median": med("delta_per"),
                          "mean": (sum(r["delta_per"] for r in group if r["delta_per"] is not None) /
                                   max(1, sum(1 for r in group if r["delta_per"] is not None))),
                          "q25": quantile([r["delta_per"] for r in group], 0.25),
                          "q75": quantile([r["delta_per"] for r in group], 0.75),
                          "frac_gt_0.05": (sum(1 for r in group if (r["delta_per"] or 0) > 0.05) / len(group)) if group else None,
                          "frac_gt_0.10": (sum(1 for r in group if (r["delta_per"] or 0) > 0.10) / len(group)) if group else None},
            "coverage_patched_median": med("patched.coverage"),
            "coverage_clean_median": med("clean.coverage"),
            "delta_coverage_median": med("delta_coverage"),
            "del_rate_patched_median": median([(r["patched"]["dels"] / r["patched"]["ref_len"]) if r.get("patched") and r["patched"]["ref_len"] else None for r in group]),
            "del_rate_clean_median": median([(r["clean"]["dels"] / r["clean"]["ref_len"]) if r.get("clean") and r["clean"]["ref_len"] else None for r in group]),
            "target_aligned_frac_patched": frac_target("patched"),
            "target_aligned_frac_clean": frac_target("clean"),
            "hit_max_patched": sum(1 for r in group if r["patched_hit_max"]),
            "hit_max_clean": sum(1 for r in group if r["clean_hit_max"]),
        }

    cells = {}
    for layer in (6, 18):
        for direction in ("MH", "HM"):
            g = [r for r in rows if r["layer"] == layer and r["direction"] == direction]
            cells[f"L{layer}{direction}"] = agg(g)
            clean_g = [r for r in g if (r["frames_ratio"] or 0) >= 0.8
                       and not r["patched_hit_max"] and not r["clean_hit_max"]]
            cells[f"L{layer}{direction}__clean_subset"] = {**agg(clean_g), "note": "frames_ratio>=0.8 and neither hit max frames"}
    overall = agg(rows)
    corr = {"spearman_frames_ratio_vs_delta_per_all": spearman([r["frames_ratio"] for r in rows],
                                                               [r["delta_per"] for r in rows]),
            "per_direction": {}}
    for direction in ("MH", "HM"):
        g = [r for r in rows if r["direction"] == direction]
        corr["per_direction"][direction] = spearman([r["frames_ratio"] for r in g],
                                                   [r["delta_per"] for r in g])

    out = {
        "schema": "upb-patch-integrity/1",
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "only_pair": args.only_pair,
        "provenance": {
            "prepare_script": str(PREP), "prepare_sha256": sha256(PREP),
            "score_script": str(SCORE), "score_sha256": sha256(SCORE),
            "ctc_snapshot": str(ctc), "ctc_vocab_sha256": sha256(ctc / "vocab.json"),
            "ctc_config_sha256": sha256(ctc / "config.json"),
            "mp23_analysis": str(MP23), "mp23_sha256": sha256(MP23),
            "capture_results": str(CAPTURE_EVAL / "results.json"),
            "capture_results_sha256": sha256(CAPTURE_EVAL / "results.json"),
            "combined_recognition_input": str(combined_path),
            "combined_recognition_input_sha256": sha256(combined_path),
            "scorer_out": str(score_out), "scorer_out_sha256": sha256(score_out),
            "scorer_rc": rc, "scorer_status": scored.get("status"),
            "real_speech_floor": scored.get("real_speech_floor"),
            "valid_languages": scored.get("valid_languages"),
            "pythonpath_env": os.environ.get("PYTHONPATH", ""),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "definitions": {
            "frames_ratio": "patched frames (patch_run applied item / results.patched record) / clean same-text frames (capture evaluator results, __base for MH, __replace for HM)",
            "per": "scorer item edits/ref_len vs generation-text IPA with U+02E4 stripped (neutral base phones)",
            "delta_per": "PER patched minus PER clean same-text counterpart, paired by pair",
            "coverage": "(ref_len - deletions)/ref_len from Levenshtein alignment of scorer ref/hyp (fraction of expected phones not deleted)",
            "target_aligned": "hypothesis phone aligned to the target ref index (single inserted-emphatic mapping, see target_detail) is not None",
        },
        "inventory": inventory,
        "n_patch_dirs": len(inventory),
        "n_valid_patch_dirs": sum(1 for e in inventory if e.get("valid")),
        "expected_cells_from_mp23": len(expected_cells),
        "selected_cells": len(selected),
        "missing_cells": missing,
        "target_detail": target_detail,
        "cells": cells, "overall": overall, "correlations": corr,
        "rows": rows,
    }
    out["finished_utc"] = datetime.now(timezone.utc).isoformat()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    print(f"dirs={len(inventory)} valid={out['n_valid_patch_dirs']} expected_cells={len(expected_cells)} "
          f"selected={len(selected)} missing={len(missing)} scorer_status={scored.get('status')} rc={rc}")
    print(f"real_floor={json.dumps(scored.get('real_speech_floor'))} valid={scored.get('valid_languages')}")
    for name, a in cells.items():
        if name.endswith("__clean_subset"):
            continue
        fr = a["frames_ratio"]; dp = a["delta_per"]
        print(f"{name:8s} n={a['n']:2d} waves={a['waves']} frames_ratio_med={fr['median']:.3f} "
              f"[{fr['q25']:.3f},{fr['q75']:.3f}] min={fr['min']:.3f} <0.9:{fr['frac_below_0.9']:.2f} "
              f"PER pat={a['per_patched_median']:.3f} clean={a['per_clean_median']:.3f} "
              f"dPER_med={dp['median']:+.3f} mean={dp['mean']:+.3f} >0.05:{dp['frac_gt_0.05']:.2f} "
              f"cov pat={a['coverage_patched_median']:.3f} clean={a['coverage_clean_median']:.3f} "
              f"tgt_al pat={a['target_aligned_frac_patched']} clean={a['target_aligned_frac_clean']} "
              f"delrate pat={a['del_rate_patched_median']:.3f} clean={a['del_rate_clean_median']:.3f}")
    print(f"overall  n={overall['n']} frames_ratio_med={overall['frames_ratio']['median']:.3f} "
          f"dPER_med={overall['delta_per']['median']:+.3f} cov_pat={overall['coverage_patched_median']:.3f} "
          f"cov_clean={overall['coverage_clean_median']:.3f} spearman={corr['spearman_frames_ratio_vs_delta_per_all']}")
    for r in rows:
        p = r.get("patched") or {}; c = r.get("clean") or {}
        print(f"ROW {r['pair'][-8:]} {r['wave']} L{r['layer']}{r['direction']} fr={r['frames_ratio']:.3f} "
              f"({r['patched_frames']}/{r['clean_frames']}) PER {p.get('per')} vs {c.get('per')} "
              f"dPER={r['delta_per']} cov {p.get('coverage')} vs {c.get('coverage')} "
              f"del {p.get('dels')}/{p.get('ref_len')} vs {c.get('dels')}/{c.get('ref_len')} "
              f"sub {p.get('subs')} vs {c.get('subs')} ins {p.get('ins')} vs {c.get('ins')} "
              f"tgt {p.get('target_aligned')}/{p.get('target_hyp')} vs {c.get('target_aligned')}/{c.get('target_hyp')} "
              f"probe_ret={r['probe_retained']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
