#!/usr/bin/env python3
"""Neon #11 Stage-0 CPU audit: prompt/target trailing-silence, EOS margins, ES over-trim, DEACQ-S23 provenance.

Existing artifacts only, CPU only (run on a DGX via $STAGE/cpu.sh, PYTHONPATH=<pinned STIT>/src).
Sections A-F write CSVs + summary.json to the output dir given as argv[1].

Estimator discipline (predeclared):
- Trail = stit.speech_bounds.measure trail_s_est (level-independent energy estimate) unless labelled
  "builder" (stit.audio.analyze speech_end_est, the trim builder's own estimator).
- Training/eval prompt segment = first prompt_seconds (5.0 in every arm config / evaluator voice_sec)
  of the resolved prompt_audio file, exactly as cache_audio_rows truncates pwav[..., :prompt_s*sr]
  (native-sr timing; the trainer resamples to 24 kHz first, which does not change segment duration).
- EOS margin: stit.eos_margin.item_facts/analyze at thr=-1.0 (every recognition effective_config),
  frame_rate 12.5. speech_end = speech_bounds end, admitted as "verified" only when stit.audio.analyze
  agrees within 0.30 s (dual-energy agreement; NOT recogniser-verified - deviation from the stit
  docstring definition is labelled wherever the numbers are used). Sensitivity: all bounds-found items.
- Capped = recognition hit_max_frames.
"""
from __future__ import annotations
import csv, hashlib, json, os, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/home/gabriele/upb-runtime")
NC1 = ROOT / "exp" / "nc1"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PROMPT_S = 5.0
RNG = np.random.RandomState(20261218)

from stit import speech_bounds as SB            # noqa: E402
from stit.audio import analyze as audio_analyze  # noqa: E402
from stit import eos_margin as EOSM              # noqa: E402
import stit as _stit                            # noqa: E402

print("stit version:", getattr(_stit, "__version__", "?"), "src:", _stit.__file__, flush=True)
try:
    import subprocess
    print("stit git HEAD:", subprocess.check_output(
        ["git", "-C", str(ROOT / "stit" / "current"), "rev-parse", "HEAD"], text=True).strip(), flush=True)
except Exception as e:
    print("stit git HEAD: ?", e, flush=True)

SUMMARY = {}

# ---------------------------------------------------------------- helpers
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

_bounds_cache = {}
def bounds_of(path):
    p = str(path)
    if p not in _bounds_cache:
        try:
            _bounds_cache[p] = SB.measure_file(p)
        except Exception as e:
            _bounds_cache[p] = {"error": f"{type(e).__name__}: {e}", "speech_found": False,
                                "trail_s_est": None, "total_s": None, "speech_end_s_est": None}
    return _bounds_cache[p]

_seg_cache = {}
def segment_bounds(path, seconds=PROMPT_S):
    """speech_bounds on the first `seconds` of the file (trainer prompt segment)."""
    key = (str(path), seconds)
    if key in _seg_cache:
        return _seg_cache[key]
    try:
        x, sr = sf.read(str(path), dtype="float64", always_2d=True)
        mono = x.mean(axis=1)
        seg = mono[: int(round(seconds * sr))]
        m = SB.measure(seg, sr)
        m = dict(m); m["seg_s"] = round(len(seg) / sr, 3) if sr else 0.0
        m["file_s"] = round(len(mono) / sr, 3) if sr else 0.0
    except Exception as e:
        m = {"error": f"{type(e).__name__}: {e}", "speech_found": False, "trail_s_est": None,
             "total_s": None, "speech_end_s_est": None, "seg_s": None, "file_s": None}
    _seg_cache[key] = m
    return m

_analyze_cache = {}
def analyze_end(path):
    p = str(path)
    if p not in _analyze_cache:
        try:
            _analyze_cache[p] = audio_analyze(p).get("speech_end_est")
        except Exception:
            _analyze_cache[p] = None
    return _analyze_cache[p]

def dist_stats(vals):
    v = sorted(float(x) for x in vals if x is not None)
    if not v:
        return {"n": 0}
    a = np.asarray(v)
    return {"n": len(v), "min": round(float(a.min()), 3), "median": round(float(np.percentile(a, 50)), 3),
            "p90": round(float(np.percentile(a, 90)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "max": round(float(a.max()), 3), "mean": round(float(a.mean()), 3),
            "frac_gt_0.25": round(float((a > 0.25).mean()), 4), "frac_gt_0.5": round(float((a > 0.5).mean()), 4),
            "frac_gt_1.0": round(float((a > 1.0).mean()), 4)}

def boot_ci_of_mean(diffs, B=10000, seed=7):
    d = np.asarray([x for x in diffs if x is not None], dtype=float)
    if len(d) == 0:
        return {"n": 0}
    rng = np.random.RandomState(seed)
    means = d[rng.randint(0, len(d), size=(B, len(d)))].mean(axis=1)
    return {"n": int(len(d)), "mean": round(float(d.mean()), 4),
            "median": round(float(np.median(d)), 4),
            "ci95_mean": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
            "frac_negative": round(float((d < 0).mean()), 4)}

def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 5:
        return {"n": len(pairs), "rho": None}
    xa = np.asarray([p[0] for p in pairs]); ya = np.asarray([p[1] for p in pairs])
    def rank(v):
        order = np.argsort(v); r = np.empty(len(v), dtype=float); r[order] = np.arange(len(v))
        # average ties
        sv = v[order]; i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = rank(xa), rank(ya)
    rho = float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else None
    return {"n": len(pairs), "rho": round(rho, 4) if rho is not None else None}

def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

def write_csv(name, rows):
    if not rows:
        rows = [{}]
    fields = list(rows[0].keys())
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"wrote {name}: {len(rows)} rows", flush=True)
    return rows

# trainer pool resolution: verbatim copies of read_manifest / assign_independent_prompts from
# runtime/cpe/bin/train_cpe_distill.py (md5 recorded below), T.filtered semantics from upbn/train.py:107.
def read_manifest(path, limit=0, path_map=()):
    rows = []; seen = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["filename"] in seen:
            continue
        seen.add(r["filename"])
        for old, new in path_map:
            if str(r["audio"]).startswith(old):
                r["audio"] = new + str(r["audio"])[len(old):]
                break
        rows.append(r)
        if limit and len(rows) >= limit:
            break
    return rows

def assign_independent_prompts(rows, pool, seed):
    by_spk = defaultdict(list)
    for r in pool:
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    kept, dropped = [], 0
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):
            kept.append({**r, "prompt_filename": r["filename"]})
            continue
        mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))]
                        if m["filename"] != r["filename"]), key=lambda m: m["filename"])
        if not mates:
            dropped += 1
            continue
        pick = mates[random.Random(f"{seed}:{r['filename']}").randrange(len(mates))]
        kept.append({**r, "prompt_audio": pick["audio"], "prompt_filename": pick["filename"]})
    return kept, dropped

def filtered(rows, languages):
    return [r for r in rows if not languages or str(r.get("language")) in languages]

def resolve_pool(cfg, pool_kind):
    """Replicate acquire3 pool construction for donor/replay; returns (kept_rows_with_prompt, dropped, meta)."""
    if pool_kind == "donor":
        raw = [r for r in read_manifest(cfg["donor_manifest"]) if str(r.get("language")) == cfg["donor_language"]]
        if cfg.get("max_donor_rows"):
            raw = sorted(raw, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[: cfg["max_donor_rows"]]
        kept, dropped = assign_independent_prompts(raw, raw, cfg["seed"])
        return kept, dropped, {"pool_rows_before_assign": len(raw)}
    langs = {x.strip() for x in cfg["replay_languages"].split(",") if x.strip()}
    raw = filtered(read_manifest(cfg["replay_manifest"]), langs)
    if cfg.get("max_replay_rows") and not cfg.get("replay_stratified"):
        raw = sorted(raw, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[: cfg["max_replay_rows"]]
    kept, dropped = assign_independent_prompts(raw, raw, cfg["seed"] + 2)
    return kept, dropped, {"pool_rows_before_assign": len(raw)}

TCP_MD5 = md5_file(ROOT.parent / "upb" / "runtime" / "cpe" / "bin" / "train_cpe_distill.py") \
    if (ROOT.parent / "upb" / "runtime" / "cpe" / "bin" / "train_cpe_distill.py").exists() else None
SUMMARY["trainer_source_md5_train_cpe_distill"] = TCP_MD5
print("train_cpe_distill md5:", TCP_MD5, flush=True)

# ================================================================ A. post-trim target trails
print("\n=== A. target trails ===", flush=True)
MANIFESTS_A = {
    "trim2_replay": (ROOT / "staging-trim2" / "replay_trim.jsonl", ROOT / "staging-trim2" / "replay_trim.receipt.json"),
    "trim3_replay_dees": (ROOT / "staging-trim3" / "replay_dees_trim.jsonl", ROOT / "staging-trim3" / "replay_dees_trim.receipt.json"),
    "trim4_pt_donor": (ROOT / "staging-trim4" / "pt_dose" / "R1.jsonl", ROOT / "staging-trim4" / "pt_dose" / "R1.receipt.json"),
    "trim2_es_donor_EXTRA": (ROOT / "staging-trim2" / "es_dose" / "R1.jsonl", ROOT / "staging-trim2" / "es_dose" / "R1.receipt.json"),
}
rowsA = []
secA = {}
for label, (man, recp) in MANIFESTS_A.items():
    mrows = read_jsonl(man)
    receipt = json.loads(Path(recp).read_text())
    per_row = {r["row"]: r for r in receipt["per_row"]}
    assert len(per_row) == len(mrows), (label, len(per_row), len(mrows))
    trails_by_lang = defaultdict(list); trails_by_action = defaultdict(list)
    n_nofound = 0; builder_post = []
    for i, r in enumerate(mrows):
        pr = per_row[i]
        assert pr["filename"] == r.get("filename"), (label, i)
        b = bounds_of(r["audio"])
        trail = b.get("trail_s_est")
        if b.get("speech_found") is not True:
            n_nofound += 1
        # builder-estimator post-trim trail (by construction): trimmed -> total_after - builder_end; verbatim -> source trail
        if pr["action"] == "trim":
            bp = round(pr["target_seconds_exact"] - pr["speech_end_est_s"], 3) if pr["speech_end_est_s"] is not None else None
        elif pr["action"] == "verbatim":
            bp = pr["trail_s_exact"]
        else:
            bp = None
        if bp is not None:
            builder_post.append(bp)
        if trail is not None:
            trails_by_lang[str(r["language"])].append(trail)
            trails_by_action[pr["action"]].append(trail)
        rowsA.append({"manifest": label, "row": i, "filename": r.get("filename"), "language": r.get("language"),
                      "builder_action": pr["action"], "audio": r["audio"], "is_trimmed_copy": pr["action"] == "trim",
                      "builder_trail_source_s": pr["trail_s_exact"], "builder_speech_end_est_s": pr["speech_end_est_s"],
                      "builder_cut_s": pr["cut_s"], "builder_post_trail_s": bp,
                      "bounds_total_s": b.get("total_s"), "bounds_end_s": b.get("speech_end_s_est"),
                      "bounds_trail_s": trail, "bounds_found": b.get("speech_found"),
                      "duration_field": r.get("duration"), "self_prompt": bool(r.get("self_prompt")),
                      "has_prompt_audio": bool(r.get("prompt_audio"))})
    all_t = [v for vs in trails_by_lang.values() for v in vs]
    secA[label] = {
        "manifest": str(man), "rows": len(mrows), "receipt_trimmed_rows": receipt["trimmed_rows"],
        "receipt_verbatim_rows": receipt["verbatim_rows"], "receipt_no_speech_rows": receipt["verbatim_no_speech_rows"],
        "bounds_no_speech_found_rows": n_nofound,
        "bounds_trail_overall": dist_stats(all_t),
        "builder_post_trail_overall": dist_stats(builder_post),
        "bounds_trail_by_action": {k: dist_stats(v) for k, v in sorted(trails_by_action.items())},
        "bounds_trail_by_language": {k: dist_stats(v) for k, v in sorted(trails_by_lang.items())},
    }
    print(label, secA[label]["bounds_trail_overall"], "nofound:", n_nofound, flush=True)
write_csv("A_target_trails_rows.csv", rowsA)
SUMMARY["A_target_trails"] = secA

# ================================================================ B. training prompt trails
print("\n=== B. training prompts ===", flush=True)
ARMS_B = ["SEQTRIM-S11", "SEQTRIM-S23", "SEQSTEP3TRIM2-S11", "SEQSTEP3TRIM2-S23"]
rowsB = []
secB = {}
for arm in ARMS_B:
    cfg = json.loads((NC1 / arm / "train" / "config.json").read_text())
    assert cfg["prompt_seconds"] == PROMPT_S, (arm, cfg["prompt_seconds"])
    secB[arm] = {}
    for pool_kind in ("donor", "replay"):
        kept, dropped, meta = resolve_pool(cfg, pool_kind)
        # validation against the arm's own config bookkeeping
        exp_dropped = cfg["dropped_prompt"][0 if pool_kind == "donor" else 2]
        exp_rows = cfg["donor_rows"] if pool_kind == "donor" else cfg["replay_rows"]
        by_lang = defaultdict(int)
        segs = []; segs_self = []; segs_mate = []; n_long_target = 0
        long_check = 0
        for r in kept:
            by_lang[str(r["language"])] += 1
            resolution = "self_kept" if (r.get("self_prompt") and r.get("prompt_audio")
                                          and r.get("prompt_filename") == r["filename"]
                                          and str(r.get("prompt_audio")) == str(r.get("_orig_prompt_audio", r.get("prompt_audio")))) else None
            # resolution type: self_kept iff the row kept its manifest prompt (assign leaves it untouched);
            # detect by re-deriving: self_kept rows have prompt_filename == own filename AND self_prompt flag.
            resolution = "self_kept" if (r.get("self_prompt") and r.get("prompt_filename") == r["filename"]
                                         and r.get("prompt_audio")) else "mate_assigned"
            sb = segment_bounds(r["prompt_audio"])
            trail = sb.get("trail_s_est")
            if trail is not None:
                segs.append(trail)
                (segs_self if resolution == "self_kept" else segs_mate).append(trail)
            pfile_trail = bounds_of(r["prompt_audio"]).get("trail_s_est")
            tb = bounds_of(r["audio"])
            if tb.get("total_s") is not None and tb["total_s"] > cfg["max_seconds"]:
                n_long_target += 1
            rowsB.append({"arm": arm, "pool": pool_kind, "filename": r["filename"], "language": r.get("language"),
                          "speaker": r.get("speaker"), "resolution": resolution,
                          "self_prompt_flag": bool(r.get("self_prompt")),
                          "prompt_filename": r.get("prompt_filename"), "prompt_audio": r.get("prompt_audio"),
                          "prompt_is_staging_trim_copy": ("staging-trim" in str(r.get("prompt_audio")) and "/audio/" in str(r.get("prompt_audio"))),
                          "target_audio": r.get("audio"),
                          "prompt_file_s": sb.get("file_s"), "prompt_seg_s": sb.get("seg_s"),
                          "prompt_seg_trail_s": trail, "prompt_seg_found": sb.get("speech_found"),
                          "prompt_file_trail_s": pfile_trail,
                          "target_bounds_total_s": tb.get("total_s"), "target_bounds_trail_s": tb.get("trail_s_est")})
        entry = {"manifest": cfg["donor_manifest"] if pool_kind == "donor" else cfg["replay_manifest"],
                 "rows_before_assign": meta["pool_rows_before_assign"], "kept": len(kept), "dropped_no_mate": dropped,
                 "config_dropped_prompt": exp_dropped, "dropped_match": dropped == exp_dropped,
                 "config_rows": exp_rows, "rows_match": len(kept) == exp_rows,
                 "rows_by_language": dict(sorted(by_lang.items())),
                 "n_self_kept": len(segs_self), "n_mate_assigned": len(segs_mate),
                 "n_target_over_max_seconds(cache_would_drop)": n_long_target,
                 "seg_trail_overall": dist_stats(segs), "seg_trail_self_kept": dist_stats(segs_self),
                 "seg_trail_mate_assigned": dist_stats(segs_mate)}
        if pool_kind == "replay":
            entry["config_replay_rows_by_language"] = cfg.get("replay_rows_by_language")
        secB[arm][pool_kind] = entry
        print(arm, pool_kind, entry["seg_trail_overall"], "self:", entry["n_self_kept"], "mate:", entry["n_mate_assigned"],
              "dropped_match:", entry["dropped_match"], "rows_match:", entry["rows_match"], flush=True)
write_csv("B_training_prompt_trails_rows.csv", rowsB)
# pooled-by-manifest view (same manifest used by two arms with different mate draws)
pooledB = {}
by_man = defaultdict(list)
for r in rowsB:
    key = (r["pool"],)
    by_man[key].append(r)
# group by underlying manifest via arm config mapping
man_of = {}
for arm in ARMS_B:
    cfg = json.loads((NC1 / arm / "train" / "config.json").read_text())
    man_of[(arm, "donor")] = cfg["donor_manifest"]; man_of[(arm, "replay")] = cfg["replay_manifest"]
bym = defaultdict(list); bym_self = defaultdict(list); bym_mate = defaultdict(list)
for r in rowsB:
    m = man_of[(r["arm"], r["pool"])]
    if r["prompt_seg_trail_s"] is not None:
        bym[m].append(r["prompt_seg_trail_s"])
        (bym_self if r["resolution"] == "self_kept" else bym_mate)[m].append(r["prompt_seg_trail_s"])
for m in sorted(bym):
    pooledB[m] = {"n_arm_rows": len(bym[m]), "seg_trail": dist_stats(bym[m]),
                  "seg_trail_self_kept": dist_stats(bym_self.get(m, [])),
                  "seg_trail_mate_assigned": dist_stats(bym_mate.get(m, []))}
SUMMARY["B_training_prompts"] = {"per_arm_pool": secB, "pooled_by_manifest": pooledB}
# manifest-level self_prompt coverage (raw manifests)
cov = {}
for mpath in sorted({man_of[k] for k in man_of}):
    mr = read_manifest(mpath)
    cov[mpath] = {"rows_deduped": len(mr),
                  "frac_self_prompt_with_prompt_audio": round(
                      sum(1 for r in mr if r.get("self_prompt") and r.get("prompt_audio")) / max(1, len(mr)), 4),
                  "frac_has_prompt_audio": round(sum(1 for r in mr if r.get("prompt_audio")) / max(1, len(mr)), 4),
                  "by_language_self_frac": {}}
    bl = defaultdict(list)
    for r in mr:
        bl[str(r["language"])].append(bool(r.get("self_prompt") and r.get("prompt_audio")))
    cov[mpath]["by_language_self_frac"] = {k: {"n": len(v), "frac_self": round(sum(v) / len(v), 4)}
                                           for k, v in sorted(bl.items())}
SUMMARY["B_manifest_prompt_coverage"] = cov

# ================================================================ C. eval prompts + capped correlation
print("\n=== C. eval prompts ===", flush=True)
PANELS = {
    "PV": {"gen_parent": "DEACQ-S11PV500-EMA", "gen_dir": "gen_pv",
           "all_arm_parents": ["DEACQ-S11PV500-EMA", "DEACQ-S23PV500-EMA", "SEQTRIM-S11PV500-EMA", "SEQTRIM-S23PV500-EMA",
                               "SEQSTEP3TRIM2-S11PV500-EMA", "SEQSTEP3TRIM2-S23PV500-EMA"]},
    "DE": {"gen_parent": "DEACQ-S11E500-EMA", "gen_dir": "gen_de500",
           "all_arm_parents": ["DEACQ-S11E500-EMA", "DEACQ-S23E500-EMA", "SEQTRIM-S11DE-EMA", "SEQTRIM-S23DE-EMA",
                               "SEQSTEP3TRIM2-S11DE-EMA", "SEQSTEP3TRIM2-S23DE-EMA"]},
}
rowsC = []; secC = {}
eval_prompt_trail = {}   # (panel, filename) -> seg trail
for panel, spec in PANELS.items():
    hashes = {}
    for parent in spec["all_arm_parents"]:
        p = NC1 / parent / spec["gen_dir"] / "eval_manifest.jsonl"
        hashes[parent] = md5_file(p) if p.exists() else "MISSING"
    man = read_jsonl(NC1 / spec["gen_parent"] / spec["gen_dir"] / "eval_manifest.jsonl")
    uniq_prompt_files = {str(r["prompt_audio"]) for r in man}
    trails = []; by_lang = defaultdict(list)
    for r in man:
        sb = segment_bounds(r["prompt_audio"])
        t = sb.get("trail_s_est")
        eval_prompt_trail[(panel, r["filename"])] = t
        if t is not None:
            trails.append(t); by_lang[str(r["language"])].append(t)
        rowsC.append({"panel": panel, "filename": r["filename"], "language": r.get("language"),
                      "prompt_audio": r.get("prompt_audio"), "prompt_policy": r.get("prompt_policy"),
                      "self_prompt": bool(r.get("self_prompt")),
                      "prompt_file_s": sb.get("file_s"), "prompt_seg_s": sb.get("seg_s"),
                      "prompt_seg_trail_s": t, "prompt_seg_found": sb.get("speech_found")})
    secC[panel] = {"eval_manifest_md5_by_arm": hashes, "eval_manifest_identical_all_arms": len(set(hashes.values())) == 1,
                   "n_items": len(man), "n_unique_prompt_files": len(uniq_prompt_files),
                   "seg_trail_overall": dist_stats(trails),
                   "seg_trail_by_language": {k: dist_stats(v) for k, v in sorted(by_lang.items())}}
    print(panel, secC[panel]["seg_trail_overall"], "unique_prompts:", len(uniq_prompt_files),
          "identical:", secC[panel]["eval_manifest_identical_all_arms"], flush=True)
write_csv("C_eval_prompt_trails.csv", rowsC)

def load_recognition(parent):
    p = NC1 / parent / f"{parent}_preserve" / "recognition.json"
    return json.loads(p.read_text()), p

def perm_test_mean_diff(a, b, B=20000, seed=3):
    a = [x for x in a if x is not None]; b = [x for x in b if x is not None]
    if not a or not b:
        return {"n_a": len(a), "n_b": len(b)}
    obs = float(np.mean(a) - np.mean(b))
    pool = np.asarray(a + b); rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(B):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs):
            cnt += 1
    return {"n_a": len(a), "n_b": len(b), "mean_a": round(float(np.mean(a)), 4), "mean_b": round(float(np.mean(b)), 4),
            "median_a": round(float(np.median(a)), 4), "median_b": round(float(np.median(b)), 4),
            "mean_diff_a_minus_b": round(obs, 4), "perm_p_two_sided": round((cnt + 1) / (B + 1), 4)}

corrC = {}
for seed_arm, parent in [("s11", "SEQSTEP3TRIM2-S11PV500-EMA"), ("s23", "SEQSTEP3TRIM2-S23PV500-EMA")]:
    rec, _ = load_recognition(parent)
    valid = rec.get("valid_languages") or {}
    # dedupe items by (filename, seed)
    for gseed in (11, 29):
        items = [it for it in rec["items"] if it.get("seed") == gseed and valid.get(it.get("language"), False)]
        capped_tr = [eval_prompt_trail.get(("PV", it["filename"])) for it in items if it.get("hit_max_frames")]
        noncap_tr = [eval_prompt_trail.get(("PV", it["filename"])) for it in items if not it.get("hit_max_frames")]
        corrC[f"PV_STEP3TRIM2_{seed_arm}_seed{gseed}"] = {
            "valid_languages": valid, "n_valid_items": len(items),
            "n_capped_valid": sum(1 for it in items if it.get("hit_max_frames")),
            "capped_items": [{"filename": it["filename"], "language": it.get("language"),
                              "prompt_trail_s": eval_prompt_trail.get(("PV", it["filename"]))}
                             for it in items if it.get("hit_max_frames")],
            "capped_vs_noncapped_prompt_trail": perm_test_mean_diff(capped_tr, noncap_tr)}
        print("corr PV", seed_arm, "seed", gseed, corrC[f"PV_STEP3TRIM2_{seed_arm}_seed{gseed}"]
              ["capped_vs_noncapped_prompt_trail"], flush=True)
    # pooled across gen seeds 11+29 (the preregistered valid-caps count pools both seeds)
    items_all = [it for it in rec["items"] if valid.get(it.get("language"), False)]
    capped_any = {}
    for it in items_all:
        capped_any[it["filename"]] = capped_any.get(it["filename"], False) or bool(it.get("hit_max_frames"))
    capped_tr = [eval_prompt_trail.get(("PV", fn)) for fn, c in capped_any.items() if c]
    noncap_tr = [eval_prompt_trail.get(("PV", fn)) for fn, c in capped_any.items() if not c]
    corrC[f"PV_STEP3TRIM2_{seed_arm}_pooledseeds"] = {
        "n_valid_items_pooled_rows": len(items_all), "n_valid_filenames": len(capped_any),
        "n_capped_any_seed": sum(1 for c in capped_any.values() if c),
        "capped_any_items": [{"filename": fn, "prompt_trail_s": eval_prompt_trail.get(("PV", fn))}
                             for fn, c in sorted(capped_any.items()) if c],
        "capped_vs_noncapped_prompt_trail": perm_test_mean_diff(capped_tr, noncap_tr)}
    print("corr PV pooled", seed_arm, corrC[f"PV_STEP3TRIM2_{seed_arm}_pooledseeds"]
          ["capped_vs_noncapped_prompt_trail"], flush=True)
# paired across arms: which step first capped (either gen seed, valid = intersection across the 3 arms)
for lineage_seed, parents in [("s11", ["DEACQ-S11PV500-EMA", "SEQTRIM-S11PV500-EMA", "SEQSTEP3TRIM2-S11PV500-EMA"]),
                              ("s23", ["DEACQ-S23PV500-EMA", "SEQTRIM-S23PV500-EMA", "SEQSTEP3TRIM2-S23PV500-EMA"])]:
    caps = {}
    valid_all = None
    for step_i, parent in enumerate(parents):
        rec, _ = load_recognition(parent)
        v = {k for k, val in (rec.get("valid_languages") or {}).items() if val}
        valid_all = v if valid_all is None else (valid_all & v)
        for it in rec["items"]:
            cur = caps.setdefault(it["filename"], [False, False, False])
            cur[step_i] = cur[step_i] or bool(it.get("hit_max_frames"))
    groups = defaultdict(list)
    for fn, pat in caps.items():
        lang = fn.split("__")[0]
        if lang not in valid_all:
            continue
        first = next((i for i, c in enumerate(pat) if c), None)
        groups[first].append(eval_prompt_trail.get(("PV", fn)))
    corrC[f"PV_first_capped_step_{lineage_seed}"] = {
        "valid_languages_intersection": sorted(valid_all),
        "prompt_trail_by_first_capped_step": {str(k): dist_stats(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))},
        "never_capped_vs_capped_at_step3_only": perm_test_mean_diff(groups.get(2, []), groups.get(None, []))}
    print("first-capped", lineage_seed, {str(k): dist_stats(v)["median"] for k, v in groups.items()}, flush=True)
# DE capped vs prompt trail (STEP3TRIM2, both seeds, seed11)
for seed_arm, parent in [("s11", "SEQSTEP3TRIM2-S11DE-EMA"), ("s23", "SEQSTEP3TRIM2-S23DE-EMA")]:
    rec, _ = load_recognition(parent)
    items = [it for it in rec["items"] if it.get("seed") == 11]
    capped_tr = [eval_prompt_trail.get(("DE", it["filename"])) for it in items if it.get("hit_max_frames")]
    noncap_tr = [eval_prompt_trail.get(("DE", it["filename"])) for it in items if not it.get("hit_max_frames")]
    corrC[f"DE_STEP3TRIM2_{seed_arm}"] = {"n_items": len(items),
        "n_capped": sum(1 for it in items if it.get("hit_max_frames")),
        "capped_vs_noncapped_prompt_trail": perm_test_mean_diff(capped_tr, noncap_tr)}
SUMMARY["C_eval_prompts"] = secC
SUMMARY["C_capped_correlations"] = corrC

# ================================================================ D. EOS margin trajectories (trimmed lineage)
print("\n=== D. eos margins ===", flush=True)
LINEAGE = {
    "s11": {"DE": ["DEACQ-S11E500-EMA", "SEQTRIM-S11DE-EMA", "SEQSTEP3TRIM2-S11DE-EMA"],
            "PV": ["DEACQ-S11PV500-EMA", "SEQTRIM-S11PV500-EMA", "SEQSTEP3TRIM2-S11PV500-EMA"]},
    "s23": {"DE": ["DEACQ-S23E500-EMA", "SEQTRIM-S23DE-EMA", "SEQSTEP3TRIM2-S23DE-EMA"],
            "PV": ["DEACQ-S23PV500-EMA", "SEQTRIM-S23PV500-EMA", "SEQSTEP3TRIM2-S23PV500-EMA"]},
}
rowsD = []; eos_summaries = {}
# per (lineage_seed, panel, gen_seed, filename) -> {step: facts}
paired = defaultdict(dict)
gen_trail_by_step = defaultdict(list)
for lineage_seed, panels in LINEAGE.items():
    for panel, parents in panels.items():
        gen_dir_name = "gen_pv" if panel == "PV" else "gen_de500"
        for step_i, parent in enumerate(parents):
            gen = NC1 / parent / gen_dir_name
            rec, _ = load_recognition(parent)
            thr = rec.get("effective_config", {}).get("eos_threshold")
            if thr != -1.0:
                print(f"WARNING {parent}: eos_threshold={thr} != -1.0 (using arm thr for its item_facts)", flush=True)
            arm_thr = thr if isinstance(thr, (int, float)) else -1.0
            traces = {}
            for line in (gen / "eos_traces.jsonl").read_text().splitlines():
                if line.strip():
                    t = json.loads(line)
                    if t.get("condition") == "upb_true_cfg2":
                        traces[(t["filename"], t.get("seed"))] = t.get("eos") or []
            items_dual = []; items_allbounds = []
            for it in rec["items"]:
                fn, gseed, lang = it["filename"], it.get("seed"), it.get("language")
                wav = gen / "wav" / f"upb_true_cfg2__{fn}__s{gseed}.wav"
                b = bounds_of(wav) if wav.exists() else {"speech_found": False, "trail_s_est": None,
                                                          "speech_end_s_est": None, "total_s": None}
                aend = analyze_end(wav) if wav.exists() else None
                bend = b.get("speech_end_s_est")
                dual = bool(b.get("speech_found") and bend is not None and aend is not None
                            and abs(bend - aend) <= 0.30)
                logits = traces.get((fn, gseed)) or []
                capped = bool(it.get("hit_max_frames"))
                rec_row = {"lineage_seed": lineage_seed, "panel": panel, "step": step_i, "arm_parent": parent,
                           "filename": fn, "language": lang, "gen_seed": gseed, "capped": capped,
                           "wav_exists": wav.exists(), "bounds_found": b.get("speech_found"),
                           "bounds_end_s": bend, "analyze_end_s": aend, "dual_verified": dual,
                           "bounds_trail_s": b.get("trail_s_est"), "wav_total_s": b.get("total_s"),
                           "n_logits": len(logits)}
                for suffix, endv in (("dual", bend if dual else None), ("allbounds", bend)):
                    item = {"key": f"{fn}|{gseed}", "lang": lang, "logits": logits,
                            "speech_end": endv, "capped": capped}
                    f = EOSM.item_facts(item, thr=arm_thr)
                    rec_row[f"end_margin_{suffix}"] = f.get("end_margin")
                    rec_row[f"status_{suffix}"] = f.get("status")
                    rec_row[f"premature_{suffix}"] = f.get("premature", False)
                    rec_row[f"first_cross_rel_{suffix}"] = f.get("first_cross_rel")
                    if suffix == "dual":
                        (items_dual if dual else items_dual).append(item)
                        paired[(lineage_seed, panel, gseed, fn)][step_i] = {
                            "end_margin": f.get("end_margin"), "capped": capped, "dual": dual,
                            "trail": b.get("trail_s_est")}
                    else:
                        items_allbounds.append(item)
                rowsD.append(rec_row)
                if not capped and b.get("trail_s_est") is not None:
                    gen_trail_by_step[(lineage_seed, panel, step_i)].append(b["trail_s_est"])
            for variant, its in (("dual_verified", items_dual), ("all_bounds_found", items_allbounds)):
                rep = EOSM.analyze(its, thr=arm_thr)
                ov = rep["overall"]
                eos_summaries[f"{lineage_seed}|{panel}|step{step_i}_{parent}|{variant}"] = (
                    {k: ov[k] for k in ("attempted", "no_logits", "capped", "crossed", "never_crossed",
                                        "unverified", "verified", "premature", "premature_share",
                                        "end_margin_n", "end_margin_below_0", "end_margin_below_0_share",
                                        "end_margin_censored")}
                    | {"end_margin_q": ov["end_margin_q"], "capped_max_q": ov["capped_max_q"],
                       "stopped_cross_value_q": ov["stopped_cross_value_q"]})
            print(lineage_seed, panel, f"step{step_i}", parent, "items:", len(rec["items"]), flush=True)
write_csv("D_eos_per_item.csv", rowsD)

rowsDsum = []
for k, v in sorted(eos_summaries.items()):
    r = {"key": k}; r.update({kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
    for kk, vv in v.items():
        if isinstance(vv, dict):
            for sub, sv in vv.items():
                r[f"{kk}.{sub}"] = sv
    rowsDsum.append(r)
write_csv("D_eos_summary.csv", rowsDsum)

# paired shifts, seed 11 primary (+29 sensitivity for PV), dual-verified, non-capping in all 3 steps
shift_rows = []; secD_shifts = {}
for (lineage_seed, panel, gseed, fn), steps in sorted(paired.items()):
    if set(steps.keys()) != {0, 1, 2}:
        continue
    valid_lang = True
    if panel == "PV":
        # valid intersection computed below per lineage; apply via language check dict
        pass
    m = [steps[i]["end_margin"] for i in (0, 1, 2)]
    any_cap = any(steps[i]["capped"] for i in (0, 1, 2))
    alldual = all(steps[i]["dual"] for i in (0, 1, 2))
    shift_rows.append({"lineage_seed": lineage_seed, "panel": panel, "gen_seed": gseed, "filename": fn,
                       "language": fn.split("__")[0], "any_capped": any_cap, "all_dual_verified": alldual,
                       "margin_step0": m[0], "margin_step2": m[1], "margin_step3": m[2],
                       "shift_0_to_2": (m[1] - m[0]) if None not in (m[0], m[1]) else None,
                       "shift_2_to_3": (m[2] - m[1]) if None not in (m[1], m[2]) else None,
                       "shift_0_to_3": (m[2] - m[0]) if None not in (m[0], m[2]) else None,
                       "trail_step0": steps[0]["trail"], "trail_step2": steps[1]["trail"], "trail_step3": steps[2]["trail"],
                       "eval_prompt_trail_s": eval_prompt_trail.get((panel, fn))})
# PV valid intersection per lineage
pv_valid = {}
for lineage_seed, parents in (("s11", LINEAGE["s11"]["PV"]), ("s23", LINEAGE["s23"]["PV"])):
    inter = None
    for parent in parents:
        rec, _ = load_recognition(parent)
        v = {k for k, val in (rec.get("valid_languages") or {}).items() if val}
        inter = v if inter is None else inter & v
    pv_valid[lineage_seed] = inter
for r in shift_rows:
    r["pv_valid_intersection"] = (r["language"] in pv_valid[r["lineage_seed"]]) if r["panel"] == "PV" else ""
def shift_summary(pred, label):
    sel = [r for r in shift_rows if pred(r)]
    out = {"n_items_both_steps_margin": sum(1 for r in sel if r["shift_2_to_3"] is not None)}
    for col in ("shift_0_to_2", "shift_2_to_3", "shift_0_to_3"):
        out[col] = boot_ci_of_mean([r[col] for r in sel])
    out["eval_prompt_trail_vs_shift_2_to_3_spearman"] = spearman(
        [r["eval_prompt_trail_s"] for r in sel], [r["shift_2_to_3"] for r in sel])
    # median split on prompt trail
    tr = [(r["eval_prompt_trail_s"], r["shift_2_to_3"]) for r in sel
          if r["eval_prompt_trail_s"] is not None and r["shift_2_to_3"] is not None]
    if tr:
        med = float(np.median([t for t, _ in tr]))
        out["shift_2_to_3_by_prompt_trail_half"] = {
            "prompt_trail_median_split_s": round(med, 3),
            "below_or_equal": boot_ci_of_mean([s for t, s in tr if t <= med]),
            "above": boot_ci_of_mean([s for t, s in tr if t > med])}
    return out
for lineage_seed in ("s11", "s23"):
    for panel in ("PV", "DE"):
        for gseed in ((11,) if panel == "DE" else (11, 29)):
            base = lambda r, ls=lineage_seed, pn=panel, gs=gseed: (
                r["lineage_seed"] == ls and r["panel"] == pn and r["gen_seed"] == gs
                and (r["pv_valid_intersection"] is True if pn == "PV" else True))
            primary = lambda r, b=base: b(r) and not r["any_capped"] and r["all_dual_verified"] \
                and None not in (r["margin_step0"], r["margin_step2"], r["margin_step3"])
            secD_shifts[f"{lineage_seed}|{panel}|seed{gseed}|noncapping_dual_primary"] = shift_summary(primary, "primary")
            secD_shifts[f"{lineage_seed}|{panel}|seed{gseed}|all_items_with_margins"] = shift_summary(
                lambda r, b=base: b(r) and None not in (r["margin_step0"], r["margin_step2"], r["margin_step3"]), "all")
            print("shifts", lineage_seed, panel, gseed,
                  secD_shifts[f"{lineage_seed}|{panel}|seed{gseed}|noncapping_dual_primary"]["shift_2_to_3"], flush=True)
write_csv("D_eos_paired_shifts_items.csv", shift_rows)
SUMMARY["D_eos_summaries"] = eos_summaries
SUMMARY["D_eos_paired_shifts"] = secD_shifts
SUMMARY["D_gen_trail_substitute_noncapped_median"] = {
    f"{k[0]}|{k[1]}|step{k[2]}": dist_stats(v) for k, v in sorted(gen_trail_by_step.items())}
SUMMARY["D_pv_valid_intersection"] = {k: sorted(v) for k, v in pv_valid.items()}

# ================================================================ E. ES over-trim check
print("\n=== E. ES over-trim ===", flush=True)
ES_REC = ROOT / "staging-trim2" / "es_dose" / "R1.receipt.json"
es_receipt = json.loads(ES_REC.read_text())
es_per_row = {r["filename"]: r for r in es_receipt["per_row"]}
es_manifest = {r["filename"]: r for r in read_jsonl(ROOT / "staging-trim2" / "es_dose" / "R1.jsonl")}
# base rates over all ES donor rows (trimmed subset): cut vs bounds end of SOURCE
base_cuts = []
for fn, pr in es_per_row.items():
    if pr["action"] != "trim":
        continue
    sb_src = bounds_of(pr["source_audio"])
    if sb_src.get("speech_end_s_est") is not None and pr["cut_s"] is not None:
        base_cuts.append(pr["cut_s"] - sb_src["speech_end_s_est"])
secE = {"n_es_rows": len(es_per_row), "n_trimmed": es_receipt["trimmed_rows"],
        "cut_minus_bounds_end_source_all_trimmed": {
            **dist_stats(base_cuts),
            "frac_cut_inside_bounds_span": round(float(np.mean([c < 0 for c in base_cuts])), 4) if base_cuts else None,
            "frac_cut_more_than_0.1_inside": round(float(np.mean([c < -0.1 for c in base_cuts])), 4) if base_cuts else None}}
# high-error items in SEQTRIM ES gens
hi = {}
for lineage_seed, parent in (("s11", "SEQTRIM-S11ES-EMA"), ("s23", "SEQTRIM-S23ES-EMA")):
    rec, _ = load_recognition(parent)
    items = sorted(rec["items"], key=lambda it: -(it["edits"] / max(1, it["ref_len"])))
    for it in items[:30]:
        per = it["edits"] / max(1, it["ref_len"])
        cur = hi.setdefault(it["filename"], {"per_s11": None, "per_s23": None})
        cur[f"per_{lineage_seed}"] = round(per, 4)
print("ES high-error union items:", len(hi), flush=True)
# NOTE (measured in run1): SEQTRIM ES eval-panel items are disjoint from the es_dose donor manifest
# (0/43 by filename), so donor over-trimming cannot be checked on those items directly. The integrity
# check therefore runs on donor rows stratified by cut margin (riskiest cuts vs median-margin control).
donor_overlap = sorted(set(hi) & set(es_per_row))
cut_margins = {}
for _fn, _pr in es_per_row.items():
    if _pr["action"] == "trim" and _pr["cut_s"] is not None:
        _se = bounds_of(_pr["source_audio"]).get("speech_end_s_est")
        if _se is not None:
            cut_margins[_fn] = _pr["cut_s"] - _se
_med_margin = float(np.median(list(cut_margins.values()))) if cut_margins else 0.0
_riskiest = sorted(cut_margins, key=lambda f: (cut_margins[f], f))[:15]
_control = [f for f in sorted(cut_margins, key=lambda f: (abs(cut_margins[f] - _med_margin), f)) if f not in _riskiest][:15]
selected_E = [(f, "riskiest_cut") for f in _riskiest] + [(f, "control_median_cut") for f in _control]
print(f"ES donor overlap with eval high-error: {len(donor_overlap)}; riskiest15 margins:",
      [round(cut_margins[f], 3) for f in _riskiest], flush=True)
# recogniser PER on trimmed vs source real audio (existing scorer load_recogniser, CPU)
sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments/bin")
from score_recognition import load_recogniser  # noqa: E402
from upb_iface.ipa import phone_string        # noqa: E402
from upb_iface.metrics import edit_distance, align  # noqa: E402
rec_es, _ = load_recognition("SEQTRIM-S11ES-EMA")
model_dir = Path(rec_es["recogniser"])
print("recogniser:", model_dir, flush=True)
transcribe = load_recogniser(model_dir, "cpu")
rowsE = []
per_diffs = []
for fn, dose_class in selected_E:
    info = hi.get(fn, {"per_s11": None, "per_s23": None})
    pr = es_per_row.get(fn); row = es_manifest.get(fn)
    if pr is None:
        rowsE.append({"filename": fn, "in_es_dose": False, "dose_class": dose_class, **info}); continue
    src_b = bounds_of(pr["source_audio"]); tgt_b = bounds_of(pr["target_audio"])
    src_aend = analyze_end(pr["source_audio"]); tgt_aend = analyze_end(pr["target_audio"])
    ref = phone_string(row["ipa"]) if row else []
    hyp_src = transcribe(Path(pr["source_audio"]))
    hyp_tgt = transcribe(Path(pr["target_audio"]))
    per_src = edit_distance(ref, hyp_src) / max(1, len(ref))
    per_tgt = edit_distance(ref, hyp_tgt) / max(1, len(ref))
    def trailing_del(hyp):
        ops = align(ref, hyp)
        # align returns (ref_tok, hyp_tok) pairs; count trailing ref tokens aligned to None
        n = 0
        for r, h in reversed(ops):
            if r is not None and h is None:
                n += 1
            elif r is not None:
                break
        return n
    cut_margin_bounds = (pr["cut_s"] - src_b["speech_end_s_est"]) if (pr["cut_s"] is not None and src_b.get("speech_end_s_est") is not None) else None
    if pr["action"] == "trim":
        per_diffs.append(per_tgt - per_src)
    rowsE.append({"filename": fn, "in_es_dose": True, "dose_class": dose_class,
                  "per_s11": info["per_s11"], "per_s23": info["per_s23"],
                  "builder_action": pr["action"], "cut_s": pr["cut_s"],
                  "builder_end_source_s": pr["speech_end_est_s"], "builder_trail_source_s": pr["trail_s_exact"],
                  "bounds_end_source_s": src_b.get("speech_end_s_est"), "bounds_trail_source_s": src_b.get("trail_s_est"),
                  "bounds_end_target_s": tgt_b.get("speech_end_s_est"), "bounds_trail_target_s": tgt_b.get("trail_s_est"),
                  "analyze_end_source_s": src_aend, "analyze_end_target_s": tgt_aend,
                  "source_total_s": src_b.get("total_s"), "target_total_s": tgt_b.get("total_s"),
                  "duration_delta_s": round(src_b["total_s"] - tgt_b["total_s"], 3)
                  if None not in (src_b.get("total_s"), tgt_b.get("total_s")) else None,
                  "cut_minus_bounds_end_source_s": round(cut_margin_bounds, 3) if cut_margin_bounds is not None else None,
                  "per_real_source": round(per_src, 4), "per_real_trimmed": round(per_tgt, 4),
                  "per_diff_trimmed_minus_source": round(per_tgt - per_src, 4),
                  "trailing_del_run_source": trailing_del(hyp_src), "trailing_del_run_trimmed": trailing_del(hyp_tgt),
                  "ref_len": len(ref)})
    print("ES", fn, rowsE[-1]["builder_action"], "per_src", round(per_src, 3), "per_tgt", round(per_tgt, 3),
          "cutmarg", rowsE[-1]["cut_minus_bounds_end_source_s"], flush=True)
write_csv("E_es_overtrim_items.csv", rowsE)
trimmed_hi = [r for r in rowsE if r.get("in_es_dose") and r.get("builder_action") == "trim"]
secE["eval_high_error_overlap"] = {
    "n_union_top30_each_seed": len(hi), "n_in_es_donor_by_filename": len(donor_overlap),
    "overlap_filenames": donor_overlap[:10],
    "note": "SEQTRIM ES eval items are disjoint from es_dose donor rows; donor integrity checked on cut-margin classes below"}
def _class_stats(cls):
    sel = [r for r in trimmed_hi if r.get("dose_class") == cls]
    return {"n": len(sel),
            "per_diff_trimmed_minus_source": boot_ci_of_mean([r["per_diff_trimmed_minus_source"] for r in sel]),
            "n_worse": sum(1 for r in sel if r["per_diff_trimmed_minus_source"] > 0),
            "n_equal": sum(1 for r in sel if r["per_diff_trimmed_minus_source"] == 0),
            "n_better": sum(1 for r in sel if r["per_diff_trimmed_minus_source"] < 0),
            "n_trailing_del_run_increased": sum(1 for r in sel
                                                if r["trailing_del_run_trimmed"] > r["trailing_del_run_source"]),
            "cut_margin_range_s": [round(min(r["cut_minus_bounds_end_source_s"] for r in sel), 3),
                                   round(max(r["cut_minus_bounds_end_source_s"] for r in sel), 3)] if sel else None}
secE["donor_cut_classes"] = {"riskiest_cut": _class_stats("riskiest_cut"),
                             "control_median_cut": _class_stats("control_median_cut"),
                             "all_selected": _class_stats("riskiest_cut") | _class_stats("control_median_cut") | {}
                             if False else {
                                 "n": len(trimmed_hi),
                                 "per_diff_trimmed_minus_source": boot_ci_of_mean(
                                     [r["per_diff_trimmed_minus_source"] for r in trimmed_hi])}}
SUMMARY["E_es_overtrim"] = secE
print(json.dumps(secE, indent=1)[:1200], flush=True)

# ================================================================ F. DEACQ-S23 provenance audit
print("\n=== F. DEACQ-S23 provenance ===", flush=True)
q = json.loads((ROOT / "queues" / "standalone.json").read_text())
want_ids = [f"SA-E1-DGX-DEACQ23-{s}-GEN" for s in ("E100", "E250", "E500")] + \
           [f"SA-E1-DGX-DEACQ23-{s}-SCORE" for s in ("E100", "E250", "E500")] + \
           ["SA-E1-DGX-DEACQ23-PV500-GEN", "SA-E1-DGX-DEACQ23-PV500-SCORE",
            "SA-E1-DGX-DEACQ11-E500-GEN", "SA-E1-DGX-DEACQ11-E500-SCORE"]
qmap = {e.get("id"): e for e in q}
rowsF = []
for wid in want_ids:
    e = qmap.get(wid)
    if e is None:
        rowsF.append({"id": wid, "present_in_queue": False}); continue
    exp = e.get("expect") or {}
    stages = []
    for st in exp.get("stages", []):
        stages.append(f"{st.get('name')}:results={st.get('results','')} glob={st.get('glob','')} count={st.get('count','')} nonempty={st.get('nonempty','')}")
    rowsF.append({"id": wid, "present_in_queue": True, "status": e.get("status"), "raw_status": e.get("raw_status"),
                  "taxonomy": e.get("taxonomy"), "artifact_state": e.get("artifact_state"),
                  "blocked_reason": e.get("blocked_reason"), "depends": ";".join(e.get("depends") or []),
                  "allow_dependency_status": ";".join(e.get("allow_dependency_status") or []),
                  "started_at": e.get("started_at"), "finished_at": e.get("finished_at"),
                  "expect_stages": " | ".join(stages), "command_head": (e.get("command") or "")[:300]})
write_csv("F_deacq23_queue_entries.csv", rowsF)

secF = {}
def verify_report_for(entry_id):
    e = qmap.get(entry_id) or {}
    vr = e.get("verify_report")
    if vr and Path(vr).exists():
        return json.loads(Path(vr).read_text())
    return None
secF["verify_reports"] = {}
for wid in ("SA-E1-DGX-DEACQ23-E500-GEN", "SA-E1-DGX-DEACQ23-E100-GEN", "SA-E1-DGX-DEACQ23-E250-GEN",
            "SA-E1-DGX-DEACQ11-E500-GEN"):
    vr = verify_report_for(wid)
    secF["verify_reports"][wid] = {"result": vr.get("result"), "errors": vr.get("errors")} if vr else None

def provenance_block(parent, gen_dir, ckpt_rel):
    base = NC1 / parent
    gen = base / gen_dir
    pres = base / f"{parent}_preserve"
    out = {}
    res_p = gen / "results.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {}
    out["gen_results_status"] = res.get("status")
    out["gen_results_keys"] = sorted(res.keys())
    out["gen_results_checkpoint_step"] = res.get("checkpoint_step")
    # checkpoint identity fields if present (bounded dump)
    for k in ("checkpoint", "checkpoint_sha256", "model_sha256"):
        if k in res:
            out[f"gen_results_{k}"] = str(res[k])[:200]
    wav_dir = gen / "wav"
    out["gen_wav_count"] = len(list(wav_dir.glob("*.wav"))) if wav_dir.exists() else -1
    prov = gen / "standalone_provenance.txt"
    out["gen_provenance_exists"] = prov.exists()
    if prov.exists():
        txt = prov.read_text(errors="replace")
        out["gen_provenance_head"] = txt[:600]
    rec_p = pres / "recognition.json"
    if rec_p.exists():
        rec = json.loads(rec_p.read_text())
        out["recognition_sha256"] = sha256_file(rec_p)
        out["recognition_status"] = rec.get("status")
        out["recognition_n_items"] = len(rec.get("items") or [])
        out["recognition_valid_languages"] = rec.get("valid_languages")
        out["recognition_by_condition_language"] = rec.get("by_condition_language")
        out["recognition_effective_config"] = rec.get("effective_config")
        out["recognition_recogniser"] = rec.get("recogniser")
        out["recognition_mtime_iso"] = Path(rec_p).stat().st_mtime
    sh_p = pres / "source_hashes.sha256"
    if sh_p.exists():
        checks = []
        for line in sh_p.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                h, p = parts[0], parts[1]
                ok = Path(p).exists() and sha256_file(p) == h
                checks.append({"path": p, "hash_match": ok})
        out["source_hashes_checks"] = checks
    comp_p = pres / "recognition.complete"
    out["recognition_complete_exists"] = comp_p.exists()
    if comp_p.exists():
        out["recognition_complete_text_head"] = comp_p.read_text(errors="replace")[:500]
    inp_p = pres / "recognition_input.json"
    if inp_p.exists():
        inp = json.loads(inp_p.read_text())
        items_inp = inp.get("items") if isinstance(inp, dict) else inp
        out["recognition_input_n"] = len(items_inp) if isinstance(items_inp, list) else type(items_inp).__name__
        if isinstance(items_inp, list) and items_inp and isinstance(items_inp[0], dict):
            out["recognition_input_filenames_match_gen_eval_manifest"] = (
                {x.get("filename") for x in items_inp} ==
                {r["filename"] for r in read_jsonl(gen / "eval_manifest.jsonl")})
    ck = ROOT / ckpt_rel
    if ck.exists():
        out["checkpoint_sha256_actual_file"] = sha256_file(ck)
    out["dir_mtimes"] = {str(p): Path(p).stat().st_mtime for p in [gen, pres] if Path(p).exists()}
    return out

secF["DEACQ-S23_E500"] = provenance_block("DEACQ-S23E500-EMA", "gen_de500", "exp/nc1/DEACQ-S23/train/checkpoint_000500.pt")
secF["DEACQ-S23_PV500"] = provenance_block("DEACQ-S23PV500-EMA", "gen_pv", "exp/nc1/DEACQ-S23/train/checkpoint_000500.pt")
# E100/E250 presence (same template class?)
for lbl, parent, gd in [("DEACQ-S23_E100", "DEACQ-S23E100-EMA", "gen_de500"), ("DEACQ-S23_E250", "DEACQ-S23E250-EMA", "gen_de500")]:
    d = NC1 / parent
    secF[lbl] = {"dir_exists": d.exists(), "gen_results_status":
                 (json.loads((d / gd / "results.json").read_text()).get("status") if (d / gd / "results.json").exists() else None),
                 "recognition_exists": (NC1 / f"{parent}_preserve" / "recognition.json").exists(),
                 "recognition_complete_exists": (NC1 / f"{parent}_preserve" / "recognition.complete").exists()}
SUMMARY["F_deacq23_provenance"] = secF
print(json.dumps(secF["DEACQ-S23_E500"], indent=1, default=str)[:2500], flush=True)

(OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=str))
print("\nDONE ->", OUT / "summary.json", flush=True)
