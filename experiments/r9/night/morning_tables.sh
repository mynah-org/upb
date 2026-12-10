#!/usr/bin/env bash
# Morning tables of one worker (CPU, read-only on evaluations): for every arm / control pair of the overnight plan
# whose two evaluations are complete AND pass the readout check, the split table and the paired bootstrap; reuse
# tables; GPU hours per queue entry. Missing or invalid evaluations are listed, never skipped silently.
# usage: morning_tables.sh w1|w2 [SUFFIX]  -> summaries/overnight_20261210/{tables_<w><SUFFIX>.txt, morning_<w><SUFFIX>.json}
# (a later run of the same worker, after entries added during the night, writes its own files with a SUFFIX)
set -uo pipefail
W=${1:?}; SFX=${2:-}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
OUT=$R9/summaries/overnight_20261210; mkdir -p "$OUT"
cd "$R9" || exit 1
python3 - "$W" "$OUT" "$SFX" <<'PY'
import datetime as dt, glob, json, os, subprocess, sys
w, out, sfx = sys.argv[1:4]
R9 = os.getcwd()
PAIRS_JSON, CAL = "panels/acq/pairs.json", "/home/gabriele/fable-upb-staging/regression/reuse_h1/realcal.json"
def loc(run):                      # a run's directory on this worker: local, or the peer's synchronised copy
    for base in ("runs", "peer/runs"):
        if os.path.exists(f"{base}/{run}"):
            return f"{base}/{run}"
    return f"runs/{run}"
F = "R10-FLAT-"
pairs = [  # (stage, control run, arm run)
 ("seed2", F+"A4K", F+"A4K-S2"), ("seed2", F+"A0", F+"A0-S2"), ("seed2", F+"A0-S2", F+"A4K-S2"),
 ("seed3", F+"A4K", F+"A4K-S3"), ("seed3", F+"A0", F+"A0-S3"), ("seed3", F+"A0-S3", F+"A4K-S3"),
 ("C1", F+"A0", F+"A0-ANC"), ("C1", "ACQ-FLAT-PE", F+"A0-ANC"), ("C1", F+"A4K", F+"A4K-ANC"), ("C1", F+"A0-ANC", F+"A4K-ANC"),
 ("C5", F+"A4K", F+"CONS"), ("C5", F+"A4K", F+"CONS-CTL"), ("C5", F+"CONS-CTL", F+"CONS"),
 ("HYB", "ACQ-HYBRID-A4K", "R10-HYBRID-A4K"), ("HYB", "ACQ-HYBRID-PE", "R10-HYBRID-A0"), ("HYB", "R10-HYBRID-A0", "R10-HYBRID-A4K"), ("HYB", "ACQ-HYBRID-PE", "R10-HYBRID-A4K"),
 ("C2", F+"A4K", F+"S-HEAD"), ("C2", F+"A4K", F+"S-BODY"), ("C2", F+"A4K", F+"S-NOSPK"),
 ("C3", F+"A4K", F+"M-SYM"), ("C3", F+"A4K", F+"M-LOC"),
 ("C4", F+"A0", F+"A0-HN"),
 ("C6Z", F+"A4K", F+"XZ"), ("C6Z", "ACQ-FLAT-PE", F+"XZ"), ("C6Z", "R10-HYBRID-A4K", "R10-HYBRID-XZ"), ("C6Z", "ACQ-HYBRID-PE", "R10-HYBRID-XZ"),
 ("EXTW", "R10-W2T-PE", "R10-W2T-A0"), ("EXTW", "R10-W2T-A0", "R10-W2T-A4K"), ("EXTW", F+"A4K", "R10-W2T-A4K"),
 ("EXT", F+"A4K", F+"A4K-VD5"), ("EXT", F+"A4K", F+"A4K-F1"), ("EXT", F+"A4K", F+"A4K-2K"),
 # added 2026-12-10 17:30 (second part of the night, OVERNIGHT_PLAN addendum)
 ("C6ZS", "R10-SHUF-PE", "R10-SHUF-A4K"), ("C6ZS", "R10-SHUF-A4K", "R10-SHUF-XZ"), ("C6ZS", "R10-SHUF-PE", "R10-SHUF-XZ"), ("C6ZS", F+"A4K-S3", F+"XZ-S3"),
 ("C6ZA", "R10-ATOM-PE", "R10-ATOM-A4K"), ("C6ZA", "R10-ATOM-A4K", "R10-ATOM-XZ"), ("C6ZA", "R10-ATOM-PE", "R10-ATOM-XZ"),
 ("C4D", F+"A4K", F+"A4K-HN"), ("C4D", F+"A0-HN", F+"A4K-HN"),
 ("C5B", F+"A4K", F+"A4K-DVD8"), ("EXT2", F+"A0", F+"A0-2K"), ("EXT2", F+"A0-2K", F+"A4K-2K"), ("EXT2", F+"A0", F+"A0-VD5"), ("EXT2", F+"A0-VD5", F+"A4K-VD5"),
]
ref = next((d for d in (loc(F+"A0") + "/eval",) if os.path.exists(d + "/results.json")), None)
lines, done, missing, invalid = [], [], [], []
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)
checked = {}
def valid(d):
    if d not in checked:
        if not os.path.exists(d + "/results.json"):
            checked[d] = None
        else:
            # the reference itself is checked against another checked evaluation (a directory is never its own reference)
            r_ = ref if ref and os.path.realpath(d) != os.path.realpath(ref) else next((x for x in (loc(F+"A4K") + "/eval",) if os.path.exists(x + "/results.json")), None)
            rc, _ = run(["python3", "v3/readout_check.py", f"{out}/readout_{w}_{d.replace('/', '_')}.json", "--reference", r_, d]) if r_ else (4, "")
            checked[d] = rc == 0
    return checked[d]
systems = {}
for stage, c, a in pairs:
    for sub in ("eval", "eval_ema"):
        dc, da = f"{loc(c)}/{sub}" if sub == "eval" or os.path.exists(f"{loc(c)}/{sub}") else f"{loc(c)}/eval", f"{loc(a)}/{sub}"
        vc, va = valid(dc), valid(da)
        key = f"{stage}: {a}/{sub} against {c}/{os.path.basename(dc)}"
        if va is None or vc is None:
            missing.append(key); continue
        if not (va and vc):
            invalid.append(key); continue
        rc, txt = run(["python3", "v3/paired_bridge.py", f"{c}={dc}", f"{a}{'-EMA' if sub == 'eval_ema' else ''}={da}"])
        lines += [f"### {key}", txt.strip(), ""]
        done.append(key)
        systems[c + ("" if os.path.basename(dc) == "eval" else "-EMA")] = dc; systems[a + ("-EMA" if sub == "eval_ema" else "")] = da
if systems:
    rc, txt = run(["python3", "v3/split_table.py", PAIRS_JSON, CAL] + [f"{k}={v}" for k, v in sorted(systems.items())])
    lines = ["## Split table (SELECT / REPORT / ALL) of every valid system", txt, ""] + lines
# guidance-1 preservation (C4)
c4 = []
for run_name in (F+"A0-HN", F+"A0", "W2-FLAT", F+"A4K-HN", F+"A4K"):
    p = f"{loc(run_name)}/eval_cfg1/recognition.json"
    if os.path.exists(p):
        try:
            rec = json.load(open(p))
            c4.append(f"{run_name} cfg 1: " + json.dumps(rec.get("by_condition_language"), ensure_ascii=False)[:1500])
        except Exception as exc:
            c4.append(f"{run_name} cfg 1: unreadable ({type(exc).__name__})")
if c4:
    lines += ["## Guidance-1 preservation readouts (stage C4)"] + c4 + [""]
# reuse tables (worker 2 has the runner and the panels)
if os.path.exists("acq/reuse/reuse_table.py"):
    for d in sorted(glob.glob("runs/REUSE/FLAT-R10*")):
        if os.path.exists(d + "/results.json"):
            rc, txt = run(["python3", "acq/reuse/reuse_table.py", PAIRS_JSON, CAL, d])
            lines += [f"## Reuse panel {os.path.basename(d)}", txt, ""]
# alignment coverage, paired common-sample differences and missing-sample sensitivity of every pair read above
# (owner instruction 2026-12-10 18:10: for all phonetic readouts)
if os.path.exists("acq/xz/xz_table.py") and done:
    lines += ["## Coverage and missing-sample sensitivity (standard Kabyle panel): arm against control, per pair of systems"]
    seen_pairs = set()
    for stage, c, a in pairs:
        for sub in ("eval", "eval_ema"):
            dc, da = f"{loc(c)}/{sub}" if sub == "eval" or os.path.exists(f"{loc(c)}/{sub}") else f"{loc(c)}/eval", f"{loc(a)}/{sub}"
            if (dc, da) in seen_pairs or not (checked.get(dc) and checked.get(da)):
                continue
            seen_pairs.add((dc, da))
            rc, txt = run(["python3", "acq/xz/xz_table.py", "--pairs", "q|k,zˤ|z,sˤ|s,ħ|h", "--against", "CONTROL", f"CONTROL={dc}", f"ARM={da}"])
            lines += [f"### {stage}: ARM = {a}/{sub}, CONTROL = {c}/{os.path.basename(dc)}", txt.strip(), ""]
# held-out-segment panel (composition stages): recall and twin false alarm of zˤ on 146 held-out sentences
xz = sorted(d for d in glob.glob("runs/XZ/*") + glob.glob("peer/runs/XZ/*") if os.path.exists(d + "/results.json"))
if xz and os.path.exists("acq/xz/xz_table.py"):
    ok = [d for d in xz if json.load(open(d + "/results.json")).get("status") == "COMPLETE" and os.path.exists(d + "/kab_tokens.jsonl")]
    lines += ["## Held-out zˤ panel (runs/XZ; local and peer). Not complete: " + (", ".join(sorted(set(xz) - set(ok))) or "none")]
    for fam, refs in (("FLAT", ("FLAT-A4K", "FLAT-A4K-S3")), ("SHUF", ("SHUF-A4K",)), ("HYBRID", ("HYBRID-A4K",)), ("ATOM", ("ATOM-A4K",))):
        mine = [d for d in ok if os.path.basename(d).startswith(fam)]
        labels = {os.path.basename(d): d for d in mine}                # a label present on both machines: the local one wins (sorted: peer/ first, runs/ last)
        ref = next((r for r in refs if r in labels), None)
        if labels:
            rc, txt = run(["python3", "acq/xz/xz_table.py"] + (["--against", ref] if ref else []) + ["--json", f"{out}/xz_{w}{sfx}_{fam}.json"] + [f"{k}={v}" for k, v in sorted(labels.items())])
            lines += [f"### {fam} (paired against {ref})", txt, ""]
# GPU hours
hours, per = 0.0, []
for qp in sorted(glob.glob("/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_*.json")):
    for e in json.load(open(qp)):
        if e["id"].startswith("R10") and e.get("started_at") and e.get("finished_at"):
            h = (dt.datetime.fromisoformat(e["finished_at"]) - dt.datetime.fromisoformat(e["started_at"])).total_seconds() / 3600
            hours += h; per.append(f"{e['id']:44s} {e['status']:12s} {h:6.2f} h  {e.get('raw_status')}")
lines += [f"## Campaign queue entries of this worker (R10*): {hours:.2f} h of job wall time"] + per
open(f"{out}/tables_{w}{sfx}.txt", "w").write("\n".join(lines) + "\n")
res = {"status": "COMPLETE", "generated_at": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "worker": w, "pairs_read": done, "pairs_missing": missing,
       "pairs_invalid": invalid, "campaign_hours_this_worker": round(hours, 2), "reference_for_readout_check": ref}
json.dump(res, open(f"{out}/morning_{w}{sfx}.json", "w"), indent=1)
print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()}, indent=1))
PY
