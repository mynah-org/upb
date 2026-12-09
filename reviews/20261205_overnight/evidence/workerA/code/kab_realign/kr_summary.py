"""KR summary (CPU, seconds): deterministic reading of the Kabyle encoder realignment night.
Access (from regression/night/KR4_kab_realign.json, rule stated there): ACCESS_RESTORED / PARTIAL / NOT_RESTORED / INCONCLUSIVE.
Preservation (from regression/night/KR5_preserve.json, primary pairing kab+realign vs base+upb, calibrated languages):
PRESERVED (upper 95 % <= +.03) / DEGRADED (lower > 0 and mean > +.03) / INCONCLUSIVE. Missing inputs -> INCONCLUSIVE.
GPU seconds per job from each job's results.json (job wall time on the main lane, which holds the GPU; trainer elapsed_s).
usage: kr_summary.py RUNS_DIR OUT_PREFIX"""
import json, sys, glob, os
from pathlib import Path
RUNS, pre = Path(sys.argv[1]), sys.argv[2]
S = Path.home() / "fable-upb-staging"; N = Path(os.environ.get("SUMMARY_NIGHT", str(S / "regression/night")))
for ext in (".txt", ".json"):
    if Path(pre + ext).exists():
        sys.exit(f"{pre}{ext} exists: refusing to overwrite")
JOBS = ["KR1-kab-upb23-on-adapted", "KR2-kab-realign800", "KR3-kab-realign-replayonly800", "KR4-kab-realign-eval", "KR5-kab-realign-preserve23"]
jobs = {}
for j in JOBS:
    ds = sorted(glob.glob(str(RUNS / f"{j}-2*")))
    if not ds: jobs[j] = {"status": "NOT_RUN"}; continue
    p = Path(ds[-1]) / "results.json"
    r = json.load(open(p)) if p.exists() and p.stat().st_size else {}
    jobs[j] = {"run": ds[-1], "status": r.get("status", "NO_RESULTS"), "gpu_wall_s": r.get("gpu_wall_s"), "trainer_elapsed_s": r.get("elapsed_s"),
               "generation_s": r.get("generation_s"), "job_start": r.get("job_start"), "job_end": r.get("job_end")}
gpu_total = sum(v.get("gpu_wall_s") or 0 for v in jobs.values())
acc = json.load(open(N / "KR4_kab_realign.json")) if (N / "KR4_kab_realign.json").exists() else None
pres = json.load(open(N / "KR5_preserve.json")) if (N / "KR5_preserve.json").exists() else None
access = acc["verdict"] if acc else "INCONCLUSIVE"
pv = pres["verdicts"]["primary: kab+realign vs base+upb"] if pres else {"status": "INCONCLUSIVE", "reason": "KR5_preserve.json missing"}
inv_p = S / "regression/kab_realign/feat_inventory.json"
inv = json.load(open(inv_p)) if inv_p.exists() else {}
merged = json.load(open(S / "checkpoints/kab1b_merged/hf_v3_kab_lora4000/MERGED_FROM.json"))
out = {"schema": "kr-summary/1", "access": access, "access_why": acc.get("why") if acc else "KR4_kab_realign.json missing", "preservation": pv["status"], "preservation_detail": pv,
       "secondary_preservation": {k: v for k, v in (pres or {}).get("verdicts", {}).items() if k.startswith("secondary")},
       "gains": acc.get("gains") if acc else None, "jobs": jobs, "gpu_wall_s_total": gpu_total,
       "merged_backbone": {k: merged.get(k) for k in ("base_sha256", "delta_sha256", "merged_sha256", "tensors_changed", "table_rows_changed")} | {"forward_equivalence": merged.get("forward_equivalence_cpu", {}).get("status")},
       "feature_inventory": {k: {"differ": v["differing_features"], "untrained": v["differing_features_never_trained"]} for k, v in inv.get("pairs", {}).items()}}
L = ["# Kabyle encoder realignment on the Kabyle-adapted backbone: summary (deterministic; probes + recogniser only, NO listening)", "",
     f"ACCESS        {access}  ({out['access_why']})",
     f"PRESERVATION  {pv['status']}  primary kab+realign vs base+upb, calibrated pooled PER delta {pv.get('mean')} CI {pv.get('ci95')} n {pv.get('n')}"]
for k, v in out["secondary_preservation"].items(): L.append(f"              {k}: {v.get('status')} {v.get('mean', '')} {v.get('ci95', '')}")
if acc:
    L.append("\nrealigned - UPB-23 on the adapted backbone (hit rate): " + json.dumps(acc["gains"]["realign_minus_upb_on_adapted"], ensure_ascii=False))
    L.append("replay-only control - UPB-23 on the adapted backbone: " + json.dumps(acc["gains"]["replayonly_minus_upb_on_adapted"], ensure_ascii=False))
L.append("\nfeature inventory (released encoder, 69-D): " + "; ".join(f"{k}: {'+'.join(v['differ'])}{' (column never trained)' if v['untrained'] else ''}" for k, v in out["feature_inventory"].items()))
L.append(f"merged backbone {merged.get('merged_sha256')} (Mixed23 {merged.get('base_sha256')[:12]} + delta {merged.get('delta_sha256')[:12]}), forward equivalence {out['merged_backbone']['forward_equivalence']}")
L.append("\n## jobs (GPU = job wall time on the main lane)")
for j, v in jobs.items(): L.append(f"  {j:<34} {v.get('status'):<18} gpu_wall_s {v.get('gpu_wall_s')}  trainer_elapsed_s {v.get('trainer_elapsed_s')}  run {v.get('run', '-')}")
L.append(f"  total GPU wall {gpu_total} s = {gpu_total / 3600:.2f} h")
L.append("\nRules: ACCESS_RESTORED = realigned - UPB-23 on the adapted backbone > +.30 for ħ|h and one more validated contrast, replay-only control not;"
         " PARTIAL = some validated contrast > +.30; NOT_RESTORED otherwise. PRESERVED = pooled calibrated paired PER upper 95 % <= +.03;"
         " DEGRADED = lower > 0 and mean > +.03; else INCONCLUSIVE. Details: KR4_kab_realign.txt, KR5_preserve.txt.")
Path(pre + ".txt").write_text("\n".join(L) + "\n"); json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False); print("\n".join(L))
