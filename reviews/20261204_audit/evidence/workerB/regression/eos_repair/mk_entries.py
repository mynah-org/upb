"""Writes regression/eos_repair/entries_er.json (lane-2 queue entries, PREREG_20261204.md section 4) and, with --append,
appends them atomically to the lane-2 queue (load, append, write tmp, os.replace). Refuses duplicate ids."""
import json, os, sys
from pathlib import Path
S = "/home/gabriele/fable-upb-staging"; J = f"bash {S}/regression/eos_repair/er_jobs.sh"
E = "/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"; L2 = "/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2b/runs"
RB = f"{E}/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors"
REP15 = f"{E}/B9-ta3-replay_only-20261203T220001Z/train/delta_001500.safetensors"
REP40 = f"{E}/K1-kab1b-replay_only-20261204T014634Z/train/delta_004000.safetensors"
PXE, B9E, K1E = f"{E}/PX-ta-eval-20261204T105611Z", f"{E}/B9-ta3-eval-20261203T221345Z", f"{E}/K1-kab1b-eval-2-20261204T022144Z"
LIM = (" Pre-registration regression/eos_repair/PREREG_20261204.md; frozen gate rule sha dd3d752c and thresholds unchanged."
       " Limitations: recogniser and probes only, no listening, Tamil content EXPLORATORY, 2-speaker short stratum.")
ANY = ["PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE"]
def e(i, cmd, dep, allow, t, ps, fs, hyp):
    return {"id": i, "status": "PENDING", "command": cmd, "depends": dep, "allow_dependency_status": allow, "timeout_s": t,
            "result_file": "{run_dir}/results.json", "pass_statuses": ps, "fail_statuses": fs,
            "package": "fable-upb-staging/regression/eos_repair", "hypothesis": hyp + LIM}
EV = (["COMPLETE", "PARTIAL", "PASS"], ["PREFLIGHT_FAILED"])
ents = [
 e("ER-F-ta-eval", f"ER_FLOOR=base:6,lora4000f:6 {J} eval {{run_dir}} {S}/run/ta3_x 2000 {PXE} 'lora4000f={RB}' 'base=base,lora4000f=lora4000'",
   [], ["PASS"], 7200, *EV, "Arm F (no-stop prior, k=6 = SHORT_SAFE min_frames_before_eos) on B11 lora4000, PX extended Tamil items (570 x 11/12); base also floored; harness vs PX-ta-eval. ~42 GPU-min."),
 e("ER-F-ta-probes", f"{J} probes {{run_dir}} ER-F-ta-eval ta lora4000f", ["ER-F-ta-eval"], ["PASS"], 1800, ["PASS"], ["FAIL"],
   "Frozen preserve gate + detached Tamil probes for lora4000f (CPU)."),
 e("ER-R-dump", f"{J} dump {{run_dir}}", [], ["PASS"], 5400, ["COMPLETE"], ["PREFLIGHT_FAILED", "INCOMPLETE"],
   "Arm R step 1: regime-matched trajectories (gate prompt path, cfg 2, head silenced) of the B11 lora4000 backbone: 8 train_replay rows per non-Tamil language + TAE's 100 Tamil rows. ~30 GPU-min."),
 e("ER-R-fit", f"{J} fit {{run_dir}}", ["ER-R-dump"], ["PASS"], 1800, ["COMPLETE"], ["SCREEN_FAILED", "PREFLIGHT_FAILED"],
   "Arm R step 2 (CPU): eos_fit_copy.py unchanged (L2 1e-3) + offline replay of orig / TAE2 / R heads: mechanism reading (H2) and screen; COMPLETE only if the screen passes."),
 e("ER-R-eval", f"H=$(ls -d {L2}/ER-R-fit-2* | tail -1)/fit/head_refit.pt; ER_HEAD=lora4000r:$H,lora4000rf:$H ER_FLOOR=lora4000rf:6 {J} eval {{run_dir}} {S}/run/ta3_x 2000 {PXE} 'lora4000r={RB} lora4000rf={RB}' 'base=base'",
   ["ER-R-fit"], ["PASS"], 9000, *EV, "Arm R free-running: base, lora4000r (R head in memory), lora4000rf (R head + F) on the PX extended Tamil items. ~55 GPU-min."),
 e("ER-R-probes", f"{J} probes {{run_dir}} ER-R-eval ta lora4000r lora4000rf", ["ER-R-eval"], ["PASS"], 1800, ["PASS"], ["FAIL"],
   "Frozen preserve gate + detached Tamil probes for lora4000r / lora4000rf (CPU)."),
 e("ER-F-rta-eval", f"ER_FLOOR=base:6,replay1500f:6 {J} eval {{run_dir}} {S}/run/ta3 120 {B9E} 'replay1500f={REP15}' 'base=base,replay1500f=replay1500'",
   [], ["PASS"], 5400, *EV, "Arm F on the Tamil REPLAY-ONLY arm (B9 replay1500) on the B9 evaluation items (ta3, 120 per role x 11/12): is its completeness failure a stop failure (H3)? ~22 GPU-min."),
 e("ER-F-rta-probes", f"{J} probes {{run_dir}} ER-F-rta-eval ta replay1500f", ["ER-F-rta-eval"], ["PASS"], 1800, ["PASS"], ["FAIL"],
   "Frozen preserve gate + detached Tamil probes for replay1500f (CPU)."),
 e("ER-F-rkab-eval", f"ER_FLOOR=base:6,replay4000f:6 {J} eval {{run_dir}} {S}/run/kab1b 120 {K1E} 'replay4000f={REP40}' 'base=base,replay4000f=replay4000'",
   [], ["PASS"], 6000, *EV, "Arm F on the Kabyle REPLAY-ONLY arm (K1 replay4000) on the K1-kab1b-eval-2 items (kab1b, 120 per role x 11/12) (H3). ~28 GPU-min."),
 e("ER-F-rkab-probes", f"{J} probes {{run_dir}} ER-F-rkab-eval kab replay4000f", ["ER-F-rkab-eval"], ["PASS"], 1800, ["PASS"], ["FAIL"],
   "Frozen preserve gate + detached Kabyle probes for replay4000f (CPU)."),
 e("ER-F-ta-fullgate", f"WAIT_S=9000 {J} fullgate {{run_dir}} ER-F-ta-eval ta lora4000f", ["ER-F-ta-probes"], ANY, 12600, ["PASS"], ["FAIL"],
   "FULL adaptation gate (adapt_gate.py, frozen) on lora4000f. Not adopted by itself."),
 e("ER-R-fullgate", f"WAIT_S=9000 {J} fullgate {{run_dir}} ER-R-eval ta lora4000r lora4000rf", ["ER-R-probes"], ANY, 12600, ["PASS"], ["FAIL"],
   "FULL adaptation gate on lora4000r (decides the job status) and lora4000rf (own block reported)."),
 e("ER-F-rta-fullgate", f"WAIT_S=9000 {J} fullgate {{run_dir}} ER-F-rta-eval ta replay1500f", ["ER-F-rta-probes"], ANY, 12600, ["PASS"], ["FAIL"],
   "FULL adaptation gate on replay1500f (H3)."),
 e("ER-F-rkab-fullgate", f"WAIT_S=9000 {J} fullgate {{run_dir}} ER-F-rkab-eval kab replay4000f", ["ER-F-rkab-probes"], ANY, 12600, ["PASS"], ["FAIL"],
   "FULL adaptation gate on replay4000f (H3)."),
]
Path(f"{S}/regression/eos_repair/entries_er.json").write_text(json.dumps(ents, indent=1, ensure_ascii=False) + "\n")
print(len(ents), "entries written")
if "--append" in sys.argv:
    q = Path("/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx2b.json")
    cur = json.loads(q.read_text()); ids = {x["id"] for x in cur}
    dup = [x["id"] for x in ents if x["id"] in ids]
    if dup: raise SystemExit(f"duplicate ids {dup}")
    Path(f"{S}/regression/eos_repair/queue_dgx2b_before_append.json").write_text(json.dumps(cur, indent=1))
    tmp = q.with_suffix(".json.tmp_er"); tmp.write_text(json.dumps(cur + ents, indent=2, ensure_ascii=False) + "\n"); os.replace(tmp, q)
    print("appended", [x["id"] for x in ents])
