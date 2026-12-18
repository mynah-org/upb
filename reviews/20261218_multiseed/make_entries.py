#!/usr/bin/env python3
"""Generate MULTISEED_ENTRIES_DRAFT.json (draft only; NOT queued).

Design (see REPORT.md): direct standalone/run_generate.sh entries on the
ORIGINAL panel_test8.jsonl (202 rows, sha c1d64f18... = run.sh preserve pin),
replicating run.sh preserve's evaluator args exactly (--languages all-8,
--per-language 12, --min-seconds 1.5 --max-seconds 14, cfg 2, EMA, rev
e58f996) so ONLY the generation seed varies. The full panel must stay the
manifest because assign_prompts draws speaker mates from the whole manifest
pool: a pre-filtered 94-row panel changes prompts for 5 rows and drops 6
rows entirely (measured, snap4). run_generate.sh hardcodes a base --seed 11
and the evaluator *appends* --seed values, therefore:
  - gen-seed-11 entries carry NO --seed token (seeds=[11], 94 records);
  - gen-seed-47 entries carry `--seed 47` (seeds=[11,47], 188 records; readout
    filters seed==47, the seed-11 portion is a replicate check).
Expect: no `records` key on the producer stage (entry_preflight derives
rows x seeds from the manifest and ignores --per-language, so a records
expect would falsely fail; queue verification of cardinality is carried by
exact per-seed wav glob counts instead).
"""
import json
from pathlib import Path

CKPT = {"S11": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/checkpoint_000500.pt",
        "S23": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S23/train/checkpoint_000500.pt"}
PANEL = "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
LANGS = "cs,en,hi,it,rw,sw,xh,yo"
WRITER = ("python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
          "open(sys.argv[3],\"w\"),indent=1)'")


def gen_entry(tag, gseed):
    arm = f"SEQSTEP3TRIM2-{tag}PV8G{gseed}-EMA"
    eid = f"SA-E1-DGX-STEP3T2MS-{tag[-2:]}-G{gseed}-GEN"
    seed_arg = "" if gseed == 11 else " --seed 47"
    records = 94 if gseed == 11 else 188
    out = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/gen_pv8"
    audio_stages = [{"name": "audio", "glob": f"{out}/wav/*.wav", "count": records},
                    {"name": "audio_s11", "glob": f"{out}/wav/*__s11.wav", "count": 94}]
    if gseed == 47:
        audio_stages.append({"name": "audio_s47", "glob": f"{out}/wav/*__s47.wav", "count": 94})
    cmd = (f"UPB_STAGE_ESTIMATE_H=0.15 UPB_EVAL_UPBN_REV=e58f996 "
           f"bash $HOME/upb/standalone/run_generate.sh {out} {CKPT[tag]} {PANEL} 2 "
           f"--weights ema --languages {LANGS} --per-language 12 --min-seconds 1.5 --max-seconds 14{seed_arg} "
           f"> {{run_dir}}/gen.log 2>&1; rc=$?; {WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc")
    return {
        "id": eid, "command": cmd, "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"], "timeout_s": 7200, "gpu_h": 0.15,
        "expect": {"version": 1, "stages": [
            {"name": "producer", "results": f"{out}/results.json", "status": "COMPLETE"},
            {"name": "provenance", "nonempty": [f"{out}/standalone_provenance.txt"]}] + audio_stages,
            "parent": {"status": ["COMPLETE"]}},
        "status": "PENDING"}


def score_entry(tag, gseed):
    arm = f"SEQSTEP3TRIM2-{tag}PV8G{gseed}-EMA"
    eid = f"SA-E1-DGX-STEP3T2MS-{tag[-2:]}-G{gseed}-SCORE"
    gen_id = f"SA-E1-DGX-STEP3T2MS-{tag[-2:]}-G{gseed}-GEN"
    out = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/gen_pv8"
    pres = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/{arm}_preserve"
    cmd = (f"bash $HOME/upb/experiments/nc1/preserve_score.sh {arm}@{out} "
           f"> {{run_dir}}/preserve.log 2>&1; rc=$?; {WRITER} {{run_dir}}/preserve.log $rc {{run_dir}}/results.json; exit $rc")
    return {
        "id": eid, "command": cmd, "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"], "allow_dependency_status": ["PASS"],
        "depends": [gen_id], "timeout_s": 3600, "gpu_h": 0.0,
        "expect": {"version": 1, "stages": [
            {"name": "scored", "nonempty": [f"{pres}/recognition.json", f"{pres}/recognition_input.json",
                                            f"{pres}/recognition.complete", f"{pres}/source_hashes.sha256"]}],
            "parent": {"status": ["COMPLETE"]}},
        "status": "PENDING"}


entries = []
for tag in ("S11", "S23"):
    for gseed in (11, 47):
        entries += [gen_entry(tag, gseed), score_entry(tag, gseed)]

out = Path(__file__).resolve().parent / "MULTISEED_ENTRIES_DRAFT.json"
out.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {len(entries)} entries to {out}")
for e in entries:
    print(e["id"])
