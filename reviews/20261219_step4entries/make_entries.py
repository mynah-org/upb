#!/usr/bin/env python3
"""Generate SEQSTEP4AR_ENTRIES_DRAFT_20261219.json (DRAFT ONLY; do NOT queue).

Clones reviews/20261215_research/SEQSTEP3TRIM25PS23_ENTRIES_20261218.json
(step-3 TRIM25P-S23, seed 23) with the step-4 substitutions tasked for
2026-12-19, plus wiring the post-train GEN entries to depend on TRAIN
(the step-3 draft relied on queue order because its checkpoint pre-existed;
the step-4 checkpoint is produced by its own TRAIN entry).

Step-4 changes vs the clone:
  - TRAIN arm SEQSTEP4AR-S23, parent SEQSTEP3TRIM25P-S23 checkpoint_000500.pt;
    donor ar trimmed staging-step4/ar_donor/R1.jsonl (+dev.jsonl, R1.receipt.json,
    language ar); replay staging-step4/replay_pvdeespt_trim.jsonl (3021 rows),
    --replay-languages ... ,de,es,pt (10 languages: pt ADDED vs step-3),
    --max-replay-rows 4000 (full pool, no truncation; step-3 cap was 3000);
    --donor-share 0.25 (unchanged), --anchor-vel-weight 1.0 (lambda_vel=1.0,
    unchanged), --anchor-eos-weight 0.01 (unchanged), seed 23, 500 steps.
  - ARFS0 zero-shot GEN+SCORE from the step-3 parent BEFORE training, on the
    new 60-row AR500 panel, via the DIRECT standalone/run_generate.sh route
    (multiseed precedent, reviews/20261218_multiseed): run.sh gen has no slot
    for an explicit evaluator flag, while run_generate.sh takes evaluator
    options verbatim, so --unknown-language null is explicit in the entry
    (the pinned evaluator e58f996/e1108354 flag is --unknown-language
    {error,null}, default error; run_generate.sh also hardcodes it in its
    base args -- the duplicate occurrence in EVAL_ARGS is last-wins, same value).
  - Post-train GEN+SCORE for DE500, ES500, PT500, AR500 (new panel, 60 rows),
    PV500 (preserve, unchanged shape), all cloned from step-3 entries with
    the step-4 checkpoint/arm names and depends=[TRAIN] on each GEN.
  - Entry IDs SA-E1-DGX2-SEQSTEP4AR-23-*.

Expects mirror the clone (producer results.json + provenance + exact wav
glob counts; PV500 producer+provenance only, as cloned; no `records` key,
per the multiseed/clone precedent -- cardinality is pinned by the wav
globs and derived by entry_preflight from the panel).
"""
import json
from pathlib import Path

H = "/home/gabriele"
PARENT_CKPT = f"{H}/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
TRAIN_ARM = "SEQSTEP4AR-S23"
TRAIN_CKPT = f"{H}/upb-runtime/exp/nc1/{TRAIN_ARM}/train/checkpoint_000500.pt"
TRAIN_ID = "SA-E1-DGX2-SEQSTEP4AR-23-TRAIN"
AR_PANEL = f"{H}/upb-runtime/staging-step4/ar500_eval_manifest.jsonl"
WRITER = ("python3 -c 'import json,sys; r=int(sys.argv[2]); "
          "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
          "open(sys.argv[3],\"w\"),indent=1)'")
PREFIX = "SA-E1-DGX2-SEQSTEP4AR-23"


def score_entry(gen_id, arm, gen_out, score_token=None):
    pres = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/{arm}_preserve"
    # Score path must equal the preflight-derived gen output dir exactly:
    # run.sh gen/preserve derive "$HOME/upb-runtime/exp/nc1/<ARM>/gen_<PN>" (clone
    # form); direct run_generate.sh derives its literal OUT token (absolute here).
    token = score_token if score_token is not None else gen_out
    cmd = (f"bash $HOME/upb/experiments/nc1/preserve_score.sh {arm}@{token} "
           f"> {{run_dir}}/preserve.log 2>&1; rc=$?; {WRITER} {{run_dir}}/preserve.log $rc {{run_dir}}/results.json; exit $rc")
    eid = gen_id.replace("-GEN", "-SCORE")
    return {
        "id": eid, "command": cmd, "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"], "allow_dependency_status": ["PASS"],
        "depends": [gen_id], "timeout_s": 3600, "gpu_h": 0.0,
        "expect": {"version": 1, "stages": [
            {"name": "scored", "nonempty": [f"{pres}/recognition.json", f"{pres}/recognition_input.json",
                                            f"{pres}/recognition.complete", f"{pres}/source_hashes.sha256"]}],
            "parent": {"status": ["COMPLETE"]}},
        "status": "PENDING"}


def gen_entry(panel_tag, lang, panel, arm, n_wav, depends_train=True):
    eid = f"{PREFIX}-{panel_tag}-GEN"
    out = f"/home/gabriele/upb-runtime/exp/nc1/{arm}/gen_{panel_tag.lower()}"
    cmd = (f"UPB_STAGE_ESTIMATE_H=0.3 UPB_EVAL_UPBN_REV=e58f996 UPB_GENERATE_LANGUAGES={lang} UPB_GEN_WEIGHTS=ema "
           f"bash $HOME/upb/experiments/nc1/run.sh gen {{run_dir}}/results.json {arm} "
           f"$HOME/upb-runtime/exp/nc1/{TRAIN_ARM}/train/checkpoint_000500.pt {panel_tag.lower()} {panel} e58f996")
    e = {
        "id": eid, "command": cmd, "result_file": "{run_dir}/results.json",
        "pass_statuses": ["COMPLETE"], "timeout_s": 7200, "gpu_h": 0.3,
        "expect": {"version": 1, "stages": [
            {"name": "producer", "results": f"{out}/results.json", "status": "COMPLETE"},
            {"name": "provenance", "nonempty": [f"{out}/standalone_provenance.txt"]},
            {"name": "audio", "glob": f"{out}/wav/*.wav", "count": n_wav}],
            "parent": {"status": ["COMPLETE"]}},
        "status": "PENDING"}
    if depends_train:
        e["depends"] = [TRAIN_ID]
    return e


entries = []

# --- ARFS0 zero-shot control (direct run_generate.sh; --unknown-language null explicit) ---
ARFS0_ARM = "SEQSTEP3TRIM25PS23-ARFS0-EMA"
ARFS0_OUT = f"/home/gabriele/upb-runtime/exp/nc1/{ARFS0_ARM}/gen_ar500"
arfs0_gen_id = f"{PREFIX}-ARFS0-GEN"
arfs0_cmd = (f"UPB_STAGE_ESTIMATE_H=0.3 UPB_EVAL_UPBN_REV=e58f996 "
             f"bash $HOME/upb/standalone/run_generate.sh {ARFS0_OUT} {PARENT_CKPT} {AR_PANEL} 2 "
             f"--weights ema --languages ar --per-language 100000 --min-seconds 0 --max-seconds 30 "
             f"--unknown-language null "
             f"> {{run_dir}}/gen.log 2>&1; rc=$?; {WRITER} {{run_dir}}/gen.log $rc {{run_dir}}/results.json; exit $rc")
entries.append({
    "id": arfs0_gen_id, "command": arfs0_cmd, "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"], "timeout_s": 7200, "gpu_h": 0.3,
    "expect": {"version": 1, "stages": [
        {"name": "producer", "results": f"{ARFS0_OUT}/results.json", "status": "COMPLETE"},
        {"name": "provenance", "nonempty": [f"{ARFS0_OUT}/standalone_provenance.txt"]},
        {"name": "audio", "glob": f"{ARFS0_OUT}/wav/*.wav", "count": 60}],
        "parent": {"status": ["COMPLETE"]}},
    "status": "PENDING"})
entries.append(score_entry(arfs0_gen_id, ARFS0_ARM, ARFS0_OUT))

# --- STEP4 TRAIN ---
entries.append({
    "id": TRAIN_ID,
    "command": (f"UPB_GATE_STAGE=VELDIST8 "
                f"UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl "
                f"UPB_DONOR_MANIFEST=/home/gabriele/upb-runtime/staging-step4/ar_donor/R1.jsonl "
                f"UPB_DONOR_DEV_MANIFEST=/home/gabriele/upb-runtime/staging-step4/ar_donor/dev.jsonl "
                f"UPB_DONOR_LANGUAGE=ar "
                f"UPB_DONOR_RECEIPT=/home/gabriele/upb-runtime/staging-step4/ar_donor/R1.receipt.json "
                f"UPB_STAGE_ESTIMATE_H=1.3 bash /home/gabriele/upb/experiments/nc1/run.sh train {{run_dir}}/results.json "
                f"{TRAIN_ARM} {PARENT_CKPT} "
                f"--scope joint --replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt "
                f"--max-donor-rows 100000 --max-replay-rows 4000 --donor-share 0.25 "
                f"--flow-batch-multiplier 4 --seed 23 --twin-weight 0 --parent-weights ema "
                f"--steps 500 --save-every 500 --no-initial-save "
                f"--anchor-vel-weight 1.0 --anchor-vel-null-prob 0.0 --anchor-eos-weight 0.01 --anchor-z-weight 0"),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"], "timeout_s": 14400, "gpu_h": 0.6,
    "expect": {"version": 1, "stages": [
        {"name": "producer",
         "results": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP4AR-S23/train/results.json", "status": "COMPLETE"},
        {"name": "ckpts",
         "glob": "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP4AR-S23/train/checkpoint_*.pt", "count": 1}]},
    "status": "PENDING"})

# --- Post-train GEN/SCORE: DE500 ES500 PT500 AR500 PV500 (clones, depends=[TRAIN] on GEN) ---
for tag, lang, panel, arm, n in (
    ("DE500", "de", "/home/gabriele/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl", f"{TRAIN_ARM}DE-EMA", 100),
    ("ES500", "es", "/home/gabriele/upb-runtime/exp/s1/es_dose/eval_manifest.jsonl", f"{TRAIN_ARM}ES-EMA", 100),
    ("PT500", "pt", "/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl", f"{TRAIN_ARM}PT-EMA", 100),
    ("AR500", "ar", AR_PANEL, f"{TRAIN_ARM}AR-EMA", 60),
):
    g = gen_entry(tag, lang, panel, arm, n)
    entries.append(g)
    entries.append(score_entry(g["id"], arm, f"/home/gabriele/upb-runtime/exp/nc1/{arm}/gen_{tag.lower()}",
                               score_token=f"$HOME/upb-runtime/exp/nc1/{arm}/gen_{tag.lower()}"))

# PV500 (preserve shape cloned)
pv_arm = f"{TRAIN_ARM}PV500-EMA"
pv_gen_id = f"{PREFIX}-PV500-GEN"
pv_out = f"/home/gabriele/upb-runtime/exp/nc1/{pv_arm}/gen_pv"
entries.append({
    "id": pv_gen_id,
    "command": (f"UPB_STAGE_ESTIMATE_H=0.15 UPB_EVAL_UPBN_REV=e58f996 UPB_GEN_WEIGHTS=ema "
                f"bash $HOME/upb/experiments/nc1/run.sh preserve {{run_dir}}/results.json {pv_arm} "
                f"$HOME/upb-runtime/exp/nc1/{TRAIN_ARM}/train/checkpoint_000500.pt e58f996"),
    "result_file": "{run_dir}/results.json",
    "pass_statuses": ["COMPLETE"], "depends": [TRAIN_ID], "timeout_s": 7200, "gpu_h": 0.15,
    "expect": {"version": 1, "stages": [
        {"name": "producer", "results": f"{pv_out}/results.json", "status": "COMPLETE"},
        {"name": "provenance", "nonempty": [f"{pv_out}/standalone_provenance.txt"]}],
        "parent": {"status": ["COMPLETE"]}},
    "status": "PENDING"})
entries.append(score_entry(pv_gen_id, pv_arm, pv_out,
                           score_token=f"$HOME/upb-runtime/exp/nc1/{pv_arm}/gen_pv"))

# sanity: ids unique, depends targets present, all PENDING
ids = [e["id"] for e in entries]
assert len(ids) == len(set(ids)), "duplicate ids"
for e in entries:
    assert e["status"] == "PENDING"
    for d in e.get("depends", []):
        assert d in ids, f"{e['id']} depends on unknown {d}"
assert len(entries) == 13, len(entries)

out = Path(__file__).resolve().parent / "SEQSTEP4AR_ENTRIES_DRAFT_20261219.json"
out.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {len(entries)} entries to {out}")
for e in entries:
    print(e["id"], "| depends=", e.get("depends"))
