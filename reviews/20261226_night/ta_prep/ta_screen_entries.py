#!/usr/bin/env python3
"""Build (do NOT queue) the Tamil retroflex screen entries.

Clones the proven ka screen shapes from the live standalone queue:
donor train from SA-E1-DGX-KAEJ1-TRAIN2, FS0 control from
SA-E1-DGX-KAEJ1FS02-TRAIN (donor-share 0), generations from the
SA-E1-DGX-KABIG-PARENT direct-eval command. Transforms: gate stage
VELDIST8 -> PLAST9 (trainer revision r9), donor ta manifests, 500 steps
with saves 100/250/500, seed 23. Generation panel: deterministic 200
retroflex-bearing ta_dev rows. Per-save SCORE entries (CPU, gpu_h 0) run
ta_gen_manifest -> ta_probe_extract (cpu) -> ta_probe_multiclass with
--rt-tokens (frozen REAL thresholds; codec-tier gates judge GEN cells).

Writes staging-ta1/ta_screen_entries.json and ta_panel.jsonl. Queueing is
the coordinator's explicit step after the codec RT tier passes
(TA_JOINT_PROBE_PLAN.md §2/§5); this script never touches the queue file.

usage: ta_screen_entries.py QUEUE_JSON STAGING_TA1_DIR
"""
import copy
import json
import os
import sys

RETRO = ("ʈ", "ɭ", "ɳ", "ɻ")
STATE = ["started_at", "finished_at", "run_id", "result_sha256", "returncode",
         "raw_status", "taxonomy", "artifact_state", "verified",
         "verify_report", "worker_host", "blocked_at", "blocked_by",
         "blocked_kind", "blocked_origin", "blocked_reason"]


def fresh(tmpl, new_id):
    e = copy.deepcopy(tmpl)
    e["id"] = new_id
    e["status"] = "PENDING"
    for f in STATE:
        e.pop(f, None)
    return e


def main():
    qpath, ta_dir = sys.argv[1], sys.argv[2]
    q = json.load(open(qpath))
    by_id = {e["id"]: e for e in q}
    tmpl_donor = by_id["SA-E1-DGX-KAEJ1-TRAIN2"]
    tmpl_fs0 = by_id["SA-E1-DGX-KAEJ1FS02-TRAIN"]
    # run.sh gen route (contract-checked pinned bundle), NOT the KABIG
    # direct-eval shape: Tamil checkpoints train under current sources, so
    # the eval bundle revision must equal the training-time revision.
    tmpl_gen = by_id["SA-E1-DGX-PLAST-L4-S11-E500-GEN"]
    assert "e58f996" not in tmpl_gen["command"], "GEN template rev not retargeted"

    if not os.path.exists(os.path.join(ta_dir, "ta_donor.receipt.json")):
        print("ABORT: ta_donor.receipt.json missing in", ta_dir); return 2
    open(os.path.join(ta_dir, "empty.jsonl"), "w").close()

    dev = [json.loads(l) for l in open(os.path.join(ta_dir, "ta_dev.jsonl")) if l.strip()]
    panel = [r for r in dev if any(s in r.get("ipa", "") for s in RETRO)]
    panel.sort(key=lambda r: r["filename"])
    panel = panel[:200]
    assert len(panel) >= 150, len(panel)
    # Eval contract: prompt must be a different recording with different
    # text (prompt_is_target_recording otherwise; donor-prep rows self-prompt).
    panel_ids = {r["filename"] for r in panel}
    prompt = None
    for line in open(os.path.join(ta_dir, "ta_donor.jsonl")):
        r = json.loads(line)
        if r["filename"] not in panel_ids and os.path.exists(r["audio"]):
            prompt = r
            break
    assert prompt is not None, "no independent prompt donor row"
    for r in panel:
        r.pop("self_prompt", None)
        r["prompt_audio"] = prompt["audio"]
        r["prompt_source_filename"] = prompt["filename"]
        r["prompt_ipa"] = prompt["ipa"]
    panel_p = os.path.join(ta_dir, "ta_panel.jsonl")
    with open(panel_p, "w") as fh:
        for r in panel:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("panel rows", len(panel), "->", panel_p)

    def train_entry(tmpl, new_id, run_name):
        e = fresh(tmpl, new_id)
        c = e["command"]
        c = c.replace("UPB_GATE_STAGE=VELDIST8", "UPB_GATE_STAGE=PLAST9")
        c = c.replace("staging-ka1/ka_donor.jsonl", "staging-ta1/ta_donor.jsonl")
        c = c.replace("staging-ka1/ka_dev.jsonl", "staging-ta1/ta_dev.jsonl")
        c = c.replace("staging-ka1/ka_donor.receipt.json", "staging-ta1/ta_donor.receipt.json")
        c = c.replace("UPB_DONOR_LANGUAGE=ka", "UPB_DONOR_LANGUAGE=ta")
        c = c.replace("KAEJ1FS0-S23", run_name).replace("KAEJ1-S23", run_name)
        c = c.replace("--steps 1000", "--steps 500")
        c = c.replace("--save-every 100,250,500,1000", "--save-every 100,250,500")
        e["command"] = c
        e.pop("expect", None)  # ka-era expect paths must not carry over
        e["depends"] = []
        e["timeout_s"] = 14400
        return e

    def gen_entry(arm_tag, run_name, save):
        # run.sh gen <name> <ckpt> <PN> <manifest> <rev>; gen dir = gen_<PN>
        e = fresh(tmpl_gen, "SA-E1-DGX-%s-E%d-GEN" % (arm_tag, save))
        gen_name = "%sE%d-EMA" % (run_name, save)
        c = e["command"]
        c = c.replace("PLAST-L4-S11E500-EMA", gen_name)
        c = c.replace(
            "exp/nc1/PLAST-L4-S11/train/checkpoint_000500.pt",
            "exp/nc1/%s/train/checkpoint_%06d.pt" % (run_name, save))
        c = c.replace("UPB_GENERATE_LANGUAGES=es", "UPB_GENERATE_LANGUAGES=ta")
        c = c.replace(" es500 ", " ta%d " % save)
        c = c.replace("/home/gabriele/upb-runtime/exp/s1/es_dose/eval_manifest.jsonl", panel_p)
        assert "e58f996" not in c and "PLAST" not in c and "es500" not in c, c[:300]
        e["command"] = c
        if e.get("expect"):
            e["expect"] = json.loads(
                json.dumps(e["expect"]).replace("PLAST-L4-S11E500-EMA", gen_name)
                .replace("gen_es500", "gen_ta%d" % save)
                .replace('"count": 100', '"count": %d' % len(panel)))
        e["depends"] = ["SA-E1-DGX-%s-TRAIN" % arm_tag]
        e["timeout_s"] = 7200
        e["gpu_h"] = 0.3
        return e

    def score_entry(arm_tag, run_name, save, gen_id):
        cmd = (
            "$HOME/upb-env/bin/python $HOME/fable-upb-staging/ta_prep/ta_gen_manifest.py "
            "$HOME/upb-runtime/exp/nc1/{rn}E{s}-EMA/gen_ta{s} {panel} {ta}/ta_gen_{tag}{s}.jsonl "
            "&& $HOME/fable-upb-staging/cpu.sh $HOME/fable-upb-staging/ta_prep/ta_probe_extract.py "
            "{ta}/ta_gen_{tag}{s}.jsonl {ta}/empty.jsonl {ta}/hull_manifest.jsonl "
            "{ta}/ta_tokens_gen_{tag}{s}.jsonl --device cpu "
            "&& $HOME/fable-upb-staging/cpu.sh $HOME/fable-upb-staging/ta_prep/ta_probe_multiclass.py "
            "{ta}/ta_tokens_real.jsonl {ta}/probe_gen_{tag}{s}.json "
            "--rt-tokens {ta}/ta_tokens_gen_{tag}{s}.jsonl "
            "> {{run_dir}}/score.log 2>&1; rc=$?; "
            "python3 -c 'import json,sys; r=int(sys.argv[2]); "
            "json.dump({{{{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r}}}},"
            "# builder .format collapses {{{{ -> {{ (stored), worker format {{ -> { (shell)"
            "open(sys.argv[3],\"w\"),indent=1)' {{run_dir}}/score.log $rc {{run_dir}}/results.json; exit $rc"
        ).format(rn=run_name, s=save, panel=panel_p, ta=ta_dir, tag=arm_tag)
        return {"id": "SA-E1-DGX-%s-E%d-SCORE" % (arm_tag, save),
                "status": "PENDING", "command": cmd,
                "result_file": "{run_dir}/results.json",
                "pass_statuses": ["COMPLETE"], "depends": [gen_id],
                "timeout_s": 3600, "gpu_h": 0.0}

    entries = []
    for arm_tag, run_name, tmpl in (
            ("TAMIL1", "TAMIL1-S23", tmpl_donor),
            ("TAMIL1FS0", "TAMIL1FS0-S23", tmpl_fs0)):
        entries.append(train_entry(tmpl, "SA-E1-DGX-%s-TRAIN" % arm_tag, run_name))
        for save in (100, 250, 500):
            g = gen_entry(arm_tag, run_name, save)
            entries.append(g)
            entries.append(score_entry(arm_tag, run_name, save, g["id"]))

    out_p = os.path.join(ta_dir, "ta_screen_entries.json")
    with open(out_p, "w") as fh:
        json.dump(entries, fh, indent=1, ensure_ascii=False)
    print("wrote", len(entries), "entries ->", out_p)
    for e in entries:
        print(e["id"], "depends", e.get("depends"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
