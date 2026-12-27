#!/usr/bin/env python3
"""Synthetic Mac-side test for battery_entries.py (throwaway probe, not shipped)."""
import json, os, subprocess, sys

REPO = "/Users/gabrielemastrapasqua/source/personal/upb"
B = os.path.join(REPO, "reviews/20261227_prep/battery/battery_entries.py")
T = os.path.dirname(os.path.abspath(__file__))

def run(*args):
    r = subprocess.run([sys.executable, B, *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

# synthetic audio files for panel_validate
for name in ("tgt.wav", "prm.wav"):
    open(os.path.join(T, name), "wb").write(b"RIFFfake")
panel = os.path.join(T, "panel.jsonl")
with open(panel, "w") as fh:
    fh.write(json.dumps({"filename": "a.wav", "audio": os.path.join(T, "tgt.wav"),
                         "ipa": "a b", "language": "xx",
                         "prompt_audio": os.path.join(T, "prm.wav"),
                         "prompt_ipa": "c d", "prompt_source_filename": "p.wav"}) + "\n")

queue = [
    {"id": "SA-E1-DGX-KAEG-PARENT", "status": "COMPLETE",
     "command": "eval --ckpt /PARENT3000.pt --manifest /ka_panel.jsonl --out /KAEG/parent --languages ka --seed 11"},
    {"id": "SA-E1-DGX-PLAST-L4-S11-E500-GEN", "status": "COMPLETE", "started_at": "x", "returncode": 0,
     "command": "run.sh gen PLASTOLD-EMA /exp/PLASTOLD/train/checkpoint_000500.pt es500 /es_manifest.jsonl",
     "expect": {"version": 1, "stages": [{"name": "ev", "nonempty": ["/exp/PLASTOLD-EMA/gen_es500/results.json"]}]}},
    {"id": "SA-E1-DGX-PLAST-L4-S11-E500-SCORE", "status": "COMPLETE", "verified": True,
     "command": "score /exp/PLASTOLD-EMA/gen_es500 --ckpt /exp/PLASTOLD/train/checkpoint_000500.pt --manifest /es_manifest.jsonl"},
]
qpath = os.path.join(T, "queue.json"); json.dump(queue, open(qpath, "w"))

replay = os.path.join(T, "replay.jsonl")
with open(replay, "w") as fh:
    for lang in ("ar", "de", "es"):
        fh.write(json.dumps({"language": lang}) + "\n")
replay_noar = os.path.join(T, "replay_noar.jsonl")
with open(replay_noar, "w") as fh:
    fh.write(json.dumps({"language": "de"}) + "\n")

spec = {
    "entry_id_prefix": "SA-E1-DGX-TEST-BATT",
    "replay": {"critical_languages": ["ar", "de"]},
    "entry_templates": {
        "plain_eval": {"template_id": "SA-E1-DGX-KAEG-PARENT",
                       "old_parent_checkpoint": "/PARENT3000.pt",
                       "old_manifest": "/ka_panel.jsonl",
                       "old_out_dir": "/KAEG/parent",
                       "old_languages_flag": "--languages ka"},
        "gen_score": {"gen_template_id": "SA-E1-DGX-PLAST-L4-S11-E500-GEN",
                      "score_template_id": "SA-E1-DGX-PLAST-L4-S11-E500-SCORE",
                      "extra_substitutions": [["PLASTOLD-EMA", "{arm}EMA"],
                                              ["/exp/PLASTOLD/train/checkpoint_000500.pt", "{ckpt}"],
                                              ["/es_manifest.jsonl", "{manifest}"],
                                              ["gen_es500", "gen_{lang}{step}"],
                                              [" es500 ", " {lang}{step} "]]}},
    "legs": [
        {"id": "S-DONOR", "tier": "SCREEN", "mode": "plain_eval", "languages": "xx",
         "panel": {"manifest_by_reference": panel},
         "out_dir_template": "/out/{leg}/{arm}{step}",
         "arms": [{"tag": "DONOR", "checkpoint_template": "/donor/checkpoint_{step:06d}.pt", "steps": [100, 500]},
                  {"tag": "FS0", "checkpoint_template": "/fs0/checkpoint_{step:06d}.pt", "steps": [500]}],
         "measurer_calibrated": True, "gpu_h_per_entry": 0.3},
        {"id": "F-GEN", "tier": "FULL", "mode": "gen_score", "languages": "xx",
         "panel": {"manifest_by_reference": panel},
         "out_dir_template": "/out/{leg}/{arm}{step}",
         "arms": [{"tag": "DONOR", "checkpoint_template": "/donor/checkpoint_{step:06d}.pt", "steps": [500]}],
         "measurer_calibrated": False},
        {"id": "S-EOS", "tier": "SCREEN", "mode": "cpu_only",
         "panel": {"manifest_by_reference": panel}, "arms": []},
    ],
}
spath = os.path.join(T, "spec.json"); json.dump(spec, open(spath, "w"))
outp = os.path.join(T, "out.json")

fails = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else " :: " + extra))
    if not cond: fails.append(name)

# 1 emit ALL with replay + panels
rc, o = run(spath, qpath, outp, "--replay-manifest", replay, "--check-panels")
check("emit ALL rc0", rc == 0, o[-500:])
entries = json.load(open(outp)) if rc == 0 else []
ids = [e["id"] for e in entries]
check("plain_eval ids", "SA-E1-DGX-TEST-BATT-S-DONOR-DONOR-S100" in ids and "SA-E1-DGX-TEST-BATT-S-DONOR-FS0-S500" in ids, str(ids))
check("gen_score pair", "SA-E1-DGX-TEST-BATT-F-GEN-DONOR-S500-GEN" in ids and "SA-E1-DGX-TEST-BATT-F-GEN-DONOR-S500-SCORE" in ids, str(ids))
gen = next((e for e in entries if e["id"].endswith("-GEN")), {})
check("gen subst", "/donor/checkpoint_000500.pt" in gen.get("command", "") and "PLASTOLD" not in gen.get("command", ""), gen.get("command", ""))
check("gen state stripped", "started_at" not in gen and "returncode" not in gen)
score = next((e for e in entries if e["id"].endswith("-SCORE")), {})
check("score depends gen", score.get("depends") == [gen.get("id")], str(score.get("depends")))
check("cpu leg skipped not emitted", not any("S-EOS" in i for i in ids))

# 2 tier filter
rc, o = run(spath, qpath, outp, "--tier", "SCREEN", "--replay-manifest", replay)
check("tier SCREEN only", rc == 0 and all("F-GEN" not in e["id"] for e in json.load(open(outp))), o[-300:])

# 3 Gate0 fail (no ar in replay)
rc, o = run(spath, qpath, outp, "--replay-manifest", replay_noar)
check("gate0 fail-closed rc2", rc == 2 and "Gate 0" in o, o[-300:])

# 4 check-replay subcommand pass/fail
rc, o = run("check-replay", replay, "ar,de"); check("check-replay pass", rc == 0 and "Gate 0 PASS" in o, o[-200:])
rc, o = run("check-replay", replay_noar, "ar,de"); check("check-replay fail rc2", rc == 2, o[-200:])

# 5 template spec refused (placeholders)
rc, o = run(os.path.join(REPO, "reviews/20261227_prep/battery/battery_spec.json"), qpath, outp)
check("template refused rc2", rc == 2 and "placeholder" in o.lower(), o[-400:])

# 6 missing replay manifest arg when critical declared
rc, o = run(spath, qpath, outp)
check("missing --replay-manifest rc2", rc == 2 and "Gate 0" in o, o[-300:])

print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
