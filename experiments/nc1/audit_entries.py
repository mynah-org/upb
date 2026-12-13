#!/usr/bin/env python3
"""Execution evidence of the queue entries a worker ran since a given time, read from the ARTEFACTS (not from the
queue's status): for every entry what kind of step it was, when it really ran, and whether what it left on disk is
what it was asked to make. Read-only; CPU; hashes the checkpoints and panels it meets (once each).

usage: audit_entries.py OUT.json SINCE_UTC_ISO [ID_PREFIX ...]      (default prefixes: SA-dep13- SA-ema- SA-n2- SA-mix- SA-c1- SA-e1-)
Classes per entry:
  VERIFIED    every check that applies to its step passed
  FAILED      the entry failed, or a check that must hold does not (listed)
  REUSED      the entry passed without making its output: the output was written before the entry started
  INCOMPLETE  running, pending or blocked
  UNVERIFIED  passed, but a check could not be made (listed)
Generation steps (gen, read, preserve, gen-lang): the directory's results.json was written inside the entry's own
window; the evaluator's contract checks all PASS; the checkpoint it records is the path given AND that file's
SHA-256 now; the weights it records are the ones asked (raw unless UPB_GEN_WEIGHTS=ema); the panel hash in the
launcher's provenance is the panel file's SHA-256 now; the records are exactly the panel's sentences (times the
seeds); every audio file exists and is not empty; the inference configuration is the standard one; the evaluator
bundle's revision is the one given. Training steps: result status and steps, expected steps, every number of the
progress and telemetry logs finite, last logged step, the checkpoints present with their hashes against their index
files, the gate file, elapsed time against the queue's window."""
import hashlib
import json
import math
import os
import re
import shlex
import sys
from datetime import datetime, timezone

HOME = os.path.expanduser("~")
RT = os.path.join(HOME, "upb-runtime")
X = os.path.join(RT, "exp", "nc1")
STD = {"cfg": [2.0], "lang_modes": ["true"], "temp": 0.3, "eos_threshold": -1.0, "eos_countdown": 1, "max_frames": 240, "voice_sec": 5.0, "n_steps": 1}
PV_PANEL = os.path.join(HOME, "fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl")
_sha = {}


def sha256(path):
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _sha:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        _sha[key] = h.hexdigest()
    return _sha[key]


def ts(s):
    return datetime.fromisoformat(s).timestamp() if s else None


def non_finite(obj, path=""):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += non_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += non_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(path)
    return bad


def parse(command):
    """(env {name: value}, step, args) of an entry's command."""
    toks = shlex.split(command)
    env = {}
    while toks and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", toks[0]):
        k, v = toks.pop(0).split("=", 1); env[k] = v
    i = next(k for k, t in enumerate(toks) if t.endswith("/run.sh"))
    return env, toks[i + 1], toks[i + 3:]


def audit_generation(e, env, step, args, t0, t1):
    c, problems, unverified = {}, [], []
    arm, ck = args[0], args[1]
    if step == "preserve":
        pn, panel, rev, seeds = "pv", PV_PANEL, (args[2] if len(args) > 2 else None), [11, 29]
    elif step == "gen-lang":
        pn, panel, rev, seeds = args[2], args[3], (args[5] if len(args) > 5 else None), [11, 29]
    else:
        pn, panel, rev, seeds = args[2], args[3], (args[4] if len(args) > 4 else None), [11]
    d = os.path.join(X, arm, f"gen_{pn}")
    c.update(arm=arm, panel_name=pn, directory=d.replace(HOME, "~"), checkpoint_given=ck.replace(HOME, "~"), revision_given=rev)
    rj = os.path.join(d, "results.json")
    if not os.path.isfile(rj):
        return "FAILED", c, ["no results.json in the generation directory"], unverified
    m = os.stat(rj).st_mtime
    c["results_written_utc"] = datetime.fromtimestamp(m, timezone.utc).isoformat(timespec="seconds")
    c["written_inside_the_entry_window"] = bool(t0 - 2 <= m <= t1 + 2)
    r = json.load(open(rj, encoding="utf-8"))
    con, rec = r.get("contract", {}), r.get("records", [])
    cp = con.get("checkpoint", {})
    c["evaluator_status"], c["contract_checks"] = r.get("status"), con.get("checks")
    c["evaluator_elapsed_s"] = r.get("elapsed_s")
    if r.get("status") != "COMPLETE" or not con.get("checks") or any(v != "PASS" for v in con["checks"].values()):
        problems.append(f"evaluator status {r.get('status')!r} or a contract check not PASS")
    want = "ema" if env.get("UPB_GEN_WEIGHTS") == "ema" else "raw"
    c["weights_asked"], c["weights_recorded"] = want, cp.get("weights")
    if cp.get("weights") != want:
        problems.append("recorded weights are not the weights asked")
    c["checkpoint_recorded"], c["checkpoint_sha256_recorded"], c["checkpoint_step"] = str(cp.get("path", "")).replace(HOME, "~"), cp.get("sha256"), cp.get("step")
    if os.path.realpath(str(cp.get("path"))) != os.path.realpath(ck):
        problems.append("the evaluator recorded another checkpoint path than the one given")
    if os.path.isfile(ck):
        now = sha256(ck); c["checkpoint_sha256_now"] = now
        if now != cp.get("sha256"):
            problems.append("the checkpoint file's hash now differs from the one the evaluator recorded")
    else:
        unverified.append("the checkpoint file is no longer there (removed after its generation): hash not re-checked")
    prov = os.path.join(d, "standalone_provenance.txt")
    ph = {}
    if os.path.isfile(prov):
        for line in open(prov, encoding="utf-8"):
            p = line.split()
            if len(p) == 2:
                ph[p[1]] = p[0]
        for line in open(prov, encoding="utf-8"):
            if line.startswith("upbn_rev "):
                c["bundle_revision_recorded"] = line.split()[1]
        if rev and c.get("bundle_revision_recorded") != rev:
            problems.append("the evaluator bundle's revision is not the one given")
        c["encoder_files_sha256"] = {os.path.basename(k): v[:16] for k, v in ph.items() if "/upbn/" in k}
        c["evaluator_sha256"] = next((v for k, v in ph.items() if k.endswith("eval_upb_native.py")), None)
        if os.path.isfile(panel):
            now = sha256(panel); c["panel_sha256_now"] = now
            c["panel_sha256_recorded"] = ph.get(panel)
            if step == "preserve" or ph.get(panel) != now:
                if ph.get(panel) != now:
                    problems.append("the panel hash in the provenance is not the panel file's hash now")
        if ph.get(ck) and ph.get(ck) != cp.get("sha256"):
            problems.append("the launcher's checkpoint hash differs from the evaluator's")
        if not ph.get(panel) and step != "preserve":
            problems.append("the launcher's provenance has no hash for the panel given")
    else:
        unverified.append("no launcher provenance file")
    # records against the panel
    if os.path.isfile(panel):
        rows = [json.loads(x) for x in open(panel, encoding="utf-8") if x.strip()]
        if step in ("gen", "read"):
            exp = {(str(x["filename"]), s) for x in rows for s in seeds}
            got = {(str(x["filename"]), x.get("seed")) for x in rec}
            c["panel_sentences"], c["records"] = len(rows), len(rec)
            c["records_missing_from_panel"], c["records_not_in_panel"] = len(exp - got), len(got - exp)
            if got - exp:
                problems.append("records that are not sentences of the panel")
            if exp - got:
                problems.append(f"{len(exp - got)} sentences of the panel have no record")
            ipa = {str(x["filename"]): x["ipa"] for x in rows}
            if any(ipa.get(str(x["filename"])) != x.get("ipa") for x in rec):
                problems.append("a record's text differs from the panel's")
        else:
            c["records"] = len(rec)
            c["languages"] = sorted({str(x.get("language")) for x in rec})
            c["seeds"] = sorted({x.get("seed") for x in rec})
    if len({(str(x.get("filename")), x.get("seed"), str(x.get("condition"))) for x in rec}) != len(rec):
        problems.append("the same sentence and seed twice in the records")
    rows_c = con.get("rows") or {}
    c["evaluator_rows"] = {k: rows_c.get(k) for k in ("in_manifest", "chosen", "admissible", "by_language", "manifest_sha256")}
    idx = ck[:-3] + ".json"                                    # the producing training's own index, when the checkpoint still sits beside it
    if os.path.isfile(idx) and not ck.endswith("chimera.pt"):
        ih = json.load(open(idx)).get("full_sha256")
        c["training_index_sha256_equal"] = ih == cp.get("sha256")
        if ih != cp.get("sha256"):
            problems.append("the checkpoint's hash is not the one in the index its training wrote")
    if os.path.isfile(panel) and rows_c.get("manifest_sha256") != sha256(panel):
        problems.append("the panel hash the EVALUATOR recorded is not the panel file's hash now")
    if os.path.realpath(str(rows_c.get("manifest"))) != os.path.realpath(panel):
        problems.append("the evaluator read another panel path than the one given")
    if step in ("preserve", "gen-lang") and os.path.isfile(panel):          # the evaluator chooses a subset: every record must be a row of the panel, each chosen row once per seed
        prow = {str(x["filename"]): x for x in (json.loads(y) for y in open(panel, encoding="utf-8") if y.strip())}
        foreign = [x["filename"] for x in rec if str(x["filename"]) not in prow or prow[str(x["filename"])].get("ipa") != x.get("ipa")]
        per = {}
        for x in rec:
            per[str(x["filename"])] = per.get(str(x["filename"]), 0) + 1
        c["records_not_in_panel"], c["sentences"], c["records_per_language_seed"] = len(foreign), len(per), {}
        for x in rec:
            k = f"{x.get('language')}/{x.get('seed')}"; c["records_per_language_seed"][k] = c["records_per_language_seed"].get(k, 0) + 1
        if foreign:
            problems.append(f"{len(foreign)} records that are not rows of the panel (or with another text)")
        if any(n != len(seeds) for n in per.values()) or (rows_c.get("chosen") is not None and len(per) != rows_c.get("chosen")):
            problems.append("a chosen sentence without every seed, or a count that is not the evaluator's own")
    if c.get("evaluator_sha256") is not None and not str(c["evaluator_sha256"]).startswith("e110835478202977"):
        problems.append("the evaluator bytes are not the pinned ones")
    c["evaluator_declared_sources"] = {k: str(v)[:16] for k, v in (con.get("sources") or {}).items()}
    m_ck = re.search(r"checkpoint_(\d+)\.pt$", ck)
    if m_ck and cp.get("step") != int(m_ck.group(1)):
        problems.append(f"the checkpoint's recorded step {cp.get('step')} is not the step in its file name")
    wavs = [os.path.join(d, str(x.get("wav_file"))) for x in rec]
    present = [w for w in wavs if os.path.isfile(w)]
    outside = [w for w in present if not (t0 - 2 <= os.stat(w).st_mtime <= t1 + 2)]
    c["audio_files_written_inside_window"] = f"{len(present) - len(outside)} of {len(present)} present as WAV"
    stale_audio = bool(outside) and len(outside) == len(present) and all(os.stat(w).st_mtime < t0 - 2 for w in outside)
    if outside and not (stale_audio and m < t0 - 2):           # everything older than the entry = a reuse (classified below), anything else = a failure
        problems.append(f"{len(outside)} audio files were not written inside the entry's window")
    eff = r.get("effective_config") or {}
    c["effective_config"] = eff
    for k, v in STD.items():
        if eff.get(k) != v:
            problems.append(f"inference configuration: {k} = {eff.get(k)!r}, standard {v!r}")
    if sorted(eff.get("seeds") or []) != seeds:
        problems.append(f"seeds {eff.get('seeds')} are not {seeds}")
    miss = [x.get("wav_file") for x in rec if not any(os.path.isfile(p) and os.path.getsize(p) > 0 for p in (os.path.join(d, str(x.get("wav_file"))), os.path.splitext(os.path.join(d, str(x.get("wav_file"))))[0] + ".flac"))]
    c["audio_missing_or_empty"] = len(miss)
    if miss:
        problems.append(f"{len(miss)} records without a non-empty audio file")
    c["at_cap"] = sum(bool(x.get("hit_max_frames")) for x in rec)
    c["set_aside_attempts"] = sorted(x for x in os.listdir(os.path.dirname(d)) if x.startswith(f"gen_{pn}.failed_") or x.startswith(f"gen_{pn}.partial_"))
    if c["set_aside_attempts"]:
        unverified.append(f"earlier attempts were set aside: {c['set_aside_attempts']}")
    if step == "read":
        pj = d + "_probe.json"
        c["scored_inside_the_entry_window"] = os.path.isfile(pj) and t0 - 2 <= os.stat(pj).st_mtime <= t1 + 2
        if not c["scored_inside_the_entry_window"]:
            problems.append("the read entry's scoring output was not written inside its window")
    if step == "gen" and ck.endswith("chimera.pt"):            # a derived diagnostic file: its own record must name its source
        cj = ck[:-3] + ".json"
        if os.path.isfile(cj):
            dj = json.load(open(cj))
            c["derived_from"] = {"source": str((dj.get("source") or {}).get("path", "")).replace(HOME, "~"), "source_sha256": (dj.get("source") or {}).get("sha256"), "what": dj.get("ema_for_prefixes") or {k: dj.get(k) for k in ("modifier_row", "scale")}}
            if dj.get("sha256") != cp.get("sha256"):
                problems.append("the derived file's own record names another hash than the evaluator read")
        else:
            unverified.append("no record of the derived file (removed by its cleanup or never written)")
    if problems:
        return "FAILED", c, problems, unverified
    if not c["written_inside_the_entry_window"]:
        return "REUSED", c, ["the generation directory was complete before this entry started: the entry made nothing"], unverified
    return ("UNVERIFIED" if unverified else "VERIFIED"), c, problems, unverified


def audit_training(e, env, step, args, t0, t1):
    c, problems, unverified = {}, [], []
    arm = args[0]
    if step == "smoke":
        cands = [x for x in os.listdir(os.path.join(X, "_smoke")) if x.startswith(arm + ".") and t0 - 2 <= os.stat(os.path.join(X, "_smoke", x)).st_ctime]
        cands = [x for x in cands if os.path.isfile(os.path.join(X, "_smoke", x, "train", "results.json")) and t0 - 2 <= os.stat(os.path.join(X, "_smoke", x, "train", "results.json")).st_mtime <= t1 + 2]
        d = os.path.join(X, "_smoke", cands[0]) if len(cands) == 1 else None
    else:
        d = os.path.join(X, arm)
    c.update(arm=arm, directory=str(d).replace(HOME, "~"))
    tr = os.path.join(d, "train") if d else None
    if not tr or not os.path.isfile(os.path.join(tr, "results.json")):
        return "FAILED", c, ["no training result file"], unverified
    r = json.load(open(os.path.join(tr, "results.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(tr, "config.json"), encoding="utf-8"))
    want = int(args[args.index("--steps") + 1]) if "--steps" in args else (6 if step == "smoke" else 1000)
    c.update(result_status=r.get("status"), steps_completed=r.get("steps"), steps_expected=want, trainer_elapsed_s=r.get("elapsed_s"), queue_window_s=round(t1 - t0, 1),
             seed=cfg.get("seed"), exclude_donor_segments=cfg.get("exclude_donor_segments"), donor_rows=cfg.get("donor_rows"), donor_rows_removed_excluded=cfg.get("donor_rows_removed_excluded"),
             twin_weight=cfg.get("twin_weight"), lr_min_ratio=cfg.get("lr_min_ratio"), parent=(cfg.get("parent") or r.get("parent") or {}).get("sha256"), parent_weights=cfg.get("parent_weights"),
             result_written_inside_window=bool(t0 - 2 <= os.stat(os.path.join(tr, "results.json")).st_mtime <= t1 + 2))
    if r.get("status") != "COMPLETE" or r.get("steps") != want:
        problems.append(f"status {r.get('status')!r}, steps {r.get('steps')} of {want}")
    opt = lambda name, default=None: args[args.index(name) + 1] if name in args else default  # noqa: E731
    asked = {"seed": int(opt("--seed", 20261209)), "twin_weight": float(opt("--twin-weight", 0.0)), "exclude_donor_segments": opt("--exclude-donor-segments", ""), "flow_batch_multiplier": int(opt("--flow-batch-multiplier", 1)),
             "max_donor_rows": int(opt("--max-donor-rows", 0)), "max_replay_rows": int(opt("--max-replay-rows", 0)), "parent_weights": opt("--parent-weights", "ema"),
             "lr_min_ratio": float(opt("--lr-min-ratio", 1.0)), "lr_encoder": float(opt("--lr-encoder", 2e-4)), "scope": opt("--scope")}
    if step == "smoke":                                        # the runner's smoke step itself bounds the rows (experiments/nc1/run.sh: 200 donor rows, 70 replay rows, 6 steps)
        asked.update(max_donor_rows=200, max_replay_rows=70)
    got = {k: cfg.get(k) for k in asked}
    c["options_asked_and_recorded_equal"] = asked == got
    if asked != got:
        problems.append(f"recorded options differ from the command: asked {asked}, recorded {got}")
    parent_given = args[1]
    c["parent_given"] = parent_given.replace(HOME, "~")
    if os.path.isfile(parent_given):
        c["parent_sha256_now"] = sha256(parent_given)
        if c["parent"] != c["parent_sha256_now"]:
            problems.append("the parent hash recorded by the trainer is not the hash of the parent file given")
    else:
        unverified.append("the parent file is not there: its hash was not re-checked")
    if not c["result_written_inside_window"]:
        problems.append("the training result was not written inside the entry's window")
    for name in ("progress.jsonl", "train_telemetry.jsonl"):
        p = os.path.join(tr, name)
        rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.isfile(p) else []
        bad = [b for x in rows for b in non_finite(x)]
        steps = [x.get("step") for x in rows if isinstance(x.get("step"), int)]
        c[name] = {"lines": len(rows), "first_step": min(steps) if steps else None, "last_step": max(steps) if steps else None, "non_finite_values": len(bad)}
        if bad:
            problems.append(f"{name}: {len(bad)} non-finite values, first at {bad[0]}")
        if not steps or max(steps) != want:
            problems.append(f"{name}: last logged step {max(steps) if steps else None}, expected {want}")
    tel = [json.loads(x) for x in open(os.path.join(tr, "train_telemetry.jsonl"), encoding="utf-8") if x.strip()]
    if tel:
        c["loss_first_last"] = [tel[0].get("loss"), tel[-1].get("loss")]
        c["telemetry_steps_logged"] = len(tel)
    cks = {}
    for f in sorted(os.listdir(tr)):
        if f.endswith(".pt"):
            p = os.path.join(tr, f); idx = p[:-3] + ".json"
            h = sha256(p)
            ih = json.load(open(idx)).get("full_sha256") if os.path.isfile(idx) else None
            cks[f] = {"sha256": h, "bytes": os.path.getsize(p), "index_sha256_equal": ih == h if ih else None, "written_inside_window": bool(t0 - 2 <= os.stat(p).st_mtime <= t1 + 2)}
            if ih != h:
                problems.append(f"{f}: no index file, or its hash differs from the file's")
            if not cks[f]["written_inside_window"]:
                problems.append(f"{f} was not written inside the entry's window")
    c["checkpoints"] = cks
    if step == "train":
        saves = [int(x) for x in args[args.index("--save-every") + 1].split(",")] if "--save-every" in args else [want]
        missing = [s for s in saves if f"checkpoint_{s:06d}.pt" not in cks]
        if missing:
            problems.append(f"checkpoints missing for steps {missing}")
        gates = sorted((x for x in os.listdir(d) if x.startswith("gate_")), key=lambda x: os.stat(os.path.join(d, x)).st_mtime)
        c["gate_files"] = gates
        g = json.load(open(os.path.join(d, gates[-1]))) if gates else {}
        if gates and not (t0 - 2 <= os.stat(os.path.join(d, gates[-1])).st_mtime <= t1 + 2):
            problems.append("the newest gate file was not written inside the entry's window")
        if len(gates) > 1:
            unverified.append(f"{len(gates)} gate files in the arm directory (earlier attempts?)")
        c["gate"] = {"stage": g.get("stage"), "status": g.get("status"), "blocking_unresolved": len(g.get("blocking_unresolved") or [])}
        if g.get("status") != "COMPLETE" or g.get("stage") != env.get("UPB_GATE_STAGE", "NC1"):
            problems.append("no COMPLETE gate of the stage asked")
    else:
        c["smoke_weights_removed"] = os.path.isfile(os.path.join(d, "cleanup.json")) and not cks
        if cks:
            problems.append("smoke weights still present")
    return ("FAILED" if problems else "UNVERIFIED" if unverified else "VERIFIED"), c, problems, unverified


def gate_dispatch(cls, problems, unverified, dispatch_problem, dispatch_unknown):
    """The dispatched command is part of the class: another command than the queue's fails the entry, no dispatch
    record leaves it unverified (never VERIFIED)."""
    if dispatch_problem:
        return "FAILED", list(problems) + [dispatch_problem], unverified
    if dispatch_unknown and cls == "VERIFIED":
        return "UNVERIFIED", problems, list(unverified) + [dispatch_unknown]
    return cls, problems, unverified


def audit_derive(step, args, t0, t1):
    """modscale: the derived file's record names the source given, its hash now, the row and the scale; cleanup:
    the removal record exists, was written inside the window, and no weight file is left under the arm."""
    c, problems, unverified = {"arm": args[0]}, [], []
    d = os.path.join(X, args[0])
    if step == "modscale":
        cj = os.path.join(d, "chimera.json")
        if not os.path.isfile(cj):
            return "FAILED", c, ["no record of the derived file"], unverified
        dj = json.load(open(cj)); src = dj.get("source") or {}
        c.update(source=str(src.get("path", "")).replace(HOME, "~"), source_sha256=src.get("sha256"), modifier_row=dj.get("modifier_row"), scale=dj.get("scale"),
                 row_norm_before=dj.get("row_norm_before"), row_norm_after=dj.get("row_norm_after"), written_inside_window=bool(t0 - 2 <= os.stat(cj).st_mtime <= t1 + 2))
        if os.path.realpath(str(src.get("path"))) != os.path.realpath(args[1]) or dj.get("modifier_row") != int(args[2]) or abs(float(dj.get("scale")) - float(args[3])) > 1e-12:
            problems.append("the derived file's record does not name the source, row and scale given")
        if os.path.isfile(args[1]) and sha256(args[1]) != src.get("sha256"):
            problems.append("the source's hash now differs from the one recorded at derivation")
        if not c["written_inside_window"]:
            problems.append("the record was not written inside the entry's window")
    else:
        cj = os.path.join(d, "cleanup.json")
        if not os.path.isfile(cj):
            return "FAILED", c, ["no removal record"], unverified
        dj = json.load(open(cj))
        left = [f for sub, _, fs in os.walk(d) for f in fs if f.endswith((".pt", ".safetensors"))]
        c.update(removed=len(dj.get("removed") or []), bytes=dj.get("bytes"), weight_files_left=len(left), written_inside_window=bool(t0 - 2 <= os.stat(cj).st_mtime <= t1 + 2))
        if left or not c["written_inside_window"]:
            problems.append("weight files are left, or the record is not from this entry's window")
    return ("FAILED" if problems else "VERIFIED"), c, problems, unverified


def main(argv):
    out, since = argv[0], ts(argv[1])
    prefixes = tuple(argv[2:]) or ("SA-dep13-", "SA-ema-", "SA-n2-", "SA-mix-", "SA-c1-", "SA-e1-", "SA-probe-")
    q = json.load(open(os.path.join(RT, "queues", "standalone.json"), encoding="utf-8"))
    res = {"schema": "upb-execution-audit/1", "host": os.uname().nodename, "since_utc": argv[1], "made_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "entries": []}
    for e in q:
        if not isinstance(e, dict) or not str(e.get("id", "")).startswith(prefixes):
            continue
        env, step, args = parse(e["command"])
        row = {"id": e["id"], "queue_status": e.get("status"), "raw_status": e.get("raw_status"), "returncode": e.get("returncode"), "step": step,
               "started_utc": e.get("started_at"), "finished_utc": e.get("finished_at"), "estimate_h": float(env.get("UPB_STAGE_ESTIMATE_H", "nan")) if env.get("UPB_STAGE_ESTIMATE_H") else None,
               "depends": e.get("depends"), "run_id": e.get("run_id")}
        t0, t1 = ts(e.get("started_at")), ts(e.get("finished_at"))
        if t0 and t1:
            row["wall_s"] = round(t1 - t0, 1)
        if e.get("status") in ("PENDING", "RUNNING", "BLOCKED") or not t1:
            row["class"] = "INCOMPLETE"
        elif t0 < since:
            continue
        elif e.get("status") != "PASS":
            row["class"], row["problems"] = "FAILED", [f"queue status {e.get('status')} ({e.get('raw_status')}, rc {e.get('returncode')})"]
        else:
            rd = os.path.join(RT, "worker", "standalone", "runs", str(e.get("run_id")))
            rr = json.load(open(os.path.join(rd, "results.json"))) if os.path.isfile(os.path.join(rd, "results.json")) else {}
            row["runner_commit"], row["runner_rc"] = (rr.get("commit") or "")[:10], rr.get("rc")
            pv_ = os.path.join(rd, "provenance.json")
            disp = json.load(open(pv_)).get("command") if os.path.isfile(pv_) else None
            row["dispatched_command_equals_queue_command"] = (disp == e["command"].replace("{run_dir}", rd)) if disp else None
            row["dispatched"] = (disp or "").split("/run.sh ")[-1].replace(rd + "/results.json ", "").replace(HOME, "~")
            dispatch_problem = "the command the worker dispatched is not the queue's command" if row["dispatched_command_equals_queue_command"] is False else None
            dispatch_unknown = "no dispatch record of the worker for this entry" if row["dispatched_command_equals_queue_command"] is None else None
            try:
                if step in ("gen", "read", "preserve", "gen-lang"):
                    cls, c, problems, unv = audit_generation(e, env, step, args, t0, t1)
                elif step in ("train", "smoke"):
                    cls, c, problems, unv = audit_training(e, env, step, args, t0, t1)
                elif step in ("modscale", "cleanup"):
                    cls, c, problems, unv = audit_derive(step, args, t0, t1)
                else:
                    cls, c, problems, unv = "UNVERIFIED", {}, [], [f"step {step}: no artefact check written for it"]
            except Exception as exc:                              # an audit that cannot read an artefact says so
                cls, c, problems, unv = "UNVERIFIED", {}, [], [f"audit error: {type(exc).__name__}: {exc}"]
            cls, problems, unv = gate_dispatch(cls, problems, unv, dispatch_problem, dispatch_unknown)
            row.update({"class": cls, "checks": c, "problems": problems, "unverified": unv})
        res["entries"].append(row)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    cnt = {}
    for r in res["entries"]:
        cnt[r["class"]] = cnt.get(r["class"], 0) + 1
    print(res["host"], cnt)
    for r in res["entries"]:
        if r["class"] in ("FAILED", "REUSED", "UNVERIFIED"):
            print(" ", r["class"], r["id"], (r.get("problems") or []) + (r.get("unverified") or []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
