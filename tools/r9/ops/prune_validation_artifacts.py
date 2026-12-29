#!/usr/bin/env python3
"""Free disk space taken by the multi-GB checkpoint copies of COMPLETED smoke tests and CPU validation runs (owner
authorisation 2026-12-10, categories A and B). Only checkpoint payload files (`checkpoint_*.pt`, `*.pt.tmp`) inside
run directories whose NAME matches a validation pattern are removed. Everything that documents the run stays: the
directory, configuration, telemetry, progress and result files, logs, source hashes, the checkpoint index files
(which hold each checkpoint's sha256), every verdict / comparison / evidence JSON.

A manifest is written BEFORE anything is removed (path, bytes, sha256 from the index or computed, reason) and is
refused, with nothing removed, when:
  - a queue entry that is RUNNING, PENDING or HELD names one of the files, or one of the run directories as a
    checkpoint source / resume point (command, preflight, requires);
  - an evidence file of the audit ledger names one of the files;
  - a run directory looks unfinished (no results.json / verdict) or was modified in the last 20 minutes;
  - a path resolves outside RUNS_DIR.
Never matched, whatever the pattern: scientific runs (R10-*, ACQ-*, W2*, parents), `_moved_aside`, panels, summaries.

`--tree REASON` (owner authorisation 2026-12-10 21:10, the returned smoke tests of 2026-12-09 on worker 2): RUNS_DIR
is then a directory of smoke-test directories of ANY name, each holding sub-runs (`<smoke>/<sub>/train/`); the same
files are selected in every sub-run, the same refusals apply, and in addition nothing is removed when a queue entry
still to run or the configuration of any run under `--genealogy DIR` (its parent / resume fields) names the tree.

usage: prune_validation_artifacts.py RUNS_DIR MANIFEST.json LEDGER.json QUEUE_GLOB [--apply] [--only NAME ...]
       prune_validation_artifacts.py TREE MANIFEST.json LEDGER.json QUEUE_GLOB --tree REASON --genealogy RUNS_DIR [--apply]"""
import glob
import hashlib
import json
import os
import re
import sys
import time

# revision-3+ validation runs only (names ACQ3-...): the smoke tests of the earlier campaign (ACQ-SMOKE-*, 2026-12-09) are left
# as they are, as historical evidence
PATTERN = re.compile(r"^ACQ3-(SMOKE|STAGE|POWERCUT|CPURESUME|QPOWERCUT|R4EQ|R5EQ|R5EQA|R5ATOM)-[A-Za-z0-9_.-]+$")
REASON = {"SMOKE": "A: completed smoke test", "STAGE": "A: completed stage smoke", "POWERCUT": "B: completed CPU power-cut validation", "CPURESUME": "B: completed CPU resume validation",
          "QPOWERCUT": "B: completed queue power-cut validation", "R4EQ": "B: completed revision-equivalence run", "R5EQ": "B: completed revision-equivalence run",
          "R5EQA": "B: completed revision-equivalence run", "R5ATOM": "B: completed CPU resume validation (revision 5)"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def select(runs: str, only: list[str], now: float) -> tuple[list[dict], list[str]]:
    files, skipped = [], []
    for name in sorted(os.listdir(runs)):
        d = os.path.join(runs, name)
        if not PATTERN.match(name) or not os.path.isdir(d) or os.path.islink(d) or (only and name not in only):
            continue
        train = os.path.join(d, "train")
        cks = sorted(glob.glob(os.path.join(train, "checkpoint_*.pt")) + glob.glob(os.path.join(train, "*.pt.tmp")))
        if not cks:
            continue
        finished = os.path.exists(os.path.join(train, "results.json")) or any(os.path.exists(os.path.join(d, v)) for v in ("smoke.json", "cpu_resume.json", "powercut.json", "powercut_last.json"))
        newest = max(os.path.getmtime(os.path.join(root, f)) for root, _, fs in os.walk(d) for f in fs)
        if not finished or now - newest < 1200:
            skipped.append(f"{name}: {'not finished' if not finished else 'modified in the last 20 minutes'}")
            continue
        kind = re.match(r"ACQ3?-([A-Z0-9]+)-", name).group(1)
        for p in cks:
            if os.path.islink(p) or not os.path.realpath(p).startswith(os.path.realpath(runs) + os.sep):
                skipped.append(f"{p}: link or outside the runs directory"); continue
            idx, digest = p[:-3] + ".json", None
            try:
                digest = json.load(open(idx)).get("full_sha256")
            except Exception:
                pass
            files.append({"path": p, "run": name, "bytes": os.path.getsize(p), "sha256": digest, "sha256_from": "checkpoint index" if digest else None, "reason": REASON.get(kind, "A: completed smoke test")})
    return files, skipped


def select_tree(tree: str, reason: str, now: float) -> tuple[list[dict], list[str]]:
    files, skipped = [], []
    for name in sorted(os.listdir(tree)):
        top = os.path.join(tree, name)
        if not os.path.isdir(top) or os.path.islink(top):
            continue
        newest = max((os.path.getmtime(os.path.join(root, f)) for root, _, fs in os.walk(top) for f in fs), default=now)
        if now - newest < 1200:
            skipped.append(f"{name}: modified in the last 20 minutes"); continue
        for sub in sorted(os.listdir(top)):
            train = os.path.join(top, sub, "train")
            cks = sorted(glob.glob(os.path.join(train, "checkpoint_*.pt")) + glob.glob(os.path.join(train, "*.pt.tmp")))
            if not cks:
                continue
            if not os.path.exists(os.path.join(train, "results.json")):
                skipped.append(f"{name}/{sub}: not finished"); continue
            for p in cks:
                if os.path.islink(p) or not os.path.realpath(p).startswith(os.path.realpath(tree) + os.sep):
                    skipped.append(f"{p}: link or outside the tree"); continue
                digest = None
                try:
                    digest = json.load(open(p[:-3] + ".json")).get("full_sha256")
                except Exception:
                    pass
                files.append({"path": p, "run": f"{name}/{sub}", "bytes": os.path.getsize(p), "sha256": digest, "sha256_from": "checkpoint index" if digest else None, "reason": reason})
    return files, skipped


def tree_references(tree: str, queue_glob: str, genealogy: str) -> list[str]:
    """Anything still to run, or any run's configuration, that names the tree (by its directory name or a smoke's name)."""
    out, keys = [], [os.path.basename(os.path.normpath(tree))] + sorted(n for n in os.listdir(tree) if os.path.isdir(os.path.join(tree, n)))
    for qp in sorted(glob.glob(queue_glob)):
        try:
            q = json.load(open(qp))
        except Exception:
            continue                                            # reported by references()
        for e in q if isinstance(q, list) else []:
            if isinstance(e, dict) and e.get("status") in ("RUNNING", "PENDING", "HELD"):
                text = json.dumps([e.get("command"), e.get("preflight"), e.get("requires"), e.get("env")], ensure_ascii=False)
                out += [f"{os.path.basename(qp)} {e.get('id')} ({e.get('status')}) names {k}" for k in keys if k in text]
    real = os.path.realpath(tree)
    for cfg in sorted(glob.glob(os.path.join(genealogy, "*", "train", "config.json")) + glob.glob(os.path.join(genealogy, "*", "*", "train", "config.json"))):
        if os.path.realpath(cfg).startswith(real + os.sep):
            continue
        try:
            text = open(cfg, encoding="utf-8").read()
        except Exception as exc:
            out.append(f"{cfg}: unreadable ({type(exc).__name__})"); continue
        out += [f"run configuration {cfg} names {k}" for k in keys if k in text]
    return out


def references(files: list[dict], queue_glob: str, ledger: str, runs: str) -> list[str]:
    """Reasons to refuse: something still to run, or the ledger's evidence, names a selected file or run as an input."""
    out = []
    paths = {f["path"] for f in files}
    names = {f["run"] for f in files}
    for qp in sorted(glob.glob(queue_glob)):
        try:
            q = json.load(open(qp))
        except Exception as exc:
            out.append(f"{qp}: unreadable ({type(exc).__name__})"); continue
        for e in q if isinstance(q, list) else []:
            if not isinstance(e, dict) or e.get("status") not in ("RUNNING", "PENDING", "HELD"):
                continue
            text = json.dumps([e.get("command"), e.get("preflight"), e.get("requires"), e.get("env")], ensure_ascii=False)
            for p in paths:
                if p in text:
                    out.append(f"{os.path.basename(qp)} {e.get('id')} ({e.get('status')}) names {p}")
            for n in names:                                     # a run used as parent / resume point / checkpoint source (its directory followed by a checkpoint file)
                if re.search(re.escape(n) + r"/train/[^\s\"']*\.pt", text):
                    out.append(f"{os.path.basename(qp)} {e.get('id')} ({e.get('status')}) reads a checkpoint of {n}")
    try:
        ev = json.load(open(ledger)).get("evidence") or {}
        for eid, spec in ev.items():
            for k in ("path", "config"):
                if isinstance(spec.get(k), str) and spec[k].endswith(".pt"):
                    out.append(f"ledger evidence {eid} names a checkpoint file {spec[k]}")
    except Exception as exc:
        out.append(f"ledger unreadable ({type(exc).__name__})")
    return out


def main(argv: list[str]) -> int:
    runs, manifest, ledger, queue_glob = argv[:4]
    apply = "--apply" in argv[4:]
    only = argv[argv.index("--only") + 1:] if "--only" in argv else []
    only = [x for x in only if not x.startswith("--")]
    now = time.time()
    tree_reason = argv[argv.index("--tree") + 1] if "--tree" in argv else None
    if tree_reason is not None:
        files, skipped = select_tree(runs, tree_reason, now)
        refusals = references(files, queue_glob, ledger, runs) + tree_references(runs, queue_glob, argv[argv.index("--genealogy") + 1])
    else:
        files, skipped = select(runs, only, now)
        refusals = references(files, queue_glob, ledger, runs)
    for f in files:
        if f["sha256"] is None and apply and not refusals:      # identity of what is removed: computed when the index does not hold it
            f["sha256"], f["sha256_from"] = sha256(f["path"]), "computed before removal"
    res = {"schema": "upb-prune-manifest/1", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "authorisation": "owner, 2026-12-10: categories A (completed smoke tests) and B (completed CPU validation runs)" + ("; 21:10 UTC: the returned smoke tests of 2026-12-09 on worker 2" if tree_reason else ""),
           "runs_dir": runs, "applied": False, "refusals": refusals, "skipped": skipped, "files": files, "bytes": sum(f["bytes"] for f in files),
           "kept_in_every_run": "directory, config.json, telemetry, progress, results, logs, source hashes, checkpoint index files (sha256), verdict / comparison JSON"}
    def write():
        with open(manifest + ".tmp", "w") as fh:
            json.dump(res, fh, indent=1, ensure_ascii=False); fh.flush(); os.fsync(fh.fileno())
        os.replace(manifest + ".tmp", manifest)
    write()
    print(json.dumps({"files": len(files), "gb": round(res["bytes"] / 1e9, 1), "runs": len({f["run"] for f in files}), "refusals": refusals[:6], "skipped": skipped[:8]}, ensure_ascii=False))
    if refusals:
        return 4
    if not apply:
        return 0
    removed = 0
    for f in files:
        os.remove(f["path"]); f["removed"] = True; removed += f["bytes"]
    res.update({"applied": True, "removed_bytes": removed, "removed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    write()
    print(json.dumps({"removed_gb": round(removed / 1e9, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
