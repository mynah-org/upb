#!/usr/bin/env python3
"""Retention manifest of a historical model family, file by file (read-only; standard library; metadata and small
text files only — no weight, audio or dataset content is opened).

A RUN is a directory that holds at least one `checkpoint_<step>.pt`. Every weight file of a run gets one decision:

  KEEP    last           the checkpoint of the run's last step
          best           best_checkpoint / best_model
          export         model.safetensors and other exported inference weights
          hardlinked     the inode has another name (a frozen model, a milestone, a candidate): removing this name
                         would free nothing, and the other name shows that somebody selected it
          referenced     a record OUTSIDE the run names the file (a child's configuration, a copy or resume step of a
                         recipe, a queue entry, a script, a report, an evaluation): a parent or an evaluated checkpoint.
                         The records are listed. Not counted: a trainer's own "saved / resumed" lines, and listings
                         that name more than 60 weight files (audit inventories), which are reported apart.
          unknown        any weight file whose name no rule knows — never proposed
  REMOVE  optimizer_intermediate   optim_<step>.pt of a step that is not the last (useless without its checkpoint's
                                   continuation; the run has moved on)
          optimizer_last           optim_<last>.pt / optimizer_last.pt: needed ONLY to resume this run exactly
                                   (its own class: the owner decides per family whether continuation is plausible)
          intermediate             checkpoint_<step>.pt that is not last, best, hardlinked or referenced

References: every text file (configuration, script, log, report, manifest; at most 8 MB) under the reference roots is
searched for names of weight files. An absolute name is one file. A relative name is resolved against the record's
directory and — to stay on the safe side — against every weight file whose path ends with the same
`<directory>/<file name>` (three components when the directory is a generic `run`, `train`, …); a bare file name
never matches. A record inside the run itself is not a reference.

          milestone      named in the milestone file (published models and lineage boundaries of a training record)
usage: family_manifest.py OUT.json --family NAME=DIR [--family ...] --refs DIR [--refs ...] [--milestones FILE.json] [--min-mb 20]
The output is the input of an owner decision and of the prune step; this tool removes nothing."""
from __future__ import annotations

import json
import os
import re
import sys
import time

WEIGHT_EXT = (".pt", ".safetensors", ".ckpt", ".pth", ".bin")
TEXT_EXT = (".json", ".yaml", ".yml", ".sh", ".py", ".txt", ".log", ".md", ".jsonl", ".cfg", ".toml", ".tsv", ".csv", ".out")
SKIP_DIRS = {".git", "__pycache__", "node_modules", "site-packages", ".venv", "envs", "wav", "audio", "latents", "blobs", "snapshots"}
NAME = re.compile(r"[A-Za-z0-9_.~/+\-]*?(?:checkpoint_\d+|optim_\d+|optimizer_last|best_checkpoint|best_model|model|delta_[A-Za-z0-9_]+|inference_\d+|step_\d+)\.(?:pt|safetensors)")
CKPT = re.compile(r"checkpoint_(\d+)\.pt$")
OPTIM = re.compile(r"optim_(\d+)\.pt$")


def weights_under(root: str, min_bytes: int) -> list[dict]:
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not os.path.islink(os.path.join(d, x)))
        for f in sorted(files):
            if not f.endswith(WEIGHT_EXT):
                continue
            p = os.path.join(d, f)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if os.path.islink(p) or st.st_size < min_bytes:
                continue
            out.append({"path": p, "bytes": st.st_size, "allocated": st.st_blocks * 512, "inode": [st.st_dev, st.st_ino], "links": st.st_nlink, "mtime": int(st.st_mtime)})
    return out


OWN_LINE = re.compile(r"\bsaved\b|\bnew best\b|\bresumed from\b|no optimizer state|\bwrote\b|\bwriting\b")
INVENTORY_AT = 60


def references(roots: list[str], max_bytes: int = 8 << 20) -> tuple[dict, dict]:
    """({mention: [record, ...]}, {record: mentions} for the records left out as inventories).
    A mention is a path-like string with at least one directory, found on a line that is not a trainer's own message
    about a file it has just written or resumed ("saved …", "new best …", "resumed from …": these describe the run,
    they do not make another run depend on the file). A record that names more than INVENTORY_AT different weight
    files is a listing (an audit inventory, a manifest), not a dependency, and is reported apart."""
    found: dict[str, list[str]] = {}
    inventories: dict[str, int] = {}
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not os.path.islink(os.path.join(d, x))]
            for f in files:
                if not f.endswith(TEXT_EXT):
                    continue
                p = os.path.join(d, f)
                try:
                    if os.path.getsize(p) > max_bytes:
                        continue
                    text = open(p, encoding="utf-8", errors="ignore").read()
                except OSError:
                    continue
                mine = set()
                for line in text.splitlines():
                    if "." not in line or OWN_LINE.search(line):
                        continue
                    for m in NAME.findall(line):
                        m = os.path.normpath(os.path.expanduser(m))
                        if "/" in m:
                            mine.add(m)
                if len(mine) > INVENTORY_AT:
                    inventories[p] = len(mine); continue
                for m in mine:
                    found.setdefault(m, []).append(p)
                    if not os.path.isabs(m):
                        found.setdefault(os.path.normpath(os.path.join(d, m)), []).append(p)
    return found, inventories


GENERIC = {"run", "runs", "train", "ckpt", "ckpts", "checkpoints", "checkpoint", "out", "output", "model", "models"}


def tail_key(path: str):
    """Key for matching a RELATIVE mention by its end: two components, three when the directory name says nothing
    (every phoneme run lives in `<name>/run/`); None when even that is not available."""
    parts = path.split("/")
    if len(parts) >= 2 and parts[-2] not in GENERIC:
        return "/".join(parts[-2:])
    return "/".join(parts[-3:]) if len(parts) >= 3 else None


def decide(files: list[dict], refs: dict, milestones: list[str] | None = None) -> list[dict]:
    """Adds run, decision, reason, named_by to every weight file (pure, given the reference map).
    `milestones`: path endings (e.g. "recipe_africa/a6/run/checkpoint_00011000.pt") of checkpoints a training record
    documents — published models, lineage boundaries: always KEEP, whatever the other rules say."""
    milestones = [m.strip("/") for m in (milestones or []) if m.strip("/")]
    by_tail: dict[str, list[str]] = {}
    for m, recs in refs.items():
        if not os.path.isabs(m) and tail_key(m):               # an absolute mention names exactly one file
            by_tail.setdefault(tail_key(m), []).extend(recs)
    by_dir: dict[str, list[dict]] = {}
    for f in files:
        by_dir.setdefault(os.path.dirname(f["path"]), []).append(f)
    names_of_inode: dict[tuple, int] = {}
    for f in files:
        names_of_inode[tuple(f["inode"])] = names_of_inode.get(tuple(f["inode"]), 0) + 1
    for d, fs in by_dir.items():
        steps = [int(CKPT.search(f["path"]).group(1)) for f in fs if CKPT.search(f["path"])]
        last = max(steps) if steps else None
        for f in fs:
            n = os.path.basename(f["path"])
            recs = sorted({r for r in refs.get(f["path"], []) + refs.get(os.path.realpath(f["path"]), []) + by_tail.get(tail_key(f["path"]), []) if os.path.dirname(r) != d and not r.startswith(d + os.sep)})
            f["run"], f["run_last_step"], f["named_by"] = d, last, recs[:8]
            c, o = CKPT.search(n), OPTIM.search(n)
            if any(f["path"].endswith("/" + m) for m in milestones):
                f["decision"], f["reason"] = "KEEP", "milestone"
            elif last is None:
                f["decision"], f["reason"] = "KEEP", ("export" if n in ("model.safetensors", "best_model.safetensors") else "unknown")
            elif f["links"] > 1:
                f["decision"], f["reason"] = "KEEP", "hardlinked"
            elif recs:
                f["decision"], f["reason"] = "KEEP", "referenced"
            elif c:
                f["decision"], f["reason"] = ("KEEP", "last") if int(c.group(1)) == last else ("REMOVE", "intermediate")
            elif o or n == "optimizer_last.pt":
                f["decision"], f["reason"] = "REMOVE", ("optimizer_last" if (n == "optimizer_last.pt" or int(o.group(1)) == last) else "optimizer_intermediate")
            elif n.startswith("best"):
                f["decision"], f["reason"] = "KEEP", "best"
            elif n in ("model.safetensors",) or n.startswith(("inference_", "model")):
                f["decision"], f["reason"] = "KEEP", "export"
            else:
                f["decision"], f["reason"] = "KEEP", "unknown"
    return files


def summarise(files: list[dict]) -> dict:
    seen, total = set(), 0
    out = {"files": len(files), "allocated_gib": 0.0, "runs": len({f["run"] for f in files if f.get("run_last_step") is not None}), "by_decision": {}}
    for f in sorted(files, key=lambda x: x["decision"]):                 # KEEP first: an inode with a kept name is counted as kept
        k = f"{f['decision']}:{f['reason']}"
        e = out["by_decision"].setdefault(k, {"files": 0, "allocated_gib": 0.0}); e["files"] += 1
        if tuple(f["inode"]) in seen:
            continue                                                     # another name of an inode already counted: no further space
        seen.add(tuple(f["inode"])); total += f["allocated"]; e["allocated_gib"] += f["allocated"] / 2**30
    out["allocated_gib"] = round(total / 2**30, 1)
    for e in out["by_decision"].values():
        e["allocated_gib"] = round(e["allocated_gib"], 1)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    out_p, fams, roots, min_mb, i, keep = argv[0], [], [], 20.0, 1, []
    while i < len(argv):
        if argv[i] == "--family":
            name, d = argv[i + 1].split("=", 1); fams.append((name, os.path.abspath(os.path.expanduser(d))))
        elif argv[i] == "--refs":
            roots.append(os.path.abspath(os.path.expanduser(argv[i + 1])))
        elif argv[i] == "--milestones":                     # JSON {"milestones": [{"path": ENDING, "why": TEXT}, ...]}
            keep = [m["path"] for m in json.load(open(argv[i + 1], encoding="utf-8"))["milestones"]]
        elif argv[i] == "--min-mb":
            min_mb = float(argv[i + 1])
        else:
            print(__doc__, file=sys.stderr); return 2
        i += 2
    if os.path.exists(out_p) or not fams or not roots:
        print("the output exists, or no family / reference root given", file=sys.stderr); return 2
    refs, inventories = references(roots)
    body = {"schema": "upb-family-manifest/2", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reference_roots": roots, "mentions": len(refs),
            "records_treated_as_inventories": inventories, "milestones": keep, "families": {}}
    for name, d in fams:
        files = decide(weights_under(d, int(min_mb * 2**20)), refs, keep)
        body["families"][name] = {"root": d, "summary": summarise(files), "files": files}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
    os.replace(out_p + ".tmp", out_p)
    for name, fam in body["families"].items():
        s = fam["summary"]
        print(f"{name}: {s['allocated_gib']} GiB in {s['files']} weight files, {s['runs']} runs")
        for k, e in sorted(s["by_decision"].items(), key=lambda x: -x[1]["allocated_gib"]):
            print(f"    {k:32} {e['allocated_gib']:8.1f} GiB  {e['files']:5d} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
