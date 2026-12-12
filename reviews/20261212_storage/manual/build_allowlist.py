#!/usr/bin/env python3
"""Explicit allowlist for the manual cleanup of 2026-12-12 (owner's authorisation of that day). Read-only.

usage: build_allowlist.py FAMILY_MANIFEST.json QUEUES_DIR OUT_DIR [--smoke-root DIR ...] [--family NAME ...] [--exclude-glob GLOB ...]

Historical group: the files a family manifest decided REMOVE (not last, not best, not exported, not hardlinked, not a
documented milestone, named by no record outside their run), re-verified NOW, one by one. Smoke group: weight files
of step 6 or earlier under run directories named R9-V2-SMOKE*. A file enters the allowlist only if every check holds;
otherwise it goes to skipped.tsv with the reason, and the others proceed. Nothing is ever selected by a pattern alone:
the output is a list of individual files with size, device, inode and modification time."""
import glob
import json
import os
import re
import sys

WAITING = {"PENDING", "RUNNING", "HELD", "queued"}
NAME_OK = re.compile(r"(checkpoint|optim|parent)_\d+\.pt")
SMOKE = re.compile(r"(checkpoint|parent)_0*([0-6])\.pt")


def tail(path, n=3):
    return "/".join(path.split("/")[-n:])


def main(a):
    man_p, qdir, out = a[0], a[1], a[2]
    smoke_roots = [a[i + 1] for i, x in enumerate(a) if x == "--smoke-root"]
    only = {a[i + 1] for i, x in enumerate(a) if x == "--family"}
    step0 = "--step0-runs" in a
    import fnmatch
    excl = [os.path.expanduser(a[i + 1]) for i, x in enumerate(a) if x == "--exclude-glob"]      # parents and other trees kept whole
    os.makedirs(out, exist_ok=False)
    man = json.load(open(man_p))
    waiting = []
    for q in sorted(glob.glob(os.path.join(qdir, "*.json"))):
        body = json.load(open(q))
        waiting += [json.dumps(e) for e in body if isinstance(e, dict) and e.get("status") in WAITING]
    waiting = "\n".join(waiting)
    cand = []
    for name, fam in sorted(man["families"].items()):
        if only and name not in only:
            continue
        last = {f["run"]: f for f in fam["files"] if f["decision"] == "KEEP" and re.fullmatch(r"checkpoint_(\d+)\.pt", os.path.basename(f["path"]))
                and int(re.fullmatch(r"checkpoint_(\d+)\.pt", os.path.basename(f["path"])).group(1)) == f.get("run_last_step")}
        for f in fam["files"]:
            if f["decision"] == "REMOVE":
                cand.append((name, f["reason"], f, last.get(f["run"])))
        if step0:
            # runs the manifest left whole as "unknown" ONLY because their step-0 checkpoint is smaller than the others
            # (it is written before the optimizer exists): verified here run by run, then their unnamed intermediates
            # are candidates like any other
            runs = {}
            for f in fam["files"]:
                runs.setdefault(f["run"], []).append(f)
            ck = re.compile(r"checkpoint_(\d+)\.pt")
            for run, fs in runs.items():
                cks = [(int(ck.fullmatch(os.path.basename(f["path"])).group(1)), f) for f in fs if ck.fullmatch(os.path.basename(f["path"]))]
                if len(cks) < 2 or not any(f["reason"] == "unknown" for _, f in cks):
                    continue
                big = max(f["bytes"] for _, f in cks)
                short = [st for st, f in cks if f["bytes"] < 0.9 * big]
                top, topf = max(cks, key=lambda x: x[0])
                if short != [0] or topf["bytes"] < 0.9 * big or topf["mtime_ns"] != max(f["mtime_ns"] for _, f in cks):
                    continue                                     # anything else than "only step 0 is short and the highest step is whole and newest": left whole
                if not os.path.isfile(topf["path"][:-3] + ".json"):
                    continue                                     # the last checkpoint has no index beside it: its save is not confirmed
                for st, f in cks:
                    if st < top and f["decision"] == "KEEP" and f["reason"] == "unknown" and not f["named_by"] and f["links"] == 1:
                        cand.append((name, "intermediate_of_a_finished_run", f, topf))
    for root in smoke_roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
            for x in sorted(files):
                p = os.path.join(d, x)
                if x.endswith(".pt") and not os.path.islink(p) and os.path.getsize(p) > 50 << 20:
                    st = os.lstat(p)
                    cand.append(("SMOKE", "smoke_payload", {"path": p, "bytes": st.st_size, "inode": [st.st_dev, st.st_ino], "mtime_ns": st.st_mtime_ns, "run": d}, "smoke"))
    ok, skipped, seen = [], [], set()
    for group, reason, f, anchor in cand:
        p = f["path"]
        why = None
        try:
            st = os.lstat(p)
        except OSError:
            skipped.append((group, p, "not there")); continue
        base = os.path.basename(p)
        if (st.st_dev, st.st_ino) in seen:
            continue
        seen.add((st.st_dev, st.st_ino))
        if not os.path.isfile(p) or os.path.islink(p) or os.path.realpath(p) != os.path.normpath(p):
            why = "not an ordinary file, or a link in its path"
        elif st.st_nlink != 1:
            why = f"has {st.st_nlink} names"
        elif [st.st_dev, st.st_ino] != list(f["inode"]) or st.st_size != f["bytes"] or st.st_mtime_ns != f["mtime_ns"]:
            why = "changed since the manifest"
        elif not NAME_OK.fullmatch(base):
            why = "not a checkpoint / optimizer payload by name"
        elif open(p, "rb").read(2) != b"PK":
            why = "not a torch archive"
        elif "moved_aside" in p or "/milestones/" in p or "/frozen/" in p or "/candidates" in p:
            why = "under a moved_aside, milestones, frozen or candidates directory: left alone"
        elif any(fnmatch.fnmatch(p, g) for g in excl):
            why = "under an excluded tree (parent or kept whole)"
        elif group == "SMOKE" and not (SMOKE.fullmatch(base) and re.search(r"/runs?/R9-V2-SMOKE[^/]*/|/R9-V2-SMOKE[^/]*/", p)):
            why = "not a step <= 6 file of an R9-V2-SMOKE run"
        elif group != "SMOKE" and (anchor is None or not os.path.isfile(anchor["path"]) or os.path.getsize(anchor["path"]) != anchor["bytes"]):
            why = "its run's last checkpoint is not there unchanged"
        elif p in waiting or tail(p) in waiting or (group != "SMOKE" and tail(os.path.dirname(p), 2) + "/" in waiting):
            why = "named by a pending, running or held queue entry"
        if why:
            skipped.append((group, p, why)); continue
        ok.append((group, reason, p, st.st_size, st.st_blocks * 512, st.st_dev, st.st_ino, st.st_mtime_ns))
    # records the manifest could not read: searched now for every selected file's identifying end
    unread = [u for u in man.get("records_too_large_or_unreadable", []) if os.path.isfile(u)]
    tails = {tail(r[2]): r[2] for r in ok if r[0] != "SMOKE"}
    hit = {}
    for u in unread:
        try:
            with open(u, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if "checkpoint_" in line or "optim_" in line:
                        for t, p in tails.items():
                            if t in line:
                                hit[p] = u
        except OSError:
            hit["*"] = u
    if "*" in hit:
        raise SystemExit(f"a record could not be read: {hit['*']}")
    final = []
    for r in ok:
        if r[2] in hit:
            skipped.append((r[0], r[2], f"named by {hit[r[2]]}"))
        else:
            final.append(r)
    with open(os.path.join(out, "allowlist.tsv"), "x") as fh:
        for r in final:
            fh.write("\t".join(str(x) for x in r) + "\n")
    with open(os.path.join(out, "skipped.tsv"), "x") as fh:
        for r in skipped:
            fh.write("\t".join(r) + "\n")
    by = {}
    for r in final:
        k = (r[0], r[1]); by[k] = (by.get(k, (0, 0))[0] + 1, by.get(k, (0, 0))[1] + r[4])
    for k, (n, b) in sorted(by.items()):
        print(f"{k[0]:28} {k[1]:24} {n:4d} files {b / 2**30:8.1f} GiB")
    print(f"TOTAL {len(final)} files {sum(r[4] for r in final) / 2**30:.1f} GiB; skipped {len(skipped)}; unread records searched {len(unread)}")


if __name__ == "__main__":
    main(sys.argv[1:])
