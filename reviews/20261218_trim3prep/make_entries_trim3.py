#!/usr/bin/env python3
"""Clone SEQSTEP3S11 entries -> SEQSTEP3TRIM-S11 draft entries (trim3 prep).

Transformations (only these):
- ids: SEQSTEP3S11 -> SEQSTEP3TRIM11 (entry ids and depends targets)
- arm/paths: SEQSTEP3-S11 -> SEQSTEP3TRIM-S11 (arm arg, output dirs, expect)
- TRAIN only: UPB_REPLAY_MANIFEST staging-step3/replay_dees.jsonl ->
  staging-trim3/replay_dees_trim.jsonl; parent checkpoint arg
  SEQDEREPLAY-S11/train/checkpoint_000500.pt -> SEQTRIM-S11 parent path
  CONSTRUCTED BY GLOB below (asserted equal to the canonical path, exactly
  one match); PT donor envs (UPB_DONOR_MANIFEST / _DEV_MANIFEST /
  _LANGUAGE / _RECEIPT) carried over byte-identical and asserted unchanged.
Everything else (recipe flags, seed, steps, gate stage, timeouts, gpu_h,
expect structure) is cloned unchanged. Status stays PENDING.
Writes the draft entries JSON and a summary JSON. Never enqueues anything.
Run on dgx via $STAGE/cpu.sh.
"""
import argparse
import copy
import glob as globmod
import hashlib
import json
import os
import shlex
import sys

H = "/home/gabriele"
PARENT_GLOB = f"{H}/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_*.pt"
PARENT_CANONICAL = f"{H}/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_000500.pt"
OLD_REPLAY = f"{H}/upb-runtime/staging-step3/replay_dees.jsonl"
NEW_REPLAY = f"{H}/upb-runtime/staging-trim3/replay_dees_trim.jsonl"
OLD_PARENT = f"{H}/upb-runtime/exp/nc1/SEQDEREPLAY-S11/train/checkpoint_000500.pt"
PT_ENVS = ("UPB_DONOR_MANIFEST", "UPB_DONOR_DEV_MANIFEST",
           "UPB_DONOR_LANGUAGE", "UPB_DONOR_RECEIPT")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def env_of(cmd):
    env = {}
    for t in shlex.split(cmd):
        if "=" in t and not env.get("_done"):
            k, v = t.split("=", 1)
            if k.isupper() or "_" in k:
                env[k] = v
                continue
        env["_done"] = True
    return env


def walk_strings(x, fn):
    if isinstance(x, str):
        return fn(x)
    if isinstance(x, list):
        return [walk_strings(v, fn) for v in x]
    if isinstance(x, dict):
        return {k: walk_strings(v, fn) for k, v in x.items()}
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-entries", required=True)
    ap.add_argument("--output-entries", required=True)
    ap.add_argument("--summary-out", required=True)
    args = ap.parse_args()

    # Parent path constructed by glob; assert exactly one match and equality
    # with the canonical path (no hand-typed variants of the filename).
    matches = sorted(globmod.glob(PARENT_GLOB))
    assert len(matches) == 1, f"glob {PARENT_GLOB} -> {matches}"
    parent = matches[0]
    assert parent == PARENT_CANONICAL, (parent, PARENT_CANONICAL)
    assert os.path.exists(parent), parent
    parent_sha = sha(parent)
    parent_size = os.path.getsize(parent)

    orig = json.load(open(args.source_entries, encoding="utf-8"))
    assert isinstance(orig, list) and len(orig) == 9, len(orig)
    out = []
    summary_entries = []
    pt_envs_before = pt_envs_after = None
    for e in orig:
        ne = copy.deepcopy(e)
        old_id = e["id"]
        is_train = old_id.endswith("-TRAIN")
        if is_train:
            env0 = env_of(e["command"])
            pt_envs_before = {k: env0.get(k) for k in PT_ENVS}
            assert all(pt_envs_before.values()), pt_envs_before
            assert env0.get("UPB_REPLAY_MANIFEST") == OLD_REPLAY, env0
            assert OLD_PARENT in e["command"], e["command"]

        def repl(s):
            s = s.replace("SEQSTEP3S11", "SEQSTEP3TRIM11")
            s = s.replace("SEQSTEP3-S11", "SEQSTEP3TRIM-S11")
            return s

        ne = walk_strings(ne, repl)
        if is_train:
            cmd = ne["command"]
            assert OLD_REPLAY in cmd
            assert OLD_PARENT in cmd
            cmd = cmd.replace(OLD_REPLAY, NEW_REPLAY)
            cmd = cmd.replace(OLD_PARENT, parent)
            ne["command"] = cmd
            env1 = env_of(cmd)
            pt_envs_after = {k: env1.get(k) for k in PT_ENVS}
            assert pt_envs_after == pt_envs_before, (pt_envs_before, pt_envs_after)
            assert env1.get("UPB_REPLAY_MANIFEST") == NEW_REPLAY
            # PT donor files must exist (untrimmed donor, scoped out by design)
            for k in ("UPB_DONOR_MANIFEST", "UPB_DONOR_DEV_MANIFEST",
                      "UPB_DONOR_RECEIPT"):
                assert os.path.exists(pt_envs_after[k]), (k, pt_envs_after[k])
        assert ne["status"] == "PENDING", ne["id"]
        # token diff for the record
        old_toks, new_toks = e["command"].split(), ne["command"].split()
        removed = [t for t in old_toks if t not in new_toks]
        added = [t for t in new_toks if t not in old_toks]
        summary_entries.append({
            "old_id": old_id, "new_id": ne["id"],
            "renamed": old_id != ne["id"],
            "command_tokens_removed": removed,
            "command_tokens_added": added,
            "depends": ne.get("depends"),
        })
        out.append(ne)

    dumped = json.dumps(out, ensure_ascii=False)
    for bad in ("SEQSTEP3S11", "SEQSTEP3-S11", "SEQDEREPLAY-S11",
                "staging-step3/replay_dees.jsonl"):
        assert bad not in dumped, bad
    assert pt_envs_before == pt_envs_after

    with open(args.output_entries, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    summary = {
        "source_entries": os.path.abspath(args.source_entries),
        "source_entries_sha256": sha(args.source_entries),
        "output_entries": os.path.abspath(args.output_entries),
        "output_entries_sha256": sha(args.output_entries),
        "entries": summary_entries,
        "parent": {
            "glob_pattern": PARENT_GLOB,
            "glob_matches": matches,
            "constructed_path": parent,
            "canonical_path": PARENT_CANONICAL,
            "sha256": parent_sha,
            "size_bytes": parent_size,
        },
        "replay_manifest": {"old": OLD_REPLAY, "new": NEW_REPLAY,
                            "new_exists": os.path.exists(NEW_REPLAY)},
        "pt_donor_envs_unchanged": pt_envs_after,
        "scope_note": ("PT donor (pt_dose/R1, untrimmed) carried over unchanged: "
                         "§44 trimmed donor+replay; for step3-TRIM the donor PT "
                         "trimming is a SECOND variable and is scoped OUT of "
                         "this prep. The screen differs from SEQSTEP3 only by "
                         "replay trimming + parent (SEQTRIM-S11 vs "
                         "SEQDEREPLAY-S11)."),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
