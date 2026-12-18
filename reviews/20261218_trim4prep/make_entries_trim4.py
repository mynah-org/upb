#!/usr/bin/env python3
"""Clone SEQSTEP3TRIM entries -> SEQSTEP3TRIM2-S11 draft entries (trim4 prep).

Source: reviews/20261215_research/SEQSTEP3TRIM_ENTRIES_20261218.json
(cloned to staging-trim4; sha 5c8a58a3... verified by caller / asserted here
against the recorded sha if present).

Transformations (only these):
- ids: SEQSTEP3TRIM11 -> SEQSTEP3TRIM2-11 (entry ids and depends targets),
  i.e. SA-E1-DGX-SEQSTEP3TRIM2-11-{TRAIN,DE500,ES500,PT500,PV500}-{GEN,SCORE}
- arm/paths: SEQSTEP3TRIM-S11 -> SEQSTEP3TRIM2-S11 (arm arg, GEN arm args,
  all output/expect paths, SCORE ARM@path args)
- TRAIN only: UPB_DONOR_MANIFEST exp/s1/pt_dose/R1.jsonl ->
  staging-trim4/pt_dose/R1.jsonl; UPB_DONOR_RECEIPT likewise ->
  staging-trim4/pt_dose/R1.receipt.json. UPB_DONOR_DEV_MANIFEST (pt_dose/dev),
  UPB_DONOR_LANGUAGE and UPB_REPLAY_MANIFEST (staging-trim3) unchanged and
  asserted token-equal.
- Parent checkpoint arg is CONSTRUCTED BY GLOB below (SEQTRIM-S11 ckpt,
  exactly one match, asserted equal to the canonical path already in the
  source TRAIN command and sha256 42ca04f8...); not hand-typed.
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
EXPECTED_PARENT_SHA = "42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f"
EXPECTED_SOURCE_ENTRIES_SHA = "5c8a58a3b3d9d551e2475c9cac414bae51edb0e69aaf7734f37b083741468613"
OLD_DONOR_MANIFEST = f"{H}/upb-runtime/exp/s1/pt_dose/R1.jsonl"
NEW_DONOR_MANIFEST = f"{H}/upb-runtime/staging-trim4/pt_dose/R1.jsonl"
OLD_DONOR_RECEIPT = f"{H}/upb-runtime/exp/s1/pt_dose/R1.receipt.json"
NEW_DONOR_RECEIPT = f"{H}/upb-runtime/staging-trim4/pt_dose/R1.receipt.json"
UNCHANGED_ENVS = ("UPB_DONOR_DEV_MANIFEST", "UPB_DONOR_LANGUAGE",
                  "UPB_REPLAY_MANIFEST")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def env_of(cmd):
    env = {}
    for t in shlex.split(cmd):
        if "=" in t:
            k, v = t.split("=", 1)
            if k.isupper() or "_" in k:
                env[k] = v
                continue
        break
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

    src_sha = sha(args.source_entries)
    assert src_sha == EXPECTED_SOURCE_ENTRIES_SHA, (src_sha, EXPECTED_SOURCE_ENTRIES_SHA)

    # Parent path constructed by glob; assert exactly one match, equality
    # with the canonical path, and the recorded sha (no hand-typed filename).
    matches = sorted(globmod.glob(PARENT_GLOB))
    assert len(matches) == 1, f"glob {PARENT_GLOB} -> {matches}"
    parent = matches[0]
    assert parent == PARENT_CANONICAL, (parent, PARENT_CANONICAL)
    assert os.path.exists(parent), parent
    parent_sha = sha(parent)
    assert parent_sha == EXPECTED_PARENT_SHA, (parent_sha, EXPECTED_PARENT_SHA)
    parent_size = os.path.getsize(parent)

    # New donor files must exist (trimmed PT donor built before this script).
    for p in (NEW_DONOR_MANIFEST, NEW_DONOR_RECEIPT):
        assert os.path.exists(p), p

    orig = json.load(open(args.source_entries, encoding="utf-8"))
    assert isinstance(orig, list) and len(orig) == 9, len(orig)
    out = []
    summary_entries = []
    unchanged_before = unchanged_after = None
    donor_before = donor_after = None
    for e in orig:
        ne = copy.deepcopy(e)
        old_id = e["id"]
        is_train = old_id.endswith("-TRAIN")
        if is_train:
            env0 = env_of(e["command"])
            unchanged_before = {k: env0.get(k) for k in UNCHANGED_ENVS}
            donor_before = {"UPB_DONOR_MANIFEST": env0.get("UPB_DONOR_MANIFEST"),
                            "UPB_DONOR_RECEIPT": env0.get("UPB_DONOR_RECEIPT")}
            assert all(unchanged_before.values()), unchanged_before
            assert donor_before["UPB_DONOR_MANIFEST"] == OLD_DONOR_MANIFEST, env0
            assert donor_before["UPB_DONOR_RECEIPT"] == OLD_DONOR_RECEIPT, env0
            assert PARENT_CANONICAL in e["command"], e["command"]

        def repl(s):
            s = s.replace("SEQSTEP3TRIM11", "SEQSTEP3TRIM2-11")
            s = s.replace("SEQSTEP3TRIM-S11", "SEQSTEP3TRIM2-S11")
            return s

        ne = walk_strings(ne, repl)
        if is_train:
            cmd = ne["command"]
            # parent already canonical via arm-rename? No: parent path is
            # SEQTRIM-S11 (unchanged); assert glob-constructed parent is the
            # token present in the command (constructed, not hand-typed here).
            assert parent in cmd, cmd
            assert OLD_DONOR_MANIFEST in cmd and OLD_DONOR_RECEIPT in cmd
            cmd = cmd.replace(OLD_DONOR_MANIFEST, NEW_DONOR_MANIFEST)
            cmd = cmd.replace(OLD_DONOR_RECEIPT, NEW_DONOR_RECEIPT)
            ne["command"] = cmd
            env1 = env_of(cmd)
            unchanged_after = {k: env1.get(k) for k in UNCHANGED_ENVS}
            donor_after = {"UPB_DONOR_MANIFEST": env1.get("UPB_DONOR_MANIFEST"),
                           "UPB_DONOR_RECEIPT": env1.get("UPB_DONOR_RECEIPT")}
            assert unchanged_after == unchanged_before, (unchanged_before, unchanged_after)
            assert donor_after == {"UPB_DONOR_MANIFEST": NEW_DONOR_MANIFEST,
                                   "UPB_DONOR_RECEIPT": NEW_DONOR_RECEIPT}, donor_after
            for k in ("UPB_DONOR_MANIFEST", "UPB_DONOR_DEV_MANIFEST",
                      "UPB_DONOR_RECEIPT", "UPB_REPLAY_MANIFEST"):
                assert os.path.exists(env1[k]), (k, env1[k])
        assert ne["status"] == "PENDING", ne["id"]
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
    for bad in ("SEQSTEP3TRIM11", "SEQSTEP3TRIM-S11",
                "exp/s1/pt_dose/R1.jsonl", "exp/s1/pt_dose/R1.receipt.json"):
        # note: dev manifest keeps exp/s1/pt_dose/dev.jsonl (allowed); the
        # two TRAIN donor paths above must be gone entirely.
        assert bad not in dumped, bad
    assert unchanged_before == unchanged_after
    # every id follows the requested pattern
    for e in out:
        assert e["id"].startswith("SA-E1-DGX-SEQSTEP3TRIM2-11-"), e["id"]
    assert "SEQSTEP3TRIM2-S11" in dumped

    with open(args.output_entries, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    summary = {
        "source_entries": os.path.abspath(args.source_entries),
        "source_entries_sha256": src_sha,
        "output_entries": os.path.abspath(args.output_entries),
        "output_entries_sha256": sha(args.output_entries),
        "entries": summary_entries,
        "parent": {
            "glob_pattern": PARENT_GLOB,
            "glob_matches": matches,
            "constructed_path": parent,
            "canonical_path": PARENT_CANONICAL,
            "expected_sha256": EXPECTED_PARENT_SHA,
            "sha256": parent_sha,
            "size_bytes": parent_size,
        },
        "donor_env_swap": {
            "UPB_DONOR_MANIFEST": {"old": OLD_DONOR_MANIFEST, "new": NEW_DONOR_MANIFEST},
            "UPB_DONOR_RECEIPT": {"old": OLD_DONOR_RECEIPT, "new": NEW_DONOR_RECEIPT},
        },
        "unchanged_envs": unchanged_after,
        "scope_note": ("SEQSTEP3TRIM2-S11 = exact SEQSTEP3TRIM recipe (parent "
                       "SEQTRIM-S11 ckpt, staging-trim3 trimmed replay) with the PT "
                       "donor ALSO trimmed (staging-trim4/pt_dose, sec44 rule); "
                       "donor dev reused untrimmed (mirrors trim2). Discriminator "
                       "for SEQSTEP3TRIM-S11 PV caps valid-only 6 (covprop secC)."),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
