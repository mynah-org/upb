#!/usr/bin/env python3
"""Clone SEQSTEP3TRIM17P entries -> SEQSTEP3TRIM25P-S11 draft entries (trim25p prep).

Source: reviews/20261215_research/SEQSTEP3TRIM17P_ENTRIES_20261218.json
(sha256 b3a1d9c0... asserted in-script against the copy staged on dgx).

Transformations (only these):
- ids: SEQSTEP3TRIM17P-11 -> SEQSTEP3TRIM25P-11 (entry ids and depends targets),
  i.e. SA-E1-DGX-SEQSTEP3TRIM25P-11-{TRAIN,DE500,ES500,PT500,PV500}-{GEN,SCORE}
- arm/paths: SEQSTEP3TRIM17P-S11 -> SEQSTEP3TRIM25P-S11 (arm arg, GEN arm args,
  all output/expect paths, SCORE ARM@path args)
- TRAIN only: UPB_REPLAY_MANIFEST staging-trim17p/replay_dees_trim17p.jsonl ->
  staging-trim25p/replay_dees_trim25p.jsonl (sha256 asserted against the
  builder receipt in staging-trim25p/receipt.json, read here — never
  hand-derived). PT donor envs (staging-trim4 manifest/receipt, untrimmed
  dev, language) and UPB_GATE_STAGE unchanged and asserted token-equal.
- Parent checkpoint arg is CONSTRUCTED BY GLOB below (SEQTRIM-S11 ckpt,
  exactly one match, asserted equal to the canonical path already in the
  source TRAIN command and sha256 42ca04f8...); not hand-typed.
Everything else (recipe flags, seed, steps, timeouts, gpu_h, expect
structure) is cloned unchanged. Status stays PENDING.
Writes the draft entries JSON and a summary JSON. Never enqueues anything.
Run on dgx via $STAGE/cpu.sh (after the TRIM25P builder has run).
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
EXPECTED_SOURCE_ENTRIES_SHA = "b3a1d9c0f470377af83cd58f643f7ffc0bfcd76d6f512b596a99c20a91aa6e2c"
OLD_REPLAY_MANIFEST = f"{H}/upb-runtime/staging-trim17p/replay_dees_trim17p.jsonl"
EXPECTED_OLD_POOL_SHA = "12a3446de856a4b3e71418485cf479e9ec13f20ed58aa7667ec6dbf010fd4de1"
NEW_REPLAY_MANIFEST = f"{H}/upb-runtime/staging-trim25p/replay_dees_trim25p.jsonl"
NEW_RECEIPT = f"{H}/upb-runtime/staging-trim25p/receipt.json"
EXPECTED_TOTAL_EFFECTIVE = 706
UNCHANGED_ENVS = ("UPB_GATE_STAGE", "UPB_DONOR_MANIFEST", "UPB_DONOR_DEV_MANIFEST",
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

    # Old (TRIM17P) pool must still exist with its built sha (clone source).
    assert os.path.exists(OLD_REPLAY_MANIFEST), OLD_REPLAY_MANIFEST
    assert sha(OLD_REPLAY_MANIFEST) == EXPECTED_OLD_POOL_SHA

    # New replay pool must exist with the builder-receipt sha (derived from
    # the receipt written by build_trim25p.py this session, not hardcoded).
    assert os.path.exists(NEW_REPLAY_MANIFEST), NEW_REPLAY_MANIFEST
    receipt = json.load(open(NEW_RECEIPT, encoding="utf-8"))
    assert receipt["schema"] == "upb-trim25p-replay/1", receipt["schema"]
    pool_sha = receipt["output"]["sha256"]
    assert sha(NEW_REPLAY_MANIFEST) == pool_sha, (NEW_REPLAY_MANIFEST, pool_sha)
    assert sum(receipt["targets_effective"].values()) == EXPECTED_TOTAL_EFFECTIVE
    assert receipt["totals"]["simulated_effective"] == EXPECTED_TOTAL_EFFECTIVE
    pool_rows = receipt["output"]["pool_rows"]

    orig = json.load(open(args.source_entries, encoding="utf-8"))
    assert isinstance(orig, list) and len(orig) == 9, len(orig)
    out = []
    summary_entries = []
    unchanged_before = unchanged_after = None
    replay_before = replay_after = None
    for e in orig:
        ne = copy.deepcopy(e)
        old_id = e["id"]
        is_train = old_id.endswith("-TRAIN")
        if is_train:
            env0 = env_of(e["command"])
            unchanged_before = {k: env0.get(k) for k in UNCHANGED_ENVS}
            replay_before = env0.get("UPB_REPLAY_MANIFEST")
            assert all(unchanged_before.values()), unchanged_before
            assert replay_before == OLD_REPLAY_MANIFEST, env0
            assert PARENT_CANONICAL in e["command"], e["command"]

        def repl(s):
            s = s.replace("SEQSTEP3TRIM17P-11", "SEQSTEP3TRIM25P-11")
            s = s.replace("SEQSTEP3TRIM17P-S11", "SEQSTEP3TRIM25P-S11")
            return s

        ne = walk_strings(ne, repl)
        if is_train:
            cmd = ne["command"]
            # parent token already canonical in source command (unchanged by
            # the arm rename: SEQTRIM-S11 is not SEQSTEP3TRIM17P-S11); assert the
            # glob-constructed parent is exactly that token.
            assert parent in cmd, cmd
            assert OLD_REPLAY_MANIFEST in cmd, cmd
            cmd = cmd.replace(OLD_REPLAY_MANIFEST, NEW_REPLAY_MANIFEST)
            ne["command"] = cmd
            env1 = env_of(cmd)
            unchanged_after = {k: env1.get(k) for k in UNCHANGED_ENVS}
            replay_after = env1.get("UPB_REPLAY_MANIFEST")
            assert unchanged_after == unchanged_before, (unchanged_before, unchanged_after)
            assert replay_after == NEW_REPLAY_MANIFEST, replay_after
            for k in ("UPB_DONOR_MANIFEST", "UPB_DONOR_DEV_MANIFEST",
                      "UPB_DONOR_RECEIPT", "UPB_REPLAY_MANIFEST"):
                assert os.path.exists(env1[k]), (k, env1[k])
        assert ne["status"] == "PENDING", ne["id"]
        assert ne.get("gpu_h") == e.get("gpu_h"), (old_id, e.get("gpu_h"), ne.get("gpu_h"))
        old_toks, new_toks = e["command"].split(), ne["command"].split()
        removed = [t for t in old_toks if t not in new_toks]
        added = [t for t in new_toks if t not in old_toks]
        summary_entries.append({
            "old_id": old_id, "new_id": ne["id"],
            "renamed": old_id != ne["id"],
            "command_tokens_removed": removed,
            "command_tokens_added": added,
            "depends": ne.get("depends"),
            "gpu_h": ne.get("gpu_h"),
        })
        out.append(ne)

    dumped = json.dumps(out, ensure_ascii=False)
    for bad in ("SEQSTEP3TRIM17P-11", "SEQSTEP3TRIM17P-S11",
                "staging-trim17p/replay_dees_trim17p.jsonl"):
        assert bad not in dumped, bad
    assert unchanged_before == unchanged_after
    for e in out:
        assert e["id"].startswith("SA-E1-DGX-SEQSTEP3TRIM25P-11-"), e["id"]
    assert "SEQSTEP3TRIM25P-S11" in dumped
    assert dumped.count("staging-trim25p/replay_dees_trim25p.jsonl") == 1

    with open(args.output_entries, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    summary = {
        "source_entries": os.path.abspath(args.source_entries),
        "source_entries_sha256": src_sha,
        "output_entries": os.path.abspath(args.output_entries),
        "output_entries_sha256": sha(args.output_entries),
        "entries_count": len(out),
        "declared_gpu_h_total": sum(e.get("gpu_h", 0) for e in out),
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
        "replay_env_swap": {
            "UPB_REPLAY_MANIFEST": {"old": OLD_REPLAY_MANIFEST,
                                    "new": NEW_REPLAY_MANIFEST,
                                    "new_sha256": pool_sha},
        },
        "unchanged_envs": unchanged_after,
        "scope_note": ("SEQSTEP3TRIM25P-S11 = exact SEQSTEP3TRIM17P recipe "
                       "(parent SEQTRIM-S11 ckpt, trimmed PT donor "
                       "staging-trim4) with ONLY the replay manifest swapped "
                       "to the prompt-aware ~25% compressed trimmed pool "
                       f"(staging-trim25p, {pool_rows} pool / "
                       f"{EXPECTED_TOTAL_EFFECTIVE} simulated effective). "
                       "Discriminator for the step-3 s11 PV-macro failure of "
                       "the 17% pool (CI-up +0.0239, xh-led; caps passed)."),
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
