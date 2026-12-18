#!/usr/bin/env python3
"""Retrospective SEQ46-01/02 sweep: scan every ~/upb-runtime/exp/nc1/*/train/config.json
on one worker, extract replay fields, count languages in the replay manifest file
(where it still exists), and emit CSV rows to stdout.

Usage: cpu.sh scan_configs.py WORKER_LABEL
Read-only: no writes anywhere. Manifest language counts cached per path; sha256 of
each distinct manifest computed once (bounded: manifests <= ~50MB JSONL).
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.expanduser("~/upb-runtime/exp/nc1")
worker = sys.argv[1] if len(sys.argv) > 1 else "unknown"

FIELDS = [
    "worker", "arm", "config_mtime_utc", "replay_manifest", "manifest_exists",
    "manifest_sha256_config", "manifest_sha256_now", "manifest_sha_match",
    "manifest_total_rows", "manifest_lang_counts", "replay_languages",
    "replay_rows", "replay_rows_by_language", "excluded_languages",
    "excluded_rows_in_manifest", "max_replay_rows", "donor_language",
    "donor_rows", "donor_manifest", "steps", "seed",
]

manifest_cache = {}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_info(path):
    """(exists, sha_now, total_rows, Counter) for a manifest path, cached."""
    if path in manifest_cache:
        return manifest_cache[path]
    if not path or not os.path.isfile(path):
        manifest_cache[path] = (False, "", 0, Counter())
        return manifest_cache[path]
    counts = Counter()
    total = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    row = json.loads(line)
                except Exception:
                    counts["<unparseable>"] += 1
                    continue
                counts[str(row.get("language", "<no-language-field>"))] += 1
    except OSError:
        manifest_cache[path] = (False, "", 0, Counter())
        return manifest_cache[path]
    try:
        sha = sha256_of(path)
    except OSError:
        sha = ""
    manifest_cache[path] = (True, sha, total, counts)
    return manifest_cache[path]


def jdump(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


rows = []
arms = sorted(
    d for d in os.listdir(ROOT)
    if os.path.isfile(os.path.join(ROOT, d, "train", "config.json"))
)
for arm in arms:
    cfg_path = os.path.join(ROOT, arm, "train", "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:
        rows.append({k: "" for k in FIELDS} | {
            "worker": worker, "arm": arm, "replay_manifest": f"<config unparseable: {e}>"})
        continue
    mtime = datetime.fromtimestamp(os.stat(cfg_path).st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
    rman = cfg.get("replay_manifest") or ""
    exists, sha_now, total, counts = manifest_info(rman)
    sha_cfg_map = cfg.get("manifests_sha256") or {}
    sha_cfg = sha_cfg_map.get(rman, "") if isinstance(sha_cfg_map, dict) else ""
    match = ""
    if exists and sha_cfg:
        match = "yes" if sha_now == sha_cfg else "NO"
    by_lang = cfg.get("replay_rows_by_language") or {}
    if not isinstance(by_lang, dict):
        by_lang = {}
    excluded = sorted(set(counts) - set(by_lang)) if exists else []
    excl_rows = sum(counts[l] for l in excluded)
    rl = cfg.get("replay_languages")
    rl_str = ",".join(rl) if isinstance(rl, list) else (rl or "")
    rows.append({
        "worker": worker,
        "arm": arm,
        "config_mtime_utc": mtime,
        "replay_manifest": rman,
        "manifest_exists": "yes" if exists else "no",
        "manifest_sha256_config": sha_cfg,
        "manifest_sha256_now": sha_now if exists else "",
        "manifest_sha_match": match,
        "manifest_total_rows": total if exists else "",
        "manifest_lang_counts": jdump(dict(counts)) if exists else "",
        "replay_languages": rl_str,
        "replay_rows": cfg.get("replay_rows", ""),
        "replay_rows_by_language": jdump(by_lang),
        "excluded_languages": ";".join(excluded),
        "excluded_rows_in_manifest": excl_rows if exists else "",
        "max_replay_rows": cfg.get("max_replay_rows", ""),
        "donor_language": cfg.get("donor_language", ""),
        "donor_rows": cfg.get("donor_rows", ""),
        "donor_manifest": cfg.get("donor_manifest", ""),
        "steps": cfg.get("steps", ""),
        "seed": cfg.get("seed", ""),
    })

w = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
w.writeheader()
for r in rows:
    w.writerow({k: r.get(k, "") for k in FIELDS})
print(f"# scanned {len(rows)} configs on {worker}", file=sys.stderr)
print(f"# distinct replay manifests seen: {len(manifest_cache)}", file=sys.stderr)
for p, (ex, sha, tot, counts) in sorted(manifest_cache.items()):
    print(f"# manifest {p} exists={ex} rows={tot} langs={dict(counts)}", file=sys.stderr)
