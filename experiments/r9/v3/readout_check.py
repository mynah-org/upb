#!/usr/bin/env python3
"""Validity of acquisition evaluation directories before any number is read from them (audit ledger NA-I12c:
run_acq_eval.sh reports COMPLETE on the mere existence of its readout files).

Per directory: results.json reports COMPLETE with every scorer return code 0; every generation panel holds the
expected number of records, each with a frame count; the token file holds scored tokens of the model; the probe
file has cells; both host score files hold records with scored targets; the recognition file holds an item with a
reference and a hypothesis for every preservation record. Expected sizes are those of the fixed panels (Kabyle
probes 200, host text 168, host text with Kabyle voices 89, preservation 188) unless given.

usage: readout_check.py OUT.json EVAL_DIR [EVAL_DIR ...] [--sizes kab=200,host=168,kabvoice=89,preserve=188]
       -> OUT.json {status COMPLETE | FAILED, per-directory problems}; exit 0 / 4"""
from __future__ import annotations

import json
import os
import sys

SIZES = {"kab": 200, "host": 168, "kabvoice": 89, "preserve": 188}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_dir(d: str, sizes: dict) -> list[str]:
    problems = []

    def need(rel, fn):
        p = os.path.join(d, rel)
        try:
            if os.path.getsize(p) == 0:
                raise ValueError("empty file")
            msg = fn(p)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
        if msg:
            problems.append(f"{rel}: {msg}")

    def results(p):
        r = load(p)
        if r.get("status") != "COMPLETE":
            return f"status {r.get('status')}"
        bad = {k: v for k, v in (r.get("scorer_rc") or {}).items() if str(v).strip() != "0"}    # the runner stores them as text
        return f"scorer return codes {bad}" if bad or not r.get("scorer_rc") else None

    def panel(name, rel, key="records"):
        def fn(p):
            recs = load(p)[key]
            if len(recs) != sizes[name]:
                return f"{len(recs)} records, expected {sizes[name]}"
            missing = sum(not isinstance(r.get("frames"), int) or r["frames"] <= 0 for r in recs)
            return f"{missing} records without a frame count" if missing else None
        need(rel, fn)

    def tokens(p):
        n = scored = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)
                if t.get("role") == "reference" or t.get("rec") == "file":
                    continue
                n += 1
                scored += (t.get("status") == "ok" and bool(t.get("scores"))) if "rec" in t else (t.get("judged_marked") is not None)
        return None if scored >= 100 else f"{scored} scored model tokens of {n}"

    def scores(p):
        recs = load(p)["records"]
        ok = sum(any(t.get("status") == "ok" for t in (r.get("targets") or {}).values()) for r in recs)
        return None if recs and ok >= 0.5 * len(recs) else f"{ok} of {len(recs)} records with a scored target"

    def recognition(p):
        items = load(p)["items"]
        good = sum(bool(i.get("ref")) and i.get("hyp") is not None for i in items)
        return None if good == sizes["preserve"] else f"{good} recognised items, expected {sizes['preserve']}"

    need("results.json", results)
    panel("kab", "kab/results.json"); panel("host", "host/results.json"); panel("kabvoice", "kabvoice/results.json")
    panel("preserve", "preserve/recognition_input.json")
    need("kab_tokens.jsonl", tokens)
    need("kab_probe.json", lambda p: None if load(p).get("cells") else "no probe cells")
    need("h1_host_scores.json", scores); need("h1_kabvoice_scores.json", scores)
    need("preserve/recognition.json", recognition)
    return problems


def main(argv: list[str]) -> int:
    sizes = dict(SIZES)
    if "--sizes" in argv:
        i = argv.index("--sizes")
        sizes.update({k: int(v) for k, v in (x.split("=") for x in argv[i + 1].split(","))})
        del argv[i:i + 2]
    out, dirs = argv[0], argv[1:]
    per = {d: check_dir(d, sizes) for d in dirs}
    res = {"schema": "upb-readout-check/1", "status": "COMPLETE" if dirs and not any(per.values()) else "FAILED", "sizes": sizes, "directories": per}
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
