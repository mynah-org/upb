#!/usr/bin/env python3
"""Validity of acquisition evaluation directories before any number is read from them (audit ledger NA-I12c:
run_acq_eval.sh reports COMPLETE on the mere existence of its readout files).

Per directory: results.json reports COMPLETE with every scorer return code 0; every generation panel holds the
expected number of records, each with a frame count; the token file holds scored tokens of the model; the probe
file has cells; both host score files hold records with scored targets; the recognition file holds an item with a
reference and a hypothesis for every preservation record. Expected sizes are those of the fixed panels (Kabyle
probes 200, host text 168, host text with Kabyle voices 89, preservation 188) unless given.

Identity (second version, after the operations review of 2026-12-10 showed that sizes and non-emptiness accept a
fabricated directory): with --reference DIR (an evaluation of the same panels that is itself checked, normally the
parent's) every panel must hold EXACTLY the reference's items (file / text id, seed, condition), each once; the
scored tokens must be the reference's tokens (file, position, symbol); the host score files must hold the
reference's text ids with numeric scores for the same target positions; the recognition file must hold the
reference's (file, seed) items with a reference transcription equal to the reference's and a hypothesis that is a
list. The scorer return codes must be exactly the three expected ones. Without --reference the result is
INCOMPLETE_NO_REFERENCE, never COMPLETE.

usage: readout_check.py OUT.json --reference REF_DIR EVAL_DIR [EVAL_DIR ...] [--sizes kab=200,host=168,kabvoice=89,preserve=188]
       -> OUT.json {status COMPLETE | FAILED | INCOMPLETE_NO_REFERENCE, per-directory problems}; exit 0 / 4"""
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


SCORERS = {"kab_probe", "h1_host", "h1_kabvoice"}


def _panel_ids(d, rel):
    return [(r.get("filename") or r.get("text_id"), r.get("seed"), r.get("condition")) for r in load(os.path.join(d, rel))["records"]]


def _tokens(d):
    """(inventory, legacy): the model's token records as {(file, symbol)}, whatever their scoring status. The current
    scorer writes one record per text token (the inventory is the panel's, identical for every model); the earlier
    one wrote one record per (scored token, pair), so its inventory is a subset. Scored records must carry numeric
    scores / a boolean verdict."""
    inv, legacy = set(), None
    with open(os.path.join(d, "kab_tokens.jsonl"), encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            if legacy is None:
                legacy = "rec" not in t
            if t.get("role") == "reference" or t.get("rec") not in (None, "token"):
                continue                                   # reference speech and non-token records (file summaries)
            if "rec" in t:
                if t.get("status") == "ok" and (not t.get("scores") or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in t["scores"].values())):
                    raise ValueError("scored token with non-numeric or missing scores")
                inv.add((t["filename"], str(t["sym"]).replace("ː", "")))
            else:
                if t.get("judged_marked") is not None and not isinstance(t["judged_marked"], bool):
                    raise ValueError("legacy token with a non-boolean verdict")
                inv.add((t["filename"], str(t.get("phone")).replace("ː", "")))
    return inv, bool(legacy)


def _targets(d, rel):
    out = {}
    for r in load(os.path.join(d, rel))["records"]:
        for pos, t in (r.get("targets") or {}).items():
            if t.get("status") == "ok":
                if not t.get("scores") or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in t["scores"].values()):
                    raise ValueError("scored target with non-numeric or missing scores")
        out[r["text_id"]] = sorted((r.get("targets") or {}).keys())
    return out


def _recognised(d):
    out = {}
    for i in load(os.path.join(d, "preserve/recognition.json"))["items"]:
        if not (isinstance(i.get("ref"), list) and i["ref"] and all(isinstance(x, str) for x in i["ref"]) and isinstance(i.get("hyp"), list)):
            raise ValueError("recognition item without a list reference / hypothesis")
        key = (i["filename"], i.get("seed"), i.get("condition"))
        if key in out:
            raise ValueError("duplicate recognition item")
        out[key] = i["ref"]
    return out


def identity_problems(d: str, ref: str) -> list[str]:
    """Is `d` an evaluation of the same panels as the checked reference `ref`?"""
    problems = []

    def same(name, fn, note=""):
        try:
            a, b = fn(d), fn(ref)
            if isinstance(a, list):
                if len(a) != len(set(a)):
                    problems.append(f"{name}: duplicated items")
                a, b = sorted(map(str, a)), sorted(map(str, b))
            if a != b:
                problems.append(f"{name}: not the reference's items{note}")
        except Exception as exc:
            problems.append(f"{name}: {type(exc).__name__}: {exc}")

    try:
        rc = load(os.path.join(d, "results.json")).get("scorer_rc") or {}
        if set(rc) != SCORERS:
            problems.append(f"results.json: scorers {sorted(rc)}, expected {sorted(SCORERS)}")
    except Exception as exc:
        problems.append(f"results.json: {type(exc).__name__}: {exc}")
    for name, rel in (("kab", "kab/results.json"), ("host", "host/results.json"), ("kabvoice", "kabvoice/results.json"), ("preserve", "preserve/recognition_input.json")):
        same(f"{name} panel", lambda x, rel=rel: _panel_ids(x, rel))
    try:
        (inv, legacy), (rinv, rlegacy) = _tokens(d), _tokens(ref)
        ok = inv == rinv if legacy == rlegacy and not legacy else (inv <= rinv if legacy and not rlegacy else rinv <= inv if rlegacy and not legacy else bool(inv & rinv))
        if not inv or not ok:
            problems.append(f"tokens: {len(inv - rinv)} (file, symbol) records are not in the reference's inventory ({'earlier' if legacy else 'current'} schema against {'earlier' if rlegacy else 'current'})")
    except Exception as exc:
        problems.append(f"tokens: {type(exc).__name__}: {exc}")
    same("host targets", lambda x: _targets(x, "h1_host_scores.json"))
    same("Kabyle-voice host targets", lambda x: _targets(x, "h1_kabvoice_scores.json"))
    same("recognised items and their references", _recognised)
    return problems


def main(argv: list[str]) -> int:
    sizes = dict(SIZES)
    ref = None
    if "--reference" in argv:
        i = argv.index("--reference")
        ref = argv[i + 1]
        del argv[i:i + 2]
    if "--sizes" in argv:
        i = argv.index("--sizes")
        sizes.update({k: int(v) for k, v in (x.split("=") for x in argv[i + 1].split(","))})
        del argv[i:i + 2]
    out, dirs = argv[0], argv[1:]
    per = {d: check_dir(d, sizes) for d in dirs}
    if ref is not None:
        ref_problems = check_dir(ref, sizes)
        for d in dirs:
            per[d] = per[d] + (["reference directory itself fails the check"] if ref_problems else identity_problems(d, ref))
    status = "FAILED" if not dirs or any(per.values()) else ("COMPLETE" if ref is not None else "INCOMPLETE_NO_REFERENCE")
    import time
    res = {"schema": "upb-readout-check/2", "status": status, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "reference": ref, "sizes": sizes, "directories": per}
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
