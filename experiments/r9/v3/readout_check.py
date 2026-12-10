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
                if not line.strip():
                    continue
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
    """(inventory, legacy, files): the model's token records as {(file, symbol)}, whatever their scoring status, and
    for the current schema the scorer's verdict per generated file ({file: status}). The current scorer writes one
    record per text token of every file it could align; a file whose generated audio it could not align or map
    (`abstained_*`) has a file record and NO token records. The earlier scorer wrote one record per (scored token,
    pair), so its inventory is a subset. Scored records must carry numeric scores / a boolean verdict."""
    from collections import Counter
    inv, legacy, files = Counter(), None, {}
    with open(os.path.join(d, "kab_tokens.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue                                   # the table reader accepts blank lines: so does the check
            t = json.loads(line)
            if t.get("role") == "reference":
                continue                                   # reference speech (skipped BEFORE the schema is read off a record)
            if legacy is None:
                legacy = "rec" not in t
            if t.get("rec") == "file":
                files[t["filename"]] = str(t.get("status"))
            if t.get("rec") not in (None, "token"):
                continue                                   # non-token records (file summaries, spans)
            if "rec" in t:
                if t.get("status") == "ok" and (not t.get("scores") or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in t["scores"].values())):
                    raise ValueError("scored token with non-numeric or missing scores")
                inv[(t["filename"], str(t["sym"]).replace("ː", ""))] += 1          # a multiset: a duplicated or dropped token changes it
            else:
                if t.get("judged_marked") is not None and not isinstance(t["judged_marked"], bool):
                    raise ValueError("legacy token with a non-boolean verdict")
                inv[(t["filename"], str(t.get("phone")).replace("ː", ""))] += 1
    return inv, bool(legacy), files


def token_identity(inv, legacy, files, rinv, rlegacy, rfiles):
    """Problems of an evaluation's token inventory against the reference's. Both in the current schema: every panel
    file has a file record in both; the files the scorer aligned in BOTH carry exactly the same (file, symbol)
    records; a file without token records must be one the scorer abstained on (its tokens are then missing from every
    rate: reported, see `abstained`). With an earlier-schema side only inclusion can be checked."""
    from collections import Counter
    inv, rinv = Counter(inv), Counter(rinv)                     # (file, symbol) -> count; a plain set counts each once
    if not inv:
        return ["tokens: no token record"]
    if legacy or rlegacy:
        a_, b_ = set(inv), set(rinv)
        ok = a_ <= b_ if legacy and not rlegacy else b_ <= a_ if rlegacy and not legacy else bool(a_) and a_ == b_
        return [] if ok else [f"tokens: {len(set(inv) - set(rinv))} (file, symbol) records are not in the reference's inventory ({'earlier' if legacy else 'current'} schema against {'earlier' if rlegacy else 'current'})"]
    problems = []
    if set(files) != set(rfiles):
        problems.append(f"tokens: file records differ from the reference's ({len(set(files) ^ set(rfiles))} files)")
    silent = sorted(f for f, st in files.items() if st == "ok" and not any(x[0] == f for x in inv))
    if silent:
        problems.append(f"tokens: {len(silent)} files marked ok carry no token record")
    both = {f for f in files if files[f] == "ok" and rfiles.get(f) == "ok"}
    a = {x: n for x, n in inv.items() if x[0] in both}
    b = {x: n for x, n in rinv.items() if x[0] in both}
    if a != b:
        problems.append(f"tokens: {len(set(a.items()) ^ set(b.items()))} (file, symbol) records (with their counts) differ from the reference's on files both scorings aligned")
    unverifiable = sorted(f for f in files if files[f] == "ok" and rfiles.get(f) != "ok")
    if unverifiable:                                            # tokens nobody can check: the reference must be a scoring with no alignment abstention
        problems.append(f"tokens: {len(unverifiable)} files are scored here and not in the reference: their tokens cannot be checked against it")
    if not both:
        problems.append("tokens: no file is scored in both this evaluation and the reference")
    stray = {x[0] for x in inv} - {f for f, st in files.items() if st == "ok"}
    if stray:
        problems.append(f"tokens: token records for {len(stray)} files the scorer did not mark ok")
    return problems


def _positions(d):
    """Current schema only: ({(file, position, symbol)} scored on the generated audio, the same on the REAL recordings
    of the panel, problems). The table's coverage and missing-sample bounds are built on these positions (expected =
    scored on real speech): a token without a position, a position written twice or an export without scored real
    recordings would make them wrong or unavailable without any other sign (review of 2026-12-10, finding 7)."""
    model, real, problems, current = set(), set(), [], False
    index = {True: {}, False: {}}                            # per side: file -> its scored positions
    with open(os.path.join(d, "kab_tokens.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            if t.get("rec") != "token":
                continue
            current = True
            side = real if t.get("role") == "reference" else model
            side_index = index[t.get("role") == "reference"]
            if "j" not in t:
                problems.append("a token record without a position"); break
            key = (t["filename"], t["j"], str(t.get("sym")).replace("ː", ""))
            if t.get("status") != "ok":
                continue
            if any(k[0] == key[0] and k[1] == key[1] for k in side_index.get(key[0], ())):
                problems.append("a position scored twice"); break
            side.add(key); side_index.setdefault(key[0], []).append(key)
    if current and not problems and not real:
        problems.append("no scored token of the real recordings (the expected inventory of the coverage)")
    return model, real, problems, current


def position_identity(d, ref):
    """Problems of the positions of `d` against the checked reference's (both in the current schema; nothing to
    compare otherwise): the real recordings are the same audio scored by the same probe, so their scored positions
    must be the reference's exactly."""
    model, real, problems, current = _positions(d)
    _, rreal, rproblems, rcurrent = _positions(ref)
    if not current or not rcurrent:
        return []
    out = [f"tokens: {x}" for x in problems] + [f"tokens (reference): {x}" for x in rproblems]
    if not problems and not rproblems and real != rreal:
        out.append(f"tokens: {len(real ^ rreal)} scored positions of the real recordings differ from the reference's")
    return out


def scored_counts(d):
    """{model, real}: scored token positions (current schema), read beside every rate; {} when not available."""
    try:
        model, real, _, current = _positions(d)
        return {"model": len(model), "real": len(real)} if current else {}
    except Exception:
        return {}


def abstained(d):
    """{status: count} of generated files the Kabyle scorer did not score (current schema; {} for the earlier one).
    Their tokens are in no recall / false-alarm rate: a model whose output cannot be aligned loses its worst files."""
    out = {}
    try:
        for st in _tokens(d)[2].values():
            if st != "ok":
                out[st] = out.get(st, 0) + 1
    except Exception:
        pass
    return out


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
        problems += token_identity(*_tokens(d), *_tokens(ref))
        problems += position_identity(d, ref)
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
    if ref is not None and os.path.realpath(ref) in {os.path.realpath(d) for d in dirs}:
        print("the reference cannot be one of the checked directories", file=sys.stderr)
        return 2
    per = {d: check_dir(d, sizes) for d in dirs}
    if ref is not None:
        ref_problems = check_dir(ref, sizes)
        for d in dirs:
            per[d] = per[d] + (["reference directory itself fails the check"] if ref_problems else identity_problems(d, ref))
    status = "FAILED" if not dirs or any(per.values()) else ("COMPLETE" if ref is not None else "INCOMPLETE_NO_REFERENCE")
    import time
    res = {"schema": "upb-readout-check/2", "status": status, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "reference": ref, "sizes": sizes, "directories": per,
           "kab_tokens_scored": {d: scored_counts(d) for d in dirs + ([ref] if ref else [])},
           "kab_files_not_scored": {d: abstained(d) for d in dirs + ([ref] if ref else [])}}       # their tokens are in no rate (survivors only): read beside every recall
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
