You are an independent reviewer (role: Neon, high effort). Review NEW, high-risk code before it is used: (A) a reproducibility receipt for dataset constructions in a speech measurement toolkit (STIT: src/stit/receipt.py with tests), (B) its integration in a dose builder of a research repository (experiments/s1/build_dose.py, with a deterministic-rebuild test), and (C) the correction of a selector's tie precision made after your earlier review (diff below). You did not write any of it.

Why it exists: subsets of French speech were built, models were trained on them, and a later rebuild from the same source file, seed and hours gave different subsets — the builder script had been corrected in between and neither its revision nor its command line had been recorded. Owner's requirements for the receipt: source corpus revisions and hashes; selector implementation revision; complete effective configuration; random seeds and deterministic ordering rules; speaker splits and exclusions; selection objective and constraints; exact reproducible invocation; output manifest hashes and licence receipts; a deterministic rebuild test.

Questions:
1. For each requirement: where the receipt records it, and what is still NOT captured that can change the outputs (Python version and hash randomisation — does anything iterate over a set or dict whose order depends on PYTHONHASHSEED? locale; the order of rows in the source file; files the builder tests for existence (audio paths) whose presence changes the selection; floating-point differences across machines; the STIT package being importable from two places; constants edited in the builder — covered by the builder's file hash?; environment variables).
2. build_dose.py, line by line: every source of non-determinism or of machine dependence; the correctness of the receipt's fields against what the code actually does (is "ordering" true to the code? are the per-reader seeds described exactly? is `exclusions.texts_sha256` computed over what is actually excluded?); the absolute paths written into the receipt and the manifests (a public-repository concern and a portability concern: what should be relative, and to what root?).
3. receipt.py: can `make` / `validate` accept a receipt that omits something material; can `check` report MATCH wrongly (relative versus absolute paths, sources not found under a root, symlinks, a file that changes between hash and use); is `same_build` a sound definition of "the same construction" (what does it ignore that it should not: python version? invocation? and what does it compare that makes two honest rebuilds on two machines differ, e.g. absolute paths inside config or splits)? Is `implementation()` (digest of the package's .py files) stable and sufficient?
4. The deterministic-rebuild test: can it pass while the builder is non-deterministic across PROCESSES or MACHINES (both builds run with the same environment)? What would make it bite (different PYTHONHASHSEED per build, shuffled source order as a negative control)? Mutations of build_dose.py or receipt.py that the tests let live.
5. (C) the selector's change from nine decimals to twelve significant digits: is it correct, can equal gains still be split by rounding boundaries, is there a cleaner rule; are the three new tests able to fail?
6. What should the receipt of a TRAINING RUN add (which subset receipt it consumed), in one or two fields, without a new framework?
7. Verdict per part: GO / GO WITH CHANGES / NO-GO for (A) merging into the toolkit, (B) using the builder for the next real subset, (C) making selector version 5 the pin. Minimal changes for each.
Give a table (item, status, severity, concrete scenario, minimal fix).

===== FILE src/stit/receipt.py =====
"""Reproducibility receipt of a dataset construction: what went in, what decided, what came out.

A selection or a split that cannot be rebuilt is not evidence. Every tool that builds a training or evaluation
subset writes ONE receipt beside its outputs; `check` re-hashes the files it names, `same_build` says whether two
receipts describe the same construction (the deterministic-rebuild test of a builder: run it twice, compare).

A receipt (schema stit.dataset-receipt/1) holds, all required:
  tool          name, version and sha256 of the builder script that ran (its own file), optional repository commit
  toolkit       this package: version, the selector's name and version when one was used, and `implementation`,
                the digest of every .py file of the installed package (so the code is identified without git)
  sources       every input file: path, sha256, bytes (a corpus revision is its manifest's hash)
  config        the COMPLETE effective configuration (defaults included), JSON
  seeds         every random seed by name
  ordering      the deterministic ordering rules in words (how ties and iteration orders are fixed)
  splits        speaker / reader lists per split, and `exclusions` (what was held out and how it was matched)
  objective     what the selection optimised and under which constraints
  invocation    argv exactly as run, and the working directory relative to nothing (recorded as given)
  outputs       every output file: path (relative to the receipt), sha256, bytes, rows
  licences      licence records of the sources (free form, at least source and licence), may be empty with a reason
It records; it does not judge. Absolute paths inside a receipt are the builder's business: a tool that publishes
receipts should pass paths relative to a root.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

NAME, VERSION, SCHEMA = "receipt", "1", "stit.dataset-receipt/1"
REQUIRED = (
    "tool",
    "toolkit",
    "sources",
    "config",
    "seeds",
    "ordering",
    "splits",
    "exclusions",
    "objective",
    "invocation",
    "outputs",
    "licences",
)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path, root=None, rows: bool = False) -> dict:
    """path (relative to `root` when given), sha256, bytes, and the number of lines for a row file."""
    p = Path(path)
    rec = {
        "path": str(p.resolve().relative_to(Path(root).resolve())) if root is not None else str(path),
        "sha256": sha256(p),
        "bytes": p.stat().st_size,
    }
    if rows:
        with open(p, "rb") as f:
            rec["rows"] = sum(1 for _ in f)
    return rec


def implementation() -> str:
    """Digest of the installed package's source files: identifies the code that ran, with or without git."""
    pkg = Path(__file__).resolve().parent
    items = sorted((str(p.relative_to(pkg)), sha256(p)) for p in pkg.rglob("*.py"))
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def toolkit(selector=None) -> dict:
    from . import __version__ as version  # the package's own version string

    out = {"name": "stit", "version": str(version), "implementation": implementation(), "python": platform.python_version()}
    if selector is not None:
        out["selector"] = {"name": selector.NAME, "version": selector.VERSION, "schema": selector.SCHEMA}
    return out


def make(
    *,
    tool: dict,
    sources: list,
    config: dict,
    seeds: dict,
    ordering: list,
    splits: dict,
    exclusions: dict,
    objective: dict,
    outputs: list,
    licences: list,
    invocation: list | None = None,
    selector=None,
    notes: str = "",
) -> dict:
    """The receipt as a dict. Refuses an incomplete one: every part must be given, and be JSON without NaN."""
    rec = {
        "schema": SCHEMA,
        "tool": tool,
        "toolkit": toolkit(selector),
        "sources": sources,
        "config": config,
        "seeds": seeds,
        "ordering": ordering,
        "splits": splits,
        "exclusions": exclusions,
        "objective": objective,
        "invocation": {"argv": list(sys.argv if invocation is None else invocation)},
        "outputs": outputs,
        "licences": licences,
        "notes": notes,
    }
    validate(rec)
    return rec


def validate(rec: dict) -> None:
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} receipt")
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        raise ValueError(f"receipt incomplete: {missing}")
    for k in ("sources", "outputs"):
        if not isinstance(rec[k], list) or not rec[k]:
            raise ValueError(f"receipt needs at least one entry in {k}")
        for f in rec[k]:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not _is_sha(f.get("sha256")):
                raise ValueError(f"{k}: every file needs a path and a sha256")
    if not isinstance(rec["tool"], dict) or not rec["tool"].get("name") or not _is_sha(rec["tool"].get("sha256")):
        raise ValueError("tool: name and the sha256 of the builder's own file are required")
    if not isinstance(rec["seeds"], dict) or not isinstance(rec["config"], dict) or not rec["config"]:
        raise ValueError("config (complete, effective) and seeds (by name) are required")
    if not isinstance(rec["ordering"], list) or not rec["ordering"]:
        raise ValueError("ordering: state how iteration orders and ties are fixed")
    if not isinstance(rec["invocation"], dict) or not rec["invocation"].get("argv"):
        raise ValueError("invocation: the argv that ran is required")
    if not isinstance(rec["licences"], list):
        raise ValueError("licences must be a list (empty only with the reason in notes)")
    if not rec["licences"] and not str(rec.get("notes") or "").strip():
        raise ValueError("no licence record: say why in notes")
    json.dumps(rec, allow_nan=False)  # a receipt is plain JSON


def _is_sha(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def write(path, rec: dict) -> None:
    validate(rec)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def check(receipt_path, sources_root=None) -> dict:
    """Re-hash what the receipt names. Outputs are looked for relative to the receipt's directory, sources as
    recorded (or under `sources_root`). -> {"status": "MATCH" | "MISMATCH", "problems": [...], "checked": n}.
    A file that is not there is a problem, never a skip."""
    rec = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    validate(rec)
    base = Path(receipt_path).resolve().parent
    problems, n = [], 0
    for kind, root in (("outputs", base), ("sources", Path(sources_root) if sources_root is not None else None)):
        for f in rec[kind]:
            p = Path(f["path"])
            p = p if p.is_absolute() or root is None else root / p
            n += 1
            if not p.is_file():
                problems.append(f"{kind}: {f['path']} is missing")
            elif sha256(p) != f["sha256"]:
                problems.append(f"{kind}: {f['path']} differs from the receipt")
    return {"status": "MISMATCH" if problems else "MATCH", "problems": problems, "checked": n}


def same_build(a: dict, b: dict) -> list:
    """Differences between two receipts that should describe ONE construction (a deterministic rebuild): empty when
    tool, toolkit implementation and selector, sources, config, seeds, splits, exclusions, objective and every
    output hash agree. Paths of outputs are compared by file name; the invocation and notes are not compared."""
    validate(a)
    validate(b)
    diff = []
    for k in ("config", "seeds", "ordering", "splits", "exclusions", "objective"):
        if a[k] != b[k]:
            diff.append(k)
    if (a["tool"].get("name"), a["tool"].get("sha256")) != (b["tool"].get("name"), b["tool"].get("sha256")):
        diff.append("tool")
    for k in ("implementation", "selector"):
        if a["toolkit"].get(k) != b["toolkit"].get(k):
            diff.append(f"toolkit.{k}")
    if sorted(f["sha256"] for f in a["sources"]) != sorted(f["sha256"] for f in b["sources"]):
        diff.append("sources")
    oa = {os.path.basename(f["path"]): f["sha256"] for f in a["outputs"]}
    ob = {os.path.basename(f["path"]): f["sha256"] for f in b["outputs"]}
    diff += [f"outputs:{name}" for name in sorted(set(oa) | set(ob)) if oa.get(name) != ob.get(name)]
    return diff

===== FILE tests/test_receipt.py =====
"""stit.receipt: a dataset construction that cannot be rebuilt is not evidence."""

import hashlib
import json

import pytest

from stit import receipt as R
from stit import select as S


def build(tmp, seed=1, body=b"row\n"):
    tmp.mkdir(parents=True, exist_ok=True)
    src = tmp / "source.jsonl"
    src.write_bytes(b'{"id": 1}\n{"id": 2}\n')
    out = tmp / "P1.jsonl"
    out.write_bytes(body * (seed + 1))
    tool = tmp / "builder.py"
    tool.write_text("# the builder\n")
    rec = R.make(
        tool={"name": "builder", "version": "1", "sha256": R.sha256(tool)},
        sources=[R.file_record(src)],
        config={"hours": [1.0], "cap_s": 150.0},
        seeds={"split": seed},
        ordering=["readers sorted by id, then shuffled with the split seed"],
        splits={"eval": ["a"], "train": ["b", "c"]},
        exclusions={"speakers": ["a"], "texts_sha256": "0" * 64},
        objective={"method": "greedy", "weights": "rare"},
        outputs=[R.file_record(out, root=tmp, rows=True)],
        licences=[{"source": "corpus", "licence": "CC BY 4.0"}],
        invocation=["builder.py", "source.jsonl", "--seed", str(seed)],
        selector=S,
    )
    R.write(tmp / "RECEIPT.json", rec)
    return rec, tmp


def test_a_receipt_names_code_inputs_settings_and_outputs_by_hash(tmp_path):
    rec, d = build(tmp_path)
    assert rec["schema"] == "stit.dataset-receipt/1"
    assert rec["outputs"] == [{"path": "P1.jsonl", "sha256": hashlib.sha256(b"row\nrow\n").hexdigest(), "bytes": 8, "rows": 2}]
    assert rec["toolkit"]["selector"] == {"name": "select", "version": S.VERSION, "schema": S.SCHEMA}
    assert len(rec["toolkit"]["implementation"]) == 64 and rec["toolkit"]["implementation"] == R.implementation()
    assert rec["invocation"]["argv"] == ["builder.py", "source.jsonl", "--seed", "1"]
    stored = json.loads((d / "RECEIPT.json").read_text())
    assert stored == rec and R.check(d / "RECEIPT.json") == {"status": "MATCH", "problems": [], "checked": 2}


def test_check_reports_a_changed_or_missing_file_and_never_skips(tmp_path):
    rec, d = build(tmp_path)
    (d / "P1.jsonl").write_bytes(b"row\nrow!")  # same size, one byte differs
    out = R.check(d / "RECEIPT.json")
    assert out["status"] == "MISMATCH" and out["problems"] == ["outputs: P1.jsonl differs from the receipt"]
    (d / "P1.jsonl").unlink()
    (d / "source.jsonl").write_bytes(b"changed corpus\n")
    out = R.check(d / "RECEIPT.json")
    assert out["status"] == "MISMATCH" and len(out["problems"]) == 2 and "missing" in out["problems"][0]


def test_two_builds_of_one_construction_are_the_same_and_any_difference_is_named(tmp_path):
    a, _ = build(tmp_path / "a")
    b, _ = build(tmp_path / "b")
    assert R.same_build(a, b) == []
    c, _ = build(tmp_path / "c", seed=2)
    assert R.same_build(a, c) == ["seeds", "outputs:P1.jsonl"]
    d = json.loads(json.dumps(a))
    d["toolkit"]["implementation"] = "f" * 64  # the toolkit's code changed, the outputs happen to agree
    assert R.same_build(a, d) == ["toolkit.implementation"]
    e = json.loads(json.dumps(a))
    e["tool"]["sha256"] = "e" * 64  # the builder script changed
    e["sources"][0]["sha256"] = "d" * 64
    assert R.same_build(a, e) == ["tool", "sources"]
    f = json.loads(json.dumps(a))
    f["outputs"].append({"path": "R1.jsonl", "sha256": "a" * 64, "bytes": 1})
    assert R.same_build(a, f) == ["outputs:R1.jsonl"]


def test_an_incomplete_receipt_is_refused(tmp_path):
    rec, _ = build(tmp_path)
    for key in R.REQUIRED:
        bad = {k: v for k, v in rec.items() if k != key}
        with pytest.raises(ValueError):
            R.validate(bad)
    for change in (
        {"outputs": []},
        {"sources": [{"path": "x"}]},
        {"config": {}},
        {"ordering": []},
        {"tool": {"name": "b"}},
        {"invocation": {"argv": []}},
        {"licences": [], "notes": ""},
        {"config": {"x": float("nan")}},
        {"schema": "other/1"},
    ):
        with pytest.raises(ValueError):
            R.validate({**rec, **change})
    R.validate({**rec, "licences": [], "notes": "synthetic rows made for a test: no licence applies"})


def test_the_implementation_digest_changes_with_the_code(tmp_path, monkeypatch):
    before = R.implementation()
    pkg = tmp_path / "stit"
    pkg.mkdir()
    (pkg / "receipt.py").write_text("x = 1\n")
    monkeypatch.setattr(R, "__file__", str(pkg / "receipt.py"))
    one = R.implementation()
    (pkg / "select.py").write_text("y = 2\n")
    assert len({before, one, R.implementation()}) == 3

===== FILE experiments/s1/build_dose.py =====
#!/usr/bin/env python3
"""Track S, dose pilot: training subsets of one new language at fixed unique hours, with a reader-disjoint evaluation
panel (CPU; selection by STIT's `stit.select`, pinned by PYTHONPATH = the canonical STIT's src).

Source rows: a JSONL with path / duration / transcript (IPA) per recording (the phoneme line's prepared manifest);
the reader id is the first field of the file name (Multilingual LibriSpeech layout). Output directory (new):
  eval.jsonl        N_EVAL sentences from held-out readers (2-14 s), each with a prompt from another utterance of
                    its reader; dev.jsonl: 24 more rows of the same readers (the trainer's donor dev set)
  R<h>.jsonl        random subsets of <h> unique hours: `readers(h)` readers, at most CAP_S seconds each
  P<h>.jsonl        coverage-selected subsets under the SAME readers, cap, duration limits and hours
  REPORT.json       hashes, counts, seconds, readers, and the coverage of every subset (phones, contexts, thin
                    phones): the CPU check of whether selection has headroom before any GPU run
  RECEIPT.json      the reproducibility receipt (STIT `stit.receipt`, schema stit.dataset-receipt/1): this script
                    and the toolkit by hash, the source by hash, every setting, the seed, the ordering rules, the
                    reader splits and exclusions, the selection objective, the exact command line, the hash of
                    every output. A build without a receipt does not exist: the first French subsets (12 December
                    2026) could not be rebuilt because none of this was recorded (docs/DATA_OUTCOMES.md).
                    Rebuilding with the same command and the same code must give the same receipt
                    (tests/test_build_dose_rebuild.py; `stit.receipt.same_build`).
Rules enforced here, not left to the caller: no evaluation reader or text in a training subset; rows longer than
the trainer's limit are removed before selection and counted; a reader with fewer than two rows is not used (a row
needs another row of its reader as a voice prompt); the subsets are nested for the random arm (R1 ⊂ R3 ⊂ R10) so
dose is not confounded with a different draw.
usage: build_dose.py SOURCE.jsonl PATH_SUBSTRING LANG OUT_DIR [--hours 1,3,10] [--seed 20261212]"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys

from stit import receipt as RCP
from stit import select as S

CAP_S, MIN_S, MAX_S, EVAL_MAX_S, N_EVAL, EVAL_READERS = 150.0, 2.0, 20.0, 14.0, 100, 16


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("substring"); ap.add_argument("lang"); ap.add_argument("out")
    ap.add_argument("--hours", default="1,3,10"); ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--source-name", default="", help="the corpus, for the licence record of the receipt")
    ap.add_argument("--licence", default="", help="its licence, for the receipt (the donor receipt of a training run is a separate file)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f"{a.out} exists", file=sys.stderr); return 6
    rows, missing = [], 0
    for x in open(a.source, encoding="utf-8"):
        if a.substring not in x:                               # fast pre-filter on the line; the PATH is what is tested
            continue
        r = json.loads(x)
        p = r["path"]
        if a.substring not in p:
            continue
        if not os.path.exists(p):
            missing += 1; continue
        name = os.path.splitext(os.path.basename(p))[0]
        rows.append({"id": name, "audio": p, "ipa": r["transcript"], "duration": float(r["duration"]), "speaker": name.split("_")[0]})
    by = {}
    for r in rows:
        by.setdefault(r["speaker"], []).append(r)
    rng = random.Random(a.seed)
    usable = lambda v: [r for r in v if MIN_S <= r["duration"] <= EVAL_MAX_S]  # noqa: E731
    readers = sorted(k for k, v in by.items() if len(usable(v)) >= 12)        # enough rows of usable length to serve either side
    rng.shuffle(readers)
    ev_readers, tr_readers = readers[:EVAL_READERS], readers[EVAL_READERS:]
    ev_pool = [r for k in ev_readers for r in by[k] if MIN_S <= r["duration"] <= EVAL_MAX_S]
    rng.shuffle(ev_pool)
    per = {}
    ev = []
    for r in ev_pool:                                                          # at most N_EVAL / readers + 2 per reader: no reader dominates
        if per.get(r["speaker"], 0) < N_EVAL // EVAL_READERS + 2 and len(ev) < N_EVAL + 24:
            ev.append(r); per[r["speaker"]] = per.get(r["speaker"], 0) + 1
    eval_rows, dev_rows = ev[:N_EVAL], ev[N_EVAL:N_EVAL + 24]
    n_dev = {}
    for r in dev_rows:
        n_dev[r["speaker"]] = n_dev.get(r["speaker"], 0) + 1
    dev_rows = [r for r in dev_rows if n_dev[r["speaker"]] >= 2]              # a row needs a prompt mate inside its own manifest
    exclude = {"speakers": ev_readers, "texts": [" ".join(r["ipa"].lower().split()) for r in ev]}
    hours = [float(h) for h in a.hours.split(",")]
    order = list(tr_readers)                                                   # one reader order: R1's readers are R3's first readers
    subsets, report = {}, {"schema": "upb-dose-build/1", "source": a.source, "source_sha256": sha(a.source), "language": a.lang, "seed": a.seed,
                           "rows_found": len(rows), "audio_missing": missing, "readers": len(by), "eval_readers": ev_readers, "training_readers_available": len(tr_readers),
                           "limits": {"cap_s_per_reader": CAP_S, "min_s": MIN_S, "max_s": MAX_S, "eval_max_s": EVAL_MAX_S}, "subsets": {}}
    for h in hours:
        n_readers = int(round(h * 3600 / CAP_S))
        if n_readers > len(order):
            report["subsets"][f"{h:g}h"] = {"status": "NOT_BUILT", "reason": f"needs {n_readers} readers, {len(order)} available"}; continue
        pool = [r for k in order[:n_readers] for r in by[k]]
        kw = dict(speaker_cap_s=CAP_S, exclude=exclude, min_s=MIN_S, max_s=MAX_S)
        # random arm: one draw PER READER (its own seed), so a reader's rows are the same at every dose and the
        # subsets are nested by construction; the coverage arm gets the random arm's actual seconds as its budget
        picked = []
        for k in order[:n_readers]:
            picked += S.random_matched(by[k], CAP_S, int(hashlib.sha256(f"{a.seed}:{k}".encode()).hexdigest(), 16) % (2 ** 31), **kw)["rows"]
        rnd = {"method": "random_per_reader", "rows": picked, "removed_before_selection": S.admissible(pool, exclude, MIN_S, MAX_S)[1], "pool_rows": len(pool),
               "coverage": S.describe(picked, S.admissible(pool, exclude, MIN_S, MAX_S)[0])}
        cov = S.greedy(pool, sum(r["duration"] for r in picked), weights="rare", **kw)
        for tag, sel in ((f"R{h:g}", rnd), (f"P{h:g}", cov)):
            subsets[tag] = sel["rows"]
            report["subsets"][tag] = {"method": sel["method"], "removed_before_selection": sel["removed_before_selection"], "pool_rows": sel["pool_rows"], "coverage": sel["coverage"]}
    built = [k for k in subsets]
    problems = []
    if len(eval_rows) != N_EVAL or len(dev_rows) < 12:
        problems.append(f"evaluation panel {len(eval_rows)} of {N_EVAL} rows, development set {len(dev_rows)} rows")
    if not built:
        problems.append("no training subset could be built at the requested hours")
    os.makedirs(a.out)

    def write(name, rs, split):
        """Rows as the trainer and the evaluator read them. NO prompt is written: both assign a row's voice prompt
        from another row of the same reader INSIDE the manifest they are given, so a subset is never exposed to
        recordings outside itself. A reader with a single row in a subset would lose it there: refused here."""
        per = {}
        for r in rs:
            per[r["speaker"]] = per.get(r["speaker"], 0) + 1
        lone = sorted(k for k, n in per.items() if n < 2)
        if lone:
            problems.append(f"{name}: readers with a single row (no prompt mate inside the subset): {lone[:5]}")
        out = [{"filename": f"{a.lang}__{r['id']}", "audio": r["audio"], "ipa": r["ipa"], "language": a.lang, "duration": r["duration"],
                "speaker": f"{a.lang}-{r['speaker']}", "split": split} for r in rs]
        p = os.path.join(a.out, name)
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
        return {"file": name, "rows": len(out), "seconds": round(sum(x["duration"] for x in out), 1), "speakers": len({x["speaker"] for x in out}), "sha256": sha(p)}

    report["files"] = [write("eval.jsonl", eval_rows, "eval"), write("dev.jsonl", dev_rows, "dev")] + [write(f"{k}.jsonl", v, "train") for k, v in subsets.items()]
    tr_ids = {r["id"] for v in subsets.values() for r in v}
    tr_spk = {r["speaker"] for v in subsets.values() for r in v}
    report["leakage_check"] = {"eval_rows_in_training": len(tr_ids & {r["id"] for r in ev}), "eval_readers_in_training": len(tr_spk & set(ev_readers)),
                               "eval_texts_in_training": len({" ".join(r["ipa"].lower().split()) for v in subsets.values() for r in v} & set(exclude["texts"]))}
    nested = {f"R{hours[i]:g} within R{hours[i + 1]:g}": None for i in range(len(hours) - 1)}
    for i in range(len(hours) - 1):
        a_, b_ = subsets.get(f"R{hours[i]:g}"), subsets.get(f"R{hours[i + 1]:g}")
        if a_ is not None and b_ is not None:
            nested[f"R{hours[i]:g} within R{hours[i + 1]:g}"] = round(len({r["id"] for r in a_} & {r["id"] for r in b_}) / max(len(a_), 1), 3)
    report["random_subsets_overlap"] = nested
    report["eval_texts"] = sorted(exclude["texts"])           # for tools that select from the same pool later
    report["selector"] = {"name": S.NAME, "version": S.VERSION, "schema": S.SCHEMA}      # which STIT selector made the subsets
    report["problems"] = problems
    report["status"] = "COMPLETE" if not any(report["leakage_check"].values()) and not problems else "FAILED"
    json.dump(report, open(os.path.join(a.out, "REPORT.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    here = os.path.abspath(__file__)
    try:
        commit = subprocess.run(["git", "-C", os.path.dirname(here), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    receipt = RCP.make(
        tool={"name": "experiments/s1/build_dose.py", "version": report["schema"], "sha256": sha(here), "repository_commit": commit},
        sources=[RCP.file_record(a.source)],
        config={"language": a.lang, "path_substring": a.substring, "hours": hours, "cap_s_per_reader": CAP_S, "min_s": MIN_S, "max_s": MAX_S, "eval_max_s": EVAL_MAX_S,
                "n_eval": N_EVAL, "eval_readers": EVAL_READERS, "dev_rows_requested": 24, "min_usable_rows_per_reader": 12,
                "coverage_arm": {"selector_call": "greedy", "weights": "rare", "budget": "the seconds of the random arm at the same hours"},
                "random_arm": {"selector_call": "random_matched", "per_reader": True}},
        seeds={"split_and_order": a.seed, "random_arm_per_reader": "sha256('<seed>:<reader>') mod 2**31"},
        ordering=["source rows in file order", "readers with at least 12 rows of usable length, sorted by id, then shuffled once with the seed",
                  "the first eval_readers of that order are the evaluation readers, the rest the training readers in that order",
                  "evaluation pool shuffled with the same generator after the reader shuffle", "a subset of h hours uses the first round(h * 3600 / cap) training readers",
                  "ties in the coverage selection: the selector's rule (gain, then id)"],
        splits={"eval_readers": ev_readers, "training_readers_in_order": order, "training_readers_per_subset": {k: sorted({r["speaker"] for r in v}) for k, v in subsets.items()}},
        exclusions={"speakers": ev_readers, "texts": "IPA of every evaluation and development candidate row, lower-cased, whitespace-normalised",
                    "texts_sha256": hashlib.sha256("\n".join(sorted(exclude["texts"])).encode()).hexdigest(), "rows_with_missing_audio": missing},
        objective={"random": "seeded draw per reader up to the cap", "coverage": "greedy phone and context coverage, rarity weights, speaker cap, duration limits",
                   "constraints": {"speaker_cap_s": CAP_S, "min_s": MIN_S, "max_s": MAX_S, "no_evaluation_reader_or_text": True}},
        outputs=[RCP.file_record(os.path.join(a.out, f["file"]), root=a.out, rows=True) for f in report["files"]] + [RCP.file_record(os.path.join(a.out, "REPORT.json"), root=a.out)],
        licences=[{"source": a.source_name, "licence": a.licence}] if a.source_name and a.licence else [],
        selector=S, notes="" if a.source_name and a.licence else "no licence given on the command line: the donor receipt of each training run carries it",
    )
    receipt["status"] = report["status"]
    RCP.write(os.path.join(a.out, "RECEIPT.json"), receipt)
    print(json.dumps({"status": report["status"], "files": report["files"], "leakage_check": report["leakage_check"], "overlap": nested,
                      "coverage": {k: {"phones": v["coverage"]["phones"]["covered"], "missing": len(v["coverage"]["phones"]["missing"]), "thin": len(v["coverage"]["phones"]["with_fewer_than_5"]),
                                       "contexts": v["coverage"]["contexts"]["covered"], "rows": v["coverage"]["rows"], "q50": v["coverage"]["duration_s"]["q50"]}
                                   for k, v in report["subsets"].items() if "coverage" in v}}, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main())

===== FILE tests/test_build_dose_rebuild.py =====
"""Deterministic rebuild of a dose build (experiments/s1/build_dose.py): the same command on the same source with
the same code gives the same files and the same receipt; a changed seed or source does not. Pure: the 'audio' files
are empty placeholders (the builder only checks that they exist). Needs a STIT with `stit.receipt` on the path."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

receipt = pytest.importorskip("stit.receipt", reason="needs STIT with stit.receipt (PYTHONPATH = its src)")
BUILD = Path(__file__).resolve().parents[1] / "experiments" / "s1" / "build_dose.py"
PH = ["pa", "ta", "ka", "ʃi", "ʒu", "ŋo", "ʁe", "sa", "mi", "nu", "lo", "be", "do", "fy"]


def source(tmp, n_readers=40, rows=16, salt=0):
    audio = tmp / "corpus_fr" / "audio"; audio.mkdir(parents=True)
    lines = []
    for r in range(n_readers):
        for i in range(rows):
            p = audio / f"{1000 + r}_{7}_{i:06d}.flac"; p.write_bytes(b"")
            ipa = " ".join(PH[(r * 7 + i * 3 + k * (1 + (r + i) % 5) + salt) % len(PH)] for k in range(6 + (i % 4)))
            lines.append(json.dumps({"path": str(p), "duration": 4.0 + ((r * 13 + i * 7) % 90) / 10.0, "transcript": ipa}, ensure_ascii=False))
    src = tmp / "source.jsonl"; src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return src


def build(src, out, *extra):
    r = subprocess.run([sys.executable, str(BUILD), str(src), "corpus_fr", "fr", str(out), "--hours", "0.1,0.2", *extra], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))


def test_the_same_command_rebuilds_the_same_subsets_and_the_same_receipt(tmp_path):
    src = source(tmp_path)
    a = build(src, tmp_path / "a", "--source-name", "synthetic", "--licence", "none (test rows)")
    b = build(src, tmp_path / "b", "--source-name", "synthetic", "--licence", "none (test rows)")
    names = sorted(f["path"] for f in a["outputs"])
    assert names == ["P0.1.jsonl", "P0.2.jsonl", "R0.1.jsonl", "R0.2.jsonl", "REPORT.json", "dev.jsonl", "eval.jsonl"], names
    assert receipt.same_build(a, b) == []
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n
    assert receipt.check(tmp_path / "a" / "RECEIPT.json")["status"] == "MATCH"
    assert a["status"] == "COMPLETE" and a["invocation"]["argv"][1:5] == [str(src), "corpus_fr", "fr", str(tmp_path / "a")]
    assert a["tool"]["name"] == "experiments/s1/build_dose.py" and len(a["tool"]["sha256"]) == 64
    assert a["config"]["hours"] == [0.1, 0.2] and a["seeds"]["split_and_order"] == 20261212
    assert len(a["splits"]["eval_readers"]) == 16 and not set(a["splits"]["eval_readers"]) & set(a["splits"]["training_readers_in_order"])
    assert a["licences"] == [{"source": "synthetic", "licence": "none (test rows)"}]


def test_another_seed_or_another_source_is_another_build_and_says_where(tmp_path):
    src = source(tmp_path)
    a = build(src, tmp_path / "a")
    c = build(src, tmp_path / "c", "--seed", "7")
    d = receipt.same_build(a, c)
    assert "seeds" in d and "splits" in d and any(x.startswith("outputs:") for x in d)
    other = source(tmp_path / "other", salt=3)
    e = receipt.same_build(a, build(other, tmp_path / "e"))
    assert "sources" in e and "seeds" not in e
    assert a["licences"] == [] and "no licence given" in a["notes"]            # stated, not silently empty


def test_a_changed_output_is_found_by_the_receipt(tmp_path):
    src = source(tmp_path)
    build(src, tmp_path / "a")
    p = tmp_path / "a" / "P0.1.jsonl"
    rows = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(rows[1:] + rows[:1]) + "\n", encoding="utf-8")        # the same rows in another order
    out = receipt.check(tmp_path / "a" / "RECEIPT.json")
    assert out["status"] == "MISMATCH" and out["problems"] == ["outputs: P0.1.jsonl differs from the receipt"]

===== DIFF selector version 4 -> 5 and tests (STIT) =====
diff --git a/src/stit/select.py b/src/stit/select.py
index ab5991a..5495ea3 100644
--- a/src/stit/select.py
+++ b/src/stit/select.py
@@ -49,7 +49,7 @@ from collections import Counter
 
 from . import phonetics
 
-NAME, VERSION, SCHEMA = "select", "4", "stit.selection/0"  # 4: exact ties, progress guard (2026-12-13)
+NAME, VERSION, SCHEMA = "select", "5", "stit.selection/0"  # 5: ties at relative precision (third review, 2026-12-13); 4: exact ties, progress guard
 
 
 PROFILE_KEYS = {
@@ -218,9 +218,11 @@ def greedy(
         return g * quality[i] / float(pool[i]["duration"])
 
     def bound(i: int) -> float:
-        """The row's (negated) gain, rounded to nine decimals: gains equal up to rounding noise become EQUAL, so the
-        heap's own order (gain, then id) decides ties exactly, for any number of tied rows."""
-        return round(-gain(i), 9)
+        """The row's (negated) gain at twelve SIGNIFICANT digits: gains equal up to rounding noise become EQUAL, so
+        the heap's own order (gain, then id) decides ties exactly, for any number of tied rows. The precision is
+        relative: a fixed number of decimals (version 4: nine) turned every gain under 5e-10 into zero and let a
+        zero-gain row with a smaller id win; a positive gain stays positive and ordered at any scale."""
+        return -float(f"{gain(i):.12g}")
 
     heap = [(bound(i), str(pool[i].get("id")), i) for i in range(len(pool))]
     heapq.heapify(heap)
diff --git a/tests/test_identity.py b/tests/test_identity.py
index 91910aa..289a6e4 100644
--- a/tests/test_identity.py
+++ b/tests/test_identity.py
@@ -285,3 +285,15 @@ def test_more_malformed_evidence_inputs():
         assert I.evidence({**good, "posterior": post}, ["q"]) is None
     with pytest.raises(TypeError):
         I.evidence(good, ["q"], I.PAIR, "k")  # a bare string for the negative symbols
+
+
+# --- third independent review of 2026-12-13 ---------------------------------------------------------------------------
+def test_case_the_threshold_is_finite_when_refusing_everything_would_score_best():
+    """The earlier test of the finite threshold deleted EVERY positive of the fit half and returned before the loop:
+    restoring `finite + [inf]` passed. Here one positive has weak evidence, one is a miss and the negatives score
+    high, so "refuse everything" (infinity: sensitivity 0, specificity 1) beats every finite threshold (0.5 and 0)."""
+    import math
+
+    t = I._threshold([0.1, None], [0.9, 0.9, 0.9])
+    assert t is not None and math.isfinite(t) and t == 0.1
+    assert I._threshold([None, None], [0.9]) is None  # no positive has evidence: nothing to fit
diff --git a/tests/test_select.py b/tests/test_select.py
index 214d7f7..d7a15bc 100644
--- a/tests/test_select.py
+++ b/tests/test_select.py
@@ -421,3 +421,30 @@ def test_case_repeats_are_counted_not_merely_deduplicated():
     assert [r["id"] for r in S.greedy(rows, 1.0, context=False, profile=prof)["rows"]] == ["b_double"]
     d = S.describe([{"id": "z", "ipa": "p", "duration": 0.0, "speaker": "s"}], [])
     assert d["largest_speaker_share"] is None  # no division by a zero total
+
+
+# --- third independent review of 2026-12-13 ---------------------------------------------------------------------------
+def test_case_a_very_small_positive_gain_still_beats_a_zero_gain():
+    """Version 4 rounded gains to nine DECIMALS: a gain under 5e-10 became zero and the zero-gain row with the smaller
+    id was selected instead."""
+    rows = [
+        {"id": "a", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 0.0},
+        {"id": "b", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 1e-9},
+    ]
+    assert [r["id"] for r in S.greedy(rows, 10.0, weights="uniform", context=False)["rows"]] == ["b"]
+
+
+def test_case_small_gains_keep_their_order_at_any_scale():
+    """Two rows whose gains differ by a third stay ordered when both are scaled down by quality (nine decimals made
+    them equal below about 1e-9 and the smaller id won)."""
+    for scale in (1.0, 1e-6, 1e-9, 1e-12, 1e-15):
+        rows = [
+            {"id": "a", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 0.75 * scale},
+            {"id": "b", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 1.0 * scale},
+        ]
+        assert [r["id"] for r in S.greedy(rows, 10.0, weights="uniform", context=False)["rows"]] == ["b"], scale
+
+
+def test_case_equal_gains_still_go_to_the_smaller_id_at_small_scale():
+    rows = [{"id": i, "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 3e-11} for i in ("c", "a", "b")]
+    assert [r["id"] for r in S.greedy(rows, 10.0, weights="uniform", context=False)["rows"]] == ["a"]

===== FILE src/stit/select.py =====
"""Objective-driven selection of speech rows under an audio-hour budget (stdlib only; EXPERIMENTAL).

One source corpus, different subsets for different objectives: an acquisition set that covers a language's phones
and contexts in few hours, a compact replay set, a matched random baseline to compare them with. This module only
SELECTS from labels and metadata (it reads no audio); whether a selected subset trains a better model is an
experiment, and "coverage selection helps" may be claimed only against the matched random baseline of
``random_matched`` (same budget, same speaker cap, same duration limits, same exclusions).

Rows: ``{"id", "ipa", "duration" (seconds), "speaker", ...}``; optional per-row ``"quality"`` in [0, 1] (alignment
confidence, recording quality: any calibrated score) multiplies the row's gain.

Objective (monotone submodular, so greedy selection is within 1 - 1/e of the best subset for the cardinality case;
with durations the greedy rule is gain per second):
    F(S) = sum over units u of  w(u) * log(1 + count_S(u))
units = phones (``stit.phonetics.segment``) and, with ``context=True``, ordered phone pairs inside the utterance.
``weights``: "uniform" (every unit 1), "rare" (inverse square root of the unit's corpus frequency: rare phones and
contexts first) or a dict unit -> weight (model weaknesses, regression risks, contrasts to protect: any unit named
there gets that weight, the others 1). The concave count means the tenth example of a phone is worth less than the
first: coverage first, then balance, never one speaker's favourite sentence repeated.

Profiles (``PROFILES``; a profile is a small dict of the settings below, not a quality score): the SAME corpus
gives different subsets for different objectives.
    breadth    log utility, rarity weights: as many phone and context types as possible (the first selector)
    depth      a target number of examples per context (5), then almost nothing: exposure, not variety
    balanced   targets for phones (20) and contexts (3), with distinct speakers counted inside each target
    rare_floor every phone gets a minimum exposure (20) before anything else counts; contexts weigh little
    retention  protect a given set of units (``protect``, REQUIRED with this profile: a model's validated contrasts,
               plain twins, past regressions): each gets ``target`` examples from distinct speakers; everything else
               weighs ``other_weight`` (0.05 by default)
Utility of a unit seen c times: "log" = log(1 + c); "target" = min(c, T) / T plus a small residual beyond T
(``residual``), so the T-th example is worth as much as the first and the next ones almost nothing. ``speaker_bonus``
adds, per unit, a gain for each NEW speaker up to ``speaker_target`` (diversity inside a target, not only over the
whole subset). Both stay monotone submodular, so the lazy greedy rule is unchanged.
None of this says a subset trains a model better: ``curves`` gives the CPU comparison (coverage at several
exposure thresholds and budgets, against the matched random baseline over seeds); the training comparison is the
consumer's experiment.

Constraints: total seconds <= budget; seconds per speaker <= ``speaker_cap_s``; duration limits; ``exclude``
(ids, speakers or normalised texts that belong to calibration or evaluation: they are removed BEFORE selection, and
the report counts them).
"""

from __future__ import annotations

import heapq
import math
import random
from collections import Counter

from . import phonetics

NAME, VERSION, SCHEMA = "select", "5", "stit.selection/0"  # 5: ties at relative precision (third review, 2026-12-13); 4: exact ties, progress guard


PROFILE_KEYS = {
    "utility",
    "target",
    "context_target",
    "residual",
    "weights",
    "context_weight",
    "speaker_bonus",
    "speaker_target",
    "protect",
    "other_weight",
}
PROFILES = {
    "breadth": {"utility": "log", "weights": "rare"},
    "depth": {"utility": "target", "target": 20, "context_target": 5, "weights": "uniform"},
    "balanced": {
        "utility": "target",
        "target": 20,
        "context_target": 3,
        "weights": "uniform",
        "speaker_bonus": 0.5,
        "speaker_target": 3,
    },
    "rare_floor": {"utility": "target", "target": 20, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
    "retention": {
        "utility": "target",
        "target": 10,
        "context_target": 10,
        "weights": "uniform",
        "speaker_bonus": 1.0,
        "speaker_target": 5,
        "other_weight": 0.05,
    },
}


def units_of(ipa: str, context: bool = True) -> list:
    """Coverage units of one utterance: its phones and, with ``context``, its ordered phone pairs (pure)."""
    ph = phonetics.segment(ipa)
    return ph + ([f"{a}+{b}" for a, b in zip(ph, ph[1:])] if context else [])


def _norm_text(row: dict) -> str:
    return " ".join(str(row.get("text") or row.get("ipa") or "").lower().split())


def admissible(rows: list, exclude: dict | None = None, min_s: float = 0.0, max_s: float = 1e9) -> tuple:
    """Rows that may be selected, and why the others were removed (pure).

    ``exclude`` = {"ids": [...], "speakers": [...], "texts": [...]}: held-out material never enters a training
    selection. A row without a positive duration or without labels is removed and counted."""
    ex = exclude or {}
    bad = set(ex) - {"ids", "speakers", "texts"}
    if bad:  # a misspelled key would silently exclude nothing
        raise ValueError(f"unknown exclude keys {sorted(bad)} (ids, speakers, texts)")
    if any(isinstance(v, str) or v is None for v in ex.values()):  # a bare string would be split into characters
        raise TypeError("exclude values must be collections (lists) of ids, speakers or texts")
    ids, spk = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ())))
    txt = {" ".join(str(t).lower().split()) for t in ex.get("texts", ())}  # the same normalisation as the rows'
    keep, why = [], Counter()
    for r in rows:
        d = float(r.get("duration") or 0.0)
        if d <= 0 or not str(r.get("ipa") or "").strip():
            why["no_duration_or_labels"] += 1
        elif not min_s <= d <= max_s:
            why["duration_limits"] += 1
        elif str(r.get("id")) in ids:
            why["excluded_id"] += 1
        elif str(r.get("speaker")) in spk:
            why["excluded_speaker"] += 1
        elif _norm_text(r) in txt:
            why["excluded_text"] += 1
        else:
            keep.append(r)
    return keep, dict(why)


def _weights(rows_units: list, weights) -> dict:
    freq = Counter(u for us in rows_units for u in set(us))
    if weights == "uniform":
        return {u: 1.0 for u in freq}
    if weights == "rare":
        return {u: 1.0 / math.sqrt(c) for u, c in freq.items()}
    if isinstance(weights, dict):
        return {u: float(weights.get(u, 1.0)) for u in freq}
    raise ValueError(f"unknown weights {weights!r}")


def greedy(
    rows: list,
    budget_s: float,
    speaker_cap_s: float | None = None,
    context: bool = True,
    weights="rare",
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
    profile: str | dict | None = None,
) -> dict:
    """Coverage selection: repeatedly take the row with the largest marginal gain per second that still fits (pure,
    deterministic: ties go to the smaller id). Lazy evaluation keeps it fast (gains only shrink).

    ``profile``: a name of ``PROFILES`` or a dict with any of utility, target, context_target, residual, weights,
    context_weight, speaker_bonus, speaker_target, protect, other_weight (see the module text). Without a profile
    the selector is the first one (log utility with ``weights``)."""
    prof = dict(PROFILES[profile]) if isinstance(profile, str) else dict(profile or {})
    unknown = set(prof) - PROFILE_KEYS
    if unknown:
        raise ValueError(f"unknown profile settings {sorted(unknown)}")
    weights = prof.get("weights", weights)
    pool, removed = admissible(rows, exclude, min_s, max_s)
    us = [units_of(r["ipa"], context) for r in pool]
    w = _weights(us, weights)
    if isinstance(prof.get("protect"), str):
        raise TypeError("protect must be a collection of units, not a string")
    protect = set(prof.get("protect") or ())
    if profile == "retention" and not protect:
        raise ValueError("the retention profile needs protect: pass {**PROFILES['retention'], 'protect': [...]}")
    if protect:  # a retention objective: the protected units carry the weight, the rest a little
        w = {u: (1.0 if u in protect else float(prof.get("other_weight", 0.05))) for u in w}
    cw = float(prof.get("context_weight", 1.0))
    if cw != 1.0:
        w = {u: (v * cw if "+" in u else v) for u, v in w.items()}
    utility, residual = prof.get("utility", "log"), float(prof.get("residual", 0.02))
    t_phone, t_ctx = prof.get("target", 5), prof.get("context_target", prof.get("target", 5))
    bonus, spk_target = float(prof.get("speaker_bonus", 0.0)), int(prof.get("speaker_target", 0))
    if utility not in ("log", "target"):
        raise ValueError(f"unknown utility {utility!r} (log, target)")
    targets = [x for t in (t_phone, t_ctx) for x in (t.values() if isinstance(t, dict) else [t])]
    ow = float(prof.get("other_weight", 0.05))
    if (
        any(not x >= 1 for x in targets)
        or spk_target < 0
        or any(not (math.isfinite(x) and x >= 0) for x in (residual, bonus, cw, ow))
    ):
        raise ValueError("targets must be >= 1; residual, speaker_bonus, context_weight, other_weight finite and >= 0")
    if "other_weight" in prof and not protect:
        raise ValueError("other_weight without protect: a retention profile needs the units to protect")
    quality = [1.0 if r.get("quality") is None else float(r["quality"]) for r in pool]
    if any(not (math.isfinite(q) and q >= 0) for q in quality):
        raise ValueError("a row's quality must be a finite number >= 0 (or absent)")
    us_counts = [sorted(Counter(u).items()) for u in us]  # (unit, occurrences in the row): repeats count as repeats
    cnt: Counter = Counter()
    per_spk: Counter = Counter()
    unit_spk: dict = {}

    def step(u: str, c: int) -> float:
        """Marginal utility of one more example of unit u seen c times."""
        if utility == "log":
            return math.log(2 + c) - math.log(1 + c)
        t = t_ctx if "+" in u else t_phone
        t = t.get(u, 1) if isinstance(t, dict) else t
        if c < t:
            return 1.0 / t
        return min(1.0 / t, residual * (math.log(2 + c - t) - math.log(1 + c - t)))  # never above the pre-target step

    def gain(i: int) -> float:
        sp = str(pool[i].get("speaker"))
        g = 0.0
        for u, n in us_counts[i]:  # the k-th repeat of a unit inside the row is worth the k-th step, not the first
            g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
            if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
                g += w[u] * bonus
        return g * quality[i] / float(pool[i]["duration"])

    def bound(i: int) -> float:
        """The row's (negated) gain at twelve SIGNIFICANT digits: gains equal up to rounding noise become EQUAL, so
        the heap's own order (gain, then id) decides ties exactly, for any number of tied rows. The precision is
        relative: a fixed number of decimals (version 4: nine) turned every gain under 5e-10 into zero and let a
        zero-gain row with a smaller id win; a positive gain stays positive and ordered at any scale."""
        return -float(f"{gain(i):.12g}")

    heap = [(bound(i), str(pool[i].get("id")), i) for i in range(len(pool))]
    heapq.heapify(heap)
    chosen, total = [], 0.0
    stale = (
        0  # consecutive requeues without a row chosen or dropped: a correct lazy greedy cannot exceed the heap's size
    )
    while heap:
        g, key, i = heapq.heappop(heap)
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            stale = 0
            continue  # does not fit: dropped for good (totals only grow)
        fresh = bound(i)
        if heap and (fresh, key) > (
            heap[0][0],
            heap[0][1],
        ):  # another row is now ahead (lower gain, or equal gain and larger id)
            heapq.heappush(heap, (fresh, key, i))
            stale += 1
            if stale > 2 * len(heap) + 10:
                raise RuntimeError("selection does not make progress (internal error): refusing to loop")
            continue
        stale = 0
        chosen.append(i)
        total += d
        per_spk[sp] += d
        cnt.update(us[i])
        if bonus:
            for u in set(us[i]):
                unit_spk.setdefault(u, set()).add(sp)
    sel = [pool[i] for i in chosen]
    return {
        "schema": SCHEMA,
        "method": "greedy_coverage",
        "selector": {"name": NAME, "version": VERSION},
        "settings": {
            "budget_s": budget_s,
            "speaker_cap_s": speaker_cap_s,
            "context": context,
            "weights": weights if isinstance(weights, str) else "custom",
            "min_s": min_s,
            "max_s": max_s,
            "profile": profile
            if isinstance(profile, str)
            else ({**prof, "protect": sorted(protect)} if prof else None),
        },
        "removed_before_selection": removed,
        "pool_rows": len(pool),
        "rows": sel,
        "coverage": describe(sel, pool, context),
    }


def random_matched(
    rows: list,
    budget_s: float,
    seed: int,
    speaker_cap_s: float | None = None,
    context: bool = True,
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """The baseline of every selection claim: a random order of the same admissible pool, filled under the same
    budget, speaker cap and duration limits (pure given the seed)."""
    pool, removed = admissible(rows, exclude, min_s, max_s)
    order = sorted(range(len(pool)), key=lambda i: str(pool[i].get("id")))
    random.Random(seed).shuffle(order)
    per_spk: Counter = Counter()
    sel, total = [], 0.0
    for i in order:
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            continue
        sel.append(pool[i])
        total += d
        per_spk[sp] += d
    return {
        "schema": SCHEMA,
        "method": "random_matched",
        "selector": {"name": NAME, "version": VERSION},
        "settings": {
            "budget_s": budget_s,
            "speaker_cap_s": speaker_cap_s,
            "context": context,
            "seed": seed,
            "min_s": min_s,
            "max_s": max_s,
        },
        "removed_before_selection": removed,
        "pool_rows": len(pool),
        "rows": sel,
        "coverage": describe(sel, pool, context),
    }


def _at_least(counts, ks) -> dict:
    return {str(k): sum(1 for c in counts.values() if c >= k) for k in ks}


def _token_share(sel_counts, pool_counts):
    """Share of the pool's context TOKENS whose context type is present in the subset: frequent contexts weigh by
    their frequency (a subset can cover many rare types and still miss little of what is actually spoken)."""
    total = sum(pool_counts.values())
    return round(sum(c for u, c in pool_counts.items() if u in sel_counts) / total, 4) if total else None


def describe(sel: list, pool: list, context: bool = True) -> dict:
    """What a subset covers of its pool: phones and contexts present, how thinly, speakers, durations, repeats
    (pure)."""

    def split(rows):
        ph, cx = Counter(), Counter()
        for r in rows:
            for u in units_of(r["ipa"], context):
                (cx if "+" in u else ph)[u] += 1
        return ph, cx

    ph_s, cx_s = split(sel)
    ph_p, cx_p = split(pool)
    dur = sorted(float(r["duration"]) for r in sel)
    spk = Counter(str(r.get("speaker")) for r in sel)
    spk_s = Counter()
    for r in sel:
        spk_s[str(r.get("speaker"))] += float(r["duration"])
    texts = Counter(_norm_text(r) for r in sel)
    q = (lambda p: dur[int(p * (len(dur) - 1))]) if dur else (lambda p: None)
    return {
        "rows": len(sel),
        "seconds": round(sum(dur), 3),
        "speakers": len(spk),
        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur and sum(dur) > 0 else None,
        "phones": {
            "in_pool": len(ph_p),
            "covered": len(ph_s),
            "missing": sorted(set(ph_p) - set(ph_s)),
            "with_fewer_than_5": sorted(u for u in ph_s if ph_s[u] < 5),
            "min_count": min(ph_s.values()) if ph_s else 0,
            "with_at_least": _at_least(ph_s, (5, 20, 50)),
            "tokens": sum(ph_s.values()),
        },
        # how many contexts are seen ONCE is not how many are learnable: the count of contexts with at least k
        # examples says how much of the coverage carries enough exposure
        "contexts": {
            "in_pool": len(cx_p),
            "covered": len(cx_s),
            "with_at_least": _at_least(cx_s, (2, 3, 5, 10)),
            "share_of_pool_tokens_covered": _token_share(cx_s, cx_p),
        }
        if context
        else None,
        "duration_s": {"q05": q(0.05), "q50": q(0.5), "q95": q(0.95)},
        "repeated_texts": sum(c - 1 for c in texts.values() if c > 1),
    }


def curves(
    rows: list,
    budgets_s: list,
    profiles=("breadth", "depth", "balanced", "rare_floor"),
    seeds=(1, 2, 3, 4, 5),
    speaker_cap_s: float | None = None,
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """CPU comparison of selection profiles with the matched random baseline at several audio budgets (pure).

    Per budget and method: phones and contexts present, contexts and phones by number of examples, the share of the
    pool's context tokens whose type is held, speakers and the median row. The random baseline is the mean over
    ``seeds`` with its minimum and maximum for the two headline counts. These are corpus statistics: whether a
    profile trains a model better is not answered here."""
    pool, _ = admissible(rows, exclude, min_s, max_s)
    out = {"schema": SCHEMA, "pool_rows": len(pool), "budgets_s": list(budgets_s), "methods": {}}
    kw = dict(speaker_cap_s=speaker_cap_s, exclude=exclude, min_s=min_s, max_s=max_s)

    def brief(d):
        return {
            "rows": d["rows"],
            "seconds": d["seconds"],
            "speakers": d["speakers"],
            "phones": d["phones"]["covered"],
            "phones_at_least": d["phones"]["with_at_least"],
            "contexts": d["contexts"]["covered"],
            "contexts_at_least": d["contexts"]["with_at_least"],
            "token_share": d["contexts"]["share_of_pool_tokens_covered"],
            "median_row_s": d["duration_s"]["q50"],
        }

    for b in budgets_s:
        rnd = [brief(random_matched(rows, b, s, **kw)["coverage"]) for s in seeds]
        mean = {}
        for k in ("rows", "seconds", "speakers", "phones", "contexts", "token_share", "median_row_s"):
            vals = [r[k] for r in rnd if r[k] is not None]  # an empty selection has no median
            mean[k] = round(sum(vals) / len(vals), 3) if vals else None
        for k in ("phones_at_least", "contexts_at_least"):
            mean[k] = {t: round(sum(r[k][t] for r in rnd) / len(rnd), 1) for t in rnd[0][k]}
        mean["contexts_min_max"] = [min(r["contexts"] for r in rnd), max(r["contexts"] for r in rnd)]
        mean["contexts_at_least_5_min_max"] = [
            min(r["contexts_at_least"]["5"] for r in rnd),
            max(r["contexts_at_least"]["5"] for r in rnd),
        ]
        out["methods"].setdefault("random", {})[str(b)] = mean
        for name in profiles:
            prof = name if isinstance(name, str) else name[1]
            label = name if isinstance(name, str) else name[0]
            out["methods"].setdefault(label, {})[str(b)] = brief(greedy(rows, b, profile=prof, **kw)["coverage"])
    return out


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker.