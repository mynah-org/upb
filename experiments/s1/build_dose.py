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
import sys

from stit import select as S

CAP_S, MIN_S, MAX_S, EVAL_MAX_S, N_EVAL, EVAL_READERS = 150.0, 2.0, 20.0, 14.0, 100, 16


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("substring"); ap.add_argument("lang"); ap.add_argument("out")
    ap.add_argument("--hours", default="1,3,10"); ap.add_argument("--seed", type=int, default=20261212)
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
    print(json.dumps({"status": report["status"], "files": report["files"], "leakage_check": report["leakage_check"], "overlap": nested,
                      "coverage": {k: {"phones": v["coverage"]["phones"]["covered"], "missing": len(v["coverage"]["phones"]["missing"]), "thin": len(v["coverage"]["phones"]["with_fewer_than_5"]),
                                       "contexts": v["coverage"]["contexts"]["covered"], "rows": v["coverage"]["rows"], "q50": v["coverage"]["duration_s"]["q50"]}
                                   for k, v in report["subsets"].items() if "coverage" in v}}, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main())
