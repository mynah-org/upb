#!/usr/bin/env python3
"""Anatomy of the generations that reach the frame cap, from files the standard readout already wrote (pure
reading, CPU): what the capped recordings are, and what the EOS logit did.

Per readout directory (run_acq_eval.sh output) and panel (kab, host, kabvoice, preserve):
  cap rate by language; EOS logit of capped vs stopped items (maximum, frame of the maximum relative to the expected
  length, value around the expected end); and a content class per capped item:
    kab (probe export: tail verdict of the neutral alignment + frame spans of every expected phone)
      INCOMPLETE          the last expected phones are not reached at the cap
      COMPLETE_THEN_TAIL  every expected phone is aligned and the last one ends well before the cap
    preserve (phone recogniser transcript against the reference)
      INCOMPLETE          transcript shorter than 0.8 x the reference
      EXTRA_SPEECH        transcript longer than 1.3 x the reference (repeated or invented content after the text)
      NON_SPEECH_TAIL     transcript length within 0.8 .. 1.3 x the reference (the rest of the 19 s is not phones)
  host / kabvoice: counted, not classified (no transcript in the readout).
The alignment is forced over the whole recording, so on a capped item the last phone's span can be stretched: the
tail length from spans is a lower bound of the non-content part. Classes are recogniser-based estimates.
usage: cap_anatomy.py OUT.json LABEL=EVAL_DIR [...]"""
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

THR = -1.0


def load_traces(path):
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            t = json.loads(line)
            out[(t["condition"], t["filename"], t["seed"])] = t["eos"]
    return out


def eos_stats(rec, eos):
    exp = rec["frames"] / rec["duration_ratio"] if rec.get("duration_ratio") else None
    m = max(eos); fm = eos.index(m)
    d = {"eos_max": m, "frame_of_max": fm}
    if exp:
        e = int(round(exp)); w = eos[max(0, e - 3): e + 8]
        d.update({"expected_frames": exp, "max_near_expected_end": max(w) if w else None, "frame_of_max_minus_expected": fm - exp})
    return d


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def panel(gen_dir):
    p = os.path.join(gen_dir, "results.json")
    if not os.path.exists(p):
        return None, {}
    return json.load(open(p, encoding="utf-8")).get("records") or [], load_traces(os.path.join(gen_dir, "eos_traces.jsonl"))


def kab_classes(eval_dir):
    files, spans = {}, {}
    p = os.path.join(eval_dir, "kab_tokens.jsonl")
    if not os.path.exists(p):
        return {}
    for line in open(p, encoding="utf-8"):
        d = json.loads(line)
        if d.get("role") == "reference":
            continue
        if d.get("rec") == "file":
            files[d["filename"]] = d
        elif d.get("rec") == "spans":
            spans[d["filename"]] = d
    out = {}
    for fn, f in files.items():
        tail = f.get("tail") or {}
        sp = spans.get(fn)
        end = max(v[1] for v in sp["spans"].values()) * sp.get("frame_s", 0.02) if sp and sp.get("spans") else None
        out[fn] = {"status": f.get("status"), "verdict": tail.get("verdict"), "expected_missing": tail.get("expected_missing"), "content_end_s": end, "duration_s": f.get("duration_s")}
    return out


def analyse(eval_dir):
    res = {}
    kc = kab_classes(eval_dir)
    rec_items = {}
    p = os.path.join(eval_dir, "preserve", "recognition.json")
    if os.path.exists(p):
        for it in json.load(open(p, encoding="utf-8")).get("items") or []:
            rec_items[(it["condition"], it["filename"], it["seed"])] = it
    for name, sub in (("kab", "kab"), ("host", "host"), ("kabvoice", "kabvoice"), ("preserve", os.path.join("preserve", "gen"))):
        recs, traces = panel(os.path.join(eval_dir, sub))
        if recs is None:
            continue
        by_lang = defaultdict(lambda: [0, 0])
        stats = {True: [], False: []}
        classes, tails, miss = Counter(), [], 0
        for r in recs:
            cap = bool(r.get("hit_max_frames"))
            by_lang[str(r.get("language"))][0] += cap; by_lang[str(r.get("language"))][1] += 1
            eos = traces.get((r["condition"], r["filename"], r["seed"]))
            if eos:
                stats[cap].append(eos_stats(r, eos))
            if not cap:
                continue
            if name == "kab":
                k = kc.get(r["filename"])
                if not k or k["status"] != "ok":
                    classes["NOT_SCORED:" + str(k and k["status"])] += 1
                elif k["verdict"] != "complete":
                    classes["INCOMPLETE"] += 1
                else:
                    classes["COMPLETE_THEN_TAIL"] += 1
                    if k["content_end_s"] is not None and k["duration_s"]:
                        tails.append(k["duration_s"] - k["content_end_s"])
            elif name == "preserve":
                it = rec_items.get((r["condition"], r["filename"], r["seed"]))
                if not it or not it.get("ref"):
                    miss += 1; classes["NOT_SCORED"] += 1
                else:
                    q = len(it.get("hyp") or []) / len(it["ref"])
                    classes["INCOMPLETE" if q < 0.8 else "EXTRA_SPEECH" if q > 1.3 else "NON_SPEECH_TAIL"] += 1
                    tails.append(q)
        summ = lambda xs: {"n": len(xs), "eos_max_median": med([x["eos_max"] for x in xs]),                                   # noqa: E731
                           "eos_max_near_expected_end_median": med([x.get("max_near_expected_end") for x in xs]),
                           "frame_of_max_minus_expected_median": med([x.get("frame_of_max_minus_expected") for x in xs]),
                           "share_eos_max_above_minus3": round(sum(x["eos_max"] > -3 for x in xs) / len(xs), 3) if xs else None}
        res[name] = {"n": len(recs), "caps": sum(v[0] for v in by_lang.values()), "by_language": {k: v for k, v in sorted(by_lang.items())},
                     "eos_capped": summ(stats[True]), "eos_stopped": summ(stats[False]), "classes_of_capped": dict(classes),
                     ("tail_seconds_after_last_phone_median_lower_bound" if name == "kab" else "transcript_to_reference_length_median"): med(tails)}
    return res


def main(argv):
    out, res = argv[0], {}
    for spec in argv[1:]:
        label, d = spec.split("=", 1)
        res[label] = analyse(d)
        for name, p in res[label].items():
            print(f"{label:24} {name:9} caps {p['caps']:3}/{p['n']:3}  classes {p['classes_of_capped']}  eos max capped {p['eos_capped']['eos_max_median']} stopped {p['eos_stopped']['eos_max_median']}"
                  f"  near-end capped {p['eos_capped']['eos_max_near_expected_end_median']} stopped {p['eos_stopped']['eos_max_near_expected_end_median']}  by lang {dict((k, v[0]) for k, v in p['by_language'].items() if v[0])}")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
