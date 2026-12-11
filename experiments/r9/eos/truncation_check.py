#!/usr/bin/env python3
"""Does a lower stop threshold cut content? Two checks from files a standard readout writes (CPU, pure reading).

exact   EVAL_DIR T [T ...]   Kabyle panel of ONE served readout (threshold -1). Below the served threshold the
        trajectory is IDENTICAL to the served one up to the first frame whose EOS logit exceeds T (neither run has
        stopped before), so the stop frame at T is exact. Content end = last aligned frame of the last expected phone
        (probe export spans, 20 ms frames; generation frames are 80 ms). Per T, among served items whose tail verdict
        is `complete`: stops before the content end (truncation, exact), stops within 0.5 s after it, later, never.
paired  SERVED_EVAL CANDIDATE_EVAL   preservation panel generated twice (same items, seeds, prompts). The recognised
        phones are aligned to the reference (edit distance, deletions at the end preferred last): `trailing deletions`
        = reference phones at the END with no counterpart. An item is CUT when the candidate loses at least 2 more
        trailing reference phones than the served run. Also: paired phone error, caps, items whose served run was
        capped and now stops.
usage: truncation_check.py exact|paired ... OUT.json"""
import json
import os
import sys


def trailing_deletions(ref, hyp):
    """Reference phones at the end left unmatched by a minimum-edit alignment (ties: match as late as possible)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, tail = n, m, 0
    while i > 0:
        if j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            break                                       # the last reference phone that is matched or substituted
        if j > 0 and d[i][j] == d[i][j - 1] + 1:
            j -= 1
            continue
        tail += 1; i -= 1
    return tail


def exact(eval_dir, thresholds):
    traces = {}
    for line in open(os.path.join(eval_dir, "kab", "eos_traces.jsonl"), encoding="utf-8"):
        t = json.loads(line); traces[t["filename"]] = t["eos"]
    files, spans = {}, {}
    for line in open(os.path.join(eval_dir, "kab_tokens.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if d.get("role") == "reference":
            continue
        if d.get("rec") == "file":
            files[d["filename"]] = d
        elif d.get("rec") == "spans":
            spans[d["filename"]] = d
    out = {}
    for T in thresholds:
        o = {"items": 0, "truncated": 0, "within_0.5s": 0, "later": 0, "never": 0, "served_capped_now_stops": 0, "served_capped": 0}
        for fn, f in files.items():
            if (f.get("tail") or {}).get("verdict") != "complete" or fn not in spans or fn not in traces or not spans[fn].get("spans"):
                continue
            end_s = (max(v[1] for v in spans[fn]["spans"].values()) + 1) * spans[fn].get("frame_s", 0.02)
            eos = traces[fn]
            first = next((i for i, v in enumerate(eos) if v > T), None)
            capped = not any(v > -1.0 for v in eos)
            o["items"] += 1; o["served_capped"] += capped
            if first is None:
                o["never"] += 1
                continue
            stop_s = (first + 1) * 0.08
            o["served_capped_now_stops"] += capped
            o["truncated" if stop_s < end_s else "within_0.5s" if stop_s <= end_s + 0.5 else "later"] += 1
        out[str(T)] = o
    return out


def paired(served, cand):
    def items(d):
        r = json.load(open(os.path.join(d, "preserve", "recognition.json"), encoding="utf-8"))
        return {(i["filename"], i["seed"]): i for i in r["items"]}, set(r.get("valid_languages") or [])
    a, valid = items(served); b, _ = items(cand)
    o = {"items": 0, "cut": [], "served_capped": 0, "candidate_capped": 0, "served_capped_now_stops": 0, "per_delta_sum": 0.0, "by_language": {}}
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if not x.get("ref"):
            continue
        o["items"] += 1; o["served_capped"] += bool(x.get("hit_max_frames")); o["candidate_capped"] += bool(y.get("hit_max_frames"))
        o["served_capped_now_stops"] += bool(x.get("hit_max_frames")) and not y.get("hit_max_frames")
        tx, ty = trailing_deletions(x["ref"], x.get("hyp") or []), trailing_deletions(y["ref"], y.get("hyp") or [])
        o["per_delta_sum"] += (y["edits"] - x["edits"]) / len(x["ref"])
        L = o["by_language"].setdefault(x["language"], {"items": 0, "cut": 0, "calibrated": x["language"] in valid})
        L["items"] += 1
        if ty - tx >= 2:
            L["cut"] += 1; o["cut"].append({"item": list(k), "language": x["language"], "trailing_deletions": [tx, ty], "served_capped": bool(x.get("hit_max_frames"))})
    o["mean_per_delta"] = round(o.pop("per_delta_sum") / max(1, o["items"]), 4)
    return o


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[-1]
    res = exact(sys.argv[2], [float(x) for x in sys.argv[3:-1]]) if mode == "exact" else paired(sys.argv[2], sys.argv[3])
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if mode == "exact":
        for T, o in res.items():
            print(T, o)
    else:
        print({k: v for k, v in res.items() if k != "cut"}); print("cut items:", len(res["cut"]), res["cut"][:6])
