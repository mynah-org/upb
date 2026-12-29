#!/usr/bin/env python3
"""Parity of a head-silenced trajectory dump (eos_dump.py) with a SERVED generation of the same rows, seed and
guidance: for every recording of the served run, the dump's logits must (a) reproduce the served EOS trace over its
whole length (rounded as the evaluator rounds) and (b) give, through eos_replay.stop_frame at the served threshold
and countdown, exactly the served number of frames and cap flag. This is the proof that replaying a rule on a dump
predicts what free running with that rule does. numpy only.
usage: eos_dump_check.py SERVED_DIR DUMP_DIR OUT.json     exit 0 / 4"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import eos_replay as er  # noqa: E402


def compare(served: dict, traces: dict, index: list[dict], logits_of, threshold: float, countdown: int, max_frames: int, states_of=None) -> dict:
    """`served`: key -> record; `traces`: key -> served trace; `index`: dump index rows; `logits_of(row)` -> list;
    `states_of(row)` -> (rows, columns, all finite) of the saved head inputs, checked against the logits when given."""
    dump = {(r["condition"], r["filename"], r["seed"]): r for r in index}
    problems, n = [], 0
    if len(dump) != len(index):
        problems.append(f"the dump index repeats a record ({len(index)} rows, {len(dump)} keys)")
    extra = sorted(set(dump) - set(served))
    if extra:
        problems.append(f"{len(extra)} dump records the served run does not hold, e.g. {extra[0][1]}")
    for k, rec in served.items():
        if k not in dump:
            problems.append(f"{k[1]}: not in the dump"); continue
        lg = [float(x) for x in logits_of(dump[k])]
        if states_of is not None:
            rows, cols, finite = states_of(dump[k])
            if rows != len(lg) or cols < 1 or not finite or dump[k].get("frames") != len(lg):
                problems.append(f"{k[1]}: saved head inputs {rows} x {cols} (finite {finite}) for {len(lg)} logits"); continue
        tr = traces.get(k)
        if tr is None or len(tr) > len(lg) or any(round(a, 3) != round(b, 3) for a, b in zip(lg, tr)):
            problems.append(f"{k[1]}: the served trace is not a prefix of the dump"); continue
        frames, fired, _ = er.stop_frame(lg[:max_frames], threshold, countdown)
        if frames != rec["frames"] or fired == rec["hit_max_frames"]:
            problems.append(f"{k[1]}: replay stops at {frames} (fired {fired}), served {rec['frames']} (cap {rec['hit_max_frames']})"); continue
        n += 1
    stopped = sum(not r["hit_max_frames"] for r in served.values())
    if served and not stopped:
        problems.append("no served recording stopped before the frame cap: the replay of a real stop was not exercised")
    return {"schema": "upb-eos-dump-parity/1", "status": "COMPLETE" if served and not problems else "FAILED", "served_records": len(served), "matching": n,
            "served_stopped_before_cap": stopped, "problems": problems[:20]}


def main(argv):
    import numpy as np
    sd, dd, out = argv[:3]
    res = json.load(open(os.path.join(sd, "results.json"), encoding="utf-8"))
    if res.get("status") != "COMPLETE":
        print(f"the served run is {res.get('status')}", file=sys.stderr); return 4
    key = lambda r: (r["condition"], r["filename"], r["seed"])                 # noqa: E731
    served = {key(r): r for r in res["records"]}
    if len(served) != len(res["records"]):
        print("the served run repeats a record", file=sys.stderr); return 4
    traces = {key(t): t["eos"] for t in map(json.loads, open(os.path.join(sd, "eos_traces.jsonl"), encoding="utf-8"))}
    index = [json.loads(x) for x in open(os.path.join(dd, "dump_index.jsonl"), encoding="utf-8") if x.strip()]
    eff = res["effective_config"]

    def states(r):
        z = np.load(os.path.join(dd, r["file"]))["z"]
        return (z.shape[0], z.shape[1] if z.ndim == 2 else 0, bool(np.isfinite(z).all()))
    body = compare(served, traces, index, lambda r: np.load(os.path.join(dd, r["file"]))["logit"].tolist(), float(eff["eos_threshold"]), int(eff["eos_countdown"]), int(eff["max_frames"]),
                   states_of=states)
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    print(json.dumps(body, ensure_ascii=False))
    return 0 if body["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
