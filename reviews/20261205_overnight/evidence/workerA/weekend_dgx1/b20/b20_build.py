"""B20-on-A realignment data (CPU). Construction = regression/mk_realign.py (Track B5b, data/ta2_realign) with the B11 lineage:
Tamil rows = the Tamil rows of run/ta3/train.jsonl (B11's own training rows, copied from worker B with sha), replay = the first 2,300
data/mls23/train.jsonl rows in sha256(filename)[:8] order (identical rule), dev = first 60 Tamil rows of run/ta3/eval.jsonl + data/mls23/dev.jsonl.
Matched replay-only control (plan B20): equal row count and total seconds within 5 %: the same 2,300 replay rows + len(ta) further mls23
rows: the window of the remaining pool sorted by (duration, hash) whose seconds are closest to the Tamil rows (no row reused).
Preflight manifests: 16 train rows (8 ta + 8 replay; control: 16 replay) + 8 dev rows. Disjointness checks vs run/ta3_x/eval.jsonl.
Refuses to overwrite. usage: b20_build.py OUT_ROOT"""
import hashlib
import json
import os
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
F = S / "weekend/b20/from_B"


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def w(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    out = Path(sys.argv[1])
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    ta = [r for r in rd(F / "run_ta3/train.jsonl") if r["language"] == "ta"]
    tev = [r for r in rd(F / "run_ta3/eval.jsonl") if r["language"] == "ta"]
    allrep = sorted(rd(S / "data/mls23/train.jsonl"), key=lambda r: h(r["filename"]))
    rep, rest = allrep[:2300], allrep[2300:]
    # mls23 rows are long (shortest 3,447 of the remainder = 27.5 ks vs 20.8 ks of Tamil): add the corrected non-Tamil replay rows of
    # run/ta3 (B11's own replay, 1,407 rows, not in rep) to the control pool so equal rows can match seconds within 5 %
    seen = {r["filename"] for r in rep}
    rest = rest + [r for r in rd(F / "run_ta3/train.jsonl") if r["language"] != "ta" and r["filename"] not in seen]
    dev = tev[:60] + rd(S / "data/mls23/dev.jsonl")
    ta_s = sum(r["duration"] for r in ta)
    # equal rows, seconds closest to the Tamil arm: the window of len(ta) consecutive rows of the remaining pool sorted by
    # (duration, hash) whose total is closest to the Tamil seconds (deterministic)
    srt = sorted(rest, key=lambda r: (r["duration"], h(r["filename"])))
    n = len(ta)
    cur = sum(r["duration"] for r in srt[:n])
    best = (abs(cur - ta_s), 0)
    for k in range(1, len(srt) - n + 1):
        cur += srt[k + n - 1]["duration"] - srt[k - 1]["duration"]
        if abs(cur - ta_s) < best[0]:
            best = (abs(cur - ta_s), k)
    extra = srt[best[1]:best[1] + n]
    acc = sum(r["duration"] for r in extra)
    xe = rd(F / "run_ta3_x/eval.jsonl")
    xspk = {r["speaker"] for r in xe if r["language"] == "ta"}
    xfn = {r["filename"] for r in xe}
    train_ta, train_ctl = ta + rep, rep + extra
    audit = {"ta_rows": len(ta), "ta_seconds": round(ta_s, 1), "replay_rows": len(rep), "control_extra_rows": len(extra),
             "control_extra_seconds": round(acc, 1), "seconds_rel_diff": round((acc - ta_s) / ta_s, 4),
             "rows": {"ta_realign": len(train_ta), "replay_control": len(train_ctl)},
             "frames_total_rel_diff": round((sum(r["duration"] for r in train_ctl) - sum(r["duration"] for r in train_ta)) / sum(r["duration"] for r in train_ta), 4),
             "eval_ta3x_speaker_overlap_with_train": len({r["speaker"] for r in ta} & xspk),
             "eval_ta3x_file_overlap": len(({r["filename"] for r in train_ta + train_ctl}) & xfn),
             "dev_file_overlap_with_train": len({r["filename"] for r in dev} & {r["filename"] for r in train_ta + train_ctl}),
             "missing_audio": sum(not os.path.exists(r["audio"]) for r in train_ta + train_ctl + dev)}
    for name, tr in (("ta_realign", train_ta), ("replay_control", train_ctl)):
        w(out / name / "train.jsonl", tr)
        w(out / name / "dev.jsonl", dev)
        pf = (ta[:8] + rep[:8]) if name == "ta_realign" else rep[:16]
        w(out / f"{name}_preflight" / "train.jsonl", pf)
        w(out / f"{name}_preflight" / "dev.jsonl", tev[:4] + dev[60:64])
    (out / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit))
    print("B20_BUILD_DONE")


if __name__ == "__main__":
    main()
