#!/usr/bin/env python3
"""Plan and manifest of the inference-only noise intervention on stopping (EOS investigation, 2026-12-09).

Finding to test causally: within a noise stream, different items stop at the same frames ("stop opportunities").
A = a stream where most items stop (default 11), B = the stream where they cap (default 29), C = an unrelated
stream used as filler (default 97). `w` is the item's own stop frame in A, from the seed-variance run; the EOS
logit at frame w is computed from the latents sampled at frames < w, so the noise that can matter is before w.

id    condition                                   what it separates
9001  A, no operation                             identity (must equal real stream A)
9002  B, no operation                             identity (must equal real stream B)
9003  A until 40, then B                          switch at a controlled boundary (history from A)
9004  A until 80, then B
9005  B until 40, then A                          does A's opportunity survive a foreign history?
9006  B until 80, then A
9007  B until 120, then A
9008  A, frame w-1 from C                         direct effect: only the last draw before the stop is replaced
9009  A, frames w-6..w-2 from C                   history effect: the last draw is kept, the five before replaced
9010  A, frames w-6..w-1 from C                   both
9011  B, frames w-6..w-1 from A                   does A's block create a stop inside the hostile stream?
9012  B, frame w-1 from A                         same with the last draw only
9013  A delayed by 7 frames (C first)             does the opportunity move with the noise (w + 7)?
9014  A delayed by 15 frames (C first)
9015  A advanced by 7 frames                      (w - 7)
9016  A, A's frames w-6..w-1 copied to 24..29     eligibility: does the same block stop an unfinished text?
9017  C, no operation                             a third stream, as reference for "any other noise"

Items: capped-in-most-streams and never-capped items of the target language plus never-capped items of a control
language, each with its own panel prompt. usage: build_noise_plan.py SEEDRUN_DIR PANEL OUT_DIR [--a 11] [--b 29]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("seedrun", type=Path); ap.add_argument("panel", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--a", type=int, default=11); ap.add_argument("--b", type=int, default=29); ap.add_argument("--c", type=int, default=97)
ap.add_argument("--lang", default="yo"); ap.add_argument("--control-lang", default="en")
ap.add_argument("--n-high", type=int, default=6); ap.add_argument("--n-never", type=int, default=4); ap.add_argument("--n-control", type=int, default=4)
a = ap.parse_args()
A, B, C = a.a, a.b, a.c
records = json.loads((a.seedrun / "recognition_input.json").read_text())["records"]
frames, caps = defaultdict(dict), defaultdict(int)
for r in records:
    frames[r["filename"]][r["seed"]] = None if r["hit_max_frames"] else int(r["frames"])
    caps[(r["language"], r["filename"])] += bool(r["hit_max_frames"])
stops_in_a = lambda f: frames[f].get(A) is not None
high = sorted(f for (l, f), c in caps.items() if l == a.lang and c >= 6 and stops_in_a(f))[:a.n_high]
never = sorted(f for (l, f), c in caps.items() if l == a.lang and c == 0)[:a.n_never]
control = sorted(f for (l, f), c in caps.items() if l == a.control_lang and c == 0)[:a.n_control]
chosen = high + never + control
panel = {}
for line in a.panel.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        panel[r["filename"]] = r
op = lambda f, t, s, **k: {"from": f, "to": t, "source": s, **k}
END = 100000
cond = {
    9001: {"base": A, "ops": []}, 9002: {"base": B, "ops": []},
    9003: {"base": A, "ops": [op(40, END, B)]}, 9004: {"base": A, "ops": [op(80, END, B)]},
    9005: {"base": B, "ops": [op(40, END, A)]}, 9006: {"base": B, "ops": [op(80, END, A)]},
    9007: {"base": B, "ops": [op(120, END, A)]},
    9008: {"base": A, "ops": [op("w-1", "w", C)]}, 9009: {"base": A, "ops": [op("w-6", "w-1", C)]},
    9010: {"base": A, "ops": [op("w-6", "w", C)]},
    9011: {"base": B, "anchor_stream": A, "ops": [op("w-6", "w", A)]},
    9012: {"base": B, "anchor_stream": A, "ops": [op("w-1", "w", A)]},
    9013: {"base": C, "ops": [op(7, END, A, offset=-7)]}, 9014: {"base": C, "ops": [op(15, END, A, offset=-15)]},
    9015: {"base": A, "ops": [op(0, END, A, offset=7)]},
    9016: {"base": A, "ops": [op(24, 30, A, offset_to="w-6")]},
    9017: {"base": C, "ops": []},
}
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "manifest.jsonl").write_text("".join(json.dumps(panel[f], ensure_ascii=False) + "\n" for f in chosen), encoding="utf-8")
plan = {"streams": {"A": A, "B": B, "C": C}, "conditions": {str(k): v for k, v in cond.items()},
        "baseline": {f: {str(s): v for s, v in frames[f].items()} for f in chosen},
        "items": {"high": high, "never": never, "control": control}, "source_run": str(a.seedrun)}
(a.out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({"items": len(chosen), "high": len(high), "never": len(never), "control": len(control),
                  "conditions": len(cond), "seed_args": " ".join(f"--seed {s}" for s in [A, B] + sorted(cond))}))
