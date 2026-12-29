#!/usr/bin/env python3
"""Trajectory dump for an EOS head refit: the PINNED evaluator runs unchanged with the head silenced (a threshold it
never reaches), and a forward hook on the head records, at every generation step, the state the head reads and the
logit it returns. A hook does not rename or replace the module, so the evaluator's state comparison is unaffected.

The evaluator calls the head in three places: its parity probe (two short generations), the optional parent-text
control, and the main loop. Only the main loop is wanted. Its calls are the LAST ones, in the order of
`eos_traces.jsonl`, so the hook log is cut from the end by the trace lengths, and every cut is verified: the logit
recorded by the hook, rounded as the evaluator rounds it, must equal the trace value at every frame (`split_log`).
One mismatch fails the whole dump.

Like an intervened run, a dump is never a standard readout (the head is silenced): the output directory must be new,
the marker `EOS_DUMP.json` is written before the evaluator starts, and its `results.json` is renamed.
Output: OUT/dump/NNNNN.npz (z: float32 [frames, d]; logit: float32 [frames]) and OUT/dump_index.jsonl (condition,
filename, seed, language, frames, file, plus what the evaluator recorded for the generation).
NOT YET RUN: written off the worker on 2026-12-11; needs a smoke and the parity check against a served readout
(validation/eos_dump_check.py: the served EOS trace must be a prefix of the dump's logits and the served rule replayed
on the dump must stop at the served frame). The audio itself is not compared: the codec decodes a whole latent
sequence at once, so a prefix of the decoded dump need not equal the decoded prefix sample by sample; what is exact
is the latent prefix, which the trace prefix and the unchanged random stream imply.
usage: eos_dump.py EVALUATOR.py [evaluator arguments: --out, --cpe-root, --pocket-root, --phoneme-root, --eos-threshold >= 1e6, exactly one --cfg, --seed and --lang-mode, ...]"""
from __future__ import annotations

import json
import os
import sys

MARKER = "EOS_DUMP.json"
SILENCED = 1e6


def split_log(logits: list[float], traces: list[list[float]], decimals: int = 3) -> list[tuple[int, int]]:
    """-> (start, end) slices of `logits` for each trace, taken from the END of the log in order. ValueError when the
    log is shorter than the traces or any recorded logit, rounded, differs from the trace."""
    need = sum(len(t) for t in traces)
    if need > len(logits):
        raise ValueError(f"the hook recorded {len(logits)} calls, the traces hold {need} frames")
    pos, out = len(logits) - need, []
    for n, t in enumerate(traces):
        seg = logits[pos:pos + len(t)]
        bad = next((i for i, (a, b) in enumerate(zip(seg, t)) if round(float(a), decimals) != round(float(b), decimals)), None)
        if bad is not None:
            raise ValueError(f"trace {n}: frame {bad} recorded {seg[bad]!r}, evaluator wrote {t[bad]!r}")
        out.append((pos, pos + len(t)))
        pos += len(t)
    return out


def _arg(argv, name):
    """Given exactly once, as two arguments (see intervene._arg)."""
    if any(a.startswith(name + "=") for a in argv) or argv.count(name) > 1:
        raise SystemExit(f"{name} must be given once, as `{name} VALUE`")
    if name not in argv or argv.index(name) + 1 >= len(argv):
        raise SystemExit(f"the evaluator arguments must include {name}")
    return argv[argv.index(name) + 1]


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    evaluator, rest = os.path.realpath(argv[0]), argv[1:]             # the evaluator resolves its own path before putting its directory on sys.path
    out = _arg(rest, "--out")
    if float(_arg(rest, "--eos-threshold")) < SILENCED:
        print(f"--eos-threshold must be >= {SILENCED:g} (head silenced)", file=sys.stderr)
        return 4
    if any(a.startswith(("--cfg=", "--seed=", "--lang-mode=")) for a in rest) or rest.count("--cfg") != 1 or rest.count("--seed") != 1 or rest.count("--lang-mode") != 1:
        print("a dump is made for exactly ONE guidance value, ONE seed and ONE language mode, all given explicitly (the evaluator's defaults are two guidance values and two seeds)", file=sys.stderr)
        return 4
    if "--base-text-control" in rest:
        print("--base-text-control is not supported in a dump (its generations carry no EOS trace)", file=sys.stderr)
        return 4
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    os.makedirs(out)
    with open(os.path.join(out, MARKER), "w", encoding="utf-8") as f:
        json.dump({"schema": "upb-eos-dump-marker/1", "arguments": rest}, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    # the evaluator's own import order (later inserts come first): its directory, --cpe-root, --phoneme-root, --pocket-root
    for p in (os.path.dirname(evaluator), _arg(rest, "--cpe-root"), _arg(rest, "--phoneme-root"), _arg(rest, "--pocket-root")):
        sys.path.insert(0, os.path.abspath(p))
    import numpy as np
    from hybrid.tts.phonemes import batch as serving
    zs, logits, hooked = [], [], []
    load = serving.PhonemeBatchTTS.load

    def load_hooked(*a, **k):
        tts = load(*a, **k)

        def hook(_module, inputs, output):
            z = inputs[0].detach().float().cpu().numpy()
            if z.ndim != 2 or z.shape[0] != 1 or output.numel() != 1:
                raise RuntimeError(f"unexpected EOS head call: input {z.shape}, output {tuple(output.shape)}")
            zs.append(z[0].astype("float32")); logits.append(float(output.detach().float().reshape(-1)[0]))
        tts.flow.out_eos.register_forward_hook(hook)
        hooked.append(1)
        return tts

    serving.PhonemeBatchTTS.load = staticmethod(load_hooked)      # called on the class by the evaluator; never bound to an instance
    import runpy
    sys.argv = [evaluator] + rest
    rc, crash = 0, None
    try:
        runpy.run_path(evaluator, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:                              # the output is quarantined below, then the error is re-raised
        rc, crash = 1, e
    res, status, n = os.path.join(out, "results.json"), "FAILED", 0
    detail = {"evaluator_rc": rc, "hooks": len(hooked), "calls": len(logits)}
    try:
        if rc == 0 and len(hooked) == 1 and os.path.exists(res):
            result = json.load(open(res, encoding="utf-8"))
            traces = [json.loads(x) for x in open(os.path.join(out, "eos_traces.jsonl"), encoding="utf-8") if x.strip()]
            recs = {(r["condition"], r["filename"], r["seed"]): r for r in result["records"]}
            if len(recs) != len(result["records"]) or len(traces) != len(recs):
                raise ValueError(f"{len(traces)} traces for {len(result['records'])} records")
            cuts = split_log(logits, [t["eos"] for t in traces])
            # call structure of the pinned evaluator: before the main loop only its parity probe runs (two generations of
            # at most 60 frames each); anything else means the hook saw calls this file does not understand
            detail["calls_before_main_loop"] = cuts[0][0] if cuts else len(logits)
            if not 2 <= detail["calls_before_main_loop"] <= 120:
                raise ValueError(f"{detail['calls_before_main_loop']} head calls before the main loop (expected the parity probe: 2 to 120)")
            os.makedirs(os.path.join(out, "dump"))
            with open(os.path.join(out, "dump_index.jsonl.tmp"), "w", encoding="utf-8") as f:
                for i, (t, (a, b)) in enumerate(zip(traces, cuts)):
                    r = recs[(t["condition"], t["filename"], t["seed"])]
                    if not r["hit_max_frames"] or r["frames"] != b - a:
                        raise ValueError(f"{t['filename']}: the head was not silenced to the frame cap (frames {r['frames']}, trace {b - a})")
                    name = f"dump/{i:05d}.npz"
                    np.savez(os.path.join(out, name), z=np.stack(zs[a:b]), logit=np.asarray(logits[a:b], dtype="float32"))
                    f.write(json.dumps({"condition": t["condition"], "filename": t["filename"], "seed": t["seed"], "language": r["language"], "speaker": r["speaker"],
                                        "ipa": r["ipa"], "frames": b - a, "file": name, "wav_file": r["wav_file"]}, ensure_ascii=False) + "\n")
                    n += 1
                f.flush(); os.fsync(f.fileno())
            os.replace(os.path.join(out, "dump_index.jsonl.tmp"), os.path.join(out, "dump_index.jsonl"))
            detail.update({"effective_config": result.get("effective_config"), "checkpoint": (result.get("contract") or {}).get("checkpoint")})
            status = "COMPLETE"
    except (ValueError, KeyError, OSError) as e:
        detail["error"] = str(e)
    if os.path.exists(res):
        os.replace(res, os.path.join(out, "evaluator_output.head_silenced.json"))
    with open(os.path.join(out, "eos_dump.json.tmp"), "w", encoding="utf-8") as f:
        json.dump({"schema": "upb-eos-dump/1", "status": status, "trajectories": n, **detail}, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(os.path.join(out, "eos_dump.json.tmp"), os.path.join(out, "eos_dump.json"))
    print(json.dumps({"status": status, "trajectories": n, **{k: detail[k] for k in ("evaluator_rc", "hooks", "calls")}, "error": detail.get("error")}))
    if crash is not None:
        raise crash
    return 0 if status == "COMPLETE" else (rc or 4)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
