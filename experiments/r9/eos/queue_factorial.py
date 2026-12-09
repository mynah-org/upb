#!/usr/bin/env python3
"""Queue entry of the matched text x prompt x seed stopping experiment (EOS investigation, 2026-12-09).

Question: do the stopping failures of a parent follow the text, the voice prompt, the noise stream, or an
interaction? Every chosen item is both text and prompt donor; the same eight noise streams as the seed-variance
run; independent same-language and stable cross-language prompts as controls. Recorded per generation: EOS logit,
latents, conditioning state, attention masses per layer (see eos_factorial_gen.py). The stop rule and threshold
are those of the parent readouts: nothing is calibrated here. Descriptive; no model selection rests on it.
Progressive form (pre-registered 2026-12-09 before any factorial reading): `STAGES` gives three entries on one
stable directory. S1 = streams 11 and 29 (the stream where most items stop and the one where they cap) on the full
text x prompt design; S2 adds 5 and 23; S3 adds 3, 7, 13, 17 and completes the eight-stream factorial. Every stage
is balanced over texts and prompts; later stages reuse the earlier generations.
usage: queue_factorial.py NAME CHECKPOINT STEP SEEDRUN_DIR [SMOKE|STAGES]"""
import json
import sys

name, ckpt, step, seedrun = sys.argv[1:5]
mode = sys.argv[5] if len(sys.argv) > 5 else ""
smoke = mode == "SMOKE"
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
seeds = " ".join(f"--seed {s}" for s in ((11,) if smoke else (11, 29, 3, 5, 7, 13, 17, 23)))
extra = " --per-language 4" if smoke else ""
entry = [{
    "id": f"R9b-EOSFACT-{name}" + ("-SMOKE" if smoke else ""), "status": "PENDING",
    "command": (f"bash {R9}/eos/run_factorial.sh {{run_dir}} {ckpt} {seedrun} {R9}/panels/panel_test8.jsonl {seeds} "
                f"--cfg 2.0 --lang-mode true --unknown-language null --weights ema --expect-step {step}{extra}"),
    "depends": [], "pass_statuses": ["COMPLETE"], "fail_statuses": ["RECORDINGS_MISSING", "CONTRACT_VIOLATION"],
    "timeout_s": 1800 if smoke else 18000, "result_file": "{run_dir}/results.json",
    "preflight": (f"set -e; test -s {ckpt}; test -s {seedrun}/recognition_input.json; "
                  f"test \"$(sha256sum {R9}/r3/eval_upb_native.py | cut -c1-16)\" = 7b0f8a0815913ff5"),
    "hypothesis": __doc__.split("usage:")[0].strip(),
    "package": "eos/run_factorial.sh (pinned evaluator under a recording loop; parity-checked against the serving bridge)",
    "scientific_gate": "Descriptive: cap and continuation class by text, prompt and stream. Not a selection criterion.",
}]
if mode == "STAGES":
    out, base = [], entry[0]
    for tag, ss in (("S1", (11, 29)), ("S2", (11, 29, 5, 23)), ("S3", (11, 29, 5, 23, 3, 7, 13, 17))):
        e = dict(base)
        e["id"] = f"{base['id']}-{tag}"
        e["command"] = f"STABLE_ID={base['id']} " + base["command"].replace(seeds, " ".join(f"--seed {s}" for s in ss))
        e["timeout_s"] = 21600
        out.append(e)
    entry = out
print(json.dumps(entry))
