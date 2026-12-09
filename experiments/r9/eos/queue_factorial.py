#!/usr/bin/env python3
"""Queue entry of the matched text x prompt x seed stopping experiment (EOS investigation, 2026-12-09).

Question: do the stopping failures of a parent follow the text, the voice prompt, the noise stream, or an
interaction? Every chosen item is both text and prompt donor; the same eight noise streams as the seed-variance
run; independent same-language and stable cross-language prompts as controls. Recorded per generation: EOS logit,
latents, conditioning state, attention masses per layer (see eos_factorial_gen.py). The stop rule and threshold
are those of the parent readouts: nothing is calibrated here. Descriptive; no model selection rests on it.
usage: queue_factorial.py NAME CHECKPOINT STEP SEEDRUN_DIR [SMOKE]"""
import json
import sys

name, ckpt, step, seedrun = sys.argv[1:5]
smoke = len(sys.argv) > 5
R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
seeds = " ".join(f"--seed {s}" for s in ((11,) if smoke else (11, 29, 3, 5, 7, 13, 17, 23)))
extra = " --per-language 4" if smoke else ""
print(json.dumps([{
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
}]))
