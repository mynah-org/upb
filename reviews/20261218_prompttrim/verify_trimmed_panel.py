#!/usr/bin/env python3
"""Simulate the pinned evaluator's pure row/prompt selection on trimmed panels.

Imports choose_rows/assign_prompts from the PINNED evaluator file on dgx
(no torch needed for those functions) and checks:
  * gen-route parameters (languages=8 panel langs, per-language 100000,
    duration 0-30) on panel_pvtrim94.jsonl choose exactly the preserve-94
    filenames, all admissible, prompt files exist, prompt != target;
  * preserve-route parameters (languages empty, per-language 12, 1.5-14 s)
    on panel_test8.jsonl (original) and on panel_test8_prompttrim.jsonl
    (trimmed 202) choose identical filename sets;
  * policy counts under the trimmed manifests.
Run on dgx via $STAGE/cpu.sh. Read-only.
"""
import importlib.util
import json
import os
import sys
from collections import Counter

EVAL = ("/home/gabriele/upb-runtime/pinned/"
        "eval_0e369e685f9c7307e12294c1d6da089375565402_"
        "upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
ROOT = "/home/gabriele/upb-runtime/staging-prompttrim"
ORIG = "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
LANGS8 = {"cs", "en", "hi", "it", "rw", "sw", "xh", "yo"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    spec = importlib.util.spec_from_file_location("pinned_eval", EVAL)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    orig = load(ORIG)
    trim202 = load(os.path.join(ROOT, "panel_test8_prompttrim.jsonl"))
    trim94 = load(os.path.join(ROOT, "panel_pvtrim94.jsonl"))

    out = {}
    # preserve-route selection on original vs trimmed202 -> identical filenames
    for name, rows in (("original202_preserve_params", orig),
                       ("trimmed202_preserve_params", trim202)):
        chosen = ev.choose_rows(rows, set(), 12, 1.5, 14.0)
        kept, skipped = ev.assign_prompts(chosen, pool=rows)
        out[name] = {"chosen": len(chosen), "admissible": len(kept),
                     "skipped": skipped,
                     "policies": dict(Counter(r["prompt_policy"] for r in kept)),
                     "filenames_sorted": sorted(r["filename"] for r in chosen)}
    assert out["original202_preserve_params"]["filenames_sorted"] == \
        out["trimmed202_preserve_params"]["filenames_sorted"], "preserve selection diverged"

    # gen-route selection on trimmed94 -> exactly the preserve-94 set
    chosen = ev.choose_rows(trim94, LANGS8, 100000, 0.0, 30.0)
    kept, skipped = ev.assign_prompts(chosen, pool=trim94)
    out["trimmed94_gen_params"] = {
        "chosen": len(chosen), "admissible": len(kept), "skipped": skipped,
        "policies": dict(Counter(r["prompt_policy"] for r in kept)),
        "filenames_sorted": sorted(r["filename"] for r in chosen)}
    assert out["trimmed94_gen_params"]["filenames_sorted"] == \
        out["original202_preserve_params"]["filenames_sorted"]

    # prompt files exist and differ from target for every kept row (gen route)
    for r in kept:
        assert os.path.exists(r["prompt_audio"]), r["filename"]
        assert os.path.realpath(r["prompt_audio"]) != os.path.realpath(r["audio"]), r["filename"]
    out["trimmed94_prompt_files_exist"] = len(kept)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
