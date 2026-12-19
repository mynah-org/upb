#!/usr/bin/env python3
"""Unicode-safe driver for the PT nasal calibration chain (run on worker via cpu.sh).

All nasal symbols are defined once here (verified by codepoint in the pure tests) so no shell
ever carries combining characters:
  atilde: U+0250 U+0303  vs  U+0250
  utilde: U+0169 (NFC segment) vs u; posterior symbols are BOTH vocab forms of nasal-u,
          U+0169 and u+U+0303 (the recogniser vocab carries the same symbol in both encodings).

usage (worker, via $UPB_STAGE/cpu.sh, script copied to the night2/ptnasal scratch dir):
  run_pt.py count OUT.json POOL.jsonl [...]
  run_pt.py export PANEL OUT [--condition C] [--role R] [--model-name N] [--summary-out S]
  run_pt.py calibrate OUT NAME CELL PANEL EXTRACT        CELL in {atilde, utilde}
  run_pt.py bootstrap EXTRACT PANEL OUT CELL [--cal CAL.json]
  run_pt.py apply OUT CAL.json CELL arm=file [arm=file ...]
identity_calib.py is the deployed copy at ~/upb/experiments/r9/next/identity_calib.py.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path.home()
IDENTITY_CALIB = HOME / "upb/experiments/r9/next/identity_calib.py"
STIT_SRC = str(HOME / "upb-runtime/stit/8b9631f/src")

A_TILDE = "ɐ̃"
A = "ɐ"
U_TILDE_SEG = "ũ"          # NFC U+0169, the segmented form
U_TILDE_NFD = "ũ"          # u + U+0303, the other vocab id
U = "u"

CELLS = {
    "atilde": {"pos_syms": [A_TILDE], "neg_syms": [A], "pos_tok": A_TILDE, "neg_tok": A},
    "utilde": {"pos_syms": [U_TILDE_SEG, U_TILDE_NFD], "neg_syms": [U],
               "pos_tok": U_TILDE_SEG, "neg_tok": U},
}
PAIR_SPEC = f"{A_TILDE}:{A},{U_TILDE_SEG}:{U}"


def run(argv):
    print("+", " ".join(argv), flush=True)
    r = subprocess.run([sys.executable] + argv)
    return r.returncode


def cmd_count(args):
    return run([str(HERE / "count_pt.py"), args[0]] + args[1:] + ["--stit-src", STIT_SRC])


def cmd_export(args):
    # export PANEL OUT [--condition C] [--role R] [--model-name N] [--summary-out S]
    argv = [str(HERE / "pt_nasal_export.py"), args[0], args[1], "--pairs", PAIR_SPEC,
            "--stit-src", STIT_SRC]
    argv += args[2:]
    return run(argv)


def cmd_calibrate(args):
    out, name, cell, panel, extract = args[:5]
    c = CELLS[cell]
    return run([str(IDENTITY_CALIB), "calibrate", out, name,
                ",".join(c["pos_syms"]), ",".join(c["neg_syms"]),
                c["pos_tok"], c["neg_tok"], panel, extract, "--one-vs-rest"])


def cmd_bootstrap(args):
    # bootstrap EXTRACT PANEL OUT CELL [--cal CAL]
    extract, panel, out, cell = args[:4]
    c = CELLS[cell]
    argv = [str(HERE / "bootstrap_ci.py"), extract, panel, out, c["pos_tok"], c["neg_tok"],
            "--pos-syms", ",".join(c["pos_syms"])]
    argv += args[4:]
    return run(argv)


def cmd_apply(args):
    out, cal, cell, specs = args[0], args[1], args[2], args[3:]
    c = CELLS[cell]
    segs = f"{c['pos_tok']},{c['neg_tok']}"
    return run([str(IDENTITY_CALIB), "apply", out, cal, segs] + specs + ["--one-vs-rest"])


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    fn = {"count": cmd_count, "export": cmd_export, "calibrate": cmd_calibrate,
          "bootstrap": cmd_bootstrap, "apply": cmd_apply}[argv[1]]
    return fn(argv[2:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
