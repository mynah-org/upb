#!/usr/bin/env python3
"""Build neon_nextcycle BUNDLE.md: PROMPT.md + inlined sanitised sources.

Usage: python3 build_bundle.py   (run from repo root or anywhere; paths absolute internally except sources resolved from repo root found by walking up for AGENTS.md)
Refuses bundle > 150000 bytes (headless reviewer truncation limit, NFR-15).
"""
import re
import sys
from pathlib import Path

LIMIT = 150_000
HERE = Path(__file__).resolve().parent


def repo_root() -> Path:
    for p in [HERE, *HERE.parents]:
        if (p / "AGENTS.md").exists() and (p / "reviews" / "20261226_night" / "NIGHT_NOTES.md").exists():
            return p
    raise SystemExit("repo root not found")


def clean(s: str) -> str:
    s = re.sub(r"/Users/[A-Za-z]+", "~", s)
    s = re.sub(r"/home/[a-z]+", "~", s)
    s = re.sub(r"\b192\.168\.\d+\.\d+\b", "10.0.0.X", s)
    s = re.sub(r"(?i)gabriele\w*|mastrapasqua", "owner", s)
    return s


def main():
    root = repo_root()
    night = root / "reviews" / "20261226_night"
    prompt = clean((HERE / "PROMPT.md").read_text())
    sources = []
    # FILE 1: full night notes (measured facts)
    sources.append(("FILE 1 reviews/20261226_night/NIGHT_NOTES.md (full)",
                    clean((night / "NIGHT_NOTES.md").read_text())))
    # FILE 2: ka_paired_bootstrap.py docstring/gates, lines 1-74 only
    ka_lines = (night / "ka_paired_bootstrap.py").read_text().splitlines(keepends=True)[:74]
    sources.append(("FILE 2 reviews/20261226_night/ka_paired_bootstrap.py lines 1-74 (docstring + gates)",
                    clean("".join(ka_lines))))
    # FILE 3: PLAST readout aggregation contract
    sources.append(("FILE 3 reviews/20261226_night/plast_readout_table.py (full)",
                    clean((night / "plast_readout_table.py").read_text())))
    # FILE 4: Tamil joint probe plan (gates/screen claim boundaries)
    sources.append(("FILE 4 reviews/20261226_night/ta_prep/TA_JOINT_PROBE_PLAN.md (full)",
                    clean((night / "ta_prep" / "TA_JOINT_PROBE_PLAN.md").read_text())))

    out = [prompt]
    names = []
    for label, text in sources:
        names.append(label)
        out.append(f"\n\n===== {label} =====\n{text}")
    out.append("\n\n===== END OF INPUT. Files inlined above, in order: "
               + "; ".join(names)
               + f" ({len(names)} files) =====\n"
               "First line of your answer: state whether you can see this END OF INPUT marker and the file count.\n")
    text = "".join(out)
    nbytes = len(text.encode())
    if nbytes > LIMIT:
        raise SystemExit(f"bundle {nbytes} bytes > {LIMIT}: split it")
    dest = HERE / "BUNDLE.md"
    dest.write_text(text)
    print(dest, nbytes, "bytes", len(names), "files")


if __name__ == "__main__":
    main()
