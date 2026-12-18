#!/usr/bin/env python3
"""Build the BLOCKED SEQTRIM entry draft by token-replacing the SEQDEREPLAY
lambda=1 s11 template (reviews/20261215_research/SEQDEREPLAY_ENTRIES_20261217.json).

Only two kinds of change, by design:
  1. SEQDEREPLAY -> SEQTRIM everywhere (arm SEQTRIM-S11, ids ...-SEQTRIM11-*,
     output dirs under exp/nc1/SEQTRIM-S11*/).
  2. In the TRAIN entry only, three envs point at the PROPOSED trimmed-build
     outputs (which do NOT exist yet -- see REPORT.md blocker section):
       UPB_REPLAY_MANIFEST  -> .../exp/s1/seqrep_trim/replay_trim.jsonl
       UPB_DONOR_MANIFEST   -> .../exp/s1/estrim_dose/R1.jsonl
       UPB_DONOR_RECEIPT    -> .../exp/s1/estrim_dose/R1.receipt.json
     UPB_DONOR_DEV_MANIFEST keeps the untrimmed es_dose/dev.jsonl (frtrim
     precedent: its dev.jsonl rows point at original audio too).

Everything else (gate VELDIST8, flags, donor-share 0.25, seed 11, 500 steps,
--replay-languages en,it,hi,xh,yo,sw,cs,de, expects gen_de500/gen_es500/gen_pv,
timeouts, gpu_h, depends, status PENDING) is byte-identical to the template.
"""
import json
import sys

TEMPLATE = "reviews/20261215_research/SEQDEREPLAY_ENTRIES_20261217.json"
OUT = "reviews/20261218_trimprep/SEQTRIM_ENTRIES_DRAFT_BLOCKED.json"

SWAPS = [
    ("UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl",
     "UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/exp/s1/seqrep_trim/replay_trim.jsonl"),
    ("UPB_DONOR_MANIFEST=/home/gabriele/upb-runtime/exp/s1/es_dose/R1.jsonl",
     "UPB_DONOR_MANIFEST=/home/gabriele/upb-runtime/exp/s1/estrim_dose/R1.jsonl"),
    ("UPB_DONOR_RECEIPT=/home/gabriele/upb-runtime/exp/s1/es_dose/R1.receipt.json",
     "UPB_DONOR_RECEIPT=/home/gabriele/upb-runtime/exp/s1/estrim_dose/R1.receipt.json"),
]


def main():
    entries = json.load(open(TEMPLATE))
    out = []
    for e in entries:
        s = json.dumps(e, ensure_ascii=False)
        s = s.replace("SEQDEREPLAY", "SEQTRIM")
        e2 = json.loads(s)
        if e2["id"].endswith("-TRAIN"):
            for old, new in SWAPS:
                assert e2["command"].count(old) == 1, (old, e2["command"])
                e2["command"] = e2["command"].replace(old, new)
        out.append(e2)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {OUT}: {len(out)} entries")
    for e in out:
        print(e["id"])


if __name__ == "__main__":
    sys.exit(main())
