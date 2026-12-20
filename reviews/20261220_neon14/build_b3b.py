#!/usr/bin/env python3
"""Build §59 B3b entries (2000-step natural) from the B1 entries by string
transformation: token SEQSTEP5B1AR->SEQSTEP5B3AR, ids DGX->DGX2, donor
enriched slice -> natural R1 manifest + R1 receipt, --steps/--save-every
1000->2000, gens checkpoint_001000.pt->checkpoint_002000.pt.
Usage: build_b3b.py B1_ENTRIES.json OUT.json"""
import json
import sys

src, outp = sys.argv[1], sys.argv[2]
items = json.load(open(src))
assert isinstance(items, list) and len(items) == 13, len(items)
out = []
for e in items:
    s = json.dumps(e).replace("SEQSTEP5B1AR", "SEQSTEP5B3AR")
    s = s.replace("SA-E1-DGX-SEQSTEP5B3AR", "SA-E1-DGX2-SEQSTEP5B3AR")
    e = json.loads(s)
    if "TRAIN" in e["id"]:
        c = e["command"]
        assert "--steps 1000" in c and "--save-every 1000" in c
        c = c.replace("--steps 1000", "--steps 2000").replace(
            "--save-every 1000", "--save-every 2000")
        c = c.replace("staging-step4/a2/donor_a2_enriched.jsonl",
                      "staging-step4/ar_donor/R1.jsonl")
        c = c.replace("staging-step4/a2/R1a2.receipt.json",
                      "staging-step4/ar_donor/R1.receipt.json")
        assert "donor_a2_enriched" not in c and "R1a2" not in c
        e["command"] = c
        e["gpu_h"] = 2.4
    if "-GEN" in e["id"]:
        assert "checkpoint_001000.pt" in e["command"]
        e["command"] = e["command"].replace("checkpoint_001000.pt",
                                            "checkpoint_002000.pt")
    e["status"] = "PENDING"
    out.append(e)
json.dump(out, open(outp, "w"), indent=1)
print("B3b", len(out), out[0]["id"])
