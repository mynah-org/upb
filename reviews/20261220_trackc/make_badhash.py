#!/usr/bin/env python3
"""Create a donor capture whose tokens_hash belongs to the HOST pair.

Runs on a worker via cpu.sh (numpy in venv). argv: SRC_DONOR_NPZ
HOST_NPZ OUT_NPZ. Copies donor arrays, transplants the host capture's
tokens_hash. Fail-closed: refuses if tokens_hash key absent in either.
"""
import sys

import numpy as np

src, host, outp = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(src)
h = np.load(host)
if "tokens_hash" not in d or "tokens_hash" not in h:
    raise SystemExit(f"tokens_hash missing: src={list(d.files)} host={list(h.files)}")
arrays = {k: d[k] for k in d.files}
arrays["tokens_hash"] = h["tokens_hash"]
np.savez(outp, **arrays)
print(f"wrote {outp}: donor arrays from {src}, tokens_hash from {host}")
print("donor hash:", str(d["tokens_hash"])[:80])
print("transplanted host hash:", str(h["tokens_hash"])[:80])
