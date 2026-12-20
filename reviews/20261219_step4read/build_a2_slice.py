#!/usr/bin/env python3
"""§58 Arm A2 q-enriched donor slice (CPU build, no GPU).
From step-4 donor R1 (10,074 rows): build equal-size enriched manifest
  q-rows (ipa contains 'q'): sampled with replacement to 6,000
  k-no-q rows: 2,074 deterministic
  ʕ/ħ rows without q: 2,000 deterministic
Seed 20261219; deterministic quotas from manifest-order strides where
replacement not needed. Receipt records counts + row sha256.
usage: build_a2_slice.py R1_JSONL OUT_JSONL OUT_RECEIPT.json"""
import hashlib
import json
import random
import sys
from pathlib import Path

src, outp, recp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
rng = random.Random(20261219)
q_rows = [r for r in rows if "q" in r.get("ipa", "")]
k_rows = [r for r in rows if "q" not in r.get("ipa", "") and "k" in r.get("ipa", "")]
h_rows = [r for r in rows if "q" not in r.get("ipa", "") and ("ʕ" in r.get("ipa", "") or "ħ" in r.get("ipa", ""))]
sel = []
sel += [q_rows[rng.randrange(len(q_rows))] for _ in range(6000)]
sel += k_rows[:: max(1, len(k_rows) // 2074)][:2074]
sel += h_rows[:: max(1, len(h_rows) // 2000)][:2000]
rng.shuffle(sel)
outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sel) + "\n")
rec = {"schema": "upb-a2-donor/1", "source": str(src), "n_source": len(rows),
       "quotas": {"q_rows_available": len(q_rows), "k_no_q_available": len(k_rows), "h_no_q_available": len(h_rows),
                  "q_sampled_with_replacement": 6000, "k_stride": len(sel[6000:8074]), "h_stride": len(sel[8074:])},
       "n_out": len(sel), "seed": 20261219,
       "out_sha256": hashlib.sha256(outp.read_bytes()).hexdigest()}
recp.write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec, indent=1))
