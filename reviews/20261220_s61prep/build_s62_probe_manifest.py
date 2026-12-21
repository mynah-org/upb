#!/usr/bin/env python3
"""Build a section-62 probe-scoring manifest from a generation dir.

usage: build_s62_probe_manifest.py POOL GEN_DIR OUT
Rows come from POOL (ar_heldout_all: carries ipa_flags + source,
which ar_probe_score.py requires), restricted to the items in
GEN_DIR/eval_manifest.jsonl in that order (150), audio pointed at
GEN_DIR/wav/upb_true_cfg2__<filename>__s11.wav (asserted present).
Fail-closed on count/order/ipa mismatches.
"""
import hashlib
import json
import sys
from pathlib import Path

pool_p, gen_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
gen_rows = [json.loads(l) for l in open(gen_dir / "eval_manifest.jsonl")]
assert len(gen_rows) == 150, len(gen_rows)
pool = {json.loads(l)["filename"]: json.loads(l) for l in open(pool_p)}
rows = []
for gr in gen_rows:
    fn = gr["filename"]
    assert fn in pool, fn
    pr = pool[fn]
    assert pr["ipa"] == gr["ipa"], f"ipa mismatch {fn}"
    wav = gen_dir / "wav" / ("upb_true_cfg2__" + fn + "__s11.wav")
    assert wav.exists(), wav
    rows.append({
        "filename": fn, "audio": str(wav), "ipa": pr["ipa"],
        "ipa_flags": pr["ipa_flags"], "language": pr.get("language", "ar"),
        "source": pr["source"], "speaker": pr["speaker"],
    })
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print(out, len(rows), hashlib.sha256(out.read_bytes()).hexdigest())
