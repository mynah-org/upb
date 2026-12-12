#!/usr/bin/env python3
"""Compare the audio two generations produced for the same rows (by wav file name).
usage: compare_audio.py NEW_GEN_DIR OLD_GEN_DIR OUT.json [--require-identical]
Reports per file: byte identity (sha256), and when the bytes differ the frame counts and the largest sample
difference. Status COMPLETE when every file of NEW exists in OLD and (with --require-identical) is byte-identical;
without the flag the comparison is a measurement and the status only says the comparison could be made."""
import hashlib
import json
import os
import sys

import numpy as np
import soundfile as sf


def main(a):
    strict = "--require-identical" in a
    a = [x for x in a if x != "--require-identical"]
    new, old, out = a
    recs = json.load(open(f"{new}/results.json"))["records"]
    rows, ident, missing, worst = [], 0, 0, 0.0
    for r in recs:
        f = r["wav_file"]; pn, po = os.path.join(new, f), os.path.join(old, f)
        if not os.path.exists(po):
            missing += 1; rows.append({"file": f, "old": "missing"}); continue
        hn, ho = (hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (pn, po))
        row = {"file": f, "identical": hn == ho}
        if hn == ho:
            ident += 1
        else:
            x, _ = sf.read(pn, dtype="int16"); y, _ = sf.read(po, dtype="int16")
            row["frames"] = [len(x), len(y)]
            n = min(len(x), len(y))
            row["max_abs_sample_difference"] = int(np.abs(x[:n].astype(np.int32) - y[:n].astype(np.int32)).max()) if n else None
            worst = max(worst, row["max_abs_sample_difference"] or 0)
        rows.append(row)
    ok = missing == 0 and len(recs) > 0 and (ident == len(recs) or not strict)
    rep = {"status": "COMPLETE" if ok else "FAILED", "files": len(recs), "byte_identical": ident, "missing_in_old": missing, "largest_sample_difference": worst, "rows": rows}
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("status", "files", "byte_identical", "missing_in_old", "largest_sample_difference")}))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
