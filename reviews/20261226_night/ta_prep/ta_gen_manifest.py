#!/usr/bin/env python3
"""Build a ta extractor donor manifest from a direct-eval generation dir.

usage: ta_gen_manifest.py EVAL_DIR PANEL_JSONL OUT_JSONL
Generated wavs are wav/upb_true_cfg2__<filename>__s<seed>.wav (eval_upb_native
convention). Panel rows are copied verbatim (text/ipa/speaker/gender/split)
with audio swapped to the generated wav. Writes OUT_JSONL.receipt.json;
exits 2 if fewer than 95% of panel rows matched a generated wav.
"""
import glob
import json
import os
import sys


def main():
    eval_dir, panel_p, out_p = sys.argv[1:4]
    panel = [json.loads(l) for l in open(panel_p) if l.strip()]
    rows, missing = [], []
    for r in panel:
        hits = sorted(glob.glob(os.path.join(
            eval_dir, "wav", "upb_true_cfg2__%s__*.wav" % r["filename"])))
        if len(hits) != 1:
            missing.append({"filename": r["filename"], "hits": len(hits)})
            continue
        nr = dict(r)
        nr["audio"] = hits[0]
        rows.append(nr)
    with open(out_p, "w") as fh:
        for nr in rows:
            fh.write(json.dumps(nr, ensure_ascii=False) + "\n")
    rec = {"eval_dir": eval_dir, "panel": panel_p, "n_panel": len(panel),
           "n_matched": len(rows), "missing": missing}
    with open(out_p + ".receipt.json", "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False)
    print("matched %d/%d" % (len(rows), len(panel)))
    return 0 if len(rows) >= 0.95 * len(panel) else 2


if __name__ == "__main__":
    sys.exit(main())
