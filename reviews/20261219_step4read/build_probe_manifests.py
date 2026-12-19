#!/usr/bin/env python3
"""Build probe-scoring manifests for generated AR500/ARFS0 wavs (dgx, CPU).
Joins the locked 60-row AR500 panel to ar_eval v2 rows (ipa_flags, source)
and points audio at the generated wav copies in /tmp/step4probe/.
Fail-closed: missing wav / panel-v2 mismatch / duplicate filename -> exit 2.
usage: build_probe_manifests.py PANEL AR_EVAL_V2 AR500_WAV_DIR ARFS0_WAV_DIR OUT_AR500 OUT_ARFS0
"""
import json, sys
from pathlib import Path

panel_p, eval_p, wav500, wav0, out500, out0 = map(Path, sys.argv[1:7])
panel = [json.loads(l) for l in open(panel_p)]
ev = {}
for l in open(eval_p):
    r = json.loads(l)
    if r["filename"] in ev:
        print("duplicate in ar_eval", r["filename"]); sys.exit(2)
    ev[r["filename"]] = r

def build(wavdir, outp):
    rows = []
    for pr in panel:
        fn = pr["filename"]
        v2 = ev.get(fn)
        if v2 is None:
            print("panel row absent from ar_eval v2:", fn); sys.exit(2)
        if v2["ipa"] != pr["ipa"]:
            print("ipa mismatch panel vs v2:", fn); sys.exit(2)
        wav = wavdir / f"upb_true_cfg2__{fn}__s11.wav"
        if not wav.exists():
            print("missing gen wav:", wav); sys.exit(2)
        rows.append({"filename": fn, "audio": str(wav), "ipa": v2["ipa"],
                     "ipa_flags": v2["ipa_flags"], "speaker": v2["speaker"],
                     "source": v2["source"], "language": "ar"})
    outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(outp, len(rows), "rows")

build(wav500, out500)
build(wav0, out0)
