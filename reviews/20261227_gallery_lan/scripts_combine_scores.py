#!/usr/bin/env python3
"""Combine split ZIPA/Omni outputs into one scores.jsonl per row set.

scripts_score.py writes scores.jsonl per mode run (zipa run, then omni run
overwrites); zipa.jsonl/omni.jsonl persist in the outdir. This combiner
recomputes PER/validity from zipa.jsonl (same logic as scripts_score.py)
and joins Omni transcripts/CER/WER, writing OUT/scores_combined.jsonl.

usage: scripts_combine_scores.py POOL.jsonl SCOREDIR
Worker CPU only (run via $STAGE/cpu.sh).
"""
import json
import sys
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "upb-runtime/stit/8b9631f/src"))
BACKENDS = HOME / "stit-backends"


def main():
    pool_path, scoredir = Path(sys.argv[1]), Path(sys.argv[2])
    from stit import phonetics as P
    from stit.asrtext import wer_cer
    rows = [json.loads(l) for l in pool_path.open() if l.strip()]
    try:
        cells = json.loads((BACKENDS / "out/zipa_small_cells.json").read_text())["cells"]
        floor = {v["lang"]: v["per"] for v in cells.values() if v.get("feature") == "PER"}
    except Exception:
        floor = {}
    zipa = {}
    zp = scoredir / "zipa.jsonl"
    if zp.exists():
        for ln in zp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                zipa[r["item"]] = r
    omni = {}
    op = scoredir / "omni.jsonl"
    if op.exists():
        for ln in op.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                omni[r["item"]] = r
    out = scoredir / "scores_combined.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = {"id": r["id"], "language": r["language"]}
            h = zipa.get(r["id"]) or {}
            rec["recogniser"] = h.get("recogniser")
            rec["status"] = h.get("status")
            if h.get("status") == "MEASURED" and h.get("phones") is not None:
                pairs = P.align(P.segment(r["used_ipa"]), P.segment(h["phones"]))
                er = P.error_rates(pairs)
                fl = floor.get(r["language"])
                rec.update({
                    "recognised_ipa": h["phones"], "per": er.get("per"),
                    "per_valid": bool(fl is not None and fl <= 0.40),
                    "per_floor": fl,
                    "per_validity": ("VALID_FLOOR<=0.40" if (fl is not None and fl <= 0.40)
                                     else ("INVALID_FLOOR>0.40" if fl is not None else "NOT_VALIDATED_NO_FLOOR")),
                })
            o = omni.get(r["id"]) or {}
            if o:
                text = o.get("text") or ""
                ref = r.get("target_text") or r.get("text") or ""
                wer = cer = None
                if ref:
                    wer, cer = wer_cer(ref, text)
                rec.update({"asr_transcript": text, "asr_status": o.get("status"),
                            "wer_vs_target": wer, "cer_vs_target": cer,
                            "asr_validity": "UNCALIBRATED (no calibrate-asr for this panel)"})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("combined ->", out)


if __name__ == "__main__":
    main()
