#!/usr/bin/env python3
"""Gallery27 scoring pass (worker CPU via $STAGE/cpu.sh).

Reuses the repo pipelines (patterns after experiments/r9/v2/independent_per.py
and independent_content.py, STIT pin 8b9631f):
- ZIPA (anyspeech zipa-small-crctc-500k, ONNX) phoneme output -> recognised
  IPA + PER via stit.phonetics (both sides segmented by STIT). Validity from
  the ZIPA real-speech PER floors (~/stit-backends/out/zipa_small_cells.json,
  valid iff floor <= 0.40), recorded per row. Languages without a floor
  (e.g. ar) are marked NOT_VALIDATED_NO_FLOOR.
- Omnilingual ASR CTC v2 1B (omni_asr_runner at the pinned STIT tree) ->
  transcript + CER/WER vs target_text via stit.asrtext. UNCALIBRATED: no
  calibrate-asr run for these languages/conditions (as in
  independent_content.py); transcripts are evidence, scores are relative.

usage: scripts_score.py POOL.jsonl OUTDIR [zipa|omni|both]
POOL rows: id, language, used_ipa, target_text/text, generated_wav (worker path).
Writes OUTDIR/scores.jsonl (one record per row, merged fields present).
"""
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
STIT_SRC = HOME / "upb-runtime/stit/8b9631f/src"
STIT_ROOT = HOME / "upb-runtime/stit/8b9631f"
BACKENDS = HOME / "stit-backends"
CPU_SH = HOME / "fable-upb-staging/cpu.sh"
sys.path.insert(0, str(STIT_SRC))


def run_zipa(rows, outdir):
    from stit import phonetics as P
    man = outdir / "zipa_items.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"item": r["id"], "audio": r["generated_wav"],
                                "ipa": r["used_ipa"], "language": r["language"],
                                "condition": "gallery27"}, ensure_ascii=False) + "\n")
    snap = sorted((BACKENDS / "hf/models--anyspeech--zipa-small-crctc-500k/snapshots").iterdir())[0]
    rec = outdir / "zipa.jsonl"
    subprocess.run([str(BACKENDS / "zipa-venv/bin/python"), str(BACKENDS / "zipa_onnx_runner.py"),
                    "--manifest", str(man), "--model", str(snap / "model.onnx"),
                    "--tokens", str(snap / "tokens.txt"), "--name", "zipa-small-crctc-500k",
                    "--system", "generated", "--threads", "6", "--out", str(rec)],
                   check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    try:
        cells = json.loads((BACKENDS / "out/zipa_small_cells.json").read_text())["cells"]
        floor = {v["lang"]: v["per"] for v in cells.values() if v.get("feature") == "PER"}
    except Exception:
        floor = {}
    hyp = {}
    for ln in rec.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            hyp[r["item"]] = r
    out = {}
    for r in rows:
        h = hyp.get(r["id"]) or {}
        rec_out = {"recogniser": h.get("recogniser"), "status": h.get("status")}
        if h.get("status") == "MEASURED" and h.get("phones") is not None:
            pairs = P.align(P.segment(r["used_ipa"]), P.segment(h["phones"]))
            er = P.error_rates(pairs)
            fl = floor.get(r["language"])
            rec_out.update({
                "recognised_ipa": h["phones"],
                "per": er.get("per"),
                "per_valid": bool(fl is not None and fl <= 0.40),
                "per_floor": fl,
                "per_validity": ("VALID_FLOOR<=0.40" if (fl is not None and fl <= 0.40)
                                 else ("INVALID_FLOOR>0.40" if fl is not None else "NOT_VALIDATED_NO_FLOOR")),
            })
        out[r["id"]] = rec_out
    return out


def run_omni(rows, outdir):
    from stit.asrtext import wer_cer
    man = outdir / "omni_items.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"item": r["id"], "audio": r["generated_wav"],
                                "language": r["language"]}, ensure_ascii=False) + "\n")
    dest = outdir / "omni.jsonl"
    OMNI = HOME / "frankenstein-lab/omni_v2"
    cache = outdir / "omni_cache.jsonl"
    cmd = [str(CPU_SH), "examples/runners/omni_asr_runner.py", "--manifest", str(man),
           "--weights", str(OMNI / "omni1b_v2.safetensors"), "--tokens", str(OMNI / "omni_v2_tokens.txt"),
           "--code-dir", str(HOME / "upb-remote-evacuation-20261129/upb-remote"),
           "--name", "omni-ctc-v2-1b", "--precision", "bf16", "--threads", "6",
           "--batch-size", "1", "--item-field", "item", "--system", "generated",
           "--root", "/", "--cache", str(cache), "--out", str(dest)]
    with open(str(dest) + ".log", "a") as log:
        subprocess.run(cmd, cwd=str(STIT_ROOT), stdout=log, stderr=log, check=True)
    hyp = {}
    for ln in dest.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            hyp[r["item"]] = r
    out = {}
    for r in rows:
        h = hyp.get(r["id"]) or {}
        text = h.get("text") or ""
        ref = r.get("target_text") or r.get("text") or ""
        wer = cer = None
        if ref:
            w, c = wer_cer(ref, text)
            wer, cer = w, c
        out[r["id"]] = {"asr_transcript": text, "asr_status": h.get("status"),
                       "wer_vs_target": wer, "cer_vs_target": cer,
                       "asr_validity": "UNCALIBRATED (no calibrate-asr for this panel)"}
    return out


def main():
    pool_path, outdir_s = Path(sys.argv[1]), Path(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "both"
    outdir_s.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in pool_path.open() if l.strip()]
    merged = defaultdict(dict)
    if mode in ("zipa", "both"):
        for k, v in run_zipa(rows, outdir_s).items():
            merged[k].update(v)
    if mode in ("omni", "both"):
        for k, v in run_omni(rows, outdir_s).items():
            merged[k].update(v)
    with (outdir_s / "scores.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            rec = {"id": r["id"], "language": r["language"]}
            rec.update(merged.get(r["id"], {}))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("scores written:", len(rows), "->", outdir_s / "scores.jsonl")


if __name__ == "__main__":
    main()
