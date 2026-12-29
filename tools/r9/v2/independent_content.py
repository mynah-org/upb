#!/usr/bin/env python3
"""Independent CONTENT readout of an evaluation directory with the orthographic ASR backend already in STIT
(`examples/runners/omni_asr_runner.py`, Omnilingual ASR CTC v2 1B, CPU). The phone recognisers answer "which phones";
this answers "were the words said", with a model that shares nothing with the XLS-R teacher of the SSL-aligned runs.

Reference per item (recorded per language in the output, never mixed silently):
  text          the panel row has the requested text (English only in this panel): CER / WER against it
  asr_of_real   no text exists for the row: CER against the SAME model's transcript of the real recording of the
                same sentence. This contains the recogniser's own errors twice; it is a paired, relative measure
                between systems on identical items, not an absolute intelligibility, and is labelled as such.
Per language the real recordings' mean ASR confidence is reported, and for `text` languages the CER of the real
recordings against their text (the floor). No language is declared valid here: `stit calibrate-asr` needs text and
faulted copies; until then every cell is UNCALIBRATED and only paired differences between arms are read.

usage: independent_content.py EVAL_DIR OUT_DIR [PANEL.jsonl]"""
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
ST = Path(os.environ.get("STIT_DIR", HOME / "stit-integration"))
sys.path.insert(0, str(ST / "src"))
from stit.asrtext import wer_cer  # noqa: E402

R9 = HOME / "fable-upb-staging/regression/upb_native_r9"
ev, out = Path(sys.argv[1]), Path(sys.argv[2])
panel = Path(sys.argv[3]) if len(sys.argv) > 3 else R9 / "panels/panel_test8.jsonl"
out.mkdir(parents=True, exist_ok=True)
OMNI = HOME / "frankenstein-lab/omni_v2"


def asr(manifest: Path, dest: Path, system: str) -> dict:
    cmd = [str(HOME / "fable-upb-staging/cpu.sh"), "examples/runners/omni_asr_runner.py", "--manifest", str(manifest),
           "--weights", str(OMNI / "omni1b_v2.safetensors"), "--tokens", str(OMNI / "omni_v2_tokens.txt"),
           "--code-dir", str(HOME / "upb-remote-evacuation-20261129/upb-remote"), "--name", "omni-ctc-v2-1b",
           "--precision", "bf16", "--threads", "6", "--batch-size", "1", "--item-field", "item", "--system", system,
           "--root", "/", "--cache", str(R9 / "summaries/independent/omni1b_cache.jsonl"), "--out", str(dest)]
    with open(str(dest) + ".log", "a") as log:
        subprocess.run(cmd, cwd=ST, stdout=log, stderr=log, check=True)
    return {json.loads(l)["item"]: json.loads(l) for l in dest.read_text(encoding="utf-8").splitlines() if l.strip()}


rows = {}
for line in panel.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    audio = r["audio"] if r["audio"].endswith(".wav") else os.path.join(r["audio"], r["filename"] + ".wav")
    rows[r["filename"]] = {"item": r["filename"], "audio": audio, "language": r["language"], "text": r.get("text")}
real_dir = R9 / "summaries/independent"
real_dir.mkdir(parents=True, exist_ok=True)
real_manifest = real_dir / f"asr_real_{panel.stem}.manifest.jsonl"
real_manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
real = asr(real_manifest, real_dir / f"asr_real_{panel.stem}.jsonl", "real")

records = json.load(open(ev / "recognition_input.json"))["records"]
gen = []
for x in records:
    if x["filename"] in rows:
        gen.append({"item": f"{x['condition']}|{x['filename']}|{x['seed']}", "audio": x["file"], "condition": x["condition"],
                    "filename": x["filename"], "language": x["language"], "hit_max_frames": bool(x.get("hit_max_frames"))})
gen_manifest = out / "asr_gen.manifest.jsonl"
gen_manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gen), encoding="utf-8")
hyp = asr(gen_manifest, out / "asr_gen.jsonl", ev.name)

cells, items = defaultdict(lambda: {"cer": [], "wer": [], "empty": 0, "n": 0, "no_reference": 0}), []
for g in gen:
    row, h, rr = rows[g["filename"]], hyp.get(g["item"]) or {}, real.get(g["filename"]) or {}
    kind = "text" if row["text"] else "asr_of_real"
    ref = row["text"] if row["text"] else rr.get("text")
    c = cells[(g["condition"], g["language"], kind)]
    c["n"] += 1
    if not ref:
        c["no_reference"] += 1
        continue
    text = h.get("text") or ""
    c["empty"] += not text.strip()
    w, ch = wer_cer(ref, text)
    if ch is None:
        c["no_reference"] += 1
        continue
    c["wer"].append(w if w is not None else 1.0); c["cer"].append(ch)
    items.append({"item": g["item"], "language": g["language"], "condition": g["condition"], "reference": kind,
                  "cer": ch, "wer": w, "hit_max_frames": g["hit_max_frames"]})
floor = defaultdict(lambda: {"conf": [], "cer": []})
for name, row in rows.items():
    rr = real.get(name) or {}
    if rr.get("mean_confidence") is not None:
        floor[row["language"]]["conf"].append(rr["mean_confidence"])
    if row["text"] and rr.get("text") is not None:
        floor[row["language"]]["cer"].append(wer_cer(row["text"], rr["text"])[1] or 0.0)
mean = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
result = {
    "schema": "r9-independent-content/1", "status": "COMPLETE", "eval_dir": str(ev), "backend": "omni-ctc-v2-1b (CPU, bf16)",
    "calibration": "UNCALIBRATED: paired differences between systems on identical items only",
    "real_speech": {l: {"mean_confidence": mean(v["conf"]), "cer_vs_text": mean(v["cer"]), "n": len(v["conf"])} for l, v in sorted(floor.items())},
    "by_condition_language": {f"{c}|{l}": {"reference": k, "n": v["n"], "scored": len(v["cer"]), "mean_cer": mean(v["cer"]),
                                           "mean_wer": mean(v["wer"]), "empty": v["empty"], "no_reference": v["no_reference"]}
                              for (c, l, k), v in sorted(cells.items())},
}
(out / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
(out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
for k, v in result["by_condition_language"].items():
    print(k, v["reference"], v["n"], v["mean_cer"], v["empty"])
print("real", json.dumps(result["real_speech"], ensure_ascii=False))
