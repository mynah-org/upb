#!/usr/bin/env python3
"""Build D3b context-expanded PT replay manifest (worker CPU via cpu.sh).

usage: build_d3b_manifest.py OUTDIR
Source: recipe_eu PT train_ipa_stress.jsonl (933 rows, CV17 lineage).
Selects 196 rows speaker-balanced (round-robin over two-number speaker
keys), eval-disjoint (PT11 eval + step-4 PT panel filenames/speakers),
converts to replay schema, trims via staging-trim3/build_trim_manifests.py
(pad 0.15, same rule as existing slice), assembles final replay manifest
(PV/DE/ES rows verbatim from replay_pvdeespt_trim.jsonl + new PT slice),
writes receipt with seconds/speaker/rate asserts. Fail-closed throughout.
Originals never modified; all outputs are new files under OUTDIR.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path("/home/gabriele/frankenstein-lab/phon/recipe_eu/data/pt/train_ipa_stress.jsonl")
TRIMTOOL = "/home/gabriele/upb-runtime/staging-trim3/build_trim_manifests.py"
REPLAY = Path("/home/gabriele/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl")
PT11_EVAL = Path("/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl")
STEP4_PT = Path("/tmp/step4read/files/step4_pt.json")
TARGET_ROWS, TARGET_SECONDS = 196, 2853.5
SEED = 20261221


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stem_of(path):
    return Path(path).stem


def speaker2(stem):
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else stem


src_rows = [json.loads(l) for l in open(SRC)]
assert len(src_rows) == 933, len(src_rows)

eval_files, eval_speakers = set(), set()
for l in open(PT11_EVAL):
    r = json.loads(l)
    fn = r.get("filename") or stem_of(r.get("audio", ""))
    eval_files.add(fn.replace("pt__", ""))
    eval_files.add(stem_of(fn))
    sp = r.get("speaker") or ""
    eval_speakers.add(sp)
    eval_speakers.add(sp.replace("pt-", ""))
s4 = json.load(open(STEP4_PT))
for it in s4["items"]:
    eval_files.add(it["filename"].replace("pt__", "").rsplit("__", 1)[0]
                   if "__" in it["filename"] else it["filename"])

cands = []
for r in src_rows:
    stem = stem_of(r["path"])
    if stem in eval_files or speaker2(stem) in eval_speakers:
        continue
    cands.append(r)
assert cands, "no candidates after eval exclusion"

by_spk = {}
for r in cands:
    by_spk.setdefault(speaker2(stem_of(r["path"])), []).append(r)
for v in by_spk.values():
    v.sort(key=lambda r: stem_of(r["path"]))

selected, idx = [], 0
spks = sorted(by_spk)
while len(selected) < TARGET_ROWS:
    progressed = False
    for sp in spks:
        if idx < len(by_spk[sp]):
            selected.append(by_spk[sp][idx])
            progressed = True
            if len(selected) >= TARGET_ROWS:
                break
    idx += 1
    if not progressed:
        break
assert len(selected) == TARGET_ROWS, len(selected)
sel_stems = [stem_of(r["path"]) for r in selected]
assert not (set(sel_stems) & eval_files), "eval filename overlap"
sel_spk2 = {speaker2(s) for s in sel_stems}
assert not (sel_spk2 & eval_speakers), "eval speaker overlap"

conv = []
for r in selected:
    stem = stem_of(r["path"])
    conv.append({
        "filename": f"pt__{stem}",
        "audio": r["path"],
        "ipa": r["transcript"],
        "language": "pt",
        "duration": r["duration"],
        "speaker": f"pt-{stem.split('_')[0]}",
        "split": "train",
    })
cand_manifest = OUT / "pt_expanded_candidates.jsonl"
cand_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in conv) + "\n")

trimmed_manifest = OUT / "pt_expanded_trim.jsonl"
trim_receipt = OUT / "pt_expanded_trim.receipt.json"
cmd = [sys.executable, TRIMTOOL,
       "--input-manifest", str(cand_manifest),
       "--output-manifest", str(trimmed_manifest),
       "--audio-dir", str(OUT / "audio"),
       "--receipt", str(trim_receipt),
       "--language", "pt",
       "--source", "recipe_eu/data/pt/train_ipa_stress.jsonl (CV17 pt train pool)",
       "--licence", "CC0-1.0 (CV17 lineage, per step-4 pool provenance)",
       "--licence-status", "RECORDED",
       "--pad-s", "0.15", "--min-saving-s", "0.10"]
subprocess.run(cmd, check=True)

pt_rows = [json.loads(l) for l in open(trimmed_manifest)]
assert len(pt_rows) == TARGET_ROWS, len(pt_rows)
seconds = sum(r["duration"] for r in pt_rows)
spk1 = {r["speaker"] for r in pt_rows}
receipt = {
    "source_manifest": str(SRC), "source_sha256": sha(SRC),
    "source_rows": len(src_rows), "candidates_after_eval_exclusion": len(cands),
    "selected_rows": len(pt_rows),
    "speakers_first_token": len(spk1), "speakers_two_token": len(sel_spk2),
    "seconds_total": round(seconds, 1), "seconds_target": TARGET_SECONDS,
    "seconds_ratio": round(seconds / TARGET_SECONDS, 3),
    "eval_disjoint_filenames": True, "eval_disjoint_speakers_two_token": True,
    "trim_receipt": str(trim_receipt),
    "selected_filenames_sha256": hashlib.sha256(
        "\n".join(sorted(sel_stems)).encode()).hexdigest(),
}
print(json.dumps(receipt, indent=1))
assert 0.85 <= seconds / TARGET_SECONDS <= 1.15, receipt["seconds_ratio"]
assert len(sel_spk2) >= 40, f"speaker diversity too low: {len(sel_spk2)}"

replay_rows = [json.loads(l) for l in open(REPLAY)]
nonpt = [r for r in replay_rows if r.get("language") != "pt"]
oldpt = [r for r in replay_rows if r.get("language") == "pt"]
assert len(oldpt) == 196 and len(nonpt) == 2825
final = nonpt + pt_rows
final_manifest = OUT / "replay_d3b.jsonl"
final_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final) + "\n")
receipt["final_manifest"] = str(final_manifest)
receipt["final_manifest_sha256"] = sha(final_manifest)
receipt["final_rows"] = len(final)
(OUT / "d3b_manifest_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print("FINAL", final_manifest, len(final), receipt["final_manifest_sha256"][:16])
