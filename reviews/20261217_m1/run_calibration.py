#!/usr/bin/env python3
"""boundary_gaps calibration on REAL references: EN PV refs (12) + FR eval refs (18) = 30.

Runs on a DGX worker via $STAGE/cpu.sh. Uses the worker copy of
experiments/prosody/boundary_gaps.py in ~/night5/m1/work/ (sha256 recorded by caller);
no deployed tree is touched. Writes only ~/night5/m1/work/cal_*.

Design (fixed before running forced alignment):
  * EN: all 12 EN rows of the B3@500 PV500 eval manifest. Audio = the PV target wav
    (mls23clean cut fragment), IPA = target IPA. Reference (words[]) gaps come from
    the G1 data_N source join (split.source_audio -> data_N path; words[words_prompt:]
    suffix), exactly the M2 smoke join. Gaps are clock-offset invariant.
  * FR: FR500 eval manifest (100 rows, mls_frv flac, full recordings). Eligibility:
    eval duration >= 4 s, >= 5 IPA words, data_N row with transcript == eval IPA and
    words[] == eval IPA words (verified 100/100 before this run; re-asserted here).
    Selection: sort eligible by (duration, filename), take 18 systematic indices
    round(i*(n-1)/17), i=0..17 (duration stratification), BEFORE any forced run.
  * Modes: reference (words[] gaps, both languages), generate --mode forced
    (CTC Viterbi, wav2vec2-xlsr-53-espeak-cv-ft snapshot 2c733782...), and
    generate --mode proxy (energy) on the same 30 wavs.
Outputs: cal_manifest.jsonl, cal_en_reference.json, cal_fr_reference.json,
cal_forced.json, cal_proxy.json, cal_selection.json (provenance + indices).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
WORK = HOME / "night5/m1/work"
BG = WORK / "boundary_gaps.py"
STIT_SRC = str(HOME / "upb-runtime/stit/8b9631f/src")
MODEL_DIR = str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
                "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/"
                "2c733782da5604684829819a5eb744c193fe9398")
DATA_N = HOME / "fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl"
B3_MAN = HOME / "upb-runtime/exp/nc1/B3DONOR25PV500-EMA/gen_pv/eval_manifest.jsonl"
FR_MAN = HOME / "upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/gen_fr500e/eval_manifest.jsonl"
N_FR = 18


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def extract_data_n(wanted_paths):
    wanted = {str(p) for p in wanted_paths}
    found = {}
    with open(DATA_N, encoding="utf-8") as fh:
        for line in fh:
            if '"path": "' not in line:
                continue
            path = line.split('"path": "', 1)[1].split('"', 1)[0]
            if path in wanted and path not in found:
                found[path] = json.loads(line)
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"data_N missing {len(missing)}: {sorted(missing)[:5]}")
    return found


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")


def run_bg(args):
    print("RUN", " ".join(args), flush=True)
    subprocess.run([sys.executable, str(BG)] + args, check=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    en_rows = [r for r in load_jsonl(B3_MAN) if r["language"] == "en"]
    fr_rows = load_jsonl(FR_MAN)
    assert len(en_rows) == 12, len(en_rows)
    # FR eligibility + join assertion (before selection outcomes)
    dn_fr_all = extract_data_n([r["audio"] for r in fr_rows])
    elig = []
    for r in fr_rows:
        s = dn_fr_all[r["audio"]]
        assert s["transcript"].split() == r["ipa"].split(), r["filename"]
        assert [w["word"] for w in s["words"]] == r["ipa"].split(), r["filename"]
        if r["duration"] >= 4.0 and len(r["ipa"].split()) >= 5:
            elig.append(r)
    elig.sort(key=lambda r: (r["duration"], r["filename"]))
    n = len(elig)
    idx = sorted({round(i * (n - 1) / (N_FR - 1)) for i in range(N_FR)})
    assert len(idx) == N_FR, (n, idx)
    fr_sel = [elig[i] for i in idx]
    print(f"FR eligible {n}, selected {len(fr_sel)} indices {idx}")

    dn_en = extract_data_n([r["split"]["source_audio"] for r in en_rows])
    for r in en_rows:
        s = dn_en[r["split"]["source_audio"]]
        suffix = [w["word"] for w in s["words"][r["split"]["words_prompt"]:]]
        assert suffix == r["ipa"].split(), r["filename"]

    # manifests
    cal = []
    for r in en_rows:
        cal.append({"filename": r["filename"], "language": "en", "speaker": r.get("speaker"),
                    "ipa": r["ipa"], "audio": r["audio"]})
    for r in fr_sel:
        cal.append({"filename": r["filename"], "language": "fr", "speaker": r.get("speaker"),
                    "ipa": r["ipa"], "audio": r["audio"]})
    assert len(cal) == 30, len(cal)
    write_jsonl(WORK / "cal_manifest.jsonl", cal)
    write_jsonl(WORK / "cal_en_ref_manifest.jsonl", en_rows)
    write_jsonl(WORK / "cal_en_source_small.jsonl", [dn_en[r["split"]["source_audio"]] for r in en_rows])
    fr_ref_rows = []
    for r in fr_sel:
        s = dict(dn_fr_all[r["audio"]])
        s["filename"] = r["filename"]
        s["language"] = "fr"
        s["speaker"] = r.get("speaker")
        fr_ref_rows.append(s)
    write_jsonl(WORK / "cal_fr_ref_manifest.jsonl", fr_ref_rows)
    (WORK / "cal_selection.json").write_text(json.dumps({
        "n_fr_eligible": n, "fr_selected_indices_in_duration_sorted_eligible": idx,
        "fr_selected_filenames": [r["filename"] for r in fr_sel],
        "en_filenames": [r["filename"] for r in en_rows],
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    for name in ("cal_en_reference.json", "cal_fr_reference.json", "cal_forced.json", "cal_proxy.json"):
        p = WORK / name
        if p.exists():
            p.unlink()  # scratch only; boundary_gaps itself refuses overwrite

    run_bg(["reference", str(WORK / "cal_en_ref_manifest.jsonl"),
            "--out", str(WORK / "cal_en_reference.json"),
            "--source", str(WORK / "cal_en_source_small.jsonl"),
            "--stit-src", STIT_SRC])
    run_bg(["reference", str(WORK / "cal_fr_ref_manifest.jsonl"),
            "--out", str(WORK / "cal_fr_reference.json"),
            "--stit-src", STIT_SRC])
    run_bg(["generate", str(WORK / "cal_manifest.jsonl"),
            "--out", str(WORK / "cal_forced.json"), "--mode", "forced",
            "--model-dir", MODEL_DIR, "--stit-src", STIT_SRC, "--threads", "3"])
    run_bg(["generate", str(WORK / "cal_manifest.jsonl"),
            "--out", str(WORK / "cal_proxy.json"), "--mode", "proxy",
            "--stit-src", STIT_SRC])
    print("calibration runs complete")


if __name__ == "__main__":
    main()
