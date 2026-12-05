#!/usr/bin/env python3
"""Score preserved free-running audio with Omni ASR, paired to real-source ASR.

The MLS package stores IPA rather than orthographic transcripts. Therefore this
artifact reports paired-reference WER/CER (generated transcript versus Omni's
transcript of the corresponding real recording), stratified by language and
condition. It is an independent intelligibility/retention measure, not an
absolute ground-truth WER and not a global validity gate.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def clean(text: str) -> str:
    text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def read_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr).astype("float32")
    return np.asarray(audio, dtype="float32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", action="append", type=Path, required=True)
    ap.add_argument("--omni", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="bf16")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, "/home/gabriele/upb-remote-evacuation-20261129/upb-remote")
    from hybrid.asr.omni.torch_asr import OmniTorchASR

    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    if not isinstance(tokens, list):
        raise SystemExit("Omni token table must be a JSON list")
    args.out.mkdir(parents=True, exist_ok=True)
    dummy = args.out / "omni_token_table.txt"
    dummy.write_text("".join(f"tok{i} {i}\n" for i in range(len(tokens))), encoding="utf-8")
    asr = OmniTorchASR(str(args.omni), str(dummy), device=args.device,
                       precision=args.precision, batch_size=1, max_seconds=40)
    asr.tok = {i: str(t) for i, t in enumerate(tokens)}

    refs: dict[str, dict] = {}
    rows: list[dict] = []
    try:
        for result_path in args.results:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            for ref in result.get("references", []):
                refs.setdefault(str(ref["filename"]), ref)
            for rec in result.get("records", []):
                source = refs.get(str(rec["filename"]))
                if source is None:
                    raise SystemExit(f"missing real reference for {rec['filename']}")
                rows.append({"result": result_path.name, "arm": result_path.parent.name,
                             "record": rec, "source": source})

        source_text: dict[str, str] = {}
        for filename, ref in sorted(refs.items()):
            source_text[filename] = asr(read_audio(ref["audio"]))

        scored = []
        for item in rows:
            rec, ref = item["record"], item["source"]
            # Each result path carries its own arm directory and ``file`` already
            # includes the ``wav/`` component.
            arm_results = next(p for p in args.results if p.parent.name == item["arm"])
            generated_path = arm_results.parent / rec["file"]
            generated = asr(read_audio(str(generated_path)))
            reference = source_text[str(ref["filename"])]
            gw, rw = clean(generated).split(), clean(reference).split()
            gc, rc = list(clean(generated).replace(" ", "")), list(clean(reference).replace(" ", ""))
            scored.append({"arm": item["arm"], "condition": rec["condition"],
                           "language": rec["language"], "filename": rec["filename"],
                           "seed": rec["seed"], "generated": generated,
                           "real_reference": reference, "wer": edit_distance(gw, rw) / max(1, len(rw)),
                           "cer": edit_distance(gc, rc) / max(1, len(rc)),
                           "duration_s": rec.get("duration_s"), "hit_max_frames": rec.get("hit_max_frames")})
    finally:
        asr.close()

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in scored:
        grouped[(row["arm"], row["language"], row["condition"])].append(row)
    summary = []
    for (arm, language, condition), group in sorted(grouped.items()):
        summary.append({"arm": arm, "language": language, "condition": condition,
                        "n": len(group), "mean_wer": sum(x["wer"] for x in group) / len(group),
                        "mean_cer": sum(x["cer"] for x in group) / len(group),
                        "cap_rate": sum(bool(x["hit_max_frames"]) for x in group) / len(group)})
    output = {"status": "COMPLETE_OMNI_PAIRED_REFERENCE", "recogniser": str(args.omni),
              "reference": "Omni transcript of the corresponding real recording",
              "results": [str(p) for p in args.results], "summary": summary, "rows": scored,
              "interpretation": "Paired-reference WER/CER is stratified by language and condition. It is not absolute ground-truth WER because the MLS manifests contain IPA rather than orthographic transcripts; no global gate is applied."}
    (args.out / "omni_paired_wer_cer.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": output["status"], "rows": len(scored), "groups": len(summary)}))


if __name__ == "__main__":
    main()
