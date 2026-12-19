#!/usr/bin/env python3
"""Independent audit of a trimmed ar donor manifest (dgx, CPU-only).

For one (filtered-input, output-manifest, receipt) triple, mirroring
reviews/20261218_trim4prep/verify_trim4.py checks:
  - receipt manifest/source/builder sha256 match recomputed hashes;
  - row count and filename ORDER identical input -> output;
  - every field except audio/duration identical on every row;
  - verbatim rows keep source audio path + duration exactly;
  - trimmed rows: output file exists, duration field == round(sf.info s, 2),
    target sha == receipt target sha, source sha == receipt source sha,
    trail > 0.25 s, cut == speech_end + 0.15;
  - every output row is vowels=="written" primary (field+count+flags);
  - audio dir contains exactly the trimmed target files referenced;
  - residual trail re-measured with stit.audio.analyze on trimmed outputs
    (all rows if --residual stride 1 with count <= 6000 else strided sample;
    the stride and n are recorded).
Usage (dgx via cpu.sh):
  audit_ar_donor.py --input-manifest F --output-manifest O --receipt R \
      --audio-dir D --builder B --stit-src S [--residual-limit N]
Prints AUDIT_PASS / AUDIT_FAIL + JSON; exit 0 iff PASS.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flags_flat(r):
    out = []
    for w in (r.get("ipa_flags") or []):
        if isinstance(w, list):
            out.extend(x for x in w if x)
        elif w:
            out.append(w)
    return out


def is_primary(r) -> bool:
    fl = flags_flat(r)
    return (r.get("vowels") == "written" and r.get("n_vowel_guess") == 0
            and "vowel_guess" not in fl and "mater_guess" not in fl)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-manifest", required=True)
    ap.add_argument("--output-manifest", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--builder", required=True)
    ap.add_argument("--stit-src", default="/home/gabriele/upb-runtime/stit/current/src")
    ap.add_argument("--residual-limit", type=int, default=6000)
    args = ap.parse_args(argv)
    errors = []

    def load(p):
        return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

    src, out = load(args.input_manifest), load(args.output_manifest)
    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    per_row = receipt.get("per_row") or []

    if sha_file(args.output_manifest) != receipt.get("manifest_sha256"):
        errors.append("receipt manifest_sha256 mismatch")
    if sha_file(args.input_manifest) != receipt.get("source_manifest_sha256"):
        errors.append("receipt source_manifest_sha256 mismatch")
    if sha_file(args.builder) != receipt.get("builder_sha256"):
        errors.append("receipt builder_sha256 mismatch")
    if len(src) != len(out):
        errors.append(f"row count {len(src)} -> {len(out)}")
    if [r.get("filename") for r in src] != [r.get("filename") for r in out]:
        errors.append("filename order differs input -> output")
    if len(per_row) != len(out):
        errors.append(f"receipt per_row {len(per_row)} != rows {len(out)}")
    non_primary = [r.get("filename") for r in out if not is_primary(r)]
    if non_primary:
        errors.append(f"{len(non_primary)} output rows not written-primary (e.g. {non_primary[:3]})")
    langs = dict(collections.Counter(str(r.get("language")) for r in out))
    if langs != {"ar": len(out)}:
        errors.append(f"languages {langs} != all ar")

    import soundfile as sf
    sys.path.insert(0, args.stit_src)
    from stit.audio import analyze

    field_diff = verbatim_bad = 0
    trimmed_idx = []
    dur_before = dur_after_exact = 0.0
    for i, (s, o) in enumerate(zip(src, out)):
        e = per_row[i] if i < len(per_row) else {}
        ds = {k for k in set(s) | set(o) if s.get(k) != o.get(k)}
        if ds - {"audio", "duration"}:
            field_diff += 1
        s_info = sf.info(s["audio"])
        dur_before += s_info.frames / s_info.samplerate
        if e.get("action") == "trim":
            trimmed_idx.append(i)
            o_info = sf.info(o["audio"])
            dur_after_exact += o_info.frames / o_info.samplerate
            if o.get("duration") != round(o_info.frames / o_info.samplerate, 2):
                verbatim_bad += 1
            if sha_file(o["audio"]) != e.get("target_sha256"):
                errors.append(f"row {i} target sha mismatch")
            if sha_file(s["audio"]) != e.get("source_sha256"):
                errors.append(f"row {i} source sha mismatch")
            if not ((e.get("trail_s_exact") or 0) > 0.25):
                errors.append(f"row {i} trimmed with trail {e.get('trail_s_exact')} <= 0.25")
            if abs((e.get("cut_s") or 0) - ((e.get("speech_end_est_s") or 0) + 0.15)) > 1e-9:
                errors.append(f"row {i} cut != end+0.15")
        else:
            dur_after_exact += s_info.frames / s_info.samplerate
            if o["audio"] != s["audio"] or o.get("duration") != s.get("duration"):
                verbatim_bad += 1
    if field_diff:
        errors.append(f"{field_diff} rows differ beyond audio/duration")
    if verbatim_bad:
        errors.append(f"{verbatim_bad} verbatim/trimmed duration-or-path violations")

    referenced = {os.path.basename(out[i]["audio"]) for i in trimmed_idx}
    on_disk = {p.name for p in Path(args.audio_dir).glob("*.flac")} if Path(args.audio_dir).exists() else set()
    if referenced != on_disk:
        errors.append(f"audio dir mismatch: missing {sorted(referenced-on_disk)[:3]} extra {sorted(on_disk-referenced)[:3]}")

    # Residual trail on trimmed outputs (builder estimator).
    n_trim = len(trimmed_idx)
    stride = 1 if n_trim <= args.residual_limit else (n_trim + args.residual_limit - 1) // args.residual_limit
    residuals = []
    for i in trimmed_idx[::stride]:
        o = out[i]
        info = sf.info(o["audio"])
        total = info.frames / info.samplerate
        prof = analyze(o["audio"])
        end = prof.get("speech_end_est")
        residuals.append(round(total - end, 6) if end is not None else None)
    resid_ok = all(r == 0.15 for r in residuals)
    if not resid_ok:
        bad = [(trimmed_idx[::stride][j], residuals[j]) for j in range(len(residuals)) if residuals[j] != 0.15]
        errors.append(f"residual trail != 0.15 on {len(bad)} sampled trimmed rows (e.g. {bad[:3]})")

    speakers = collections.Counter(str(r.get("speaker")) for r in out)
    groups = collections.Counter(str(r.get("speaker")) for r in out)
    singletons = sum(1 for r in out if groups[str(r.get("speaker"))] == 1)
    result = {
        "input_manifest": args.input_manifest,
        "output_manifest": args.output_manifest,
        "output_sha256": sha_file(args.output_manifest),
        "receipt_sha256": sha_file(args.receipt),
        "rows": len(out),
        "languages": langs,
        "speakers": len(speakers),
        "singleton_speaker_rows_descriptive": singletons,
        "trimmed_rows": n_trim,
        "verbatim_rows": len(out) - n_trim,
        "audio_files_on_disk": len(on_disk),
        "duration_exact_before_sum": round(dur_before, 3),
        "duration_exact_after_sum": round(dur_after_exact, 3),
        "receipt_duration_before": receipt.get("duration_seconds_exact_before_sum_per_row"),
        "receipt_duration_after": receipt.get("duration_seconds_exact_after_sum_per_row"),
        "residual_checked": len(residuals),
        "residual_stride": stride,
        "residual_all_0.15": resid_ok,
        "errors": errors,
    }
    print("AUDIT_PASS" if not errors else "AUDIT_FAIL", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
