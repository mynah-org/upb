#!/usr/bin/env python3
"""Generate the Pack A MIT-route panel rows on CPU (no GPU queue entry).

Adapted from the verified compat serving check
(``a1_mit_check.py``, g11-mit-compat-20261215-r1): release ``UPBTTS``
inference, strict IPA, cfg=2.0, temp=0.3, seed=11, max_frames=240,
eos_threshold=-1.0, A0 boundary mode none. Selects 8 additional
CANDIDATE_RULE_EXECUTION_CLEAN sw/xh/yo sidecar-v2 rows per language
(deterministic sha256 order, excluding the 2/language already rendered in
the compat pack) and renders their MIT IPA only. Voice conditioning uses
the pool prompt file when present (recorded per row), else the row's own
reference recording. This is gallery generation, not an evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

COMPAT = Path("/home/gabriele/upb-runtime/audit/g11-mit-compat-20261215-r1")
RELEASE_ROOT = Path("/home/gabriele/upb-runtime/releases/v0.2.0-preview.2-rev3-staging-20261215/candidate")
FOUNDATION = Path("/home/gabriele/upb-runtime/foundation/english24l")
SIDECAR = COMPAT / "sidecar-v2/g1_mit_sidecar.jsonl"
PANEL_R3 = COMPAT / "panel-r3/PANEL.jsonl"
PROMPT_ROOT = Path("/home/gabriele/fable-upb-staging/data/mls23clean/wav/prompt")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-lang", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()
    sys.path.insert(0, str(RELEASE_ROOT / "inference"))
    from upb_tts import UPBTTS  # noqa: E402

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "wav").mkdir(exist_ok=True)
    panel_names = {json.loads(x)["filename"]
                   for x in PANEL_R3.read_text(encoding="utf-8").splitlines() if x.strip()}
    side = [json.loads(x) for x in SIDECAR.read_text(encoding="utf-8").splitlines() if x.strip()]
    chosen = []
    for lang in ("sw", "xh", "yo"):
        pool = [r for r in side if r["language"] == lang
                and r.get("route_status") == "CANDIDATE_RULE_EXECUTION_CLEAN"
                and r.get("mit_ipa") and r["filename"] not in panel_names
                and Path(r["source_path"]).is_file()]
        pool.sort(key=lambda r: hashlib.sha256(f"{args.seed}\x00{r['filename']}".encode()).hexdigest())
        chosen.extend(pool[:args.per_lang])
    file_hashes = {n: sha256(RELEASE_ROOT / n) for n in ("model.safetensors", "cpe_config.json", "model.yaml")}
    (args.out / "release_file_hashes.json").write_text(json.dumps(file_hashes, indent=1), encoding="utf-8")
    tts = UPBTTS.load(str(RELEASE_ROOT), str(FOUNDATION), device="cpu", verify=False)
    records = []
    for row in chosen:
        prompt_cand = PROMPT_ROOT / f"{row['filename']}.wav"
        voice_path = prompt_cand if prompt_cand.is_file() else Path(row["source_path"])
        name = f"A0__MIT__{row['language']}__{row['filename']}__s11.wav"
        rec = {"model": "A0", "frontend": "MIT", "language": row["language"],
               "filename": row["filename"], "route_status": row["route_status"],
               "route": row.get("route"), "seed_selection": args.seed,
               "ipa_sha256": hashlib.sha256(row["mit_ipa"].encode()).hexdigest(),
               "historical_ipa_sha256": hashlib.sha256(row["historical_ipa"].encode()).hexdigest(),
               "used_ipa": row["mit_ipa"], "expected_ipa": row["historical_ipa"],
               "source_path": row["source_path"],
               "voice_path": str(voice_path),
               "voice_source": "pool_prompt_file" if prompt_cand.is_file() else "own_reference_recording",
               "cfg": 2.0, "temperature": 0.3, "seed": 11, "max_frames": 240,
               "eos_threshold": -1.0, "device": "cpu", "out": str(args.out / "wav" / name)}
        t0 = time.time()
        try:
            voice = tts.voice(str(voice_path))
            # A0 is boundary_mode "none": passing boundary_events at all is
            # rejected ("boundary_events require a typed release"), so omit.
            wav, info = tts.synthesize(row["mit_ipa"], voice, row["language"],
                                       cfg=2.0, temp=0.3, seed=11, max_frames=240,
                                       eos_threshold=-1.0, strict_ipa=True)
            import soundfile as sf
            sf.write(rec["out"], wav, tts.sr)
            rec.update({k: info.get(k) for k in ("frames", "segments", "samples", "seconds", "hit_max_frames", "unknown_symbols")})
            rec["status"] = "PASS"
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["elapsed_s"] = round(time.time() - t0, 2)
        records.append(rec)
        print(rec["status"], name, rec.get("frames"), rec.get("error", ""), flush=True)
    (args.out / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    summary = {"schema": "upb-gallery-mit-panel-gen/1", "records": len(records),
               "pass": sum(r["status"] == "PASS" for r in records),
               "fail": sum(r["status"] != "FAIL" and r["status"] != "PASS" or r["status"] == "FAIL" for r in records),
               "unknown_symbol_rows": sum(1 for r in records if (r.get("unknown_symbols") or 0) > 0),
               "cap_rows": sum(1 for r in records if r.get("hit_max_frames")),
               "release_file_hashes": file_hashes, "seed_selection": args.seed,
               "sidecar_sha256": sha256(SIDECAR)}
    (args.out / "SUMMARY.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
