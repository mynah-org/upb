#!/usr/bin/env python3
"""Does the standalone loader generate what the reference evaluator generated, and at what cost? (GPU)

For every record of an evaluator generation directory (results.json + eval_manifest.jsonl + wav/) made from the
release's weights, the standalone loader synthesises the same item (same IPA, language rule, voice prompt, guidance,
seed) and the 16-bit samples are compared. Then timing and memory in float32, and the same items in bfloat16 for
the backbone (optional deployment precision): how many items keep the float32 frame count and stop decision, and
the size of the waveform difference where the length is the same.
usage: parity_check.py RELEASE FOUNDATION EVAL_GEN_DIR OUT.json [--limit N]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upb_tts import UPBTTS  # noqa: E402


def pcm16(x, sr=24000):
    """The 16-bit samples the evaluator's writer produces for this float waveform (same library call, read back)."""
    import io
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype="float32"), sr, format="WAV")
    buf.seek(0)
    return sf.read(buf, dtype="int16")[0]


def main(a):
    release, foundation, gen, out = a[0], a[1], Path(a[2]), a[3]
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else 0
    res = json.loads((gen / "results.json").read_text())
    rows = {json.loads(x)["filename"]: json.loads(x) for x in (gen / "eval_manifest.jsonl").read_text().splitlines() if x.strip()}
    recs = res["records"][:limit] if limit else res["records"]
    if not recs:
        print("the evaluator generation holds no record: nothing to compare", file=sys.stderr); return 4
    eff = res["effective_config"]
    rep = {"schema": "upb-inference-parity/1", "release": release, "evaluator_generation": str(gen), "items": len(recs), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    import pocket_tts
    rep["pocket_tts"] = {"file": pocket_tts.__file__, "version": getattr(pocket_tts, "__version__", None)}
    per = {}
    for dtype in ("float32", "bfloat16"):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        tts = None
        rows_out = []
        try:
            tts = UPBTTS.load(release, foundation, device="cuda", dtype=dtype)
            load_s = time.perf_counter() - t0
            probe = rows[recs[0]["filename"]]
            tts.synthesize(recs[0]["ipa"], tts.voice(probe["prompt_audio"]), recs[0].get("requested_lang"), max_frames=8)
        except Exception as e:                                   # a precision that does not run is a result, not a crash of the whole check
            per[dtype] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"[:400]}
            del tts
            continue
        for i, r in enumerate(recs):
            row = rows[r["filename"]]
            voice = tts.voice(row["prompt_audio"], seconds=float(eff.get("voice_sec", 5.0)))
            wav, info = tts.synthesize(r["ipa"], voice, r.get("requested_lang"), cfg=float(r["condition"].rsplit("cfg", 1)[1]), temp=float(eff["temp"]),
                                       seed=int(r["seed"]), max_frames=int(eff["max_frames"]), eos_threshold=float(eff["eos_threshold"]), eos_countdown=int(eff["eos_countdown"]),
                                       n_steps=int(eff.get("n_steps", 1)))
            ref, sr = sf.read(str(gen / r["wav_file"]), dtype="int16")
            mine = pcm16(wav, tts.sr)
            same_len = len(ref) == len(mine) and sr == tts.sr      # a reference at another sample rate is not the same audio
            rows_out.append({"file": r["wav_file"], "frames": info["frames"], "evaluator_frames": r["frames"], "same_length": same_len,
                             "identical_pcm16": bool(same_len and np.array_equal(ref, mine)),
                             "max_abs_difference_pcm16": int(np.abs(ref.astype(np.int32) - mine.astype(np.int32)).max()) if same_len and len(ref) else None,
                             "hit_max_frames": info["hit_max_frames"], "evaluator_hit_max_frames": r["hit_max_frames"], "duration_s": info["duration_s"],
                             "seconds_total": info["seconds_total"], "seconds_to_first_frame": info["seconds_to_first_frame"], "real_time_factor": info["real_time_factor"],
                             "warmup": i == 0})
        timed = [x for x in rows_out if not x["warmup"] and x["real_time_factor"]]
        per[dtype] = {"status": "COMPLETE", "load_seconds": load_s, "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                      "identical_pcm16": sum(x["identical_pcm16"] for x in rows_out), "same_frame_count": sum(x["frames"] == x["evaluator_frames"] for x in rows_out),
                      "same_stop_decision": sum(x["hit_max_frames"] == x["evaluator_hit_max_frames"] for x in rows_out),
                      "median_real_time_factor": float(np.median([x["real_time_factor"] for x in timed])) if timed else None,
                      "median_seconds_to_first_frame": float(np.median([x["seconds_to_first_frame"] for x in timed])) if timed else None,
                      "audio_seconds": sum(x["duration_s"] for x in rows_out), "rows": rows_out}
        del tts
    rep["by_dtype"] = per
    f32 = per["float32"]
    rep["status"] = "COMPLETE"
    if f32.get("status") != "COMPLETE":
        rep["parity_with_evaluator"] = "NOT_RUN: " + str(f32.get("error"))
    else:
        rep["parity_with_evaluator"] = "PASS" if f32["identical_pcm16"] == len(recs) else ("SAME_FRAMES_NOT_IDENTICAL" if f32["same_frame_count"] == len(recs) else "FAIL")
    Path(out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_dtype"} | {d: {k: v for k, v in per[d].items() if k != "rows"} for d in per}, indent=1))
    return 0 if rep["parity_with_evaluator"] == "PASS" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
