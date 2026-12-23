"""Sec.71b Part A: free-run stop decomposition on eos_dump artifacts.

For each item in an eos_dump dir (head-silenced, full trajectories):
- stop frame from dump logits (eos_replay.stop_frame, thr -1.0 cd 1)
- speech bounds (STIT stit.speech_bounds.measure_file) on the wav
- forced alignment (lv60 CTC viterbi) of manifest IPA on the wav:
  completeness = final phone state reached with span end <= speech
  end + 0.15 s; omission otherwise (alignment abstain counted apart)
Offsets vs Tend_GT clock from items_gt (end_min * FPS).
Descriptive; the locked architectural trigger fractions are computed
from the per-item rows downstream (receipt), not gated here.
usage: cpu.sh freerun_decomp71b.py DUMP_DIR ITEMS_GT_JSONL MODEL_SNAPSHOT STIT_SRC OUT_JSON [--threads 3]
"""
import json
import os
import sys
from collections import Counter

FPS = 12.5


def main(argv):
    dump_dir, items_path, model_dir, stit_src, out_path = argv[1:6]
    threads = 3
    if "--threads" in argv:
        threads = int(argv[argv.index("--threads") + 1]
                      )
    sys.path.insert(0, os.path.abspath(stit_src))
    _next = os.environ.get("UPB_NEXT_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "experiments", "r9", "next")
    sys.path.insert(0, os.path.abspath(_next))
    import eos_replay as er
    from stit.ctc_tail import expected_phones, map_phones, viterbi_states
    from stit.speech_bounds import measure
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    assert abs(er.FPS - FPS) < 1e-9
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()

    tend = {}
    for line in open(items_path):
        if line.strip():
            r = json.loads(line)
            if r.get("end_min") is not None:
                tend[r["id"].split("|")[1]] = float(r["end_min"]) * FPS

    def align_complete(ipa, x16, speech_end_s):
        # x16: audio ALREADY SLICED at stop_s (head-silenced dumps
        # continue past the free-run stop; measuring the full-cap wav
        # would test the unstopped trajectory — contract-audit NEW-1).
        inp = fx(x16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        lp = torch.log_softmax(out.logits[0].float(), dim=-1).numpy()
        flat = [p for w in ipa.split() for p in expected_phones(w)]
        if not flat:
            return "abstain", None
        mapped = map_phones(flat, vocab)
        if mapped["unmapped"] or mapped.get("dropped") or mapped.get("collapsed"):
            return "abstain", None
        ids = [int(v) for v in mapped["ids"]]
        if not ids:
            return "abstain", None
        path = viterbi_states(lp, ids, blank)
        if path is None:
            return "abstain", None
        last = [t for t, s in enumerate(path) if s == len(ids) - 1]
        if not last:
            return "omission", None
        # lv60 frame shift: 20 ms (320 samples @16k)
        last_end_s = (last[-1] + 1) * 0.02
        complete = last_end_s <= speech_end_s + 0.15
        return ("complete" if complete else "omission"), last_end_s

    rows = []
    reasons = Counter()
    for line in open(os.path.join(dump_dir, "dump_index.jsonl")):
        if not line.strip():
            continue
        r = json.loads(line)
        fn = r["filename"]
        wav = os.path.join(dump_dir, r.get("wav_file") or "")
        npz = os.path.join(dump_dir, r["file"])
        if fn not in tend or not os.path.exists(wav) or not os.path.exists(npz):
            reasons["missing"] += 1
            continue
        d = np.load(npz)
        frames, fired, _ = er.stop_frame([float(v) for v in d["logit"]], -1.0, countdown=1)
        # Slice the head-silenced trajectory at the free-run stop before
        # ANY measurement (bounds + alignment): post-stop audio is what
        # the unstopped model would have said, not what was delivered.
        stop_s = frames / FPS
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x16 = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
        x16 = x16[:int(round(stop_s * 16000))]
        bounds = measure(x16, 16000)
        speech_end = bounds.get("speech_end_s_est")
        status, last_end = (("no_speech", None) if not bounds.get("speech_found")
                            else align_complete(str(r.get("ipa") or ""), x16, speech_end))
        rows.append({
            "filename": fn, "tend_frames": tend[fn],
            "fr_offset_frames": (frames - tend[fn]) if fired else None,
            "speech_end_s": speech_end, "speech_start_s": bounds.get("speech_start_s_est"),
            "eff_speech_s": bounds.get("effective_speech_s_est"),
            "stop_s": frames / FPS,
            "tail_lag_s": (frames / FPS - speech_end) if speech_end is not None else None,
            "align": status, "last_phone_end_s": last_end,
        })
    out = {"n": len(rows), "reasons": dict(reasons), "rows": rows}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({"n": len(rows), "reasons": dict(reasons),
                      "align_counts": dict(Counter(r["align"] for r in rows))}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
