"""Serving-side prompt preprocessing at scale: every test row with its own recording as prompt, (raw) as served today
vs (proc) speech-active 5 s window + safe gain. Same rows, same text; only the prompt handling differs."""
import json, os, sys
sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments/bin")
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from audio_audit import read_mono, measure
D = "/home/gabriele/fable-upb-staging/data"; O = D + "/mls23prompt"; os.makedirs(O + "/prompts", exist_ok=True)
raw, proc = [], []
for l in open(D + "/mls23/test.jsonl"):
    r = json.loads(l); x, sr, _ = read_mono(r["audio"])
    if sr != 24000: x = resample_poly(x, 24000, sr).astype("float32")
    hop = 480; n = len(x) // hop
    fdb = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-10)
    act = (fdb > max(np.percentile(fdb, 10) + 9, fdb.max() - 40)).astype(float)
    win = min(n, 250); c = np.concatenate([[0], np.cumsum(act)]); st = c[win:] - c[:-win] if n > win else np.array([act.sum()])
    s = int(np.argmax(st)) * hop; seg = x[s: s + win * hop]; m = measure(seg, 24000)
    gain = 0.0 if m.get("active_rms_dbfs") is None else min(-23.0 - m["active_rms_dbfs"], -1.0 - m["peak_dbfs"], 45.0)
    p = f"{O}/prompts/{r['filename']}.wav"; sf.write(p, (seg * 10 ** (gain / 20)).astype("float32"), 24000, subtype="PCM_16")
    base = {k: v for k, v in r.items() if k not in ("prompt_audio", "self_prompt")}
    raw.append({**base, "prompt_audio": r["audio"], "self_prompt": True}); proc.append({**base, "prompt_audio": p, "self_prompt": True, "prompt_gain_db": round(gain, 1), "prompt_window_start_s": round(s / 24000, 2)})
for name, rows in (("raw", raw), ("proc", proc)):
    os.makedirs(f"{O}/{name}", exist_ok=True)
    open(f"{O}/{name}/test.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.system(f"cp {D}/mls23/train.jsonl {O}/{name}/train.jsonl")
g = [r["prompt_gain_db"] for r in proc]; print(len(proc), "gain dB median %.1f p90 %.1f max %.1f" % (np.median(g), np.percentile(g, 90), max(g)))
