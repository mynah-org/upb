"""Controlled voice-prompt intervention: build prompts A (original), B (same recording, speech-active 5 s window + safe gain),
C (another clean recording of the language, chosen by measured quality), D (known-good cross-language reference)."""
import json, os, sys, collections
sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments/bin")
import numpy as np, soundfile as sf
from audio_audit import read_mono, measure, effective_prompt
R = "/home/gabriele/fable-upb-staging/run/prompt_test"; os.makedirs(R + "/prompts", exist_ok=True)
LANGS = ("en", "sw", "rw", "xh", "zu", "am")
items = [json.loads(l) for l in open("/home/gabriele/fable-upb-staging/data/mls23/sentences_23.jsonl")]
items = [r for r in items if r["language"] in LANGS]
used = {r["voice"] for r in items}
pool = collections.defaultdict(list)
for f in ("test", "dev", "train"):
    for l in open(f"/home/gabriele/fable-upb-staging/data/mls23/{f}.jsonl"):
        r = json.loads(l)
        if r["language"] in LANGS and r["audio"] not in used and len(pool[r["language"]]) < 120:
            pool[r["language"]].append(r["audio"])
D_REF = "/home/gabriele/frankenstein-lab/phon/voices/it_store_0.wav"
clean, report = {}, {"clean_reference": {}, "prompts": []}
for lang in LANGS:
    best = None
    for p in pool[lang]:
        x, sr, _ = read_mono(p); m = measure(effective_prompt(x, sr, 24000, 5.0), 24000)
        if m.get("active_rms_dbfs") is None or not (-30 <= m["active_rms_dbfs"] <= -12) or m["speech_occupancy"] < 0.7 or m["clipped_fraction"] > 0 or m["leading_silence_s"] > 0.3:
            continue
        if best is None or m["snr_db"] > best[1]["snr_db"]:
            best = (p, m)
    clean[lang] = best[0] if best else None
    report["clean_reference"][lang] = {"path": best[0], **best[1], "candidates_scanned": len(pool[lang]),
                                       "speaker_independence": "different recording; the source has no speaker ids, so a different speaker is NOT verified"} if best else None
out = []
for r in items:
    x, sr, _ = read_mono(r["voice"])
    if sr != 24000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 24000, sr).astype("float32")
    hop = 480; n = len(x) // hop
    fdb = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-10)
    act = (fdb > max(np.percentile(fdb, 10) + 9, fdb.max() - 40)).astype(float)
    win = min(n, 250); c = np.concatenate([[0], np.cumsum(act)]); starts = c[win:] - c[:-win] if n > win else np.array([act.sum()])
    s = int(np.argmax(starts)) * hop; seg = x[s: s + win * hop]
    m = measure(seg, 24000)
    gain = 0.0 if m.get("active_rms_dbfs") is None else min(-23.0 - m["active_rms_dbfs"], -1.0 - m["peak_dbfs"], 45.0)
    pb = f"{R}/prompts/{r['id']}__B.wav"; sf.write(pb, (seg * 10 ** (gain / 20)).astype("float32"), 24000, subtype="PCM_16")
    for tag, v, note in (("A", r["voice"], "original reference (first 5 s, as served)"), ("B", pb, f"same recording, speech-active window from {s/24000:.2f} s, gain {gain:+.1f} dB"),
                         ("C", clean[r["language"]], "another recording of the language selected by measured quality"), ("D", D_REF, "clean Italian reference (cross-language control)")):
        if v is None: continue
        out.append({"id": f"{r['id']}__{tag}", "language": r["language"], "kind": f"prompt {tag}: {note}", "text": r.get("text", ""), "ipa": r["ipa"], "voice": v})
        report["prompts"].append({"id": f"{r['id']}__{tag}", "voice": v, "note": note})
open(R + "/sentences.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
json.dump(report, open(R + "/prompt_selection.json", "w"), ensure_ascii=False, indent=1)
print(len(out), {k: (v and {a: v[a] for a in ("active_rms_dbfs", "snr_db", "speech_occupancy")}) for k, v in report["clean_reference"].items()})
