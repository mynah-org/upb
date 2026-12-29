#!/usr/bin/env python3
"""Panels of the inference-only reuse decomposition: text x voice prompt x language id (owner GO 2026-12-10).

Question: does access to an acquired Kabyle phone follow the VOICE prompt, the LANGUAGE ID, the phonetic CONTEXT
(Kabyle sentence vs host-language sentence), or their interactions? Nothing is trained; the same checkpoints are
read under crossed conditioning, same seed (shared noise stream) and generation settings everywhere.

Texts
  K   held-out Kabyle probe sentences (first N by sha256 of the file name, speakers disjoint from training)
  H   the pre-registered host-language pairs (control / edited sentence, cs / en / it), as in the standard readout
Voices (all level-controlled, see below)
  KV  a Kabyle speaker: for K the row's speaker mate (never the target recording), for H the pair's Kabyle voice
  HV  a host-language speaker: for H the row's own clean prompt, for K a host prompt assigned round-robin
      (independent of the text; its language is recorded)
Language id (the evaluator generates `true` = the manifest language and `null` in one pass)
  K: kab | null | host (the language of the assigned host voice)        H: own host language | null | kab

Manifests written (8 generations per model, 12 cells):
  K_KV (kab, null)   K_HV (kab, null)   K_KV_Lhost (host)   K_HV_Lhost (host)
  H_HV (host, null)  H_KV (host, null)  H_HV_Lkab (kab)     H_KV_Lkab (kab)
A parent that has no Kabyle language id generates the `kab` cells as null; the evaluator records it.

Level control: every prompt is copied with ONE gain so that the active-speech RMS of the 5 s the encoder uses is
TARGET dBFS (active frames: 20 ms frames above max(p10 + 10 dB, p99 - 30 dB), as in the prompt intervention);
the gain is reduced if the peak would pass -1 dBFS; original level, effective gain and resulting level are
recorded per prompt in design.json. No trimming.
usage: build_reuse_panels.py ACQ_PANEL_DIR KAB_EVAL.jsonl OUT_DIR [N_KAB=100]"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PAN, KAB, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 100
TARGET = -23.0
(OUT / "prompts").mkdir(parents=True, exist_ok=True)
rows = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
sha = lambda s: hashlib.sha256(str(s).encode()).hexdigest()  # noqa: E731


def stats(x, sr):
    x = x[: int(5.0 * sr)]
    hop = int(0.02 * sr)
    n = len(x) // hop
    e = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    active = e > max(np.percentile(e, 10) + 10, np.percentile(e, 99) - 30)
    act = np.concatenate([x[i * hop:(i + 1) * hop] for i in np.nonzero(active)[0]]) if active.any() else x
    db = lambda v: float(20 * np.log10(np.sqrt((v ** 2).mean()) + 1e-9))  # noqa: E731
    return {"active_rms_dbfs": round(db(act), 2), "whole_rms_dbfs": round(db(x), 2),
            "peak_dbfs": round(float(20 * np.log10(np.abs(x).max() + 1e-9)), 2)}


prompt_table = {}


def norm(path):
    """Level-controlled copy of a prompt; returns its path."""
    path = str(path)
    if path in prompt_table:
        return prompt_table[path]["file"]
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    before = stats(x, sr)
    gain = TARGET - before["active_rms_dbfs"]
    peak_after = before["peak_dbfs"] + gain
    if peak_after > -1.0:
        gain -= peak_after + 1.0
    y = x * (10 ** (gain / 20))
    dst = OUT / "prompts" / f"{Path(path).stem}__lvl.wav"
    sf.write(dst, y, sr, subtype="FLOAT")
    prompt_table[path] = {"file": str(dst), "source": path, "before": before, "after": stats(y, sr),
                          "effective_gain_db": round(gain, 2), "wanted_gain_db": round(TARGET - before["active_rms_dbfs"], 2)}
    return str(dst)


host = rows(PAN / "host_hostvoice.jsonl")
hkab = rows(PAN / "host_kabvoice.jsonl")
kab_all = sorted(rows(KAB), key=lambda r: sha(r["filename"]))
by_spk = {}
for r in kab_all:
    by_spk.setdefault(str(r["speaker"]), []).append(r)
host_voices = sorted({(r["prompt_audio"], r["language"]) for r in host})
K_KV, K_HV, assigned = [], [], {}
for r in kab_all:
    mates = [m for m in by_spk[str(r["speaker"])] if m["audio"] != r["audio"]]
    if not mates:
        continue
    i = len(K_KV)
    voice, vlang = host_voices[i % len(host_voices)]
    base = {k: r[k] for k in ("filename", "audio", "ipa", "speaker") if k in r}
    K_KV.append({**base, "language": "kab", "prompt_audio": norm(mates[0]["audio"]), "voice": "kab"})
    K_HV.append({**base, "language": "kab", "prompt_audio": norm(voice), "voice": "host", "voice_language": vlang})
    assigned[r["filename"]] = vlang
    if len(K_KV) == N:
        break
H_HV = [{**r, "prompt_audio": norm(r["prompt_audio"]), "voice": "host"} for r in host]
H_KV = [{**r, "prompt_audio": norm(r["prompt_audio"]), "voice": "kab"} for r in hkab]
man = {
    "K_KV": K_KV, "K_HV": K_HV,
    "K_KV_Lhost": [{**r, "language": assigned[r["filename"]]} for r in K_KV],
    "K_HV_Lhost": [{**r, "language": assigned[r["filename"]]} for r in K_HV],
    "H_HV": H_HV, "H_KV": H_KV,
    "H_HV_Lkab": [{**r, "language": "kab"} for r in H_HV],
    "H_KV_Lkab": [{**r, "language": "kab"} for r in H_KV],
}
for name, rs in man.items():
    for r in rs:
        if Path(r["prompt_audio"]).resolve() == Path(r["audio"]).resolve():
            raise SystemExit(f"{name}: prompt is the target recording for {r['filename']}")
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
true_lang = {"K": {r["filename"]: "kab" for r in K_KV}, "H": {r["filename"]: r["language"] for r in host}}
levels = lambda sel: sorted(v["after"]["active_rms_dbfs"] for v in prompt_table.values() if sel(v))  # noqa: E731
kabv = {r["prompt_audio"] for r in K_KV + H_KV}
summary = {
    "target_active_rms_dbfs": TARGET, "prompts": len(prompt_table),
    "gain_limited_by_peak": sum(v["effective_gain_db"] != v["wanted_gain_db"] for v in prompt_table.values()),
    "active_rms_after_kab_voices": [levels(lambda v: v["file"] in kabv)[i] for i in (0, -1)],
    "active_rms_after_host_voices": [levels(lambda v: v["file"] not in kabv)[i] for i in (0, -1)],
    "active_rms_before_range": [min(v["before"]["active_rms_dbfs"] for v in prompt_table.values()),
                                max(v["before"]["active_rms_dbfs"] for v in prompt_table.values())],
    "rows": {k: len(v) for k, v in man.items()}, "host_voice_pool": len(host_voices),
}
(OUT / "design.json").write_text(json.dumps({"schema": "reuse-decomposition/1", "summary": summary, "true_language": true_lang,
                                             "assigned_host_language": assigned, "prompts": prompt_table,
                                             "doc": __doc__.split("usage:")[0]}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(summary))
