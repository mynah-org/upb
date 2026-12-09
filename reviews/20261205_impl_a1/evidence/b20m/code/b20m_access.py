"""B20A-mechanism access generation (PREREG weekend2_dgx1/b20m/PREREG_B20M.md). A copy of weekend_dgx1/b20/b20_access.py
(B20A: B11 backbone = Mixed23 + B11 lora4000 delta applied in memory, ta3_x held-out Tamil items of roles seen / novel / twin up
to 40 each = 107 items, prompt = assign_prompts(rows, rows, 20261201), CPE path with language "ta" (fallback null), seeds 11 12)
with two changes only: (1) interfaces = the encoders in env ENCODERS (no table / upb: those B20A outputs are reused), and
(2) a parity gate first: realign_ta (B20A-enc-ta) regenerated at seed 11 on 3 items must be bitwise equal to the B20A-eval-r wavs.
The expected key universe is written before generation; COMPLETE only when every key exists.
usage: b20m_access.py OUT DEVICE"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"), str(S / "fable-experiments")]
import numpy as np  # noqa: E402
import safetensors.torch  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving  # noqa: E402
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder  # noqa: E402
from neon_cpe.serving_bridge import generate_with_cpe  # noqa: E402
from upb_iface import acq  # noqa: E402
from upb_iface.data import assign_prompts, read_manifest  # noqa: E402

OUT, DEV = Path(sys.argv[1]), sys.argv[2]; MAXR = 40
assert not (OUT / "results.json").exists(), "output exists"
(OUT / "wav").mkdir(parents=True, exist_ok=True)
t0 = time.time()
XF = S / "weekend/b20/from_B/run_ta3_x"; plan = json.load(open(XF / "plan.json"))
rows = [r for r in read_manifest(XF / "eval.jsonl", 0, []) if r["language"] == "ta"]; rows, _ = assign_prompts(rows, rows, 20261201)
by = {r["filename"]: r for r in rows}
items = [dict(role=role, **{k: it[k] for k in ("filename", "language", "speaker")}, ipa=it["text"], prompt_audio=by[it["filename"]]["prompt_audio"],
              audio=by[it["filename"]]["audio"]) for role in ("eval_seen_word", "eval_novel_word", "eval_twin") for it in plan["roles"][role][:MAXR] if it["filename"] in by]
assert len(items) == 107, len(items)
SMOKE = int(os.environ.get("B20M_SMOKE", "0"))
if SMOKE:
    items = items[:SMOKE]
SEEDS = [11] if SMOKE else [11, 12]
BACKBONE = S / "checkpoints/weekend_b20/B11_lora4000/delta_004000.safetensors"
RUNS = E / "worker-runtime/dgx1/runs"
B20R = RUNS / "B20A-eval-r-20261205T070342Z/gen"


def load_enc(d):
    d = Path(d)
    return ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text())),
                                                 safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))).eval().to(DEV)


ENC = dict(x.split("=", 1) for x in os.environ["ENCODERS"].split())
ENC["realign_ta"] = str(RUNS / "B20A-enc-ta-20261205T055446Z")
CPES = {k: load_enc(v) for k, v in ENC.items()}
enc_sha = {k: hashlib.sha256((Path(v) / "cpe_checkpoint.safetensors").read_bytes()).hexdigest() for k, v in ENC.items()}
NEW = [k for k in ENC if k != "realign_ta"]
expected = [f"b11+{k}|{it['filename']}|s{s}" for k in NEW for it in items for s in SEEDS]
json.dump({"expected_keys": expected, "n": len(expected)}, open(OUT / "expected_keys.json", "w"))
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006)
lang_err = None


def gen(k, it, seed):
    global lang_err
    voice = tts.voice_latents(str(it["prompt_audio"]))
    kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps,
              max_frames=tts.max_frames, seed=seed)
    try:
        w = generate_with_cpe(tts.flow, CPES[k], it["ipa"], voice, language="ta", **kw)["waveform"]
    except Exception as ex:  # noqa: BLE001  (B20A behaviour: fall back to the null language, record the error)
        lang_err = repr(ex)[:200]
        w = generate_with_cpe(tts.flow, CPES[k], it["ipa"], voice, language=None, **kw)["waveform"]
    return np.asarray(w.detach().cpu() if hasattr(w, "detach") else w, dtype="float32").reshape(-1)


delta = safetensors.torch.load_file(str(BACKBONE)); acq.apply_delta(tts.flow, delta, +1.0)
records, parity, stopped, done = [], {}, None, set()
try:
    if DEV != "cpu":
        ok = 0
        for it in items[:3]:
            ref, _ = sf.read(str(B20R / f"wav/b11+realign_ta__{it['role']}__{it['filename']}__s11.wav"), dtype="float32")
            x = gen("realign_ta", it, 11); ok += int(x.shape == ref.shape and float(np.abs(x - ref).max()) == 0.0)
        parity["realign_ta_b20a_bitwise"] = f"{ok}/3"
        if ok != 3:
            stopped = "parity failed"
    for k in NEW:
        if stopped:
            break
        for it in items:
            for s in SEEDS:
                x = gen(k, it, s); m = f"b11+{k}"; rel = f"wav/{m}__{it['role']}__{it['filename']}__s{s}.wav"; sf.write(OUT / rel, x, tts.sr)
                records.append({"condition": f"{m}@{it['role']}", "model": m, "role": it["role"], "filename": it["filename"], "language": "ta",
                                "speaker": it["speaker"], "ipa": it["ipa"], "seed": s, "file": rel, "frames": int(round(len(x) / tts.samples_per_frame)),
                                "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames, "duration_s": len(x) / tts.sr})
                done.add(f"{m}|{it['filename']}|s{s}")
        print(k, len(records), round(time.time() - t0), flush=True)
finally:
    acq.apply_delta(tts.flow, delta, -1.0)
missing = [x for x in expected if x not in done]
status = "COMPLETE" if not missing and not stopped else "INCOMPLETE"
refs = [{"filename": it["filename"], "language": "ta", "ipa": it["ipa"], "audio": it["audio"]} for it in items]
res = {"status": status, "schema": "upb-ta-upb/1+b20m", "stopped": stopped, "n_expected": len(expected), "n_records": len(records), "n_missing": len(missing),
       "parity": parity, "language_fallback_error": lang_err, "encoders": ENC, "encoder_sha256": enc_sha, "seeds": SEEDS, "backbone": str(BACKBONE),
       "generation_s": round(time.time() - t0, 1), "references": refs, "records": records}
tmp = OUT / "results.json.tmp"; json.dump(res, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, OUT / "results.json")
print(json.dumps({k: res[k] for k in ("status", "n_expected", "n_records", "parity", "generation_s")}))
print("DONE" if status == "COMPLETE" else "INCOMPLETE", len(records))
