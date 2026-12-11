"""A20H-v1 access generation (PREREG weekend2_dgx1/a20h/PREREG_A20H.md). The A20 evaluation panel and serving path unchanged
(weekend_dgx1/a20/a20_access.py: the same 297 Kabyle items = first 100 per eval role with an alias-free same-speaker prompt,
seed 20261201 prompt draw, null CPE language, stock decoding), with encoders loaded through hybrid_cpe.load_any (hybrid or
released class). The item-building block is copied verbatim from a20_access.py (that script executes on import).
Plan (env A20H_PLAN, "seed:backbone+iface,..."; default below):
  seed 11: held+hyb, held+hybp                                  (A20 already holds held+{table,upb,fac,shuf}, ceil+{table,facc} at s11)
  seed 12: held+fac, held+hyb, held+hybp, held+upb, held+table, ceil+facc
Parity gate (before the plan): held+fac and ceil+facc at seed 11 regenerated on 3 items each must be bitwise equal to the A20 wavs.
The expected key universe is written first; status COMPLETE only when every key exists.
env: DEVICE, HYB, HYBP (encoder run dirs), A20H_SMOKE=N (first N items), MAX_FRAMES (smoke only), GEN_BUDGET_S (default 2400)
usage: a20h_gen.py OUT_DIR"""
import hashlib
import io
import json
import os
import random as _random
import sys
import time
from pathlib import Path

S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
NEON = S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(NEON), str(S / "fable-experiments"), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
import safetensors.torch  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving  # noqa: E402
from neon_cpe.serving_bridge import generate_with_cpe  # noqa: E402
from upb_iface import acq  # noqa: E402
from upb_iface.data import read_manifest  # noqa: E402
from hybrid_cpe import load_any  # noqa: E402

OUT = Path(sys.argv[1]); DEV = os.environ.get("DEVICE", "cuda")
SMOKE = int(os.environ.get("A20H_SMOKE", "0")); MAXF = int(os.environ.get("MAX_FRAMES", "0"))
BUDGET = float(os.environ.get("GEN_BUDGET_S", "2400"))
RUNS = E / "worker-runtime/dgx1/runs"
A20GEN = RUNS / "A20-eval-20261205T004634Z/gen"
assert not (OUT / "results.json").exists(), "output exists"
(OUT / "wav").mkdir(parents=True, exist_ok=True)
t0 = time.time()
# ---- items: verbatim from weekend_dgx1/a20/a20_access.py (MAXR = 100) -------------------------------------------------
MAXR = 100
plan = json.load(open(S / "run/kab1b/plan.json"))
rows = read_manifest(S / "run/kab1b/kab_eval.jsonl", 0, [])
sys.path.insert(0, str(S / "regression/weekend_dgx1/a20"))
import a20_build as _AB  # noqa: E402
_clean = {}
for _r in rows:
    if not _AB.row_alias(_r):
        _clean.setdefault(_r["speaker"], []).append(_r)
dropped, _rows = [], []
for _r in rows:
    _m = sorted((m for m in _clean.get(_r["speaker"], []) if m["filename"] != _r["filename"]), key=lambda m: m["filename"])
    if not _m:
        dropped.append(_r["filename"]); continue
    _p = _m[_random.Random(f"20261201:{_r['filename']}").randrange(len(_m))]
    _rows.append({**_r, "prompt_audio": _p["audio"], "prompt_filename": _p["filename"]})
rows = _rows
by = {r["filename"]: r for r in rows}
items = []
for role in ("eval_seen_word", "eval_novel_word", "eval_twin"):
    for it in plan["roles"][role][:MAXR]:
        if it["filename"] in by:
            r = by[it["filename"]]
            items.append(dict(role=role, filename=r["filename"], language="kab", speaker=r["speaker"], ipa=r["ipa"],
                              prompt_audio=r["prompt_audio"], audio=r["audio"]))
assert items and all(it["prompt_audio"] != it["audio"] for it in items)
assert len(items) == 297, len(items)
if SMOKE:
    items = items[:SMOKE]
# ---- systems -------------------------------------------------------------------------------------------------------------
DELTAS = {"held": RUNS / "A20-train-held-20261204T234316Z/train/delta_001500.safetensors",
          "ceil": RUNS / "A20-train-ceiling-20261204T235809Z/train/delta_001500.safetensors"}
ENC = {"fac": RUNS / "A20-enc-ho-20261205T001121Z", "facc": RUNS / "A20-enc-ceil-20261205T003455Z",
       "upb": S / "checkpoints/20261201/bundles/UPB-23-seed1", "hyb": os.environ.get("HYB"), "hybp": os.environ.get("HYBP")}
DEFAULT_PLAN = "11:held+hyb,11:held+hybp,12:held+fac,12:held+hyb,12:held+hybp,12:held+upb,12:held+table,12:ceil+facc"
PLAN = [(int(a), b) for a, _, b in (x.partition(":") for x in os.environ.get("A20H_PLAN", DEFAULT_PLAN).split(","))]
need = {s.split("+")[1] for _, s in PLAN if s.split("+")[1] != "table"} | {"fac", "facc"}
for k in need:
    assert ENC.get(k) and (Path(ENC[k]) / "cpe_checkpoint.safetensors").exists(), f"encoder {k} missing: {ENC.get(k)}"
expected = [f"{s}|{it['filename']}|s{seed}" for bb in ("held", "ceil") for seed, s in PLAN if s.startswith(bb + "+") for it in items]
json.dump({"expected_keys": expected, "n": len(expected)}, open(OUT / "expected_keys.json", "w"))
print("expected clips", len(expected), flush=True)
if os.environ.get("A20H_PLAN_ONLY"):
    sys.exit(0)
kw_load = {"max_frames": MAXF} if MAXF else {}
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006, **kw_load)
CPES = {k: load_any(ENC[k], DEV) for k in need}
enc_sha = {k: hashlib.sha256((Path(ENC[k]) / "cpe_checkpoint.safetensors").read_bytes()).hexdigest() for k in need}


def gen(iface, it, seed):
    voice = tts.voice_latents(str(it["prompt_audio"]))
    if iface == "table":
        w = tts.generate([(it["ipa"], voice)], seed=seed)[0]
    else:
        kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
                  n_steps=tts.n_steps, max_frames=tts.max_frames, seed=seed)
        w = generate_with_cpe(tts.flow, CPES[iface], it["ipa"], voice, language=None, **kw)["waveform"]
    return np.asarray(w.detach().cpu() if hasattr(w, "detach") else w, dtype="float32").reshape(-1)


def parity_quantized(x, ref_path):
    """Compare at the archived WAV's sample representation, not unquantized floats."""
    info = sf.info(str(ref_path))
    if info.samplerate != tts.sr or info.channels != 1:
        return False, {"samplerate": info.samplerate, "channels": info.channels, "subtype": info.subtype}
    dtype = {"PCM_16": "int16", "PCM_24": "int32", "PCM_32": "int32"}.get(info.subtype, "float32")
    buf = io.BytesIO()
    sf.write(buf, x, info.samplerate, format=info.format, subtype=info.subtype)
    buf.seek(0)
    got, _ = sf.read(buf, dtype=dtype)
    ref, _ = sf.read(str(ref_path), dtype=dtype)
    return bool(got.shape == ref.shape and np.array_equal(got, ref)), {
        "samplerate": info.samplerate, "channels": info.channels, "subtype": info.subtype,
        "format": info.format, "samples": int(ref.shape[0]), "dtype": dtype,
    }


records, parity, done, stopped = [], {}, set(), None
for bb in ("held", "ceil"):          # the A20 order: held first, then ceil (delta +/- in place, as a20_access.py)
    delta = safetensors.torch.load_file(str(DELTAS[bb]))
    acq.apply_delta(tts.flow, delta, +1.0)
    try:
        if not MAXF:
            pi = "fac" if bb == "held" else "facc"
            ok = n = 0
            for it in items[:3]:
                ref_path = A20GEN / f"wav/{bb}+{pi}__{it['role']}__{it['filename']}__s11.wav"
                x = gen(pi, it, 11); n += 1
                same, meta = parity_quantized(x, ref_path)
                ok += int(same)
                parity.setdefault("details", {})[f"{bb}+{pi}|{it['filename']}"] = meta
            parity[f"{bb}+{pi}_a20_bitwise"] = f"{ok}/{n}"
            if ok != n:
                stopped = f"parity failed {bb}+{pi} {ok}/{n}"; acq.apply_delta(tts.flow, delta, -1.0); break
        for seed, s in [p for p in PLAN if p[1].startswith(bb + "+")]:
            iface = s.split("+")[1]
            for it in items:
                if time.time() - t0 > BUDGET:
                    stopped = f"generation budget {BUDGET}s reached"; break
                x = gen(iface, it, seed)
                rel = f"wav/{s}__{it['role']}__{it['filename']}__s{seed}.wav"
                sf.write(OUT / rel, x, tts.sr)
                records.append({"condition": f"{s}@{it['role']}", "model": s, "role": it["role"], "filename": it["filename"], "language": "kab",
                                "speaker": it["speaker"], "ipa": it["ipa"], "seed": seed, "file": rel, "prompt_filename": Path(it["prompt_audio"]).stem,
                                "frames": int(round(len(x) / tts.samples_per_frame)), "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames,
                                "duration_s": len(x) / tts.sr})
                done.add(f"{s}|{it['filename']}|s{seed}")
            if stopped:
                break
            print(bb, s, seed, len(records), round(time.time() - t0), flush=True)
    finally:
        if not stopped or "parity" not in stopped:
            acq.apply_delta(tts.flow, delta, -1.0)
    if stopped:
        break
missing = [k for k in expected if k not in done]
refs = [{"filename": it["filename"], "language": "kab", "ipa": it["ipa"], "audio": it["audio"]} for it in items]
status = "COMPLETE" if not missing and not stopped else "INCOMPLETE"
res = {"status": status, "schema": "kab-access/1+a20h", "stopped": stopped, "n_expected": len(expected), "n_records": len(records), "missing": missing[:50],
       "n_missing": len(missing), "parity": parity, "encoders": {k: str(ENC[k]) for k in need}, "encoder_sha256": enc_sha, "plan": PLAN, "items": len(items),
       "prompt_dropped": len(dropped), "device": DEV, "generation_s": round(time.time() - t0, 1), "references": refs, "records": records}
tmp = OUT / "results.json.tmp"
json.dump(res, open(tmp, "w"), ensure_ascii=False)
os.replace(tmp, OUT / "results.json")
print(json.dumps({k: res[k] for k in ("status", "n_expected", "n_records", "stopped", "parity", "generation_s")}))
print("DONE" if status == "COMPLETE" else "INCOMPLETE", len(records))
