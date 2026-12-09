"""KR1 / KR4: Kabyle access readout. Kabyle evaluation items (held-out speakers; plan run/kab1b roles eval_seen_word,
eval_novel_word, eval_twin; up to MAX_PER_ROLE each, same items for every condition) generated with backbone x text-side
conditions: backbones "base" = Mixed23, "kab" = Mixed23 + the Kabyle adapter delta (K1-kab1b-lora step 4000, applied in
memory; bit-identical to checkpoints/kab1b_merged/hf_v3_kab_lora4000, checked on CPU); text sides "table" = the
backbone's own token table, "upb" = released UPB-23 seed1, plus encoders named in env ENCODERS ("name=dir ...").
Which text sides run on which backbone: env IFACES "base=table,upb kab=table,upb". Seed 11; null language for the
encoder (kab is not one of its languages). Prompt: another recording of the same speaker (upb_iface.data.assign_prompts,
seed 20261201). Output: results.json (records + real references) for kab_probe_score.py.
usage: kab_access.py OUT DEVICE [MAX_PER_ROLE]

A20 copy (a20_access.py; PREREG weekend_dgx1/a20/PREREG_A20.md). Changes only: (1) backbones from env BACKBONES
"name=delta.safetensors ..." ("base" = Mixed23) instead of the fixed K1 delta; (2) every prompt is an alias-free (no ðˤ in
any alias, a20_build.row_alias) recording of the same speaker, seed 20261201, so no eval prompt carries the held-out phone;
items whose speaker has none are dropped and counted."""
import json, sys, os, time
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"), str(S / "fable-experiments")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
from neon_cpe.serving_bridge import generate_with_cpe
from upb_iface import acq
from upb_iface.data import assign_prompts, read_manifest

OUT, DEV = Path(sys.argv[1]), sys.argv[2]
MAXR = int(sys.argv[3]) if len(sys.argv) > 3 else 100
MAXF = int(os.environ.get("MAX_FRAMES", "0"))  # smoke only
(OUT / "wav").mkdir(parents=True, exist_ok=True)
t0 = time.time()
plan = json.load(open(S / "run/kab1b/plan.json"))
rows = read_manifest(S / "run/kab1b/kab_eval.jsonl", 0, [])
sys.path.insert(0, str(S / "regression/weekend_dgx1/a20"))
import random as _random
import a20_build as _AB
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
kw_load = {"max_frames": MAXF} if MAXF else {}
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006, **kw_load)


def load_enc(d):
    d = Path(d)
    return ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text())),
                                                 safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))).eval().to(DEV)


CPES = {"upb": load_enc(S / "checkpoints/20261201/bundles/UPB-23-seed1")}
for spec in os.environ.get("ENCODERS", "").split():
    k, _, v = spec.partition("=")
    CPES[k] = load_enc(v)
IF = {}
for s in os.environ.get("IFACES", "base=table,upb kab=table,upb").split():
    b, _, v = s.partition("=")
    IF[b] = tuple(x for x in v.split(",") if x)
BK = [tuple(x.split("=", 1)) for x in os.environ.get("BACKBONES", "base=base").split()]
MODELS = [(b, None if p == "base" else Path(p), tuple(i for i in IF.get(b, ()) if i == "table" or i in CPES)) for b, p in BK if b in IF]
skipped = {b: [i for i in IF[b] if i != "table" and i not in CPES] for b in IF}
print("models", MODELS, "skipped", skipped, "items", len(items), flush=True)
records = []
for name, path, ifaces in MODELS:
    delta = None if path is None else safetensors.torch.load_file(str(path))
    if delta is not None:
        acq.apply_delta(tts.flow, delta, +1.0)
    try:
        for n, it in enumerate(items):
            voice = tts.voice_latents(str(it["prompt_audio"]))
            for iface in ifaces:
                if iface == "table":
                    wave = tts.generate([(it["ipa"], voice)], seed=11)[0]
                else:
                    kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
                              n_steps=tts.n_steps, max_frames=tts.max_frames, seed=11)
                    wave = generate_with_cpe(tts.flow, CPES[iface], it["ipa"], voice, language=None, **kw)["waveform"]
                x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1)
                m = f"{name}+{iface}"
                rel = f"wav/{m}__{it['role']}__{it['filename']}__s11.wav"
                sf.write(OUT / rel, x, tts.sr)
                records.append({"condition": f"{m}@{it['role']}", "model": m, "role": it["role"], "filename": it["filename"], "language": "kab",
                                "speaker": it["speaker"], "ipa": it["ipa"], "seed": 11, "file": rel, "prompt_filename": Path(it["prompt_audio"]).stem,
                                "frames": int(round(len(x) / tts.samples_per_frame)), "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames,
                                "duration_s": len(x) / tts.sr})
            if n % 25 == 0:
                print(name, n, len(items), round(time.time() - t0), flush=True)
    finally:
        if delta is not None:
            acq.apply_delta(tts.flow, delta, -1.0)
refs = [{"filename": it["filename"], "language": "kab", "ipa": it["ipa"], "audio": it["audio"]} for it in items]
json.dump({"status": "COMPLETE", "schema": "kab-access/1", "models": sorted({r["model"] for r in records}),
           "backbones": os.environ.get("BACKBONES", ""), "encoders": os.environ.get("ENCODERS", ""), "ifaces": os.environ.get("IFACES", ""), "skipped_text_sides": skipped,
           "items": len(items), "items_by_role": {r: sum(it["role"] == r for it in items) for r in ("eval_seen_word", "eval_novel_word", "eval_twin")},
           "prompt_dropped": len(dropped), "seeds": [11], "generation_s": round(time.time() - t0, 1), "references": refs, "records": records},
          open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), "items", len(items), "s", round(time.time() - t0))
