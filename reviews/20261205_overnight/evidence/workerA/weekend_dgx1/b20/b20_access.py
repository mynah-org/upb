"""Track B5: does the RELEASED UPB-23 encoder (no training) reach what the backbone acquired? Tamil evaluation items
(held-out speakers) generated with 2 interfaces x backbones: the backbone's own token table ("table") and the released
feature encoder ("upb", which never saw Tamil and has no entry for the retroflex lateral / approximant except through
features), on Mixed23 and on Mixed23 + the Tamil adapter (4000 steps; the adapter's table rows are unused by the encoder
path). Table-only adaptation is included as the access-only reference. Output: results.json in the acquisition-readout
format, scored afterwards with the calibrated probes. usage: ta_upb.py OUT DEVICE [MAX_PER_ROLE]

B20-on-A copy (b20_access.py; PREREG weekend_dgx1/b20/PREREG_B20A.md). Changes only: items from the ta3_x plan / eval manifest copied
from worker B (weekend/b20/from_B/run_ta3_x, sha-verified), ONE backbone = Mixed23 + the B11 delta (env BACKBONE, applied in memory as
ta_upb applies the ta2 delta), interfaces table + released upb + env ENCODERS, generation seeds from env SEEDS (default 11,12)."""
import json, sys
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
OUT, DEV = Path(sys.argv[1]), sys.argv[2]; MAXR = int(sys.argv[3]) if len(sys.argv) > 3 else 60; (OUT / "wav").mkdir(parents=True, exist_ok=True)
XF = S / "weekend/b20/from_B/run_ta3_x"; plan = json.load(open(XF / "plan.json")); rows = [r for r in read_manifest(XF / "eval.jsonl", 0, []) if r["language"] == "ta"]; rows, _ = assign_prompts(rows, rows, 20261201); by = {r["filename"]: r for r in rows}
items = [dict(role=role, **{k: it[k] for k in ("filename", "language", "speaker")}, ipa=it["text"], prompt_audio=by[it["filename"]]["prompt_audio"], audio=by[it["filename"]]["audio"]) for role in ("eval_seen_word", "eval_novel_word", "eval_twin") for it in plan["roles"][role][:MAXR] if it["filename"] in by]
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006)
p = S / "checkpoints/20261201/bundles/UPB-23-seed1"; cpe = ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((p / "cpe_config.json").read_text())), safetensors.torch.load_file(str(p / "cpe_checkpoint.safetensors"))).eval().to(DEV)
import os
def load_enc(d): d = Path(d); return ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text())), safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))).eval().to(DEV)
CPES = {"upb": cpe}
for spec in os.environ.get("ENCODERS", "").split():
    k, _, v = spec.partition("="); CPES[k] = load_enc(v)
DL = S / "checkpoints/ta2_deltas"; MODELS0 = [("base", None, ("table", "upb")), ("lora4000", DL / "lora/delta_004000.safetensors", ("table", "upb")), ("lora500", DL / "lora/delta_000500.safetensors", ("upb",)), ("table4000", DL / "table_only/delta_004000.safetensors", ("table",))]
MODELS = [("b11", Path(os.environ["BACKBONE"]), ("table",) + tuple(CPES))]
SEEDS = [int(x) for x in os.environ.get("SEEDS", "11,12").split(",")]
records, lang_err = [], None
for name, path, ifaces in MODELS:
    delta = None if path is None else safetensors.torch.load_file(str(path))
    if delta is not None: acq.apply_delta(tts.flow, delta, +1.0)
    try:
        for n, it in enumerate(items):
            voice = tts.voice_latents(str(it["prompt_audio"]))
            for iface, seed in [(i, sd) for i in ifaces for sd in SEEDS]:
                if iface == "table": wave = tts.generate([(it["ipa"], voice)], seed=seed)[0]
                else:
                    kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps, max_frames=tts.max_frames, seed=seed)
                    try: wave = generate_with_cpe(tts.flow, CPES[iface], it["ipa"], voice, language="ta", **kw)["waveform"]
                    except Exception as ex: lang_err = repr(ex)[:200]; wave = generate_with_cpe(tts.flow, CPES[iface], it["ipa"], voice, language=None, **kw)["waveform"]
                x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1); m = f"{name}+{iface}"; rel = f"wav/{m}__{it['role']}__{it['filename']}__s{seed}.wav"; sf.write(OUT / rel, x, tts.sr)
                records.append({"condition": f"{m}@{it['role']}", "model": m, "role": it["role"], "filename": it["filename"], "language": "ta", "speaker": it["speaker"], "ipa": it["ipa"], "seed": seed, "file": rel, "frames": int(round(len(x) / tts.samples_per_frame)), "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames, "duration_s": len(x) / tts.sr})
            if n % 20 == 0: print(name, n, len(items), flush=True)
    finally:
        if delta is not None: acq.apply_delta(tts.flow, delta, -1.0)
refs = [{"filename": it["filename"], "language": "ta", "ipa": it["ipa"], "audio": it["audio"]} for it in items]
json.dump({"status": "COMPLETE", "schema": "upb-ta-upb/1", "models": [m for m, _, _ in MODELS], "encoder": "UPB-23-seed1 (released, unchanged)", "language_fallback_error": lang_err, "seeds": SEEDS, "backbone": os.environ.get("BACKBONE"), "encoders": os.environ.get("ENCODERS", ""), "references": refs, "records": records}, open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), "language_fallback_error", lang_err)
