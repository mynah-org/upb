"""Track B5: does the RELEASED UPB-23 encoder (no training) reach what the backbone acquired? Tamil evaluation items
(held-out speakers) generated with 2 interfaces x backbones: the backbone's own token table ("table") and the released
feature encoder ("upb", which never saw Tamil and has no entry for the retroflex lateral / approximant except through
features), on Mixed23 and on Mixed23 + the Tamil adapter (4000 steps; the adapter's table rows are unused by the encoder
path). Table-only adaptation is included as the access-only reference. Output: results.json in the acquisition-readout
format, scored afterwards with the calibrated probes. usage: ta_upb.py OUT DEVICE [MAX_PER_ROLE]"""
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
items, per_lang = [], {}
for line in open(S / "data/mls23prompt/proc/test.jsonl"):
    r = json.loads(line); lg = r["language"]
    if r["duration"] <= 8.0 and Path(r["prompt_audio"]).exists():
        per_lang[lg] = per_lang.get(lg, 0) + 1
        if per_lang[lg] <= MAXR: items.append(dict(role="replay23", filename=r["filename"], language=lg, speaker=r.get("speaker", ""), ipa=r["ipa"], prompt_audio=r["prompt_audio"], audio=r["audio"]))
sys.path[:0] = [str(S / "regression/short_utterance_20261202"), str(S / "fable-experiments/bin")]
import glob, short_diag as SD, leak as LK
from listening_pack import load_timed, read_mono
CTC = Path(sorted(glob.glob(str(E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))[0]); timed = load_timed(CTC)
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006)
p = S / "checkpoints/20261201/bundles/UPB-23-seed1"; cpe = ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((p / "cpe_config.json").read_text())), safetensors.torch.load_file(str(p / "cpe_checkpoint.safetensors"))).eval().to(DEV)
import os
def load_enc(d): d = Path(d); return ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text())), safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))).eval().to(DEV)
CPES = {"upb": cpe}
for spec in os.environ.get("ENCODERS", "").split():
    k, _, v = spec.partition("="); CPES[k] = load_enc(v)
DL = S / "checkpoints/ta2_deltas"; MODELS0 = [("base", None, ("table", "upb")), ("lora4000", DL / "lora/delta_004000.safetensors", ("table", "upb")), ("lora500", DL / "lora/delta_000500.safetensors", ("upb",)), ("table4000", DL / "table_only/delta_004000.safetensors", ("table",))]
MODELS = [("base", None, ("table",) + tuple(CPES)), ("lora4000", DL / "lora/delta_004000.safetensors", ("table",) + tuple(CPES))]
records, lang_err = [], None
for name, path, ifaces in MODELS:
    delta = None if path is None else safetensors.torch.load_file(str(path))
    if delta is not None: acq.apply_delta(tts.flow, delta, +1.0)
    try:
        for n, it in enumerate(items):
            voice = tts.voice_latents(str(it["prompt_audio"]))
            for iface in ifaces:
                if iface == "table": wave = tts.generate([(it["ipa"], voice)], seed=11)[0]
                else:
                    kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps, max_frames=tts.max_frames, seed=11)
                    try: wave = generate_with_cpe(tts.flow, CPES[iface], it["ipa"], voice, language=it["language"], **kw)["waveform"]
                    except Exception as ex: lang_err = repr(ex)[:200]; wave = generate_with_cpe(tts.flow, CPES[iface], it["ipa"], voice, language=None, **kw)["waveform"]
                x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1); m = f"{name}+{iface}"; rel = f"wav/{m}__{it['role']}__{it['filename']}__s11.wav"; sf.write(OUT / rel, x, tts.sr)
                records.append({"condition": f"{m}@{it['role']}", "model": m, "role": it["role"], "filename": it["filename"], "language": it["language"], "speaker": it["speaker"], "ipa": it["ipa"], "seed": 11, "file": rel, **SD.timing(OUT / rel), **(lambda h: {"hyp": h, "per": LK.score(h, it["ipa"], "")["per"]})("".join(p_ for p_, _ in timed(*read_mono(OUT / rel))) if len(x) > 0.2 * tts.sr else ""), "frames": int(round(len(x) / tts.samples_per_frame)), "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames, "duration_s": len(x) / tts.sr})
            if n % 20 == 0: print(name, n, len(items), flush=True)
    finally:
        if delta is not None: acq.apply_delta(tts.flow, delta, -1.0)
refs = [{"filename": it["filename"], "language": "ta", "ipa": it["ipa"], "audio": it["audio"]} for it in items]
json.dump({"status": "COMPLETE", "schema": "upb-ta-upb/1", "models": [m for m, _, _ in MODELS], "encoder": "UPB-23-seed1 (released, unchanged)", "language_fallback_error": lang_err, "seeds": [11], "references": refs, "records": records}, open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), "language_fallback_error", lang_err)
