"""KR5: preservation of the 23 original languages under the Kabyle realignment, CLEAN conditioning only.
Items: data/eval_clean/clean/test.jsonl (continuation splits: prompt = start of the recording, target = rest; or an
independent recording of the same reader). Rows whose prompt file is the target file, or whose recovery condition is not
"clean", are refused. All rows of the calibrated languages (cs de en es fr it), up to N_OTHER (default 12) of each other
language. Pairings (env PAIRINGS, "backbone+side ..."): backbones base = Mixed23, kab = Mixed23 + Kabyle adapter delta
(in memory); sides table / upb (released UPB-23 seed1) / encoders in env ENCODERS ("name=dir"). Same items, prompt and
seed (11) for every pairing. Per record: recognised phones (wav2vec2 espeak recogniser, timed), PER (leak.score),
timing (active_s etc.), frame cap, frames, voice_cos (preservation.py log-mel statistic vs the real target recording).
usage: kab_preserve.py OUT DEVICE [N_OTHER] [N_CAL]"""
import json, sys, os, time, glob
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"),
                str(S / "fable-experiments"), str(S / "fable-experiments/r1_acquisition")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
from neon_cpe.serving_bridge import generate_with_cpe
from upb_iface import acq
from preservation import logmel_stats, cos
sys.path[:0] = [str(S / "regression/short_utterance_20261202"), str(S / "fable-experiments/bin")]
import short_diag as SD, leak as LK
from listening_pack import load_timed, read_mono

OUT, DEV = Path(sys.argv[1]), sys.argv[2]
N_OTHER = int(sys.argv[3]) if len(sys.argv) > 3 else 12
N_CAL = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
MAXF = int(os.environ.get("MAX_FRAMES", "0"))  # smoke only
CAL = {"cs", "de", "en", "es", "fr", "it"}
(OUT / "wav").mkdir(parents=True, exist_ok=True)
t0 = time.time()
items, per_lang, refused = [], {}, []
for line in open(S / "data/eval_clean/clean/test.jsonl"):
    r = json.loads(line)
    lg = r["language"]
    if r["prompt_audio"] == r["audio"] or r.get("recovery", {}).get("condition") != "clean":
        refused.append(r["filename"]); continue
    per_lang[lg] = per_lang.get(lg, 0) + 1
    if per_lang[lg] <= (N_CAL if lg in CAL else N_OTHER):
        items.append(dict(filename=r["filename"], language=lg, speaker=r.get("speaker", ""), ipa=r["ipa"], prompt_audio=r["prompt_audio"], audio=r["audio"],
                          prompt_kind=r.get("recovery", {}).get("kind")))
CTC = Path(sorted(glob.glob(str(E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))[0])
timed = load_timed(CTC)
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
want = os.environ.get("PAIRINGS", "base+table base+upb base+realign kab+realign kab+table").split()
skipped = [p for p in want if p.split("+")[1] != "table" and p.split("+")[1] not in CPES]
DELTA = S / "checkpoints/kab1b_deltas/lora/delta_004000.safetensors"
MODELS = [(b, None if b == "base" else DELTA, tuple(p.split("+")[1] for p in want if p.split("+")[0] == b and p not in skipped)) for b in ("base", "kab")]
print("models", MODELS, "skipped", skipped, "items", len(items), flush=True)
real = {}
records = []
for name, path, sides in MODELS:
    if not sides:
        continue
    delta = None if path is None else safetensors.torch.load_file(str(path))
    if delta is not None:
        acq.apply_delta(tts.flow, delta, +1.0)
    try:
        for n, it in enumerate(items):
            voice = tts.voice_latents(str(it["prompt_audio"]))
            if it["filename"] not in real:
                real[it["filename"]] = logmel_stats(Path(it["audio"]))
            for side in sides:
                if side == "table":
                    wave = tts.generate([(it["ipa"], voice)], seed=11)[0]
                else:
                    kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
                              n_steps=tts.n_steps, max_frames=tts.max_frames, seed=11)
                    wave = generate_with_cpe(tts.flow, CPES[side], it["ipa"], voice, language=it["language"], **kw)["waveform"]
                x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1)
                m = f"{name}+{side}"
                rel = f"wav/{m}__{it['filename']}__s11.wav"
                sf.write(OUT / rel, x, tts.sr)
                hyp = "".join(p_ for p_, _ in timed(*read_mono(OUT / rel))) if len(x) > 0.2 * tts.sr else ""
                g = logmel_stats(OUT / rel)
                vc = None if g is None or real[it["filename"]] is None else float(cos(g, real[it["filename"]]))
                records.append({"model": m, "filename": it["filename"], "language": it["language"], "speaker": it["speaker"], "ipa": it["ipa"],
                                "prompt_kind": it["prompt_kind"], "seed": 11, "file": rel, **SD.timing(OUT / rel), "hyp": hyp,
                                "per": LK.score(hyp, it["ipa"], "")["per"], "voice_cos": vc,
                                "frames": int(round(len(x) / tts.samples_per_frame)), "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames,
                                "duration_s": len(x) / tts.sr})
            if n % 25 == 0:
                print(name, n, len(items), round(time.time() - t0), flush=True)
    finally:
        if delta is not None:
            acq.apply_delta(tts.flow, delta, -1.0)
json.dump({"status": "COMPLETE", "schema": "kab-preserve/1", "pairings": sorted({r["model"] for r in records}), "skipped_pairings": skipped,
           "encoders": os.environ.get("ENCODERS", ""), "items": len(items), "refused_rows": refused, "seeds": [11],
           "generation_s": round(time.time() - t0, 1), "records": records}, open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), "items", len(items), "s", round(time.time() - t0))
