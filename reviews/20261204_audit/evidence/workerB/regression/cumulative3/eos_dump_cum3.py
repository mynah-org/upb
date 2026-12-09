# CUM3 COPY of regression/ta_eos/refit/eos_dump_ta.py (untouched); only change: the model dir comes from env CUM3_MODEL_DIR
# (merged Tamil backbone for the sequential arms, Mixed23 for joint). Items, regime, labels: unchanged.
"""COPY of worker A regression/short_utterance_20261202/eos_dump.py (2026-12-04, regression/ta_eos/refit) for the
Tamil-ADAPTED backbone: the Tamil delta (argv[6]) is merged into the weights, one system ("adapted", plain serving
decoder, no feature encoder), one regime (cfg 2 = the serving / gate regime), the playbook items (MLS rows that are in
the ta3 plan are excluded) + Tamil TRAINING rows of run/ta3 (60 with <= 3 words, 40 with >= 6 words; never an
evaluation row; prompt = the trainer's own prompt assignment, voice latents as the evaluation computes them).
Labelling code unchanged. usage: eos_dump_ta.py OUT DEVICE SHARD NSHARDS MAX_ITEMS DELTA.safetensors

Original docstring follows.
Track A1: EOS head refit (the D1 procedure of the 21-language model) transferred to Mixed23 / UPB-23. Step 1: trajectories.
Every item is generated with the EOS head SILENCED for a fixed number of frames past the expected length, and the state the
head reads at every step (the guidance-combined z) is saved together with the original logit. Labels come from the audio:
content end = recogniser time of the phone aligned to the LAST reference phone (the whole text was spoken), accepted only
if that phone is aligned, the phone error of the hypothesis up to that time is < 0.5 and the energy end is not earlier by
more than 0.5 s. Frames up to content end - 0.1 s are "keep going", frames from content end + 0.3 s are "should have
stopped" (whatever the model does afterwards: silence, babble or prompt echo). Output is in the dump / label format of
eos_head_refit.py (fit is reused unchanged, branch cfg with zc = zu = the combined state).
usage: eos_dump.py OUT DEVICE SHARD NSHARDS [MAX_ITEMS]"""
import json, sys, hashlib, unicodedata, glob
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"; D = S / "regression/short_utterance_20261202"; TE = S / "regression/ta_eos"
sys.path[:0] = [str(S / "fable-experiments/release_upb/local_short_safe"), str(D), str(S / "release/pocket-tts-upb"), str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"), str(S / "fable-experiments"), str(S / "fable-experiments/bin")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
from neon_cpe.serving_bridge import generate_with_cpe
import prompt_guard as G, g2p_espeak as ES, short_diag as SD, leak as LK
from listening_pack import load_timed, locate, read_mono
from upb_iface.ipa import phone_string
OUT, DEV, SH, NS = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); MAXI = int(sys.argv[5]); DELTA = Path(sys.argv[6])
CTC = Path(sorted(glob.glob(str(E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))[0])
R = S / "run"; items = []
ours = json.load(open(R / "release_pack_20261202_extra2/words_ours.json")); var = json.load(open(R / "release_pack_20261202_variety/ours.json")); ex = json.load(open(R / "release_pack_20261202_extra/extra.json"))
W2 = {w["id"]: w for w in json.load(open(D / "words2.json"))}; seen = set()
CAR = {"sw": ("ninasˈema nˈeno {w}", "nˈeno {w} ni zˈuri", "{w} ni nˈeno zˈuri"), "es": ("digo la palabra {t}", "la palabra {t} es bonita", "{t} es una palabra bonita"), "de": ("ich sage das Wort {t}", "das Wort {t} ist schön", "{t} ist ein schönes Wort"), "fr": ("je dis le mot {t}", "le mot {t} est joli", "{t} est un joli mot"), "tr": ("kelime şu {t}", "ben {t} diyorum", "{t} güzel bir kelime")}
def carrier(lg, ipa, k):
    if lg == "sw": return CAR[lg][k].format(w=ipa)
    ES.set_voice(lg); a, b = CAR[lg][k].split("{t}"); return ((ES.sentence_ipa(a.strip()) + " " if a.strip() else "") + ipa + (" " + ES.sentence_ipa(b.strip()) if b.strip() else "")).strip()
def add(i, kind, lg, ipa, voice): items.append({"id": i, "kind": kind, "language": lg, "ipa": ipa, "voice": str(voice)})
for r in ours + [dict(r, language=W2[r["id"]]["language"]) for r in var if not r["alt"]]:
    if r["id"] in seen: continue
    seen.add(r["id"]); lg = r["language"]; vp = S / f"voicebank/v1/wav/{lg}.wav"
    if not vp.exists(): continue
    add(r["id"], "word", lg, r["ipa"], vp)
    if lg in CAR:
        for k, n in ((0, "final"), (2, "initial")): add(f"{r['id']}_c{n}", "carrier", lg, carrier(lg, r["ipa"], k), vp)
for r in ex:
    vp = S / f"voicebank/v1/wav/{r['language']}.wav"
    if r["id"] not in seen and vp.exists(): seen.add(r["id"]); add(r["id"], "short_sentence", r["language"], r["ipa"], vp)
per_lang = {}
PLAN = json.load(open(R / "ta3/plan.json")); PLANNED = {x["filename"] for v in PLAN["roles"].values() for x in v}
for line in open(S / "data/mls23prompt/proc/test.jsonl"):
    r = json.loads(line); lg = r["language"]
    if r["filename"] in PLANNED: continue
    if r["duration"] <= 8.0 and per_lang.get(lg, 0) < 6 and Path(r["prompt_audio"]).exists(): per_lang[lg] = per_lang.get(lg, 0) + 1; add("mls_" + r["filename"], "sentence", lg, r["ipa"], r["prompt_audio"])
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
for it in items: it["split"] = "eval" if h(it["id"].split("_c")[0]) % 4 == 0 else "fit"
import random as _rnd
from upb_iface.data import assign_prompts as _ap, read_manifest as _rm
_tr = _rm(R / "ta3/train.jsonl", 0, []); _tr, _ = _ap(_tr, _tr, 20261201)
_ta = [r for r in _tr if r["language"] == "ta" and r["filename"] not in {x["filename"] for k, v in PLAN["roles"].items() if k.startswith("eval") for x in v}]
_g = _rnd.Random(20261204); _sh = [r for r in _ta if len(r["ipa"].split()) <= 3]; _lo = [r for r in _ta if len(r["ipa"].split()) >= 6]
for r in _g.sample(_sh, 60) + _g.sample(_lo, 40):
    items.append({"id": "ta_" + r["filename"], "kind": "ta_short" if len(r["ipa"].split()) <= 3 else "ta_sentence", "language": "ta", "ipa": r["ipa"], "voice": str(r["prompt_audio"]), "split": "fit", "tts_voice": True})
import os as _os
if _os.environ.get("TA_FIRST"): items = [it for it in items if it["language"] == "ta"] + [it for it in items if it["language"] != "ta"]
items = [it for n, it in enumerate(items) if n % NS == SH][:MAXI]
class Sched:
    def __init__(self, a, b, n): self.a, self.b, self.n, self.k = a, b, n, 0
    def __ne__(self, o): return True
    def __mul__(self, t): self.k += 1; return (self.a if self.k <= self.n else self.b) * t
    __rmul__ = __mul__
class Rec(torch.nn.Module):
    """records the state the EOS head reads and its original logit; never lets it fire"""
    def __init__(self, inner): super().__init__(); self.inner, self.z, self.lg = inner, [], []
    def forward(self, z):
        y = self.inner(z); self.z.append(z.detach().float().cpu().reshape(-1).numpy()); self.lg.append(float(y.reshape(-1)[0])); return y - 1e4
import os as _os2; MD = Path(_os2.environ.get("CUM3_MODEL_DIR", str(E / "upb-remote/hf_v3")))  # CUM3 copy: model dir of the cumulative arm
tts = serving.PhonemeBatchTTS.load(MD, device=DEV, tokenizer=str(MD / "tokenizer.json"), n_bins=4006)
from upb_iface import acq as _acq
_d = safetensors.torch.load_file(str(DELTA)); assert not any("out_eos" in k for k in _d), "delta touches the head"
_acq.apply_delta(tts.flow, _d, +1.0)
rec = Rec(tts.flow.out_eos); tts.flow.out_eos = rec; MAXF = tts.max_frames
cpe = None  # feature-encoder system not run in this copy
timed = load_timed(CTC); REG = {"cfg2": 2.0}
lat = {}; idx = open(OUT / f"index_{SH}.jsonl", "a") if OUT.mkdir(parents=True, exist_ok=True) is None else None
done = {(r["id"], r["regime"], r["system"]) for f in OUT.glob("index_*.jsonl") for r in map(json.loads, open(f))}
for n, it in enumerate(items):
    lg, ipa = it["language"], it["ipa"]; ph = phone_string(ipa); nph = SD.nphones(ipa); exp = nph * 0.085 * 12.5; N = int(min(MAXF, 1.6 * exp + 20))
    if it["voice"] not in lat: lat[it["voice"]] = tts.voice_latents(it["voice"]) if it.get("tts_voice") else G.voice_latents(tts, it["voice"], 10.0)[0]
    L = lat[it["voice"]]
    for rg, c in REG.items():
        for system in ("adapted",):
            if (it["id"], rg, system) in done: continue
            tts.cfg = Sched(*c) if isinstance(c, tuple) else c; tts.max_frames = N; rec.z, rec.lg = [], []
            if system == "adapted": wave = tts.generate([(ipa, L)], seed=11)[0]
            else: wave = generate_with_cpe(tts.flow, cpe, ipa, L, language=lg, mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps, max_frames=N, seed=11)["waveform"]
            tts.max_frames = MAXF; x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1)
            tag = f"{rg}_{system}"; d = OUT / "dump" / tag / lg; d.mkdir(parents=True, exist_ok=True); w = OUT / "wav" / tag; w.mkdir(parents=True, exist_ok=True)
            Z = np.stack(rec.z); np.savez_compressed(d / f"{it['id']}.v.npz", zc=Z, zu=Z, cfg=np.float32(1.0), logit=np.asarray(rec.lg, dtype="float32"))
            f = w / f"{it['id']}.wav"; sf.write(f, x, tts.sr); t = SD.timing(f); wv, sr = read_mono(f)
            hyp = timed(wv, sr); heard, tend, how = locate(timed, wv, sr, ipa, len(ph) - 1)
            energy_end = t.get("total_s", len(x) / tts.sr) - t.get("trail_s", 0.0)
            lab = {"ok": False, "text": ipa, "kind": it["kind"], "split": it["split"], "n_steps": len(rec.lg), "energy_end": round(float(energy_end), 3), "orig_first_fire": next((k for k, v in enumerate(rec.lg) if v > tts.eos_threshold), None)}
            if tend is None or how != "aligned": lab["why"] = "last_phone_not_aligned"
            else:
                pre = "".join(p_ for p_, tt in hyp if tt <= tend + 0.03); per = LK.score(pre, ipa, "")["per"]; lab.update(ctc_end=round(float(tend), 3), cer=per)
                if per >= 0.5: lab["why"] = "asr_mismatch"
                elif energy_end < tend - 0.5: lab["why"] = "ends_disagree"
                else: lab.update(ok=True, end_min=round(float(tend), 3), end_max=round(float(max(tend, min(energy_end, tend + 0.3))), 3))
            row = {"id": it["id"], "regime": rg, "system": system, "language": lg, **lab}; idx.write(json.dumps(row, ensure_ascii=False) + "\n"); idx.flush()
    if n % 10 == 0: print(n, len(items), flush=True)
print("DONE", SH)
