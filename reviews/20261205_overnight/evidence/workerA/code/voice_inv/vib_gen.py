"""VI-B evaluation generation (GPU, generation only) for one backbone = Mixed23 (+ a delta, in memory), TABLE path (the
backbone's own token table: every arm trains its table with its LoRA, so no encoder realignment is needed; H1KV-x showed
the table path is gated like the realigned encoder: VE +.365 vs +.271). Pre-registered: regression/voice_inv/PREREG_VI_B_20261204.md.
Parts (env VI_PARTS, default "h1kv,access,preserve"):
  h1kv     every text of the sub2x2 pairs of regression/reuse_h1kv/items_x.json, host voice (condition "host") and the
           pair's Kabyle voice ("hosttag_kabvoice"); as h1_gen.py (seed 11, full prompts, no cropping)
  access   Kabyle in-language items as regression/kab_realign/kab_access.py (plan run/kab1b roles eval_seen_word /
           eval_novel_word / eval_twin, up to 100 each, prompt = another recording of the same speaker, seed 11)
  preserve calibrated languages (cs de en es fr it) of data/eval_clean/clean/test.jsonl as kab_preserve.py (N_OTHER = 0):
           recogniser phones, PER (leak.score), timing, voice_cos
Output: OUT/{h1kv,access,preserve}/results.json in the formats of h1_gen.py / kab_access.py / kab_preserve.py, model
name "<LABEL>+table" (system for h1kv).
Encoder path (env VI_ENCODER = an exported encoder dir with cpe_config.json + cpe_checkpoint.safetensors; added for the
CC replication, PREREG_VI_B_CC_REP_20261204.md): the same items / prompts / seed through neon_cpe generate_with_cpe with
the language-tag rules of the existing encoder evaluations: h1kv = the host text's language tag in both conditions
(h1kvx_gen.py "hosttag"), access = null tag (kab_access.py), preserve = the row's language (kab_preserve.py). Model /
system name "<LABEL>+enc". Unset = table path exactly as before.
usage: vib_gen.py OUT DEVICE LABEL DELTA|none   (env MAX_FRAMES, VI_MAXT for smoke)"""
import glob, json, os, sys, time
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "fable-experiments"), str(S / "fable-experiments/r1_acquisition")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from upb_iface import acq
from upb_iface.data import assign_prompts, read_manifest

OUT, DEV, LABEL, DPATH = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
PARTS = os.environ.get("VI_PARTS", "h1kv,access,preserve").split(",")
MAXF = int(os.environ.get("MAX_FRAMES", "0"))
MAXT = int(os.environ.get("VI_MAXT", "0"))
SEED = 11
t0 = time.time()
kw_load = {"max_frames": MAXF} if MAXF else {}
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006, **kw_load)
delta = None
if DPATH != "none":
    delta = safetensors.torch.load_file(DPATH)
    acq.apply_delta(tts.flow, delta, +1.0)
ENC_DIR = os.environ.get("VI_ENCODER", "")
CPE = None
if ENC_DIR:
    sys.path.insert(0, str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"))
    from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
    from neon_cpe.serving_bridge import generate_with_cpe
    CPE = ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((Path(ENC_DIR) / "cpe_config.json").read_text())),
                                                safetensors.torch.load_file(str(Path(ENC_DIR) / "cpe_checkpoint.safetensors"))).eval().to(DEV)
M = f"{LABEL}+enc" if ENC_DIR else f"{LABEL}+table"


def gen(ipa, prompt, tag=None):
    if CPE is not None:
        w = generate_with_cpe(tts.flow, CPE, ipa, tts.voice_latents(str(prompt)), language=tag, mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp,
                              eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps,
                              max_frames=tts.max_frames, seed=SEED)["waveform"]
    else:
        w = tts.generate([(ipa, tts.voice_latents(str(prompt)))], seed=SEED)[0]
    return np.asarray(w.detach().cpu() if hasattr(w, "detach") else w, dtype="float32").reshape(-1)


def frames(x):
    return int(round(len(x) / tts.samples_per_frame)), len(x) / tts.samples_per_frame >= tts.max_frames


try:
    if "h1kv" in PARTS:
        O = OUT / "h1kv"; (O / "wav").mkdir(parents=True, exist_ok=True)
        it = json.load(open(S / "regression/reuse_h1kv/items_x.json", encoding="utf-8"))
        texts = {t["text_id"]: t for t in it["texts"]}
        kabvoice, tids = {}, []
        for p in sorted((p for p in it["pairs"] if p.get("sub2x2")), key=lambda p: (p["unit"], p["pair_id"])):
            for k in (p["edited"], p["control"]):
                kabvoice.setdefault(k, p["kab_voice"])
                if k not in tids:
                    tids.append(k)
        tids = tids[:MAXT] if MAXT else tids
        recs = []
        for cond in ("host", "hosttag_kabvoice"):
            for tid in tids:
                t = texts[tid]
                v = kabvoice[tid] if cond.endswith("kabvoice") else t["prompt_audio"]
                x = gen(t["ipa"], v, t["language"])
                rel = f"wav/{M}__{cond}__{tid}__s{SEED}.wav"
                sf.write(O / rel, x, tts.sr)
                fr, cap = frames(x)
                recs.append({"system": M, "condition": cond, "text_id": tid, "language": t["language"], "tag": t["language"] if CPE is not None else None, "voice": str(v), "ipa": t["ipa"],
                             "file": rel, "seed": SEED, "frames": fr, "hit_max_frames": cap, "duration_s": len(x) / tts.sr})
            print("h1kv", cond, len(recs), round(time.time() - t0), flush=True)
        json.dump({"status": "COMPLETE", "schema": "h1-gen/1", "label": LABEL, "delta": DPATH, "encoder": ENC_DIR or None, "seed": SEED, "n_records": len(recs), "records": recs,
                   "not_generated": []}, open(O / "results.json", "w"), ensure_ascii=False)

    if "access" in PARTS:
        O = OUT / "access"; (O / "wav").mkdir(parents=True, exist_ok=True)
        plan = json.load(open(S / "run/kab1b/plan.json"))
        rows = read_manifest(S / "run/kab1b/kab_eval.jsonl", 0, [])
        rows, dropped = assign_prompts(rows, rows, 20261201)
        by = {r["filename"]: r for r in rows}
        items = []
        for role in ("eval_seen_word", "eval_novel_word", "eval_twin"):
            for x in plan["roles"][role][:(MAXT or 100)]:
                if x["filename"] in by:
                    r = by[x["filename"]]
                    items.append(dict(role=role, filename=r["filename"], language="kab", speaker=r["speaker"], ipa=r["ipa"], prompt_audio=r["prompt_audio"], audio=r["audio"]))
        assert items and all(i["prompt_audio"] != i["audio"] for i in items)
        recs = []
        for i in items:
            x = gen(i["ipa"], i["prompt_audio"])
            rel = f"wav/{M}__{i['role']}__{i['filename']}__s{SEED}.wav"
            sf.write(O / rel, x, tts.sr)
            fr, cap = frames(x)
            recs.append({"condition": f"{M}@{i['role']}", "model": M, "role": i["role"], "filename": i["filename"], "language": "kab", "speaker": i["speaker"],
                         "ipa": i["ipa"], "seed": SEED, "file": rel, "prompt_filename": Path(i["prompt_audio"]).stem, "frames": fr, "hit_max_frames": cap,
                         "duration_s": len(x) / tts.sr})
        print("access", len(recs), round(time.time() - t0), flush=True)
        refs = [{"filename": i["filename"], "language": "kab", "ipa": i["ipa"], "audio": i["audio"]} for i in items]
        json.dump({"status": "COMPLETE", "schema": "kab-access/1", "models": [M], "items": len(items),
                   "items_by_role": {r: sum(i["role"] == r for i in items) for r in ("eval_seen_word", "eval_novel_word", "eval_twin")},
                   "prompt_dropped": len(dropped), "seeds": [SEED], "generation_s": round(time.time() - t0, 1), "references": refs, "records": recs},
                  open(O / "results.json", "w"), ensure_ascii=False)

    if "preserve" in PARTS:
        sys.path[:0] = [str(S / "regression/short_utterance_20261202"), str(S / "fable-experiments/bin")]
        import short_diag as SD, leak as LK
        from listening_pack import load_timed, read_mono
        from preservation import logmel_stats, cos
        O = OUT / "preserve"; (O / "wav").mkdir(parents=True, exist_ok=True)
        CAL = {"cs", "de", "en", "es", "fr", "it"}
        items, refused = [], []
        for line in open(S / "data/eval_clean/clean/test.jsonl"):
            r = json.loads(line)
            if r["prompt_audio"] == r["audio"] or r.get("recovery", {}).get("condition") != "clean":
                refused.append(r["filename"]); continue
            if r["language"] in CAL:
                items.append(dict(filename=r["filename"], language=r["language"], speaker=r.get("speaker", ""), ipa=r["ipa"], prompt_audio=r["prompt_audio"],
                                  audio=r["audio"], prompt_kind=r.get("recovery", {}).get("kind")))
        if MAXT:
            seen, keep = {}, []
            for i in items:
                seen[i["language"]] = seen.get(i["language"], 0) + 1
                if seen[i["language"]] <= 1:
                    keep.append(i)
            items = keep
        CTC = Path(sorted(glob.glob(str(E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")))[0])
        timed = load_timed(CTC)
        recs, real = [], {}
        for i in items:
            x = gen(i["ipa"], i["prompt_audio"], i["language"])
            rel = f"wav/{M}__{i['filename']}__s{SEED}.wav"
            sf.write(O / rel, x, tts.sr)
            if i["filename"] not in real:
                real[i["filename"]] = logmel_stats(Path(i["audio"]))
            hyp = "".join(p_ for p_, _ in timed(*read_mono(O / rel))) if len(x) > 0.2 * tts.sr else ""
            g = logmel_stats(O / rel)
            vc = None if g is None or real[i["filename"]] is None else float(cos(g, real[i["filename"]]))
            fr, cap = frames(x)
            recs.append({"model": M, "filename": i["filename"], "language": i["language"], "speaker": i["speaker"], "ipa": i["ipa"], "prompt_kind": i["prompt_kind"],
                         "seed": SEED, "file": rel, **SD.timing(O / rel), "hyp": hyp, "per": LK.score(hyp, i["ipa"], "")["per"], "voice_cos": vc,
                         "frames": fr, "hit_max_frames": cap, "duration_s": len(x) / tts.sr})
        print("preserve", len(recs), round(time.time() - t0), flush=True)
        json.dump({"status": "COMPLETE", "schema": "kab-preserve/1", "pairings": [M], "skipped_pairings": [], "encoders": ENC_DIR, "items": len(items),
                   "refused_rows": refused, "seeds": [SEED], "generation_s": round(time.time() - t0, 1), "records": recs}, open(O / "results.json", "w"), ensure_ascii=False)
finally:
    if delta is not None:
        acq.apply_delta(tts.flow, delta, -1.0)
print("DONE", LABEL, round(time.time() - t0))
