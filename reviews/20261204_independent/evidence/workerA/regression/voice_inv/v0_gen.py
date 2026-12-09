"""V0 (co-review): does the held-out (HO) encoder use ONLY the `pharyngealized` feature column for ðˤ vs ð? GPU,
generation only. Pre-registered: regression/voice_inv/PREREG_V0_20261204.md.
Backbone = Mixed23 + K1 delta (in memory); text side = U3-ho encoder (KR2 recipe without any ðˤ row). Items = KR4 access
items (plan run/kab1b eval roles, 100 each, same-speaker prompts, seed 11, null language) whose IPA contains ð or ðˤ.
Conditions (model names for kab_probe_score.py):
  kab+HO        unchanged features
  kab+HOtogon   pharyngealized column set to 1 at every plain ð segment (nothing else changed)
  kab+HOtogoff  pharyngealized column set to 0 at every ðˤ segment
  kab+HOshuf    same-marginal control: the utterance's pharyngealized column permuted across its segments (seeded)
usage: v0_gen.py OUT DEVICE [MAX_PER_ROLE]   (env MAX_FRAMES for smoke)"""
import json, os, random, sys, time, unicodedata, zlib
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"), str(S / "fable-experiments")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
import neon_cpe.encoder as EN
from neon_cpe.phonetics import FEATURE_INDEX
from neon_cpe.serving_bridge import generate_with_cpe
from upb_iface import acq
from upb_iface.data import assign_prompts, read_manifest

OUT, DEV = Path(sys.argv[1]), sys.argv[2]
MAXR = int(sys.argv[3]) if len(sys.argv) > 3 else 100
MAXF = int(os.environ.get("MAX_FRAMES", "0"))
HO = Path(sorted(Path("/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1b/runs").glob("U3-ho-realign800-2*"))[-1])
assert json.load(open(HO / "results.json"))["status"] == "COMPLETE", HO
DELTA = S / "checkpoints/kab1b_deltas/lora/delta_004000.safetensors"
PH = FEATURE_INDEX["pharyngealized"]
(OUT / "wav").mkdir(parents=True, exist_ok=True)
t0 = time.time()
plan = json.load(open(S / "run/kab1b/plan.json"))
rows = read_manifest(S / "run/kab1b/kab_eval.jsonl", 0, [])
rows, dropped = assign_prompts(rows, rows, 20261201)
by = {r["filename"]: r for r in rows}
items = []
for role in ("eval_seen_word", "eval_novel_word", "eval_twin"):
    for it in plan["roles"][role][:MAXR]:
        r = by.get(it["filename"])
        if r is not None and "ð" in r["ipa"]:
            items.append(dict(role=role, filename=r["filename"], language="kab", speaker=r["speaker"], ipa=r["ipa"], prompt_audio=r["prompt_audio"], audio=r["audio"]))
kw_load = {"max_frames": MAXF} if MAXF else {}
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006, **kw_load)
cpe = ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((HO / "cpe_config.json").read_text())),
                                            safetensors.torch.load_file(str(HO / "cpe_checkpoint.safetensors"))).eval().to(DEV)
acq.apply_delta(tts.flow, safetensors.torch.load_file(str(DELTA)), +1.0)
orig_feat = cpe.featurize_texts
MODE = {"m": None, "ipa": None, "n_changed": 0}


def base(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if c not in "ˈˌː")


def featurize(texts, languages=None, device=None):
    pack = orig_feat(texts, languages=languages, device=device)
    m = MODE["m"]
    if m is None:
        return pack
    f = pack["features"].clone()
    for b, t in enumerate(texts):
        toks = EN.segment_utterance(t, cpe.cfg.segmenter)
        for i, tok in enumerate(toks):
            bs = base(tok.text)
            if m == "togon" and bs == "ð":
                f[b, i, PH] = 1.0; MODE["n_changed"] += 1
            elif m == "togoff" and bs == "ðˤ":
                f[b, i, PH] = 0.0; MODE["n_changed"] += 1
        if m == "shuf":
            n = len(toks)
            perm = list(range(n)); random.Random(zlib.crc32(t.encode())).shuffle(perm)
            col = f[b, :n, PH].clone()
            f[b, :n, PH] = col[perm]
            MODE["n_changed"] += int((col != col[perm]).sum())
    pack["features"] = f
    return pack


cpe.featurize_texts = featurize
KW = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown, n_steps=tts.n_steps, max_frames=tts.max_frames, seed=11)
records, changed = [], {}
for m in (None, "togon", "togoff", "shuf"):
    MODE["m"], MODE["n_changed"] = m, 0
    name = "kab+HO" + (m or "")
    for it in items:
        g = generate_with_cpe(tts.flow, cpe, it["ipa"], tts.voice_latents(str(it["prompt_audio"])), language=None, **KW)
        x = np.asarray(g["waveform"], dtype="float32").reshape(-1)
        rel = f"wav/{name}__{it['role']}__{it['filename']}__s11.wav"
        sf.write(OUT / rel, x, tts.sr)
        records.append({"condition": f"{name}@{it['role']}", "model": name, "role": it["role"], "filename": it["filename"], "language": "kab",
                        "speaker": it["speaker"], "ipa": it["ipa"], "seed": 11, "file": rel, "prompt_filename": Path(it["prompt_audio"]).stem,
                        "frames": int(g["frames"]), "hit_max_frames": bool(g["hit_max_frames"]), "duration_s": len(x) / tts.sr})
    changed[name] = MODE["n_changed"]
    print("done", name, len(items), "changed segment values", MODE["n_changed"], round(time.time() - t0), flush=True)
refs = [{"filename": i["filename"], "language": "kab", "ipa": i["ipa"], "audio": i["audio"]} for i in items]
json.dump({"status": "COMPLETE", "schema": "kab-access/1", "models": sorted({r["model"] for r in records}), "encoder": str(HO), "items": len(items),
           "items_by_role": {r: sum(i["role"] == r for i in items) for r in ("eval_seen_word", "eval_novel_word", "eval_twin")},
           "changed_feature_values": changed, "seeds": [11], "generation_s": round(time.time() - t0, 1), "references": refs, "records": records},
          open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), round(time.time() - t0))
