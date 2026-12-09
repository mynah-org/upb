"""U2 generation (copy of reuse_h1kv/h1kvx_gen.py; changed: PHASES, and the voice path of the scrambled conditions is remapped to the scrambled window from regression/reuse_u2/prompts/map.json; env U2_MAP). H1KV-x generation (copy of h1kv_gen.py, PHASES only; copy of reuse_h1/h1_gen.py, PHASES only changed). H1 generation (GPU, generation only, NO training). Items: regression/reuse_h1/items.json (h1_build.py).
Systems (backbone + text side), same texts, prompts and seed 11:
  kab+realign         Kabyle-adapted backbone (Mixed23 + K1 delta step 4000, in memory; = kab1b_merged) + KR2 realigned encoder  [candidate]
  kab+table           adapted backbone + its own token table (no language tag exists on this path)
  kab+upb             adapted backbone + released UPB-23 seed1 encoder
  kab+realign_replay  adapted backbone + KR3 replay-only realigned encoder (control)
  base+upb            Mixed23 + released UPB-23 seed1 [floor]
Conditions: host = host language tag + host voice (the row's clean prompt). 2x2 on the sub-sample, candidate only:
  nulltag_hostvoice / hosttag_kabvoice / nulltag_kabvoice (null tag = the tag the Kabyle rows had in realignment:
  'kab' is not one of the encoder's languages -> id 0).
Work is done in a fixed PRIORITY order and stops cleanly when the generation budget (env GEN_BUDGET_S, measured from
JOB_T0) is spent; what was not generated is listed in results.json ('not_generated'), never silently dropped.
The backbone switch restores the exact original parameters from a snapshot (no +/- float drift).
usage: h1_gen.py ITEMS.json OUT DEVICE [--max-texts N]   (env MAX_FRAMES for smoke)"""
import json, os, sys, time
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"), str(S / "fable-experiments")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
from neon_cpe.serving_bridge import generate_with_cpe

ITEMS, OUT, DEV = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
MAXT = int(sys.argv[sys.argv.index("--max-texts") + 1]) if "--max-texts" in sys.argv else None
MAXF = int(os.environ.get("MAX_FRAMES", "0"))
T0 = float(os.environ.get("JOB_T0", time.time()))
BUDGET = float(os.environ.get("GEN_BUDGET_S", "4800"))
RUNS = Path("/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs")  # main lane, pinned
ENC = {"upb": S / "checkpoints/20261201/bundles/UPB-23-seed1", "realign": RUNS / "KR2-kab-realign800-20261204T035235Z",
       "realign_replay": RUNS / "KR3-kab-realign-replayonly800-20261204T041244Z"}
DELTA = S / "checkpoints/kab1b_deltas/lora/delta_004000.safetensors"
(OUT / "wav").mkdir(parents=True, exist_ok=True)
it = json.loads(ITEMS.read_text(encoding="utf-8"))
texts = {t["text_id"]: t for t in it["texts"]}
pairs = it["pairs"]
unit_of = {}
for p in pairs:
    for k in (p["control"], p["edited"]):
        unit_of.setdefault(k, (p["pool"], p["unit"]))


def tids(pool_set, sub=False):
    ps = [p for p in pairs if p["pool"] in pool_set and (not sub or p.get("sub2x2"))]
    seen, out = set(), []
    for p in sorted(ps, key=lambda p: (p["unit"], p["pair_id"])):
        for k in (p["edited"], p["control"]):
            if k not in seen:
                seen.add(k); out.append(k)
    return out[:MAXT] if MAXT else out


kabvoice = {}
for p in pairs:
    if p.get("sub2x2"):
        kabvoice.setdefault(p["edited"], p["kab_voice"]); kabvoice.setdefault(p["control"], p["kab_voice"])
CAL, NON, EXP = tids({"cal"}), tids({"nonce"}), tids({"exp"})
SUB = tids({"cal"}, sub=True)
H = "host"
SUB = tids({"cal"}, sub=True)  # U2: every text of the H1KV-x sub2x2 pairs (old + new)
SCR = json.load(open(os.environ.get("U2_MAP", str(S / "regression/reuse_u2/prompts/map.json")), encoding="utf-8"))
# conditions: <level>_<voice>; level scr = 40-80 ms segment scramble, fine = 15-25 ms; host language tag throughout
PHASES = [  # U2 (roadmap U2); priority order; see regression/reuse_u2/PREREG_U2_20261204.md
    ("kab", "realign", "scr_kabvoice", SUB), ("base", "upb", "scr_kabvoice", SUB),
    ("kab", "realign", "scr_hostvoice", SUB), ("base", "upb", "scr_hostvoice", SUB),
    ("kab", "table", "scr_kabvoice", SUB), ("kab", "table", "scr_hostvoice", SUB),
    ("kab", "realign_replay", "scr_kabvoice", SUB), ("kab", "realign_replay", "scr_hostvoice", SUB),
    ("kab", "realign", "fine_kabvoice", SUB), ("base", "upb", "fine_kabvoice", SUB),
    ("kab", "realign", "fine_hostvoice", SUB), ("base", "upb", "fine_hostvoice", SUB),
]
if os.environ.get("U2_PHASES") == "vnat":  # V-NAT (regression/reuse_u2/PREREG_VNAT.md): natural same-speaker prompts per text
    VN = json.load(open(os.environ["VNAT_MAP"], encoding="utf-8"))
    VSUB = [t for t in SUB if t in VN["texts"]]
    PHASES = [(bb, side, c, VSUB) for c in ("vn_kQ", "vn_k0", "vn_kE", "vn_aQ", "vn_a0") for bb, side in (("kab", "realign"), ("base", "upb"))]
kw_load = {"max_frames": MAXF} if MAXF else {}
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006, **kw_load)


def load_enc(d):
    d = Path(d)
    return ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text())),
                                                 safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))).eval().to(DEV)


CPES = {k: load_enc(v) for k, v in ENC.items()}
delta = safetensors.torch.load_file(str(DELTA))
params = dict(tts.flow.named_parameters())
assert all(n in params and params[n].shape == d.shape for n, d in delta.items()), "delta does not match the backbone"
orig = {n: params[n].detach().clone() for n in delta}
state = {"bb": "base"}


def set_backbone(bb):
    if state["bb"] == bb:
        return
    for n, d in delta.items():
        params[n].copy_(orig[n])
        if bb == "kab":
            params[n].add_(d.to(params[n].device, params[n].dtype))
    state["bb"] = bb


vcache = {}


def voice(path):
    if path not in vcache:
        vcache[path] = tts.voice_latents(str(path))
    return vcache[path]


records, not_done, t_gen0 = [], [], time.time()
stopped = None
for bb, side, cond, ids in PHASES:
    sysname = f"{bb}+{side}"
    if stopped is not None:
        not_done.append({"system": sysname, "condition": cond, "n_texts": len(ids), "reason": stopped}); continue
    set_backbone(bb)
    done = 0
    for tid in ids:
        if time.time() - T0 > BUDGET:
            stopped = f"generation budget {BUDGET:.0f} s reached"
            not_done.append({"system": sysname, "condition": cond, "n_texts": len(ids) - done, "reason": stopped}); break
        t = texts[tid]
        tag = None if cond.startswith("nulltag") else t["language"]
        vpath = kabvoice[tid] if cond.endswith("kabvoice") else t["prompt_audio"]
        if cond.startswith("vn_"):
            vpath = VN["texts"][tid][cond]  # V-NAT: the natural prompt of this text's unit speaker for this condition
        elif cond.split("_")[0] in ("scr", "fine"):
            vpath = SCR[cond.split("_")[0]][str(vpath)]  # U2: scrambled window of the same prompt
        v = voice(vpath)
        if side == "table":
            wave = tts.generate([(t["ipa"], v)], seed=11)[0]
            tag = None
        else:
            kw = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
                      n_steps=tts.n_steps, max_frames=tts.max_frames, seed=11)
            wave = generate_with_cpe(tts.flow, CPES[side], t["ipa"], v, language=tag, **kw)["waveform"]
        x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1)
        rel = f"wav/{sysname}__{cond}__{tid}__s11.wav"
        sf.write(OUT / rel, x, tts.sr)
        records.append({"system": sysname, "condition": cond, "text_id": tid, "language": t["language"], "tag": tag, "voice": str(vpath),
                        "ipa": t["ipa"], "file": rel, "seed": 11, "frames": int(round(len(x) / tts.samples_per_frame)),
                        "hit_max_frames": len(x) / tts.samples_per_frame >= tts.max_frames, "duration_s": len(x) / tts.sr})
        done += 1
        if len(records) % 50 == 0:
            print(sysname, cond, done, len(ids), "records", len(records), "s", round(time.time() - t_gen0), flush=True)
    print("phase done", sysname, cond, done, "/", len(ids), round(time.time() - t_gen0), flush=True)
set_backbone("base")
json.dump({"status": "COMPLETE", "schema": "h1-gen/1", "items": str(ITEMS), "encoders": {k: str(v) for k, v in ENC.items()}, "delta": str(DELTA),
           "seed": 11, "budget_s": BUDGET, "stopped": stopped, "not_generated": not_done, "generation_s": round(time.time() - t_gen0, 1),
           "n_records": len(records), "records": records}, open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), "stopped", stopped, "s", round(time.time() - t_gen0))
