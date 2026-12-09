"""VI-A: where is the voice gate? Activation patching / interchange on the Kabyle-adapted candidate (GPU, generation
only, NO training). Pre-registered: regression/voice_inv/PREREG_VI_A_20261204.md.

Candidate = Mixed23 + K1 delta (step 4000, in memory) + KR2 realigned encoder, host language tag, seed 11 (as H1KV-x).
Texts = every text of the sub2x2 pairs of regression/reuse_h1kv/items_x.json (same set as U2).
For each text the host prompt and the pair's Kabyle prompt are cropped to a COMMON length (min of the two, <= 5 s) so
that the voice-prefix positions of the two runs correspond one to one; the reference cells are regenerated under this
cropping (they are not the H1KV-x cells).

Mechanism. Pocket generation = one prefill over [bos_before_voice, voice (Tv), text (n_seg), bos_latent] that fills the
per-layer KV cache, then one position per frame. A forward PRE-hook on transformer layer j can replace, in the PREFILL
call only and in the conditional row only (the CFG null row is bos only and is never touched), the layer-j INPUT at
chosen prefix positions. The input of layer j determines that layer's K/V at those positions, which every generated
frame reads. Sources are recorded from prefill-only runs ("record") of the same text:
  host  = candidate, host voice            kab  = candidate, Kabyle voice
  fK/fH = floor backbone (Mixed23, NO delta) with the SAME KR2 encoder, Kabyle / host voice
Conditions (voice of the run = host unless named):
  R_host, R_kab              references (no patch)
  RT_all / RV_all            RECIPROCAL (co-review V2): run with the Kabyle voice; text positions <- host run (RT) /
                             voice positions <- host run with text pinned to the Kabyle run (RV), every layer
  T_all                      text positions <- kab at every layer (voice positions stay host)
  T_w1..T_w4                 text positions <- kab at layers of the window, pinned to host elsewhere
  V_all                      voice positions <- kab at every layer; text positions pinned to host at every layer
  V_w1..V_w4                 voice positions <- kab in the window, host elsewhere; text pinned to host
  T_floorK / T_floorH        text positions <- fK / fH at every layer (floor-model donor controls)
  T_mark / T_wrong           marked segment +-1 / an equally long window >= 3 segments away, <- kab at every layer
  T_rand                     text positions <- host + norm-matched Gaussian noise (norm of kab-host per position/layer)
  D_mark1 / D_mark2 / D_all  latent intervention: host + alpha * mean(kab - host) at the marked window (alpha 1, 2) or at
                             every text position (alpha 1); the mean is taken over all text positions of the texts of the
                             OTHER unit fold (2-fold cross-fitting, fold = crc32(unit) % 2)
Windows: w1 layers 0-5, w2 6-11, w3 12-17, w4 18-23 (asserted 24 layers).
Work is done condition-major in PRIORITY order and stops cleanly at GEN_BUDGET_S; what was not generated is listed.
usage: via_gen.py ITEMS.json OUT DEVICE [--max-texts N] [--conds C1,C2]   (env MAX_FRAMES for smoke)"""
import json, os, sys, time, zlib, difflib, unicodedata
from functools import partial
from pathlib import Path
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"),
                str(S / "fable-experiments"), str(S / "regression/reuse_h1")]
import numpy as np, torch, soundfile as sf, safetensors.torch
torch.set_grad_enabled(False); torch.set_num_threads(6)
from hybrid.tts.phonemes import batch as serving
from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder
import neon_cpe.encoder as EN
from neon_cpe.serving_bridge import generate_with_cpe
import h1_core as HC

ITEMS, OUT, DEV = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
MAXT = int(sys.argv[sys.argv.index("--max-texts") + 1]) if "--max-texts" in sys.argv else None
ONLY = sys.argv[sys.argv.index("--conds") + 1].split(",") if "--conds" in sys.argv else None
MAXF = int(os.environ.get("MAX_FRAMES", "0"))
T0 = float(os.environ.get("JOB_T0", time.time()))
BUDGET = float(os.environ.get("GEN_BUDGET_S", "3600"))
RUNS = Path("/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs")  # main lane, pinned (KR2 lives here)
ENC_DIR = RUNS / "KR2-kab-realign800-20261204T035235Z"
DELTA = S / "checkpoints/kab1b_deltas/lora/delta_004000.safetensors"
SEED = 11
WIN = {"w1": range(0, 6), "w2": range(6, 12), "w3": range(12, 18), "w4": range(18, 24)}
PRIORITY = ["R_host", "R_kab", "T_all", "V_all", "RT_all", "RV_all", "T_w1", "T_w2", "T_w3", "T_w4", "V_w1", "V_w2", "V_w3", "V_w4",
            "T_floorK", "T_floorH", "T_mark", "T_wrong", "T_rand", "D_mark1", "D_mark2", "D_all"]
CONDS = [c for c in PRIORITY[:1] + ["NOOP"] + PRIORITY[1:] if (ONLY is None and c != "NOOP") or (ONLY is not None and c in ONLY)]  # NOOP: smoke only
for f in (ITEMS, DELTA, ENC_DIR / "cpe_checkpoint.safetensors"):
    assert Path(f).is_file(), f"missing {f}"
(OUT / "wav").mkdir(parents=True, exist_ok=True)

it = json.loads(ITEMS.read_text(encoding="utf-8"))
texts = {t["text_id"]: t for t in it["texts"]}
pairs = [p for p in it["pairs"] if p.get("sub2x2")]
kabvoice, unit_of, marked_idx = {}, {}, {}
for p in sorted(pairs, key=lambda p: (p["unit"], p["pair_id"])):
    for k in (p["edited"], p["control"]):
        kabvoice.setdefault(k, p["kab_voice"]); unit_of.setdefault(k, p["unit"])
        marked_idx.setdefault(k, set()).add(int(p["phone_index"]))
TIDS = []
for p in sorted(pairs, key=lambda p: (p["unit"], p["pair_id"])):
    for k in (p["edited"], p["control"]):
        if k not in TIDS:
            TIDS.append(k)
TIDS = TIDS[:MAXT] if MAXT else TIDS

kw_load = {"max_frames": MAXF} if MAXF else {}
tts = serving.PhonemeBatchTTS.load(E / "upb-remote/hf_v3", device=DEV, tokenizer=str(E / "upb-remote/hf_v3/tokenizer.json"), n_bins=4006, **kw_load)
cpe = ContextualPhoneticEncoder.from_export(CPEConfig.from_json(json.loads((ENC_DIR / "cpe_config.json").read_text())),
                                            safetensors.torch.load_file(str(ENC_DIR / "cpe_checkpoint.safetensors"))).eval().to(DEV)
fl = tts.flow
layers = fl.transformer.layers
assert len(layers) == 24, f"expected 24 layers, got {len(layers)}"
delta = safetensors.torch.load_file(str(DELTA))
params = dict(fl.named_parameters())
assert all(n in params and params[n].shape == d.shape for n, d in delta.items()), "delta does not match the backbone"
orig = {n: params[n].detach().clone() for n in delta}
bbstate = {"bb": "base"}


def set_backbone(bb):
    if bbstate["bb"] == bb:
        return
    for n, d in delta.items():
        params[n].copy_(orig[n])
        if bb == "kab":
            params[n].add_(d.to(params[n].device, params[n].dtype))
    bbstate["bb"] = bb


class Patcher:
    """forward pre-hooks: in the prefill call (sequence length > 1) record the conditional row's layer inputs, or replace
    them at given positions. Decode steps (length 1) are never touched."""

    def __init__(self):
        self.mode, self.rec, self.plan, self.fired = None, None, None, 0
        for j, l in enumerate(layers):
            l.register_forward_pre_hook(partial(self.hook, j))

    def hook(self, j, mod, args):
        x = args[0]
        if self.mode is None or x.shape[1] <= 1:
            return None
        if self.mode == "record":
            self.rec[j] = x[0].detach().clone()
            return None
        ops = self.plan.get(j)
        if not ops:
            return None
        x = x.clone()
        for pos, val in ops:
            x[0, pos] = val.to(x.dtype)
        self.fired += 1
        return (x,) + tuple(args[1:])


PT = Patcher()
GKW = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
           n_steps=tts.n_steps, max_frames=tts.max_frames, seed=SEED)
vcache = {}


def vlat(path):
    if path not in vcache:
        vcache[path] = tts.voice_latents(str(path))
    return vcache[path]


def voices(tid):
    vh, vk = vlat(texts[tid]["prompt_audio"]), vlat(kabvoice[tid])
    tv = min(vh.shape[0], vk.shape[0])
    return vh[:tv], vk[:tv], tv


def record(tid, v, bb):
    set_backbone(bb)
    PT.mode, PT.rec = "record", {}
    try:
        generate_with_cpe(fl, cpe, texts[tid]["ipa"], v, language=texts[tid]["language"], **{**GKW, "mimi": None, "max_frames": 1})
    finally:
        PT.mode = None
    assert len(PT.rec) == 24
    return PT.rec


def generate(tid, v, plan):
    set_backbone("kab")
    PT.mode, PT.plan, PT.fired = ("patch" if plan else None), plan, 0
    try:
        g = generate_with_cpe(fl, cpe, texts[tid]["ipa"], v, language=texts[tid]["language"], **GKW)
    finally:
        PT.mode, PT.plan = None, None
    return g, PT.fired


def norm_seg(s):
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if c not in "ˈˌ͜͡")


def seg_map(tid):
    """CPE segment index of every marked phone index (stit expected_phones order) via sequence alignment; None if the
    aligned segment's base does not equal the phone's base."""
    ipa = texts[tid]["ipa"]
    segs = [norm_seg(t.text) for t in EN.segment_utterance(ipa, cpe.cfg.segmenter)]
    ph, _ = HC.phones_of(ipa.split())
    phn = [norm_seg(x) for x in ph]
    sm = difflib.SequenceMatcher(a=phn, b=segs, autojunk=False)
    m = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            m[a + k] = b + k
    out = {}
    for j in marked_idx[tid]:
        s = m.get(j)
        out[j] = s if s is not None and segs[s][:1] == phn[j][:1] else None
    return out, len(segs)


META = {}
for tid in TIDS:
    mp, nseg = seg_map(tid)
    ok = [s for s in mp.values() if s is not None]
    mark = sorted({k for s in ok for k in (s - 1, s, s + 1) if 0 <= k < nseg})
    wrong = None
    if mark:
        best = None
        for c in range(1, nseg - 1):
            dmin = min(abs(c - s) for s in ok)
            if dmin >= 4 and (best is None or dmin > best[0]):
                best = (dmin, c)
        wrong = [best[1] - 1, best[1], best[1] + 1] if best else None
    META[tid] = {"unit": unit_of[tid], "fold": zlib.crc32(unit_of[tid].encode()) % 2, "seg_of_marked": {str(k): v for k, v in mp.items()},
                 "n_seg": nseg, "mark_segs": mark or None, "wrong_segs": wrong}


def positions(tid, tv):
    n = META[tid]["n_seg"]
    tp = torch.arange(tv + 1, tv + 1 + n)
    vp = torch.arange(1, tv + 1)
    mk = torch.tensor([tv + 1 + s for s in META[tid]["mark_segs"]]) if META[tid]["mark_segs"] else None
    wr = torch.tensor([tv + 1 + s for s in META[tid]["wrong_segs"]]) if META[tid]["wrong_segs"] else None
    return tp, vp, mk, wr


# ---- pass 1: per-layer mean (kab - host) over text positions, per unit fold (for the D_* conditions), and descriptive
# per-layer relative difference norms at text and voice positions.
need_dir = any(c.startswith("D_") for c in CONDS)
dsum = {f: [None] * 24 for f in (0, 1)}
dcnt = {0: 0, 1: 0}
for tid in TIDS:
    vh, vk, tv = voices(tid)
    rh, rk = record(tid, vh, "kab"), record(tid, vk, "kab")
    tp, vp, _, _ = positions(tid, tv)
    assert rh[0].shape[0] == tv + 1 + META[tid]["n_seg"] + 1, (rh[0].shape, tv, META[tid]["n_seg"])
    rel_t, rel_v = [], []
    f = META[tid]["fold"]
    for j in range(24):
        dt = (rk[j][tp] - rh[j][tp]).float()
        rel_t.append(round(float(dt.norm(dim=-1).mean() / rh[j][tp].float().norm(dim=-1).mean()), 5))
        rel_v.append(round(float((rk[j][vp] - rh[j][vp]).float().norm(dim=-1).mean() / rh[j][vp].float().norm(dim=-1).mean()), 5))
        s = dt.sum(0)
        dsum[f][j] = s if dsum[f][j] is None else dsum[f][j] + s
    dcnt[f] += len(tp)
    META[tid].update({"tv": tv, "rel_diff_text": rel_t, "rel_diff_voice": rel_v})
DIR = {}
for f in (0, 1):
    o = 1 - f
    if dcnt[o] == 0:  # smoke with one fold only: use the same fold (flagged)
        o = f
    DIR[f] = [dsum[o][j] / max(1, dcnt[o]) for j in range(24)]
dir_norms = {f: [round(float(DIR[f][j].norm()), 4) for j in range(24)] for f in (0, 1)}
cross_fit_ok = dcnt[0] > 0 and dcnt[1] > 0
print("pass1 done", len(TIDS), "texts; fold sizes", dcnt, "cross-fit", cross_fit_ok, round(time.time() - T0), flush=True)


def plan_for(cond, tid, tv, rh, rk, fk=None, fh=None):
    tp, vp, mk, wr = positions(tid, tv)
    P = {}
    if cond == "T_all":
        P = {j: [(tp, rk[j][tp])] for j in range(24)}
    elif cond == "RT_all":  # reciprocal (run with the KABYLE voice): text positions <- host-voice run, every layer
        P = {j: [(tp, rh[j][tp])] for j in range(24)}
    elif cond == "RV_all":  # reciprocal: voice positions <- host every layer; text pinned to the Kabyle-voice run
        P = {j: [(vp, rh[j][vp]), (tp, rk[j][tp])] for j in range(24)}
    elif cond == "NOOP":  # identity check: host values pinned at every layer and position must reproduce R_host
        P = {j: [(tp, rh[j][tp]), (vp, rh[j][vp])] for j in range(24)}
    elif cond in ("T_w1", "T_w2", "T_w3", "T_w4"):
        w = WIN[cond[2:]]
        P = {j: [(tp, (rk if j in w else rh)[j][tp])] for j in range(24)}
    elif cond == "V_all":
        P = {j: [(vp, rk[j][vp]), (tp, rh[j][tp])] for j in range(24)}
    elif cond in ("V_w1", "V_w2", "V_w3", "V_w4"):
        w = WIN[cond[2:]]
        P = {j: [(vp, (rk if j in w else rh)[j][vp]), (tp, rh[j][tp])] for j in range(24)}
    elif cond == "T_floorK":
        P = {j: [(tp, fk[j][tp])] for j in range(24)}
    elif cond == "T_floorH":
        P = {j: [(tp, fh[j][tp])] for j in range(24)}
    elif cond == "T_mark":
        P = {j: [(mk, rk[j][mk])] for j in range(24)} if mk is not None else None
    elif cond == "T_wrong":
        P = {j: [(wr, rk[j][wr])] for j in range(24)} if wr is not None else None
    elif cond == "T_rand":
        g = torch.Generator(device="cpu").manual_seed(zlib.crc32(tid.encode()))
        P = {}
        for j in range(24):
            d = (rk[j][tp] - rh[j][tp]).float()
            r = torch.randn(d.shape, generator=g).to(d.device)
            r = r * (d.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            P[j] = [(tp, rh[j][tp].float() + r)]
    elif cond.startswith("D_"):
        f = META[tid]["fold"]
        alpha, where = {"D_mark1": (1.0, mk), "D_mark2": (2.0, mk), "D_all": (1.0, tp)}[cond]
        if where is None:
            return None
        P = {j: [(where, rh[j][where].float() + alpha * DIR[f][j].to(rh[j].device))] for j in range(24)}
    return P


records, not_done, stopped, t_gen0 = [], [], None, time.time()
for cond in CONDS:
    if stopped is not None:
        not_done.append({"condition": cond, "n_texts": len(TIDS), "reason": stopped}); continue
    done, skipped = 0, []
    for tid in TIDS:
        if time.time() - T0 > BUDGET:
            stopped = f"generation budget {BUDGET:.0f} s reached"
            not_done.append({"condition": cond, "n_texts": len(TIDS) - done - len(skipped), "reason": stopped}); break
        vh, vk, tv = voices(tid)
        t = texts[tid]
        fired = 0
        if cond == "R_host":
            g, fired = generate(tid, vh, None); vused = "host"
        elif cond == "R_kab":
            g, fired = generate(tid, vk, None); vused = "kab"
        else:
            rh, rk = record(tid, vh, "kab"), record(tid, vk, "kab")
            fk = fh = None
            if cond == "T_floorK":
                fk = record(tid, vk, "base")
            if cond == "T_floorH":
                fh = record(tid, vh, "base")
            plan = plan_for(cond, tid, tv, rh, rk, fk, fh)
            if plan is None:
                skipped.append(tid); continue
            vused = "kab" if cond in ("RT_all", "RV_all") else "host"
            g, fired = generate(tid, vk if vused == "kab" else vh, plan)
            assert fired >= 1, f"patch did not fire for {cond} {tid}"
        x = np.asarray(g["waveform"], dtype="float32").reshape(-1)
        rel = f"wav/{cond}__{tid}__s{SEED}.wav"
        sf.write(OUT / rel, x, tts.sr)
        records.append({"system": "kab+realign", "condition": cond, "text_id": tid, "language": t["language"], "tag": t["language"],
                        "voice": "host" if vused == "host" else kabvoice[tid], "voice_used": vused, "tv": tv, "ipa": t["ipa"], "file": rel,
                        "seed": SEED, "patched_layers": fired, "frames": int(g["frames"]), "hit_max_frames": bool(g["hit_max_frames"]),
                        "duration_s": len(x) / tts.sr})
        done += 1
        if len(records) % 50 == 0:
            print(cond, done, len(TIDS), "records", len(records), "s", round(time.time() - t_gen0), flush=True)
    print("phase done", cond, done, "/", len(TIDS), "skipped", len(skipped), round(time.time() - t_gen0), flush=True)
    if skipped:
        not_done.append({"condition": cond, "n_texts": len(skipped), "reason": "no mapped marked/wrong window", "text_ids": skipped})
set_backbone("base")
json.dump({"status": "COMPLETE", "schema": "vi-a-gen/1", "items": str(ITEMS), "encoder": str(ENC_DIR), "delta": str(DELTA), "seed": SEED,
           "windows": {k: [v.start, v.stop - 1] for k, v in WIN.items()}, "conditions": CONDS, "budget_s": BUDGET, "stopped": stopped,
           "not_generated": not_done, "cross_fit_ok": cross_fit_ok, "dir_norms": dir_norms, "fold_positions": dcnt, "meta": META,
           "generation_s": round(time.time() - t_gen0, 1), "n_records": len(records), "records": records},
          open(OUT / "results.json", "w"), ensure_ascii=False)
print("DONE", len(records), "stopped", stopped, "s", round(time.time() - t_gen0))
