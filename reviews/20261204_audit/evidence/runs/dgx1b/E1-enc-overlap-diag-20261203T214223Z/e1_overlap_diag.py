#!/usr/bin/env python3
"""E1: forward-only test of whether the released UPB-23 encoders depend on OVERLAPPING conditioning.

Background: UPB-23 seed1/seed2 were distilled (train_cpe_distill.py) on data/mls23, where 76.9 % of the rows had
prompt = first 5 s of the very file that is the target (16 languages entirely, nl/pl partly). The backbone's contract
is prompt = start of a recording, target = the rest (or an independent same-speaker recording).

Rows and conditions (frozen Mixed23 backbone; models: backbone token table = "teacher", UPB-23 seed1, seed2):
  AFFECTED rows = self-prompt rows (am cs en et ha hi ko lg ru rw sn sw tr xh yo zu + nl/pl self-prompt rows) that
    data/mls23clean split at an inter-word pause (prompt = start .. pause, target = pause .. end, text = words after).
    Training rows (data/mls23clean/train) and held-out rows (dev + test) are kept apart in the report.
      C  clean continuation : prompt = split prompt, target = split target, text = rest
      O  overlap            : prompt = first 5 s of the SAME split target, target and text identical to C
      F  as trained         : prompt = first 5 s of the full source file, target = full file, text = full (reported,
                              not paired with C/O because target and text differ)
  CONTROL rows = reader rows of de es fr it pt nl pl (trained with an independent same-speaker prompt):
      I  independent prompt (the trainer's own mate assignment, same seeds), target = full file
      O  overlap            : prompt = first 5 s of the target file
  Target audio is edge-trimmed exactly as in training (UPB_TRIM_SILENCE=0.10,0.15), prompt = first 5 s, untrimmed.
  "covered" frames = target frames whose time in the untrimmed target file is < 5 s (the part an overlapping prompt
  contains); "rest" = the other frames. Wrong transcript = transcript of the next row of the same language
  (deterministic derangement), identical across conditions.

Per row, condition, model: z_mse (encoder vs teacher under the same conditioning; the trainer's distillation loss),
layer_mse (layers 4, 12), LSD flow loss on the target (paired noise: same torch seed per row/draw), z text sensitivity
S = mean ||z(wrong text) - z(right text)||^2 (the trainer's wrong_text_reference quantity), flow-loss rise with the
wrong text; each over all / covered / rest frames.

PRE-REGISTERED DECISION RULE (written before any result was seen; not to be changed after):
  For encoder s and a row set G, with "clean" = C (affected rows) or I (control rows):
   C1  dz(r) = z_mse(r, clean) - z_mse(r, O) over all frames;  R_G = mean dz / mean z_mse(O).
       C1 holds if R_AFF > 0.10 AND the 95 % row-bootstrap CI of mean dz on AFF is > 0
       AND R_AFF - R_CTRL > 0.10 with the CI of that difference > 0 (the control separates "matches the teacher
       better under the conditioning it was trained on" from a generic conditioning shift).
   C2  rho(c) = sum_r S_enc(r, c, covered) / sum_r S_teacher(r, c, covered) (encoder text sensitivity in the first 5 s
       relative to the teacher's own); Q_G = 1 - rho(O) / rho(clean).
       C2 holds if Q_AFF > 0.10 with CI > 0 AND Q_AFF - Q_CTRL > 0.10 with CI > 0.
  status = OVERLAP_DEPENDENT if (C1 or C2) holds for BOTH seed1 and seed2;
           INCONCLUSIVE if AFF rows < 150, CTRL rows < 50, fewer than 50 AFF rows with >= 10 covered frames,
           or any decision quantity is non-finite; otherwise NO_EVIDENCE.
  AFF pools training and held-out rows (the overlap was in training; the question is the encoder's dependence on it).
  Bootstrap: 2000 resamples of rows, seed 20261203, percentile CI. Everything else in results.json is descriptive.

usage: e1_overlap_diag.py --out DIR [--device cuda] [--per-lang 10] [--draws 2]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

H = Path("/home/gabriele")
N_PKG = H / "fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"
P_ROOT = H / "upb-remote-evacuation-20261129/upb-pocket-tts"
M_DIR = H / "upb-remote-evacuation-20261129/upb-remote/hf_v3"
ORIG = H / "fable-upb-staging/data/mls23"
CLEAN = H / "fable-upb-staging/data/mls23clean"
BUNDLES = H / "fable-upb-staging/checkpoints/20261201/bundles"
SP16 = ["am", "cs", "en", "et", "ha", "hi", "ko", "lg", "ru", "rw", "sn", "sw", "tr", "xh", "yo", "zu"]
CTRL_LANGS = ["de", "es", "fr", "it", "pt", "nl", "pl"]
TRIM = (0.10, 0.15)
PROMPT_S = 5.0
SEED = 20261201


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def stable(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def mates_prompt(r, pool, seed):  # train_cpe_distill.assign_independent_prompts for a reader row
    ms = sorted((m for m in pool if m["language"] == r["language"] and str(m["speaker"]) == str(r["speaker"])
                 and m["filename"] != r["filename"]), key=lambda m: m["filename"])
    if not ms:
        return None
    return ms[random.Random(f"{seed}:{r['filename']}").randrange(len(ms))]["audio"]


def select_rows(per_lang: int):
    rows = []
    for part, splits in (("train", ["train"]), ("heldout", ["dev", "test"])):
        cl = [r for s in splits for r in jl(CLEAN / f"{s}.jsonl")]
        aff = defaultdict(list)
        for r in cl:
            if r.get("split"):
                aff[r["language"]].append(r)
        for lg, rs in aff.items():
            rs.sort(key=lambda r: stable("e1:" + r["filename"]))
            for r in rs[:per_lang]:
                grp = "sp16" if lg in SP16 else "nlpl_selfprompt"
                rows.append({"set": "AFF", "group": grp, "part": part, "language": lg, "filename": r["filename"],
                             "target": r["audio"], "prompt_clean": r["prompt_audio"], "ipa": r["ipa"],
                             "full_audio": r["split"]["source_audio"], "full_ipa": r["split"]["ipa_full"]})
        for s in splits:
            pool = jl(ORIG / f"{s}.jsonl")
            seed = SEED + 1 if s == "dev" else SEED
            rd = defaultdict(list)
            for r in pool:
                if not r.get("self_prompt") and r["language"] in CTRL_LANGS:
                    rd[r["language"]].append(r)
            for lg, rs in rd.items():
                rs.sort(key=lambda r: stable("e1:" + r["filename"]))
                quota = per_lang if part == "train" else max(1, per_lang // 2)
                for r in rs[:quota]:
                    pa = mates_prompt(r, pool, seed)
                    if pa is None:
                        continue
                    rows.append({"set": "CTRL", "group": "clean_readers", "part": part, "language": lg,
                                 "filename": r["filename"], "target": r["audio"], "prompt_clean": pa, "ipa": r["ipa"]})
    # wrong transcript: next row of the same language within the same set (cyclic)
    by = defaultdict(list)
    for r in rows:
        by[(r["set"], r["language"])].append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r["filename"])
        for i, r in enumerate(rs):
            r["wrong_ipa"] = rs[(i + 1) % len(rs)]["ipa"] if len(rs) > 1 else None
            if r["set"] == "AFF":
                r["wrong_full_ipa"] = rs[(i + 1) % len(rs)]["full_ipa"] if len(rs) > 1 else None
    return [r for r in rows if r["wrong_ipa"]]


def boot(fn, n, B=2000, seed=20261203):
    rng = np.random.default_rng(seed)
    pt = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(B)])
    vals = vals[np.isfinite(vals)]
    if len(vals) < B * 0.9:
        return {"est": float(pt), "ci95": [float("nan"), float("nan")]}
    return {"est": float(pt), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-lang", type=int, default=10)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke: cap the number of rows")
    args = ap.parse_args()
    os.environ["UPB_TRIM_SILENCE"] = f"{TRIM[0]},{TRIM[1]}"
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sys.path.insert(0, str(P_ROOT)); sys.path.insert(0, str(N_PKG))
    import safetensors.torch
    import soundfile as sf
    import torch
    from pocket_tts.data.audio_utils import convert_audio
    from training.args import FlowArgs, OptimArgs, TrainArgs
    from training.modules.builders import build_models
    from training.modules.conditioner import build_sequences_with_conditions
    from neon_cpe.distill import assemble_sequence_with_prefix_embeddings, forward_backbone_with_captures
    from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder

    dev = torch.device(args.device)
    rows = select_rows(args.per_lang)
    if args.max_rows:
        rows = sorted(rows, key=lambda r: stable("smoke:" + r["filename"]))[: args.max_rows]
    old = Path.cwd(); os.chdir(M_DIR)
    targs = TrainArgs(model_config="model.yaml", start_from_pretrained=True, batch_size=8, compile=False,
                      flow_batch_multiplier=1, text_dropout=0.0, voice_dropout=0.0, flow=FlowArgs(type="lsd"),
                      optim=OptimArgs(type="adamw", lr=1e-4, weight_decay=0.0), sample_sentences=[])
    model, mimi, _ = build_models(targs); os.chdir(old)
    model, mimi = model.to(dev).eval(), mimi.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    fl = model.flow_lm
    tok = fl.conditioner.tokenizer
    encs = {}
    for name in ("seed1", "seed2"):
        d = BUNDLES / f"UPB-23-{name}"
        cfg = CPEConfig.from_json(json.loads((d / "cpe_config.json").read_text()))
        encs[name] = ContextualPhoneticEncoder.from_export(cfg, safetensors.torch.load_file(str(d / "cpe_checkpoint.safetensors"))).to(dev).eval()

    def load(path, trim):
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        w = convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1)
        start = 0
        if trim:
            hop = int(0.02 * 24000); n = w.shape[-1] // hop
            if n >= 3:
                e = w[0, : n * hop].reshape(n, hop).square().mean(1).sqrt()
                act = (e > max(float(e.max()) * 0.05, 1e-4)).nonzero().flatten()
                if act.numel():
                    start = max(0, int(act[0]) * hop - int(TRIM[0] * 24000))
                    end = min(w.shape[-1], (int(act[-1]) + 1) * hop + int(TRIM[1] * 24000))
                    w = w[..., start:end]
        return w, start

    @torch.no_grad()
    def enc_lat(w):
        return mimi.encode_to_latent(w[None].to(dev)).float()[0]

    @torch.no_grad()
    def one(lat, voice, text, wtext, lang, cover_s0, n_draws, row_seed):
        """Single-row forward for every model; returns per-frame tensors masked to valid frames."""
        T = lat.shape[0] + 1
        latp = torch.zeros(1, T, lat.shape[1], device=dev); latp[0, :-1] = lat
        mask = torch.zeros(1, T, dtype=torch.bool, device=dev); mask[0, :-1] = True
        normalized = (latp - fl.emb_mean) / fl.emb_std
        vf = torch.tensor([voice.shape[0]], dtype=torch.long)
        shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)[0]
        fdur = 1.0 / 12.5
        tt = torch.arange(T, device=dev).float() * fdur + cover_s0  # time in the untrimmed target file
        covered = shifted & (tt < PROMPT_S); rest = shifted & (tt >= PROMPT_S)
        out = {}

        def flow_pf(z):
            sel_z, sel_t = z[0][mask[0]], normalized[0][mask[0]]
            acc = torch.zeros(sel_z.shape[0], device=dev)
            for k in range(n_draws):
                torch.manual_seed(row_seed * 100 + k)
                noise = torch.randn_like(sel_t)
                v, _, _ = model.flow.loss(partial(fl.flow_net, sel_z.float()), noise.float(), sel_t.float())
                if v.ndim > 1:
                    v = v.reshape(v.shape[0], -1).mean(1)
                if v.shape[0] != sel_z.shape[0]:
                    raise RuntimeError(f"flow loss shape {tuple(v.shape)} not per frame")
                acc += v
            full = torch.full((T,), float("nan"), device=dev); full[mask[0]] = acc / n_draws
            return full

        def teacher(txt):
            ids = [torch.tensor(tok.encode(txt), dtype=torch.long)]
            x, pref = build_sequences_with_conditions(model.args, normalized, ids, voice[None], cfg_dropout=False,
                                                      num_voice_prompt_frames=vf, fl=fl, force_null=False)
            return forward_backbone_with_captures(fl, x, pref, T, capture_layers=(4, 12))

        def student(cpe, txt):
            pack = cpe.featurize_texts([txt], languages=[lang], device=dev)
            emb = cpe(pack["features"], pack["seg_ids"], pack["seg_mask"], pack["lang_ids"])
            x, pref = assemble_sequence_with_prefix_embeddings(fl, normalized, emb, pack["lengths"], voice[None], vf)
            return forward_backbone_with_captures(fl, x, pref, T, capture_layers=(4, 12))

        zt, ct = teacher(text); ztw, _ = teacher(wtext)
        res = {"teacher": {"flow": flow_pf(zt), "flow_wrong": flow_pf(ztw),
                           "sens": (ztw - zt).square().mean(-1)[0]}}
        for name, cpe in encs.items():
            zs, cs = student(cpe, text); zsw, _ = student(cpe, wtext)
            res[name] = {"z_mse": (zs - zt).square().mean(-1)[0],
                         "layer_mse": torch.stack([(cs[l] - ct[l]).square().mean(-1)[0] for l in (4, 12)]).mean(0),
                         "flow": flow_pf(zs), "flow_wrong": flow_pf(zsw), "sens": (zsw - zs).square().mean(-1)[0]}
        for m, d in res.items():
            for k, v in d.items():
                for span, msk in (("all", shifted), ("cov", covered), ("rest", rest)):
                    if k.startswith("flow"):
                        mm = msk & mask[0]
                    else:
                        mm = msk
                    out[f"{m}.{k}.{span}"] = float(v[mm].mean()) if int(mm.sum()) else float("nan")
        out["n_frames"] = int(shifted.sum()); out["n_cov"] = int(covered.sum()); out["n_rest"] = int(rest.sum())
        return out

    voice_cache = {}

    def voice_of(path):
        if path not in voice_cache:
            w, _ = load(path, trim=False)
            voice_cache[path] = enc_lat(w[..., : int(PROMPT_S * 24000)])
        return voice_cache[path]

    recs = []
    for i, r in enumerate(rows):
        rseed = int(stable("seed:" + r["filename"]) * 1e6)
        w, s0 = load(r["target"], trim=True)
        lat = enc_lat(w)
        conds = {}
        clean_name = "C" if r["set"] == "AFF" else "I"
        conds[clean_name] = one(lat, voice_of(r["prompt_clean"]), r["ipa"], r["wrong_ipa"], r["language"], s0 / 24000, args.draws, rseed)
        conds["O"] = one(lat, voice_of(r["target"]), r["ipa"], r["wrong_ipa"], r["language"], s0 / 24000, args.draws, rseed)
        if r["set"] == "AFF":
            wf, sf0 = load(r["full_audio"], trim=True)
            conds["F"] = one(enc_lat(wf), voice_of(r["full_audio"]), r["full_ipa"], r["wrong_full_ipa"], r["language"],
                             sf0 / 24000, args.draws, rseed)
        recs.append({k: r[k] for k in ("set", "group", "part", "language", "filename")} | {"cond": conds})
        if i % 50 == 0:
            print(f"row {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    (args.out / "e1_rows.json").write_text(json.dumps(recs, ensure_ascii=False) + "\n")

    # ---------------- analysis (pre-registered rule in the docstring) ----------------
    def arr(rs, cond, key):
        return np.array([x["cond"][cond][key] for x in rs], dtype=float)

    def subset(**kw):
        return [x for x in recs if all(x[k] == v for k, v in kw.items())]

    aff, ctrl = subset(set="AFF"), subset(set="CTRL")
    dec = {}
    stats = {}

    def c1_stats(rs, clean, s):
        a, o = arr(rs, clean, f"{s}.z_mse.all"), arr(rs, "O", f"{s}.z_mse.all")
        return a, o

    def q_stats(rs, clean, s):
        return (arr(rs, clean, f"{s}.sens.cov"), arr(rs, clean, "teacher.sens.cov"),
                arr(rs, "O", f"{s}.sens.cov"), arr(rs, "O", "teacher.sens.cov"))

    def finite_rows(*arrs):
        ok = np.ones(len(arrs[0]), dtype=bool)
        for a in arrs:
            ok &= np.isfinite(a)
        return ok

    for s in ("seed1", "seed2"):
        aA, oA = c1_stats(aff, "C", s); aC, oC = c1_stats(ctrl, "I", s)
        kA, kC = finite_rows(aA, oA), finite_rows(aC, oC)
        aA, oA, aC, oC = aA[kA], oA[kA], aC[kC], oC[kC]
        R = lambda a, o: (a.mean() - o.mean()) / o.mean()
        dz = boot(lambda ix: (aA[ix] - oA[ix]).mean(), len(aA))
        rA = boot(lambda ix: R(aA[ix], oA[ix]), len(aA))
        rng = np.random.default_rng(7)
        diffs = []
        for _ in range(2000):
            ia, ic = rng.integers(0, len(aA), len(aA)), rng.integers(0, len(aC), len(aC))
            diffs.append(R(aA[ia], oA[ia]) - R(aC[ic], oC[ic]))
        diffs = np.array(diffs)
        rdiff = {"est": float(R(aA, oA) - R(aC, oC)), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        c1 = bool(rA["est"] > 0.10 and dz["ci95"][0] > 0 and rdiff["est"] > 0.10 and rdiff["ci95"][0] > 0)
        # C2
        eA, tA, eoA, toA = q_stats(aff, "C", s); eC, tC, eoC, toC = q_stats(ctrl, "I", s)
        kA, kC = finite_rows(eA, tA, eoA, toA), finite_rows(eC, tC, eoC, toC)
        eA, tA, eoA, toA = eA[kA], tA[kA], eoA[kA], toA[kA]; eC, tC, eoC, toC = eC[kC], tC[kC], eoC[kC], toC[kC]
        Q = lambda e, t, eo, to: 1 - (eo.sum() / to.sum()) / (e.sum() / t.sum())
        qA = boot(lambda ix: Q(eA[ix], tA[ix], eoA[ix], toA[ix]), len(eA))
        qd = []
        for _ in range(2000):
            ia, ic = rng.integers(0, len(eA), len(eA)), rng.integers(0, len(eC), len(eC))
            qd.append(Q(eA[ia], tA[ia], eoA[ia], toA[ia]) - Q(eC[ic], tC[ic], eoC[ic], toC[ic]))
        qd = np.array(qd)
        qdiff = {"est": float(Q(eA, tA, eoA, toA) - Q(eC, tC, eoC, toC)), "ci95": [float(np.nanpercentile(qd, 2.5)), float(np.nanpercentile(qd, 97.5))]}
        c2 = bool(qA["est"] > 0.10 and qA["ci95"][0] > 0 and qdiff["est"] > 0.10 and qdiff["ci95"][0] > 0)
        dec[s] = {"C1": {"holds": c1, "R_aff": rA, "mean_dz_aff": dz, "R_ctrl": float(R(aC, oC)), "R_aff_minus_ctrl": rdiff,
                         "rows_aff": int(len(aA)), "rows_ctrl": int(len(aC))},
                  "C2": {"holds": c2, "Q_aff": qA, "Q_ctrl": float(Q(eC, tC, eoC, toC)), "Q_aff_minus_ctrl": qdiff,
                         "rows_aff": int(len(eA)), "rows_ctrl": int(len(eC))}}

    # descriptive tables: per group x part x condition, means with CI for paired differences
    desc = {}
    keys = [f"{m}.{k}.{sp}" for m in ("teacher", "seed1", "seed2") for k in ("flow", "flow_wrong", "sens") for sp in ("all", "cov", "rest")]
    keys += [f"{m}.{k}.{sp}" for m in ("seed1", "seed2") for k in ("z_mse", "layer_mse") for sp in ("all", "cov", "rest")]
    for grp in ("sp16", "nlpl_selfprompt", "clean_readers"):
        for part in ("train", "heldout", "all"):
            rs = [x for x in recs if x["group"] == grp and (part == "all" or x["part"] == part)]
            if not rs:
                continue
            clean = "C" if rs[0]["set"] == "AFF" else "I"
            cell = {"rows": len(rs), "clean_condition": clean, "mean": {}, "paired_clean_minus_O": {}}
            for c in sorted(rs[0]["cond"]):
                cell["mean"][c] = {k: float(np.nanmean(arr(rs, c, k))) for k in keys}
            for k in keys:
                a, o = arr(rs, clean, k), arr(rs, "O", k); ok = np.isfinite(a) & np.isfinite(o)
                if ok.sum() >= 5:
                    d = a[ok] - o[ok]
                    cell["paired_clean_minus_O"][k] = boot(lambda ix: d[ix].mean(), len(d)) | {"n": int(ok.sum())}
            for m in ("teacher", "seed1", "seed2"):  # flow-loss rise with the wrong transcript, covered frames
                for c in sorted(rs[0]["cond"]):
                    cell.setdefault("wrong_text_flow_rise_cov", {})[f"{m}@{c}"] = float(np.nanmean(arr(rs, c, f"{m}.flow_wrong.cov") - arr(rs, c, f"{m}.flow.cov")))
            desc[f"{grp}|{part}"] = cell

    n_cov_ok = sum(1 for x in aff if x["cond"]["O"]["n_cov"] >= 10)
    finite = all(math.isfinite(v) for s in dec.values() for c in s.values()
                 for v in [c.get("R_aff", c.get("Q_aff"))["est"], (c.get("R_aff_minus_ctrl") or c.get("Q_aff_minus_ctrl"))["ci95"][0]])
    if len(aff) < 150 or len(ctrl) < 50 or n_cov_ok < 50 or not finite:
        status = "INCONCLUSIVE"
    elif all(dec[s]["C1"]["holds"] or dec[s]["C2"]["holds"] for s in ("seed1", "seed2")):
        status = "OVERLAP_DEPENDENT"
    else:
        status = "NO_EVIDENCE"
    res = {"status": status, "rule": __doc__.split("PRE-REGISTERED DECISION RULE")[1].split("usage:")[0].strip(),
           "rows": {"aff": len(aff), "ctrl": len(ctrl), "aff_rows_with_10_covered_frames": n_cov_ok},
           "decision": dec, "descriptive": desc, "per_lang": args.per_lang, "draws": args.draws, "device": args.device,
           "elapsed_s": time.time() - t0}
    (args.out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"status": status, "rows": res["rows"],
                      "C1": {s: [dec[s]["C1"]["holds"], round(dec[s]["C1"]["R_aff"]["est"], 4), round(dec[s]["C1"]["R_ctrl"], 4)] for s in dec},
                      "C2": {s: [dec[s]["C2"]["holds"], round(dec[s]["C2"]["Q_aff"]["est"], 4), round(dec[s]["C2"]["Q_ctrl"], 4)] for s in dec}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
