#!/usr/bin/env python3
"""B-LAYER-MERGE (H-layer): training-only donor-interference measurement and the frozen layer-selection rule
(PREREG_BLAYER.md is the authority). NEW measurement script (review bundle); no training, no generation.

    wk2_interference.py --model-dir HF_V3 --pocket-root POCKET --plan PLAN.json --train-manifest TRAIN.jsonl
        --ta-delta B11.safetensors --kab-delta KC.safetensors --out OUT_DIR [--device cpu|cuda]
        [--n-ta 64 --n-kab 64 --n-rep 96] [--layers all] [--boot 2000]

Weights are always Mixed23 + a_k * B11[k] + b_k * KC[k] (k = one of the 97 delta tensors; the text table always uses
a = b = 1, i.e. sum11's table: shared text rows are preserved by a frozen rule and never selected on).
Data: a frozen, balanced, TRAIN-ONLY development set drawn from the joint_b30u plan's training roles (train_target +
train_twin for ta / kab, train_replay for the 23 legacy languages), deterministic (seed 20261205), prompts assigned
exactly as the trainer does (assign_prompts, seed 20261201), latents / prompts / tokens built with the trainer's own
helpers (upb_iface.torch_core / acq), UPB_TRIM_SILENCE as in training. No evaluation panel is read.
Loss per row: the trainer's flow-matching loss (train_r1_twin.plain_losses, LSD flow, text always present, i.e.
cfg_dropout off), with the noise and flow time of every batch fixed by a per-batch seed, so every weight variant sees
identical noise / t (paired differences). EOS loss is reported per batch (secondary).
Variants: base, B11-only, KC-only, M = sum11, and for every layer l: HK_l (KC's layer-l tensors halved), HT_l (B11's
layer-l tensors halved), A_l (both halved). Gradient compatibility at M (per layer: cosines of the ta / kab / replay
loss gradients; first-order predicted loss change of each halving; replay first-order change of the merged delta).
Frozen rule (applied here, written to SELECTION.json before any panel output of the merges exists):
  dBal(op) = .5 * mean_ta[loss(op) - loss(M)] + .5 * mean_kab[...]; dRep(op) = mean_rep[...];
  95 % intervals by a speaker-cluster bootstrap within role (seed 20261205).
  eligible(op): dBal upper < 0 and dRep upper <= .25 * |dBal point|.
  per layer keep the eligible op with the lowest dBal point; rank layers by it; keep at most 6 (the quartile).
  combined LS = all kept ops at once; it must itself satisfy the eligibility rule, otherwise drop the last-ranked
  op and re-evaluate (greedy), until it does or nothing is left (-> NO_SELECTION, B-LAYER-MERGE panel eval BLOCKED).
  NMS = c * (B11 + KC) on the 96 layer tensors with c = ||LS layers||_F / ||sum11 layers||_F; table = sum11's.
Outputs (OUT_DIR, refuses to overwrite): DEV_ROWS.json, ROW_LOSSES.jsonl, VARIANTS.json, GRADIENTS.json,
SELECTION.json, provenance.json.
"""
from __future__ import annotations

import argparse, collections, hashlib, json, math, os, random, re, statistics, sys, time
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "fable-upb-staging/fable-experiments"))
sys.path.insert(0, str(HOME / "fable-upb-staging/regression/kab_contrast"))

import torch  # noqa: E402

from upb_iface import acq  # noqa: E402
from upb_iface import torch_core as tc  # noqa: E402
from upb_iface.data import assign_prompts, file_sha256, read_manifest  # noqa: E402
import train_r1_twin as T  # noqa: E402  (plain_losses only; its main() is not called)

TABLE = "conditioner.embed.weight"
PIN = {"ta": "a65b2fedfd2ed82d5ce6aa5c7d80893de1a490738a793e208277ab909454bee9",
       "kab": "1a90071546fa612b32dfc46b94638ee91c17a96e0f1b75c6e7a353cd4bc33ec4"}
BASE_SHA = "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e"
SEL_SEED, PROMPT_SEED, MAX_SEC, PROMPT_SEC, BATCH = 20261205, 20261201, 20.0, 5.0, 8
K_MAX, REP_FRAC = 6, 0.25


def layer_of(k):
    m = re.search(r"layers\.(\d+)\.", k)
    return int(m.group(1)) if m else None


def boot_ci(diff_by_role: dict, weights: dict, nb: int, seed: int):
    """weighted mean of per-role means of paired row differences; speaker-cluster bootstrap within role."""
    rng = random.Random(seed)
    groups = {}
    for r, rows in diff_by_role.items():
        g = collections.defaultdict(list)
        for spk, d in rows:
            g[spk].append(d)
        groups[r] = list(g.values())
    point = sum(w * statistics.fmean(d for _, d in diff_by_role[r]) for r, w in weights.items())
    draws = []
    for _ in range(nb):
        tot = 0.0
        for r, w in weights.items():
            gs = groups[r]
            s = [x for _ in gs for x in rng.choice(gs)]
            tot += w * statistics.fmean(s)
        draws.append(tot)
    draws.sort()
    return point, draws[int(0.025 * nb)], draws[int(0.975 * nb) - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True); ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--ta-delta", type=Path, required=True); ap.add_argument("--kab-delta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-ta", type=int, default=64); ap.add_argument("--n-kab", type=int, default=64)
    ap.add_argument("--n-rep", type=int, default=96); ap.add_argument("--layers", default="all")
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--no-grad", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run for the CPU smoke; never a selection")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = environment default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.out.exists():
        raise SystemExit(f"refuse: {a.out} exists")
    a.out.mkdir(parents=True)
    os.environ.setdefault("UPB_TRIM_SILENCE", "0.10,0.15")
    t_start = time.time()
    dev = torch.device(a.device)
    prov = {"script": str(Path(__file__).resolve()), "script_sha256": file_sha256(Path(__file__)),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": a.device, "smoke": a.smoke,
            "UPB_TRIM_SILENCE": os.environ["UPB_TRIM_SILENCE"]}
    for n, p in (("ta", a.ta_delta), ("kab", a.kab_delta)):
        s = file_sha256(p); prov[f"{n}_delta"] = {"file": str(p), "sha256": s}
        if s != PIN[n]:
            raise SystemExit(f"{n} delta sha {s[:12]} != pinned {PIN[n][:12]}")
    ms = file_sha256(a.model_dir / "model.safetensors"); prov["base_model_sha256"] = ms
    if ms != BASE_SHA:
        raise SystemExit("base model sha mismatch")
    prov["plan_sha256"] = file_sha256(a.plan); prov["train_manifest_sha256"] = file_sha256(a.train_manifest)

    model, mimi, teacher = tc.build_trainable(a.model_dir, a.pocket_root, BATCH, dev)
    del teacher
    fl = model.flow_lm
    model.flow.eval()
    model.args.text_dropout = model.args.voice_dropout = 0.0
    tok = getattr(fl.conditioner.tokenizer, "tokenizer", None)

    # ------------------------------------------------------------ frozen train-only dev rows
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    assert plan.get("schema") == "upb-acquisition-plan/1" and plan["status"] == "PASS"
    rows = read_manifest(a.train_manifest, 0, [])
    own = {r["filename"]: r["prompt_audio"] for r in rows if r.get("prompt_audio")}
    rows, _ = assign_prompts(rows, rows, PROMPT_SEED)
    rows = [{**r, "prompt_audio": own.get(r["filename"], r["prompt_audio"])} for r in rows]
    by_name = {r["filename"]: r for r in rows}
    roles = plan["roles"]
    pool = {"ta": [x for x in roles["train_target"] + roles["train_twin"] if x["language"] == "ta"],
            "kab": [x for x in roles["train_target"] + roles["train_twin"] if x["language"] == "kab"],
            "rep": list(roles["train_replay"])}
    rng = random.Random(SEL_SEED)
    want = {"ta": a.n_ta, "kab": a.n_kab, "rep": a.n_rep}
    picked, skipped = {}, collections.Counter()
    for role in ("ta", "kab", "rep"):
        cand = sorted(pool[role], key=lambda x: x["filename"])
        rng.shuffle(cand)
        if role == "rep":   # stratified round robin over languages (deterministic)
            byl = collections.defaultdict(list)
            for x in cand:
                byl[x["language"]].append(x)
            order, i = [], 0
            while any(byl.values()):
                for L in sorted(byl):
                    if byl[L]:
                        order.append(byl[L].pop(0))
            cand = order
        out = []
        for x in cand:
            if len(out) >= want[role]:
                break
            r = by_name.get(x["filename"])
            if r is None or not r.get("prompt_audio"):
                skipped[f"{role}_no_prompt"] += 1; continue
            wav = tc.read_audio(r["audio"], 24000, MAX_SEC, None)
            if wav is None:
                skipped[f"{role}_too_long"] += 1; continue
            out.append({"filename": x["filename"], "language": x["language"], "speaker": str(x["speaker"]), "role": role,
                        "text": x["text"], "latents": tc.encode_latents(mimi, wav, dev),
                        "voice": tc.encode_latents(mimi, tc.read_audio(r["prompt_audio"], 24000, None, PROMPT_SEC), dev),
                        "tokens": acq.ids_of(tok, x["text"]), "prompt": r["prompt_audio"], "audio": r["audio"]})
        picked[role] = out
    dev_rows = [{k: v for k, v in it.items() if k not in ("latents", "voice", "tokens")} | {"frames": int(it["latents"].shape[0])}
                for role in ("ta", "kab", "rep") for it in picked[role]]
    (a.out / "DEV_ROWS.json").write_text(json.dumps({"rows": dev_rows, "skipped": dict(skipped)}, ensure_ascii=False, indent=1))
    prov["dev_rows_sha256"] = file_sha256(a.out / "DEV_ROWS.json")
    prov["dev_rows"] = {r: len(v) for r, v in picked.items()}
    prov["dev_speakers"] = {r: len({x["speaker"] for x in v}) for r, v in picked.items()}
    batches = []
    for role in ("ta", "kab", "rep"):
        v = picked[role]
        for i in range(0, len(v), BATCH):
            batches.append((role, v[i:i + BATCH]))
    seeds = [SEL_SEED * 1000 + b for b in range(len(batches))]

    # ------------------------------------------------------------ weight variants
    import safetensors.torch as st
    TA = st.load_file(str(a.ta_delta)); KB = st.load_file(str(a.kab_delta))
    assert set(TA) == set(KB), "delta key sets differ"
    params = dict(fl.named_parameters())
    for k in TA:
        if k not in params or params[k].shape != TA[k].shape or "out_eos" in k:
            raise SystemExit(f"delta key {k} not a backbone parameter")
    base = {k: params[k].detach().clone() for k in TA}
    TA = {k: v.to(dev) for k, v in TA.items()}; KB = {k: v.to(dev) for k, v in KB.items()}
    layers = sorted({layer_of(k) for k in TA if layer_of(k) is not None})
    if a.layers != "all":
        layers = [int(x) for x in a.layers.split(",")]

    @torch.no_grad()
    def set_weights(ca: dict, cb: dict, default=(1.0, 1.0)):
        for k in TA:   # ops never touch TABLE: merge variants keep sum11's table (default 1, 1)
            params[k].copy_(base[k] + ca.get(k, default[0]) * TA[k] + cb.get(k, default[1]) * KB[k])

    def keys_of(l):
        return [k for k in TA if layer_of(k) == l]

    def row_losses():
        out, eos = [], []
        with torch.no_grad():
            for (role, items), s in zip(batches, seeds):
                batch = tc.make_batch(items, dev)
                with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                    torch.manual_seed(s)
                    lo = T.plain_losses(model, batch, [it["tokens"] for it in items], cfg_dropout=False)
                out += [float(x) for x in lo["flow_rows"].float().cpu()]
                eos.append(float(lo["eos"]))
        return out, eos

    meta_rows = [(role, it["speaker"]) for role, items in batches for it in items]
    variants = {"base": ({}, {}, (0.0, 0.0)), "B11": ({}, {}, (1.0, 0.0)), "KC": ({}, {}, (0.0, 1.0)), "M": ({}, {}, (1.0, 1.0))}
    for l in layers:
        ks = keys_of(l)
        variants[f"HK_{l}"] = ({}, {k: 0.5 for k in ks}, (1.0, 1.0))
        variants[f"HT_{l}"] = ({k: 0.5 for k in ks}, {}, (1.0, 1.0))
        variants[f"A_{l}"] = ({k: 0.5 for k in ks}, {k: 0.5 for k in ks}, (1.0, 1.0))
    L = {}
    lf = (a.out / "ROW_LOSSES.jsonl").open("x")
    for name, (ca, cb, dflt) in variants.items():
        set_weights(ca, cb, dflt)
        L[name], eos = row_losses()
        lf.write(json.dumps({"variant": name, "flow_rows": L[name], "eos_batches": eos}) + "\n"); lf.flush()
        print("VARIANT", name, round(statistics.fmean(L[name]), 5), f"{time.time() - t_start:.0f}s", flush=True)

    def summarize(name):
        d = {"ta": [], "kab": [], "rep": []}
        for (role, spk), x, m in zip(meta_rows, L[name], L["M"]):
            d[role].append((spk, x - m))
        bal = boot_ci({r: d[r] for r in ("ta", "kab")}, {"ta": .5, "kab": .5}, a.boot, SEL_SEED)
        rep = boot_ci({"rep": d["rep"]}, {"rep": 1.0}, a.boot, SEL_SEED + 1)
        return {"dBal": [round(v, 6) for v in bal], "dRep": [round(v, 6) for v in rep],
                "mean": {r: round(statistics.fmean(x for (ro, _), x in zip(meta_rows, L[name]) if ro == r), 6) for r in d}}

    def eligible(s):
        return s["dBal"][2] < 0 and s["dRep"][2] <= REP_FRAC * abs(s["dBal"][0])

    summ = {n: summarize(n) for n in variants}
    gap = {"ta_M_minus_B11": round(summ["M"]["mean"]["ta"] - summ["B11"]["mean"]["ta"], 6),
           "kab_M_minus_KC": round(summ["M"]["mean"]["kab"] - summ["KC"]["mean"]["kab"], 6),
           "rep_M_minus_base": round(summ["M"]["mean"]["rep"] - summ["base"]["mean"]["rep"], 6)}

    # ------------------------------------------------------------ gradient compatibility at M (diagnostic + tie info)
    grads = None
    if not a.no_grad:
        set_weights({}, {}, (1.0, 1.0))
        lk = [k for k in TA if k != TABLE]
        for k in lk:
            params[k].requires_grad_(True)
        G = {}
        for role in ("ta", "kab", "rep"):
            for k in lk:
                params[k].grad = None
            nb = sum(1 for r, _ in batches if r == role)
            for (r, items), s in zip(batches, seeds):
                if r != role:
                    continue
                batch = tc.make_batch(items, dev)
                with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                    torch.manual_seed(s)
                    lo = T.plain_losses(model, batch, [it["tokens"] for it in items], cfg_dropout=False)
                (lo["flow"] / nb).backward()
            G[role] = {k: params[k].grad.detach().clone() for k in lk}
        for k in lk:
            params[k].requires_grad_(False); params[k].grad = None
        dot = lambda x, y, ks: float(sum((x[k] * y[k]).sum() for k in ks))  # noqa: E731
        grads = {}
        for l in layers:
            ks = keys_of(l)
            n = {r: math.sqrt(dot(G[r], G[r], ks)) for r in G}
            S = {k: TA[k] + KB[k] for k in ks}
            grads[str(l)] = {
                "cos_ta_kab": dot(G["ta"], G["kab"], ks) / max(1e-30, n["ta"] * n["kab"]),
                "cos_ta_rep": dot(G["ta"], G["rep"], ks) / max(1e-30, n["ta"] * n["rep"]),
                "cos_kab_rep": dot(G["kab"], G["rep"], ks) / max(1e-30, n["kab"] * n["rep"]),
                "fo_halveKC_on_ta": -0.5 * dot(G["ta"], KB, ks), "fo_halveKC_on_kab": -0.5 * dot(G["kab"], KB, ks),
                "fo_halveB11_on_ta": -0.5 * dot(G["ta"], TA, ks), "fo_halveB11_on_kab": -0.5 * dot(G["kab"], TA, ks),
                "fo_halveKC_on_rep": -0.5 * dot(G["rep"], KB, ks), "fo_halveB11_on_rep": -0.5 * dot(G["rep"], TA, ks),
                "fo_merged_delta_on_rep": dot(G["rep"], S, ks), "grad_norm": n}
        (a.out / "GRADIENTS.json").write_text(json.dumps(grads, indent=1))

    # ------------------------------------------------------------ frozen selection rule
    best = {}
    for l in layers:
        ops = [o for o in (f"HK_{l}", f"HT_{l}", f"A_{l}") if eligible(summ[o])]
        if ops:
            best[l] = min(ops, key=lambda o: summ[o]["dBal"][0])
    ranked = sorted(best.values(), key=lambda o: summ[o]["dBal"][0])[:K_MAX]
    trail = []

    def coeffs(ops):
        ca, cb = {}, {}
        for o in ops:
            kind, l = o.split("_"); ks = keys_of(int(l))
            if kind in ("HT", "A"):
                ca.update({k: 0.5 for k in ks})
            if kind in ("HK", "A"):
                cb.update({k: 0.5 for k in ks})
        return ca, cb

    chosen = list(ranked)
    while chosen:
        ca, cb = coeffs(chosen)
        set_weights(ca, cb, (1.0, 1.0))
        name = "LS[" + ",".join(chosen) + "]"
        L[name], _ = row_losses(); summ[name] = summarize(name)
        ok = eligible(summ[name]); trail.append({"ops": list(chosen), **summ[name], "eligible": ok})
        print("COMBINED", name, summ[name]["dBal"], summ[name]["dRep"], ok, flush=True)
        if ok:
            break
        chosen = chosen[:-1]
    sel = {"rule": "PREREG_BLAYER.md frozen rule (see docstring)", "k_max": K_MAX, "rep_frac": REP_FRAC,
           "eligible_ops": {str(l): o for l, o in best.items()}, "ranked": ranked, "greedy_trail": trail,
           "selected_ops": chosen, "status": "SELECTED" if chosen else "NO_SELECTION", "smoke": a.smoke,
           "interference_gap_training_loss": gap}
    if chosen:
        ca, cb = coeffs(chosen)
        num = sum(float(((ca.get(k, 1.0) * TA[k] + cb.get(k, 1.0) * KB[k]) ** 2).sum()) for k in TA if k != TABLE)
        den = sum(float(((TA[k] + KB[k]) ** 2).sum()) for k in TA if k != TABLE)
        c = math.sqrt(num / den)
        sel["LS_coeffs"] = {"B11": {k: v for k, v in ca.items()}, "KC": {k: v for k, v in cb.items()}}
        sel["NMS_scale"] = c
        set_weights({k: c for k in TA if k != TABLE}, {k: c for k in TA if k != TABLE}, (1.0, 1.0))
        L["NMS"], _ = row_losses(); summ["NMS"] = summarize("NMS")
        sel["NMS_training_loss"] = summ["NMS"]
    (a.out / "VARIANTS.json").write_text(json.dumps(summ, indent=1))
    (a.out / "SELECTION.json").write_text(json.dumps(sel, indent=1))
    prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); prov["elapsed_s"] = round(time.time() - t_start, 1)
    prov["selection_sha256"] = file_sha256(a.out / "SELECTION.json")
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print("SELECTION", sel["status"], chosen, "NMS_scale", sel.get("NMS_scale"), "gap", gap, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
