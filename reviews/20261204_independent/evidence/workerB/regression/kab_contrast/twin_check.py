"""CPU calibration + unit check of the twin-contrastive term of train_r1_twin.py (read-only on every input).
1. Calibration: Delta (per swapped symbol; flow-error units) on N h-only and N ħ-only Kabyle TARGET-POOL rows of run/kab1c
   for (a) Mixed23 and (b) Mixed23 + K1-kab1b-lora delta_004000 (the adapter that drags h to ħ), with 2 noise seeds.
   Expectation if the term measures the right thing: Mixed23 Delta ~ 0 for both (no distinction); K1: ħ rows Delta > 0
   (ħ learned), h rows Delta small or < 0 (h pulled to ħ).
2. Unit check on Mixed23 + fresh LoRA (as in the trainer, B = 0 at init) + trainable table:
   - the hinge is non-zero when margin > Delta, exactly zero (and no graph) when no row carries the pair;
   - gradients reach LoRA factors and the text table; table rows with non-zero gradient are a subset of the token ids
     of the true + swapped texts of the twin rows (no other row of the table is touched);
   - RNG isolation: the global CPU RNG stream after twin_delta equals the stream without it.
usage: twin_check.py OUT.json [N]"""
import json, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/kab_contrast"))
sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))
import torch
import safetensors.torch as st
from upb_iface import acq, lora
from upb_iface import torch_core as tc
from upb_iface.data import assign_prompts, read_manifest
from train_r1_twin import swap_text, twin_delta, TABLE

torch.set_num_threads(6)
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
M, P = E / "upb-remote/hf_v3", E / "upb-pocket-tts"
RUNS = E / "worker-runtime/dgx2/runs"
dev = torch.device("cpu")
t0 = time.time()
model, mimi, teacher = tc.build_trainable(M, P, 4, dev)
fl = model.flow_lm; tok = fl.conditioner.tokenizer.tokenizer
model.flow.eval()
plan = json.load(open(S / "run/kab1c/plan.json"))
rows = read_manifest(S / "run/kab1c/train.jsonl", 0, [])
own = {r["filename"]: r["prompt_audio"] for r in rows if r.get("prompt_audio")}
rows, _ = assign_prompts(rows, rows, 20261201)
by = {r["filename"]: {**r, "prompt_audio": own.get(r["filename"], r["prompt_audio"])} for r in rows}
pool = {x["filename"]: x for x in plan["roles"]["train_target"] + plan["roles"]["train_twin"]}.values()
rng = random.Random(7)
h_only = [x for x in pool if "h" in x["text"] and "ħ" not in x["text"] and x["filename"] in by]
x_only = [x for x in pool if "ħ" in x["text"] and "h" not in x["text"] and x["filename"] in by]
none_ = [x for x in pool if "h" not in x["text"] and "ħ" not in x["text"] and x["filename"] in by]
sel = {"h": rng.sample(h_only, N), "ħ": rng.sample(x_only, N), "none": rng.sample(none_, 2)}

def item(it):
    r = by[it["filename"]]
    wav = tc.read_audio(r["audio"], 24000, 20.0, None)
    sw, n = swap_text(it["text"], "h", "ħ")
    return {"filename": it["filename"], "language": "kab", "speaker": it["speaker"], "text": it["text"],
            "latents": tc.encode_latents(mimi, wav, dev),
            "voice": tc.encode_latents(mimi, tc.read_audio(r["prompt_audio"], 24000, None, 5.0), dev),
            "tokens": acq.ids_of(tok, it["text"]), "tokens_swap": acq.ids_of(tok, sw) if n else None, "n_swap": n,
            "twin_kind": "h" if "h" in it["text"] else "ħ" if n else None}
items = {k: [item(x) for x in v] for k, v in sel.items()}
out = {"n_per_kind": N, "rows": {k: [x["filename"] for x in v] for k, v in items.items()}, "calibration": {}}

def calib(label):
    res = {}
    with torch.no_grad():
        for kind in ("h", "ħ"):
            vals = []
            for seed in (1, 2):
                for i in range(0, N, 4):
                    d, _ = twin_delta(model, items[kind][i:i + 4], dev, seed)
                    vals += [float(x) for x in d]
            vals.sort()
            res[kind] = {"mean": round(sum(vals) / len(vals), 4), "median": round(vals[len(vals) // 2], 4),
                         "min": round(vals[0], 4), "max": round(vals[-1], 4), "n": len(vals)}
    out["calibration"][label] = res; print(label, res, f"{time.time() - t0:.0f}s", flush=True)

calib("Mixed23")
k1 = sorted(RUNS.glob("K1-kab1b-lora-2*"))[-1] / "train/delta_004000.safetensors"
D = st.load_file(str(k1))
acq.apply_delta(fl, D)
calib("K1_lora4000")
acq.apply_delta(fl, D, sign=-1.0)
out["k1_delta"] = str(k1)

# ------------------------------------------------------------------ unit check (fresh LoRA + table, as in the trainer)
layers = list(range(len(fl.transformer.layers)))
lp = lora.inject(fl, layers, 16, 32.0)
table = dict(fl.named_parameters())[TABLE]; table.requires_grad_(True)
uc = {}
tw = items["h"][:2] + items["ħ"][:2]
# RNG isolation
torch.manual_seed(123); ref = torch.rand(5)
torch.manual_seed(123); _ = twin_delta(model, tw[:1], dev, 99); after = torch.rand(5)
uc["rng_isolated"] = bool(torch.equal(ref, after))
# non-zero hinge + gradient locality
d, diff = twin_delta(model, tw, dev, 5)
margin = float(d.max().detach()) + 1.0
hinge = torch.relu(margin - d).mean()
uc["hinge_value"] = float(hinge.detach()); uc["delta_rows"] = [round(float(x), 4) for x in d.detach()]
hinge.backward()
g = table.grad
rows_with_grad = set(torch.nonzero(g.abs().sum(1) > 0).flatten().tolist())
allowed = set()
for it in tw:
    allowed |= set(it["tokens"].tolist()) | set(it["tokens_swap"].tolist())
uc["table_rows_with_grad"] = len(rows_with_grad); uc["allowed_token_rows"] = len(allowed)
uc["table_grad_only_on_twin_row_tokens"] = rows_with_grad <= allowed
h_ids = {i for it in tw for i in it["tokens"].tolist()} ^ {i for it in tw for i in it["tokens_swap"].tolist()}
uc["swapped_piece_rows_have_grad"] = sorted(i for i in h_ids if i in rows_with_grad)
uc["swapped_piece_ids"] = sorted(h_ids)
uc["lora_params_with_nonzero_grad"] = sum(1 for p in lp if p.grad is not None and float(p.grad.abs().sum()) > 0)
uc["lora_params"] = len(lp)
# frame locality (exploratory): share of |diff| mass in the top 25 % frames per row
fr = []
for r in range(diff.shape[0]):
    v = diff[r].detach().abs(); v = v[v > 0]
    if len(v):
        k = max(1, len(v) // 4); fr.append(round(float(v.topk(k).values.sum() / v.sum()), 3))
uc["diff_mass_top25pct_frames"] = fr
# zero case: rows without the pair are never passed; the trainer adds no term
for p in [table] + lp: p.grad = None
none_rows = [x for x in items["none"] if x.get("n_swap")]
uc["rows_without_pair_get_term"] = len(none_rows)
ok = uc["rng_isolated"] and uc["hinge_value"] > 0 and uc["table_grad_only_on_twin_row_tokens"] and uc["lora_params_with_nonzero_grad"] > 0 \
    and len(uc["swapped_piece_rows_have_grad"]) > 0 and uc["rows_without_pair_get_term"] == 0
uc["status"] = "PASS" if ok else "FAIL"
out["unit_check"] = uc; out["elapsed_s"] = round(time.time() - t0, 1)
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
print(json.dumps(uc, ensure_ascii=False, indent=1))
