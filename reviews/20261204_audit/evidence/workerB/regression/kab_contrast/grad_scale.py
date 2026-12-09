"""CPU: gradient-norm scale of the twin hinge vs the trainer's own loss (flow + 0.1 EOS), to choose --w-twin BEFORE the run.
Model = Mixed23 + K1-kab1b-lora delta_004000 merged in memory, then a fresh LoRA (r16, all layers) whose B factors are
set to small random values (so A also receives gradient, as after a few steps) + trainable table. Batch = 4 Kabyle target
rows with h or ħ + 4 replay rows (as the trainer composes it), 3 random draws. Reports ||g_main|| and ||g_twin|| (w = 1,
margin 6) over all trainables, and the w that makes w*||g_twin|| = 0.5 * ||g_main||.
usage: grad_scale.py OUT.json"""
import json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/kab_contrast"))
sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))
import torch
import safetensors.torch as st
from upb_iface import acq, lora
from upb_iface import torch_core as tc
from upb_iface.data import assign_prompts, read_manifest
from train_r1_twin import swap_text, twin_delta, plain_losses, TABLE

torch.set_num_threads(6); torch.manual_seed(0)
S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
M, P = E / "upb-remote/hf_v3", E / "upb-pocket-tts"; RUNS = E / "worker-runtime/dgx2/runs"
dev = torch.device("cpu"); t0 = time.time()
model, mimi, teacher = tc.build_trainable(M, P, 8, dev)
fl = model.flow_lm; tok = fl.conditioner.tokenizer.tokenizer; model.flow.eval()
model.args.text_dropout = model.args.voice_dropout = 0.2
acq.apply_delta(fl, st.load_file(str(sorted(RUNS.glob("K1-kab1b-lora-2*"))[-1] / "train/delta_004000.safetensors")))
plan = json.load(open(S / "run/kab1c/plan.json"))
rows = read_manifest(S / "run/kab1c/train.jsonl", 0, [])
own = {r["filename"]: r["prompt_audio"] for r in rows if r.get("prompt_audio")}
rows, _ = assign_prompts(rows, rows, 20261201)
by = {r["filename"]: {**r, "prompt_audio": own.get(r["filename"], r["prompt_audio"])} for r in rows}
tgt = [x for x in plan["roles"]["train_target"] + plan["roles"]["train_twin"] if x["filename"] in by and ("h" in x["text"] or "ħ" in x["text"])]
rep = [x for x in plan["roles"]["train_replay"] if x["filename"] in by]
def item(it):
    r = by[it["filename"]]; wav = tc.read_audio(r["audio"], 24000, 20.0, None)
    if wav is None: return None
    sw, n = swap_text(it["text"], "h", "ħ") if it["language"] == "kab" else (it["text"], 0)
    return {"filename": it["filename"], "language": it["language"], "speaker": it["speaker"],
            "latents": tc.encode_latents(mimi, wav, dev), "voice": tc.encode_latents(mimi, tc.read_audio(r["prompt_audio"], 24000, None, 5.0), dev),
            "tokens": acq.ids_of(tok, it["text"]), "tokens_swap": acq.ids_of(tok, sw) if n else None, "n_swap": n,
            "twin_kind": ("h" if "h" in it["text"] else "ħ") if n else None}
lp = lora.inject(fl, list(range(len(fl.transformer.layers))), 16, 32.0)
with torch.no_grad():
    for n_, p in fl.named_parameters():
        if p.requires_grad and ("lora_b" in n_.lower() or n_.endswith(".B") or "B" == n_.split(".")[-1]):
            p.normal_(0, 1e-3)
table = dict(fl.named_parameters())[TABLE]; table.requires_grad_(True)
params = lp + [table]
def gnorm():
    return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params if p.grad is not None)))
rng = random.Random(3); res = []
for draw in range(3):
    its = [x for x in (item(i) for i in rng.sample(tgt, 6)) if x][:4] + [x for x in (item(i) for i in rng.sample(rep, 6)) if x][:4]
    batch = tc.make_batch(its, dev); toks = [i["tokens"] for i in its]
    for p in params: p.grad = None
    L = plain_losses(model, batch, toks, cfg_dropout=True); (L["flow"] + 0.1 * L["eos"]).backward(); gm = gnorm()
    for p in params: p.grad = None
    d, _ = twin_delta(model, its[:4], dev, draw); h = torch.relu(6.0 - d).mean(); h.backward(); gt = gnorm()
    res.append({"g_main": round(gm, 5), "g_twin_w1": round(gt, 5), "hinge": round(float(h), 3), "delta": [round(float(x), 2) for x in d],
                "w_half": round(0.5 * gm / max(gt, 1e-12), 5)})
    print(res[-1], f"{time.time() - t0:.0f}s", flush=True)
lora_names = [n for n, p in fl.named_parameters() if p.requires_grad][:4]
json.dump({"draws": res, "lora_param_names_sample": lora_names}, open(sys.argv[1], "w"), indent=1)
