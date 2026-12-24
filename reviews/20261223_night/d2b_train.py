"""D2B recognizer trainer: frozen XLS-R-300M backbone + CTC head over the
UPB PT IPA inventory. Output dir is a Wav2Vec2ForCTC snapshot (+vocab.json)
loadable unchanged by d2_calib_battery.py (the v3 lock test).

Backbone frozen by default; --unfreeze-topk K unfreezes the last K encoder
layers at 0.1x LR (Neon follow-up arm). Model selection by speaker-unknown
utterance-disjoint VAL_CTC greedy PER only; CALIB_BATTERY never touched.

usage (worker GPU):
  python3 d2b_train.py <manifest.jsonl> <inventory.json> <backbone_dir>
      <out_dir> <stit_src> [--epochs N] [--lr F] [--batch N] [--max-rows N]
      [--unfreeze-topk K] [--seed S] [--val-n N]

Fail-closed (review B3): any OOV phone vs vocab aborts; empty encoded
train/val aborts. Checkpoints save atomically (sibling tmp + rename)
with vocab.json + feature extractor together, then a reload smoke
asserts pad_token_id/vocab_size/vocab round-trip before DONE.
"""
import hashlib
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2b_labels import build_vocab, collapse_greedy, encode_phones, phone_error_rate  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Rows(Dataset):
    def __init__(self, rows, fx, vocab, stit_src):
        sys.path.insert(0, stit_src)
        from stit.ctc_tail import expected_phones
        self.items = []
        self.oov_examples = []
        for r in rows:
            phones = [p for w in r["ipa"].split() for p in expected_phones(w)]
            try:
                ids = encode_phones(phones, vocab)
            except KeyError as exc:
                if len(self.oov_examples) < 5:
                    self.oov_examples.append((r["filename"], str(exc)))
                continue
            x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            assert sr == 16000, (r["audio"], sr)
            inp = fx(x, sampling_rate=16000, return_tensors="pt")
            self.items.append((inp.input_values[0], ids))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    xs, ys = zip(*batch)
    maxlen = max(x.shape[0] for x in xs)
    input_values = torch.zeros(len(xs), maxlen)
    attn = torch.zeros(len(xs), maxlen, dtype=torch.long)
    for i, x in enumerate(xs):
        input_values[i, :x.shape[0]] = x
        attn[i, :x.shape[0]] = 1
    labels = torch.full((len(ys), max(len(y) for y in ys)), -100, dtype=torch.long)
    for i, y in enumerate(ys):
        labels[i, :len(y)] = torch.tensor(y)
    return input_values, attn, labels


@torch.no_grad()
def eval_per(model, loader, device):
    """Greedy PER over the FULL loader; hypotheses trimmed to per-row
    output lengths (review M5: no pad-frame insertions, no truncation)."""
    model.eval()
    pers = []
    for iv, am, lab in loader:
        out = model(input_values=iv.to(device), attention_mask=am.to(device))
        hyp = out.logits.argmax(dim=-1).cpu().numpy()
        in_lens = am.sum(dim=1)
        try:
            out_lens = model._get_feat_extract_output_lengths(in_lens)
        except Exception:
            out_lens = [hyp.shape[1]] * len(hyp)
        for row_ids, ref, olen in zip(hyp, lab.numpy(), out_lens):
            ref_ids = [int(t) for t in ref if t >= 0]
            pers.append(phone_error_rate(
                ref_ids, collapse_greedy([int(t) for t in row_ids[:int(olen)]])))
    assert pers, "eval_per: empty loader"
    return float(np.mean(pers))


def save_checkpoint_atomic(model, fx, vocab, out_dir):
    """Save model+vocab+feature-extractor as one unit (tmp sibling, rename)."""
    tmp = out_dir.rstrip("/") + f".tmp{os.getpid()}"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    fx.save_pretrained(tmp)
    json.dump(vocab, open(os.path.join(tmp, "vocab.json"), "w"), ensure_ascii=False)
    assert os.path.exists(os.path.join(tmp, "preprocessor_config.json")), \
        "preprocessor_config.json missing after fx.save_pretrained"
    if os.path.exists(out_dir):
        os.rename(out_dir, out_dir + f".old{os.getpid()}")
    os.rename(tmp, out_dir)


def main():
    manifest_path, inv_path, backbone_dir, out_dir, stit_src = sys.argv[1:6]
    args = sys.argv[6:]
    opt = {"epochs": 20, "lr": 1e-3, "batch": 16, "max_rows": 0,
           "unfreeze_topk": 0, "seed": 11, "val_n": 0, "init_head_from": "",
           "freeze_head": 0}
    for i, a in enumerate(args):
        if a.startswith("--"):
            key = a[2:].replace("-", "_")
            if key == "init_head_from":
                opt[key] = args[i + 1]
            else:
                opt[key] = int(args[i + 1]) if args[i + 1].lstrip("-").isdigit() else float(args[i + 1])
    torch.manual_seed(opt["seed"])
    random.seed(opt["seed"])
    np.random.seed(opt["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "GPU required (use --max-rows smoke on worker)"

    rows = [json.loads(l) for l in open(manifest_path)]
    train_rows = [r for r in rows if r["split"] == "TRAIN_CTC"]
    val_rows = [r for r in rows if r["split"] == "VAL_CTC"]
    if opt["val_n"] > 0:
        val_rows = val_rows[:opt["val_n"]]
    if opt["max_rows"]:
        train_rows = train_rows[:opt["max_rows"]]
    inventory = json.load(open(inv_path))["phones"]
    vocab = build_vocab(inventory)
    print(f"vocab={len(vocab)} train={len(train_rows)} val={len(val_rows)} device={device}", flush=True)

    fx = Wav2Vec2FeatureExtractor.from_pretrained(backbone_dir)
    from transformers import Wav2Vec2Config
    cfg = Wav2Vec2Config.from_pretrained(backbone_dir)
    cfg.vocab_size = len(vocab)
    cfg.pad_token_id = 0
    cfg.hidden_dropout = 0.1
    cfg.activation_dropout = 0.1
    model = Wav2Vec2ForCTC.from_pretrained(backbone_dir, config=cfg)
    assert model.config.vocab_size == len(vocab), model.config.vocab_size
    assert model.config.pad_token_id == 0, model.config.pad_token_id
    assert model.lm_head.out_features == len(vocab), model.lm_head.out_features
    if opt["init_head_from"]:
        from safetensors.torch import load_file
        sd_path = os.path.join(opt["init_head_from"], "model.safetensors")
        sd = load_file(sd_path)
        assert "lm_head.weight" in sd and "lm_head.bias" in sd, list(sd)[:5]
        with torch.no_grad():
            model.lm_head.weight.copy_(sd["lm_head.weight"].to(device))
            model.lm_head.bias.copy_(sd["lm_head.bias"].to(device))
        print(f"init head from {sd_path} sha256={sha256_file(sd_path)[:16]}", flush=True)
    model.config.mask_time_prob = 0.05
    # freeze backbone
    for p in model.wav2vec2.parameters():
        p.requires_grad = False
    head_params = [p for p in model.lm_head.parameters()]
    if opt["freeze_head"]:
        assert opt["init_head_from"], "freeze_head requires init_head_from"
        assert opt["unfreeze_topk"] > 0, "freeze_head requires unfreeze_topk > 0"
        for p in head_params:
            p.requires_grad = False
    extra = []
    k = opt["unfreeze_topk"]
    if k > 0:
        layers = model.wav2vec2.encoder.layers
        assert k <= len(layers), f"unfreeze_topk={k} > n_layers={len(layers)}"
        for layer in layers[-k:]:
            for p in layer.parameters():
                p.requires_grad = True
                extra.append(p)
    model.to(device)
    print(f"trainable: head={sum(p.numel() for p in head_params)} unfrozen={sum(p.numel() for p in extra)}", flush=True)

    train_ds = Rows(train_rows, fx, vocab, stit_src)
    val_ds = Rows(val_rows, fx, vocab, stit_src)
    # Fail closed on ANY OOV row (review B3): a mismatched inventory must
    # abort, never silently shrink the training set.
    for name, ds, raw in (("train", train_ds, train_rows), ("val", val_ds, val_rows)):
        dropped = len(raw) - len(ds)
        assert dropped == 0, f"{name}: {dropped} OOV rows dropped, e.g. {ds.oov_examples}"
        assert len(ds) > 0, f"{name}: empty encoded dataset"
    print(f"encoded train={len(train_ds)} val={len(val_ds)} (OOV dropped: 0, asserted)", flush=True)
    train_dl = DataLoader(train_ds, batch_size=opt["batch"], shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=opt["batch"], shuffle=False, collate_fn=collate)

    groups = []
    if not opt["freeze_head"]:
        groups.append({"params": head_params, "lr": opt["lr"]})
    if extra:
        # frozen-head arm: --lr addresses the topk group directly
        groups.append({"params": extra,
                       "lr": opt["lr"] if opt["freeze_head"] else opt["lr"] * 0.1})
    optim = torch.optim.AdamW(groups, weight_decay=0.01)

    best_per, best_ep = float("inf"), -1
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    for ep in range(opt["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for iv, am, lab in train_dl:
            optim.zero_grad(set_to_none=True)
            out = model(input_values=iv.to(device), attention_mask=am.to(device), labels=lab.to(device))
            if not torch.isfinite(out.loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}")
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            tot += float(out.loss)
            nb += 1
        per = eval_per(model, val_dl, device)
        print(f"epoch {ep}: loss={tot/max(nb,1):.4f} valPER={per:.4f} t={time.time()-t0:.0f}s", flush=True)
        if per < best_per:
            best_per, best_ep = per, ep
            save_checkpoint_atomic(model, fx, vocab, out_dir)
    assert best_ep >= 0, "no checkpoint saved (VAL never finite)"
    # Reload smoke (review M2): the saved snapshot must satisfy the
    # consumer contract before DONE is printed.
    from transformers import Wav2Vec2FeatureExtractor as _FX, Wav2Vec2ForCTC as _M
    m2 = _M.from_pretrained(out_dir)
    fx2 = _FX.from_pretrained(out_dir)
    v2 = json.load(open(os.path.join(out_dir, "vocab.json")))
    reload_ok = (m2.config.pad_token_id == 0
                 and m2.config.vocab_size == len(vocab) == len(v2)
                 and v2 == vocab)
    assert reload_ok, "reload smoke failed: saved snapshot violates consumer contract"
    del m2, fx2
    trained_ids = set()
    for _x, ids in train_ds.items:
        trained_ids.update(ids)
    inv_vocab = {p: i for p, i in vocab.items() if p != "<pad>"}
    untrained = sorted(p for p, i in inv_vocab.items() if i not in trained_ids)
    bb_weights = None
    for cand in ("model.safetensors", "pytorch_model.bin"):
        if os.path.exists(os.path.join(backbone_dir, cand)):
            bb_weights = cand
            break
    ckpt_files = {}
    for cand in ("config.json", "model.safetensors", "pytorch_model.bin"):
        p = os.path.join(out_dir, cand)
        if os.path.exists(p):
            ckpt_files[cand] = sha256_file(p)
    import transformers as _tf
    receipt = {
        "manifest_sha256": sha256_file(manifest_path),
        "inventory_sha256": sha256_file(inv_path),
        "inventory_n": len(inventory),
        "vocab_sha256": sha256_file(os.path.join(out_dir, "vocab.json")),
        "backbone_dir": backbone_dir,
        "backbone_config_sha256": sha256_file(os.path.join(backbone_dir, "config.json")),
        "backbone_weights": bb_weights,
        "backbone_weights_sha256": sha256_file(os.path.join(backbone_dir, bb_weights)) if bb_weights else None,
        "checkpoint_files_sha256": ckpt_files,
        "untrained_phones": untrained,
        "stit_src": stit_src,
        "torch_version": torch.__version__,
        "transformers_version": _tf.__version__,
        "reload_smoke": {"pad_token_id": 0, "vocab_size": len(vocab), "vocab_roundtrip": True},
        "epochs_run": opt["epochs"], "best_epoch": best_ep, "best_val_per": best_per,
        "init_head_from": opt["init_head_from"] or None,
        "freeze_head": bool(opt["freeze_head"]),
        "train_rows": len(train_ds), "val_rows": len(val_ds), "val_n_opt": opt["val_n"],
        "unfreeze_topk": k, "seed": opt["seed"], "lr": opt["lr"], "batch": opt["batch"],
        "wall_s": round(time.time() - t0, 1)}
    json.dump(receipt, open(os.path.join(out_dir, "train_receipt.json"), "w"),
              indent=1, allow_nan=False)
    print("RECEIPT", json.dumps(receipt))
    print("DONE")


if __name__ == "__main__":
    main()
