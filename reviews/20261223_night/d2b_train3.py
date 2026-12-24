"""D2B trainer v3: cached projected features + encoder-topk fine-tuning.

Cache point: feature_projection output (pre-encoder), extracted once
under no_grad/eval. Training graph: encoder (pos-conv + layers) ->
dropout -> lm_head, computed manually on cached features. Trainable:
lm_head (+dropout) at --lr, last --train-topk encoder layers at
0.1x lr; everything else frozen. v2 (head-only on final features,
best VAL PER 0.367) missed Neon's <=0.25-0.30 gate, triggering this
unfreeze arm. Equivalence (augmentation off, eval mode) vs the native
Wav2Vec2ForCTC loss is asserted by --selftest before any run.
LayerDrop (config 0.1) stays active in train mode, as upstream FT.

usage (worker GPU):
  python3 d2b_train3.py <manifest> <inventory> <backbone_dir> <out_dir>
      <stit_src> [--epochs N] [--lr F] [--batch N] [--seed S]
      [--train-topk K] [--max-rows N] [--selftest]
Fail-closed inherited: OOV abort, empty-set abort, atomic checkpoint
+ reload smoke, strict-JSON receipt.
"""
import hashlib
import json
import math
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
import torch.nn.functional as F  # noqa: E402
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def time_mask_flags(T, rng, prob=0.05, span=10):
    """Pure: list[bool] length T with ~prob fraction masked in spans."""
    flags = [False] * T
    if T == 0 or prob <= 0:
        return flags
    n_spans = max(1, int(round(prob * T / span)))
    for _ in range(n_spans):
        s = rng.randrange(max(T - span + 1, 1))
        for i in range(s, min(T, s + span)):
            flags[i] = True
    return flags


def load_rows(rows, vocab, stit_src):
    """Metadata only (path + ids): raw audio is streamed during extraction
    (kernel OOM twice with all audio + features resident)."""
    sys.path.insert(0, stit_src)
    from stit.ctc_tail import expected_phones
    out = []
    oov = []
    for r in rows:
        phones = [p for w in r["ipa"].split() for p in expected_phones(w)]
        try:
            ids = encode_phones(phones, vocab)
        except KeyError as exc:
            oov.append((r["filename"], str(exc)))
            continue
        out.append({"filename": r["filename"], "audio": r["audio"], "ids": ids})
    return out, oov


def read_x(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 16000, (path, sr)
    return x.mean(axis=1)


@torch.no_grad()
def _extract_batch_arrays(model, fx, xs, device):
    """Projected (pre-encoder) features for one batch of raw arrays.

    Manual feature_extractor + feature_projection under no_grad/eval --
    exactly the tensor Wav2Vec2Model feeds its encoder (masking is a
    train-mode-only step we replace with our own time-mask)."""
    model.eval()
    w2v = model.wav2vec2
    maxlen = max(len(x) for x in xs)
    iv = torch.zeros(len(xs), maxlen)
    am = torch.zeros(len(xs), maxlen, dtype=torch.long)
    for j, x in enumerate(xs):
        inp = fx(x, sampling_rate=16000, return_tensors="pt").input_values[0]
        clean = torch.zeros(maxlen)
        clean[:len(inp)] = inp
        iv[j] = clean
        am[j, :len(inp)] = 1
    ext = w2v.feature_extractor(iv.to(device))
    proj = w2v.feature_projection(ext.transpose(1, 2))
    if isinstance(proj, tuple):  # transformers 4.56 returns (hidden, ...)
        proj = proj[0]
    lens = model._get_feat_extract_output_lengths(am.sum(dim=1).cpu()).tolist()
    h = proj.cpu()
    # float32 cache: float16 rounding amplified by trained-head weights
    # broke equivalence (rel 1.53 with init head vs 5e-3 random head).
    return [h[j, :int(lens[j])].numpy() for j in range(len(xs))]


@torch.no_grad()
def extract_to_disk(model, fx, items, device, cache_dir, batch=1):
    """Streamed per-row extraction (batch=1) to .npy files, bounded RAM.

    Batch=1 is deliberate (equivalence finding): padded-batch extraction
    lets conv/pos-conv edge effects from projection-of-zero pad frames
    leak into valid-edge features -- invisible with a random head
    (rel 5e-3) but rel 1.53 with a trained head. Single-row extraction
    matches single-stream serving exactly at both edges."""
    os.makedirs(cache_dir, exist_ok=True)
    paths = [None] * len(items)
    for i, it in enumerate(items):
        if i and i % 200 == 0:
            print(f"  extract {i}/{len(items)}", flush=True)
            torch.cuda.empty_cache()
        arr = _extract_batch_arrays(model, fx, [read_x(it["audio"])], device)[0]
        p = os.path.join(cache_dir, f"feat_{i:05d}.npy")
        np.save(p, arr)
        paths[i] = p
    torch.cuda.empty_cache()
    return paths


def load_feats(paths, idxs):
    return [np.load(paths[i]) for i in idxs]


def collate_feats(feats, ids_list, idxs, rng=None, augment=False):
    rows = load_feats(feats, idxs) if isinstance(feats[idxs[0]], str) \
        else [feats[i] for i in idxs]
    maxlen = max(r.shape[0] for r in rows)
    D = rows[0].shape[1]
    x = torch.zeros(len(rows), maxlen, D)
    lens = []
    for j, r in enumerate(rows):
        t = torch.from_numpy(r.astype("float32"))
        if augment and rng is not None:
            flags = time_mask_flags(t.shape[0], rng)
            for k, f in enumerate(flags):
                if f:
                    t[k] = 0
        x[j, :t.shape[0]] = t
        lens.append(t.shape[0])
    targets = [ids_list[i] for i in idxs]
    tlens = [len(t) for t in targets]
    return x, lens, targets, tlens


def logits_from_feats(model, x, lens, device):
    """Encoder (pos-conv+layers) -> dropout -> lm_head on padded [B,T,D]
    projected features. Attention mask derived from per-row lengths."""
    B, Tmax = x.shape[0], x.shape[1]
    am = (torch.arange(Tmax, device=device).unsqueeze(0)
          < torch.tensor(lens, device=device).unsqueeze(1)).long()
    enc = model.wav2vec2.encoder(x.to(device), attention_mask=am).last_hidden_state
    return model.lm_head(model.dropout(enc))  # [B,T,C]


def head_loss(model, x, lens, targets, tlens, device):
    """CTC loss via the manual encoder path on [B,T,D] projected features."""
    logits = logits_from_feats(model, x, lens, device)
    logp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # [T,B,C]
    tgt = torch.cat([torch.tensor(t, dtype=torch.long) for t in targets]).to(device)
    # reduction='sum' / batch: matches Wav2Vec2ForCTC native CTC loss
    # semantics (per-row nll sum, batch-mean). Verified by --selftest:
    # torch 'mean' would divide by summed target lengths (token-mean).
    return F.ctc_loss(logp, tgt, torch.tensor(lens, device=device),
                      torch.tensor(tlens, device=device), blank=0,
                      reduction="sum") / x.shape[0]


@torch.no_grad()
def eval_per_feats(model, feats, ids_list, device, batch=64):
    model.eval()
    pers = []
    idxs = list(range(len(feats)))
    for s0 in range(0, len(idxs), batch):
        sub = idxs[s0:s0 + batch]
        x, lens, targets, _tl = collate_feats(feats, ids_list, sub)
        logits = logits_from_feats(model, x, lens, device)
        hyp = logits.argmax(dim=-1).cpu().numpy()
        for j, ref in enumerate(targets):
            pers.append(phone_error_rate(ref, collapse_greedy(
                [int(t) for t in hyp[j, :lens[j]]])))
    assert pers, "eval on empty set"
    return float(np.mean(pers))


def save_checkpoint_atomic(model, fx, vocab, out_dir):
    tmp = out_dir.rstrip("/") + f".tmp{os.getpid()}"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    fx.save_pretrained(tmp)
    json.dump(vocab, open(os.path.join(tmp, "vocab.json"), "w"), ensure_ascii=False)
    assert os.path.exists(os.path.join(tmp, "preprocessor_config.json"))
    if os.path.exists(out_dir):
        old = out_dir + f".old{os.getpid()}.{int(time.time())}"
        if os.path.exists(old):
            shutil.rmtree(old)
        os.rename(out_dir, old)
    os.rename(tmp, out_dir)


def build_model(backbone_dir, vocab, device):
    fx = Wav2Vec2FeatureExtractor.from_pretrained(backbone_dir)
    cfg = Wav2Vec2Config.from_pretrained(backbone_dir)
    cfg.vocab_size = len(vocab)
    cfg.pad_token_id = 0
    cfg.hidden_dropout = 0.1
    cfg.activation_dropout = 0.1
    cfg.mask_time_prob = 0.0  # v2 masks cached features explicitly instead
    model = Wav2Vec2ForCTC.from_pretrained(backbone_dir, config=cfg)
    assert model.config.vocab_size == len(vocab)
    assert model.config.pad_token_id == 0
    for p in model.wav2vec2.parameters():
        p.requires_grad = False
    model.to(device)
    return model, fx


def equivalence_selftest(model, fx, items, device):
    """Per-row batch=1: native CTC loss (eval, no augmentation) vs manual
    encoder-path loss on single-row-extracted features must agree.
    (Padded-batch extraction diverges at conv edges with trained heads;
    per-row is the serving-aligned comparison.)"""
    model.eval()
    sub = items[:4]
    rels = []
    nat_sum = cad_sum = 0.0
    for r in sub:
        x = read_x(r["audio"])
        inp = fx(x, sampling_rate=16000, return_tensors="pt").input_values[0]
        iv = inp.unsqueeze(0)
        am = torch.ones(1, len(inp), dtype=torch.long)
        labels = torch.tensor([r["ids"]], dtype=torch.long)
        with torch.no_grad():
            native = float(model(input_values=iv.to(device),
                                 attention_mask=am.to(device),
                                 labels=labels.to(device)).loss)
            feats = _extract_batch_arrays(model, fx, [x], device)
            xc, lens, targets, tlens = collate_feats(feats, [r["ids"]], [0])
            cached = float(head_loss(model, xc, lens, targets, tlens, device))
        rel = abs(native - cached) / max(abs(native), 1e-9)
        rels.append(rel)
        nat_sum += native
        cad_sum += cached
        print(f"EQUIV-ROW native={native:.4f} cached={cached:.4f} rel={rel:.2e}", flush=True)
    max_rel = max(rels) if rels else float("inf")
    print(f"EQUIV-SUM native={nat_sum:.4f} cached={cad_sum:.4f} max_rel={max_rel:.2e}", flush=True)
    assert max_rel < 1e-3, "per-row cached-feature loss diverges from native CTC loss"
    return {"native": nat_sum, "cached": cad_sum, "rel": max_rel}


def main():
    manifest_path, inv_path, backbone_dir, out_dir, stit_src = sys.argv[1:6]
    args = sys.argv[6:]
    opt = {"epochs": 30, "lr": 3e-3, "batch": 32, "seed": 11, "max_rows": 0,
           "val_n": 0, "selftest": 0, "train_topk": 4, "init_head_from": ""}
    for i, a in enumerate(args):
        if a.startswith("--"):
            v = args[i + 1]
            key = a[2:].replace("-", "_")
            if key == "init_head_from":
                opt[key] = v
            else:
                opt[key] = int(v) if v.lstrip("-").isdigit() else float(v)
    torch.manual_seed(opt["seed"])
    random.seed(opt["seed"])
    np.random.seed(opt["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "GPU required"

    rows = [json.loads(l) for l in open(manifest_path)]
    train_rows = [r for r in rows if r["split"] == "TRAIN_CTC"]
    val_rows = [r for r in rows if r["split"] == "VAL_CTC"]
    if opt["val_n"] > 0:
        val_rows = val_rows[:opt["val_n"]]
    if opt["max_rows"]:
        train_rows = train_rows[:opt["max_rows"]]
    inventory = json.load(open(inv_path))["phones"]
    vocab = build_vocab(inventory)
    model, fx = build_model(backbone_dir, vocab, device)
    if opt["init_head_from"]:
        from safetensors.torch import load_file
        sd_path = os.path.join(opt["init_head_from"], "model.safetensors")
        sd = load_file(sd_path)
        assert "lm_head.weight" in sd and "lm_head.bias" in sd, list(sd)[:5]
        with torch.no_grad():
            model.lm_head.weight.copy_(sd["lm_head.weight"].to(device))
            model.lm_head.bias.copy_(sd["lm_head.bias"].to(device))
        print(f"init head from {sd_path} sha256={sha256_file(sd_path)[:16]}", flush=True)
    print(f"vocab={len(vocab)} train_rows={len(train_rows)} val_rows={len(val_rows)}", flush=True)

    train_items, oov_tr = load_rows(train_rows, vocab, stit_src)
    val_items, oov_va = load_rows(val_rows, vocab, stit_src)
    assert not oov_tr and not oov_va, f"OOV rows: train={oov_tr[:3]} val={oov_va[:3]}"
    assert train_items and val_items, "empty encoded set"

    if opt["selftest"]:
        eq = equivalence_selftest(model, fx, train_items, device)
        os.makedirs(out_dir, exist_ok=True)
        json.dump({"status": "SELFTEST_PASS", "equivalence": eq,
                   "manifest_sha256": sha256_file(manifest_path)},
                  open(os.path.join(out_dir, "selftest_receipt.json"), "w"), indent=1)
        print("SELFTEST_PASS", json.dumps(eq))
        print("DONE")
        return

    t0 = time.time()
    eq = equivalence_selftest(model, fx, train_items[:8], device)
    print("EQUIV_OK", json.dumps(eq), flush=True)
    print("extracting train features (disk-streamed)...", flush=True)
    train_feats = extract_to_disk(model, fx, train_items, device,
                                  out_dir.rstrip("/") + "_feats_train")
    print(f"train feats done t={time.time()-t0:.0f}s; extracting val...", flush=True)
    val_feats = extract_to_disk(model, fx, val_items, device,
                                out_dir.rstrip("/") + "_feats_val")
    train_ids = [r["ids"] for r in train_items]
    val_ids = [r["ids"] for r in val_items]
    print(f"features done t={time.time()-t0:.0f}s", flush=True)

    # Unfreeze top-K encoder layers at 0.1x lr (Neon follow-up arm);
    # build_model froze the whole backbone.
    topk = opt["train_topk"]
    enc_layers = model.wav2vec2.encoder.layers
    assert 0 <= topk <= len(enc_layers), f"train_topk={topk} out of range"
    topk_params = []
    for layer in enc_layers[len(enc_layers) - topk:] if topk else []:
        for p in layer.parameters():
            p.requires_grad = True
            topk_params.append(p)
    head_params = list(model.dropout.parameters()) + list(model.lm_head.parameters())
    groups = [{"params": head_params, "lr": opt["lr"]}]
    if topk_params:
        groups.append({"params": topk_params, "lr": opt["lr"] * 0.1})
    optim = torch.optim.AdamW(groups, weight_decay=0.01)
    params = head_params + topk_params
    print(f"trainable: head={sum(p.numel() for p in head_params)} topk={topk} ({sum(p.numel() for p in topk_params)} params)", flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=opt["epochs"], eta_min=opt["lr"] * 0.1)
    rng = random.Random(opt["seed"])
    best_per, best_ep = float("inf"), -1
    idxs_all = list(range(len(train_feats)))
    for ep in range(opt["epochs"]):
        model.train()  # dropout active on head path; backbone unused here
        rng.shuffle(idxs_all)
        tot, nb = 0.0, 0
        for s0 in range(0, len(idxs_all), opt["batch"]):
            sub = idxs_all[s0:s0 + opt["batch"]]
            x, lens, targets, tlens = collate_feats(
                train_feats, train_ids, sub, rng=rng, augment=True)
            loss = head_loss(model, x, lens, targets, tlens, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss epoch {ep}")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optim.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        per = eval_per_feats(model, val_feats, val_ids, device)
        print(f"epoch {ep}: loss={tot/max(nb,1):.3f} valPER={per:.4f} t={time.time()-t0:.0f}s", flush=True)
        if per < best_per:
            best_per, best_ep = per, ep
            save_checkpoint_atomic(model, fx, vocab, out_dir)
    assert best_ep >= 0, "no checkpoint saved"

    from transformers import Wav2Vec2FeatureExtractor as _FX, Wav2Vec2ForCTC as _M
    m2 = _M.from_pretrained(out_dir)
    _FX.from_pretrained(out_dir)
    v2 = json.load(open(os.path.join(out_dir, "vocab.json")))
    assert m2.config.pad_token_id == 0 and m2.config.vocab_size == len(vocab) and v2 == vocab
    del m2
    trained_ids = set()
    for ids in train_ids:
        trained_ids.update(ids)
    untrained = sorted(p for p, i in vocab.items() if p != "<pad>" and i not in trained_ids)
    bb_weights = next((c for c in ("model.safetensors", "pytorch_model.bin")
                       if os.path.exists(os.path.join(backbone_dir, c))), None)
    ckpt_files = {c: sha256_file(os.path.join(out_dir, c))
                  for c in ("config.json", "model.safetensors", "pytorch_model.bin")
                  if os.path.exists(os.path.join(out_dir, c))}
    import transformers as _tf
    receipt = {
        "trainer": "d2b_train3 cached-projection + encoder-topk v3",
        "train_topk": topk,
        "init_head_from": opt["init_head_from"] or None,
        "cache_point": "feature_projection output (pre-encoder)",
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
        "equivalence_selftest": eq,
        "stit_src": stit_src,
        "torch_version": torch.__version__,
        "transformers_version": _tf.__version__,
        "reload_smoke": {"pad_token_id": 0, "vocab_size": len(vocab), "vocab_roundtrip": True},
        "epochs_run": opt["epochs"], "best_epoch": best_ep, "best_val_per": best_per,
        "train_rows": len(train_items), "val_rows": len(val_items),
        "seed": opt["seed"], "lr": opt["lr"], "batch": opt["batch"],
        "augmentation": "time-mask prob=0.05 span=10 on cached features + dropout 0.1",
        "wall_s": round(time.time() - t0, 1)}
    json.dump(receipt, open(os.path.join(out_dir, "train_receipt.json"), "w"),
              indent=1, allow_nan=False)
    print("RECEIPT", json.dumps(receipt))
    print("DONE")


if __name__ == "__main__":
    main()
