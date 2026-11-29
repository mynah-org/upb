#!/usr/bin/env python3
"""Held-out context composition probe for the compact acoustic lab.

Train excludes every row whose target a/a: follows h. Test contains only rows
whose target occurrences follow h. The target is a latent reconstruction
diagnostic; generated WAVs are retained but are not phonetic promotion.
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import soundfile as sf
import torch
from torch import nn

from speaker_2x2_lab import DATA, MODEL, ROOT, SR, FPS, audio, batch_feature, decode, evaluate, timeline
from pocket_tts import TTSModel

OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "artifacts/context_holdout_lab")))


def follows_h(row):
    return any(p["xsampa"] in ("a", "a:") and i > 0 and row["phones"][i - 1]["xsampa"] == "h" for i, p in enumerate(row["phones"]))


def context_timeline(row, base_to_id, atomic_to_id, frames):
    f = timeline(row, base_to_id, atomic_to_id, frames)
    prev = torch.zeros(frames, dtype=torch.long)
    nxt = torch.zeros(frames, dtype=torch.long)
    spans = []
    for phone in row["phones"]:
        lo = max(0, int(float(phone["start_s"]) * FPS))
        hi = min(frames, max(lo + 1, int(float(phone["end_s"]) * FPS + 0.999)))
        spans.append((lo, hi, base_to_id.get(phone["xsampa"].rstrip(":"), 1)))
    for i, (lo, hi, _) in enumerate(spans):
        prev[lo:hi] = spans[i - 1][2] if i else 1
        nxt[lo:hi] = spans[i + 1][2] if i + 1 < len(spans) else 1
    f["prev"], f["next"] = prev, nxt
    return f


def pack(row, mimi, base_to_id, atomic_to_id, speaker_to_id, context):
    with torch.no_grad():
        path = str(row["audio"]).replace("/root/upb-remote", str(ROOT))
        lat = mimi.encode_to_latent(audio(path)[None].cuda()).float()[0].cpu()
    feat = context_timeline(row, base_to_id, atomic_to_id, lat.shape[0]) if context else timeline(row, base_to_id, atomic_to_id, lat.shape[0])
    feat["speaker"] = torch.tensor(speaker_to_id[row["speaker"]], dtype=torch.long)
    return {"lat": lat, "feat": feat, "row": row}


class ContextNet(nn.Module):
    def __init__(self, n_ids):
        super().__init__()
        self.base = nn.Embedding(n_ids, 64)
        self.neighbor = nn.Embedding(n_ids, 32)
        self.speaker = nn.Embedding(2, 16)
        self.gru = nn.GRU(64 + 32 + 32 + 8 + 4 + 16, 256, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32))

    def forward(self, f):
        q = torch.cat([f["quantity"][..., None], f["progress"][..., None], f["duration"][..., None], f["target"][..., None]], -1)
        q = torch.cat([q, f["quantity"][..., None].repeat_interleave(8, -1)], -1)
        s = self.speaker(f["speaker"])[:, None, :].expand(-1, f["base"].shape[1], -1)
        x = torch.cat([self.base(f["base"]), self.neighbor(f["prev"]), self.neighbor(f["next"]), q, s], -1)
        out, _ = self.gru(x)
        return self.head(out)


class FactorizedSpeakerNet(nn.Module):
    def __init__(self, n_ids):
        super().__init__()
        self.base = nn.Embedding(n_ids, 64)
        self.speaker = nn.Embedding(2, 16)
        self.gru = nn.GRU(64 + 8 + 4 + 16, 256, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32))

    def forward(self, f):
        q = torch.cat([f["quantity"][..., None], f["progress"][..., None], f["duration"][..., None], f["target"][..., None]], -1)
        q = torch.cat([q, f["quantity"][..., None].repeat_interleave(8, -1)], -1)
        s = self.speaker(f["speaker"])[:, None, :].expand(-1, f["base"].shape[1], -1)
        out, _ = self.gru(torch.cat([self.base(f["base"]), q, s], -1))
        return self.head(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (DATA / "metadata_fullphones.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["speaker"] in {"beja1238_AA", "beja1238_ZH"}]
    test_rows = [r for r in rows if follows_h(r) and all((p["xsampa"] not in ("a", "a:") or (i > 0 and r["phones"][i - 1]["xsampa"] == "h")) for i, p in enumerate(r["phones"]))]
    train_rows = [r for r in rows if not follows_h(r)]
    atomic_symbols = sorted({p["xsampa"] for r in train_rows + test_rows for p in r["phones"]})
    base_symbols = sorted({p["xsampa"].rstrip(":") for r in train_rows + test_rows for p in r["phones"]})
    atomic_to_id = {s: i + 2 for i, s in enumerate(atomic_symbols)}; base_to_id = {s: i + 2 for i, s in enumerate(base_symbols)}
    speaker_to_id = {s: i for i, s in enumerate(sorted({r["speaker"] for r in rows}))}
    os.chdir(MODEL); device = torch.device("cuda")
    loader = TTSModel.load_model(config="model.yaml").to(device).eval(); mimi = loader.mimi.eval()
    mean, std = loader.flow_lm.emb_mean.detach().cpu(), loader.flow_lm.emb_std.detach().cpu()
    results = {"status": "COMPLETE", "train_rows": len(train_rows), "test_rows": len(test_rows), "heldout_context": "previous phone h before target a/a:", "models": {}}
    for name, net in (("factorized", FactorizedSpeakerNet(len(base_to_id) + 2)), ("factorized_context", ContextNet(len(base_to_id) + 2))):
        context = name.endswith("context")
        train = [pack(r, mimi, base_to_id, atomic_to_id, speaker_to_id, context) for r in train_rows]
        test = [pack(r, mimi, base_to_id, atomic_to_id, speaker_to_id, context) for r in test_rows]
        for item in train + test: item["lat"] = (item["lat"] - mean) / std
        net = net.to(device); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4); logs=[]; started=time.time()
        for step in range(1, 1501):
            item = train[(step * 37) % len(train)]; pred = net(batch_feature(item, "feat", device))[0]; truth=item["lat"].to(device); err=(pred-truth).pow(2).mean(-1); w=1+7*item["feat"]["target"].to(device); loss=(err*w).sum()/w.sum(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step in (1,100,500,1000,1500): logs.append({"step":step,"loss":float(loss.detach())})
        tr=evaluate(net,train,device); te=evaluate(net,test,device); ck=OUT/f"{name}_1500.safetensors"; safetensors.torch.save_file(net.state_dict(),str(ck))
        fake={"phones":[{"xsampa":"h","start_s":0,"end_s":0.36},{"xsampa":"a:","start_s":0.36,"end_s":1.08},{"xsampa":"h","start_s":1.08,"end_s":1.44}],"speaker":"beja1238_AA"}
        feat=context_timeline(fake,base_to_id,atomic_to_id,18) if context else timeline(fake,base_to_id,atomic_to_id,18)
        feat["speaker"] = torch.tensor(0)
        with torch.no_grad():
            pred = net({k: v[None].to(device) for k, v in feat.items()})
            wave = decode(mimi, pred * std.to(device)[None, None, :] + mean.to(device)[None, None, :])
        sf.write(OUT / f"{name}_heldout.wav", wave, SR, subtype="PCM_16")
        results["models"][name]={"parameters":sum(p.numel() for p in net.parameters()),"train":tr,"test":te,"steps":1500,"elapsed_s":time.time()-started,"logs":logs,"checkpoint":str(ck),"sha256":hashlib.sha256(ck.read_bytes()).hexdigest()}
    results["interpretation"]="Held-out context latent laboratory; lower test MSE would support contextual representation learning, not automatically phonetic improvement or Pocket free-running control."
    (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n"); print(json.dumps(results,indent=2))


if __name__ == "__main__": main()
