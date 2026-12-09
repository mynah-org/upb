#!/usr/bin/env python3
"""UPB-native joint training with a training-only SSL alignment term (hypothesis, never tested before 2026-12-09).

Recovered proposal ("sub-frame phonetic grounding"): the flow loss supervises 12.5 Hz codec latents, where most of
the variance is voice and channel; phonetic events are shorter than a frame. During training only, the hidden
state of a middle backbone layer at each audio position is asked to predict, through one linear map, the four
20 ms frames of a multilingual phonetic SSL teacher that fall inside the latent frame being predicted. The map
and the teacher are not part of inference; the evaluator reads the checkpoint unchanged (the map is stored
under `repa_proj.*`, outside `flow_lm.*`).

The earlier negative on articulatory auxiliary targets rejected a 25 Hz teacher with missing channels, not this.

This file does not modify `train.py` (source-locked for the running waves): it wraps three of its functions and
then calls its `main`:

  cache_audio_rows  also computes the teacher targets from the SAME trimmed waveform the latents come from;
  collate           also batches the targets;
  native_loss       the same loss, plus `--repa-weight` x (1 - cosine) on rows whose text was kept.

Controls built in:
  --repa-shuffle    targets are permuted in time within each utterance (same teacher, same marginal
                    statistics, same extra parameters and gradient scale, no alignment). The effect of
                    alignment is REPA minus shuffled, not REPA minus the plain run.
  alignment gate    before training, a linear map from latent frame t to the pooled teacher target at
                    t + lag is fitted on held-in rows for lag -2 .. 2 latent frames; the run stops
                    (ALIGNMENT_FAILED) unless lag 0 explains at least 0.9 of the best lag's variance. A teacher
                    that is misaligned by construction would make every arm a shuffled arm.

Targets: teacher layer `--repa-layer` hidden states, per-utterance mean / variance normalised (reduces speaker
and channel content), projected on the first 64 principal components fitted once on training rows and saved in
the run directory (`repa_pca.pt`, reloaded on resume).
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import train as T  # noqa: E402

SUB, RANK = 4, 64          # teacher frames per latent frame, principal components kept
STATE: dict = {}


class ScaledLinear(torch.nn.Module):
    """Linear map whose output is multiplied by a constant: it sits in the backbone optimiser group (small
    learning rate) and the gain restores the step size a freshly initialised head needs."""

    def __init__(self, d_in: int, d_out: int, gain: float):
        super().__init__()
        self.lin = torch.nn.Linear(d_in, d_out)
        torch.nn.init.normal_(self.lin.weight, std=0.02 / gain)
        torch.nn.init.zeros_(self.lin.bias)
        self.gain = float(gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) * self.gain


def teacher_frames(wav24: torch.Tensor, convert_audio, device) -> torch.Tensor:
    """(frames, hidden) teacher states for one trimmed 24 kHz waveform, per-utterance normalised."""
    x = convert_audio(wav24, 24000, 16000, 1)[0]
    x = (x - x.mean()) / x.std().clamp_min(1e-5)
    with torch.no_grad():
        h = STATE["teacher"](x[None].to(device), output_hidden_states=True).hidden_states[STATE["layer"]][0].float()
    return ((h - h.mean(0)) / h.std(0).clamp_min(1e-5)).cpu()


def to_targets(h: torch.Tensor, n_latent: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher frames -> (n_latent, SUB, RANK) targets and their validity mask (frames past the audio are masked)."""
    y = (h - STATE["pca_mean"]) @ STATE["pca_basis"]
    full = torch.zeros(n_latent * SUB, RANK)
    ok = torch.zeros(n_latent * SUB, dtype=torch.bool)
    n = min(y.shape[0], n_latent * SUB)
    full[:n], ok[:n] = y[:n], True
    return full.view(n_latent, SUB, RANK), ok.view(n_latent, SUB)


def alignment_gate(items: list[dict]) -> dict:
    """R^2 of a ridge map latent(t) -> pooled target(t + lag), lag in latent frames."""
    out = {}
    for lag in (-2, -1, 0, 1, 2):
        xs, ys = [], []
        for it in items:
            lat, tgt, ok = it["latents"], it["repa"].mean(1), it["repa_ok"].all(1)
            n = lat.shape[0]
            a, b = max(0, -lag), min(n, n - lag)
            if b - a < 8:
                continue
            keep = ok[a + lag:b + lag]
            xs.append(lat[a:b][keep]); ys.append(tgt[a + lag:b + lag][keep])
        x, y = torch.cat(xs).double(), torch.cat(ys).double()
        x = torch.cat([(x - x.mean(0)) / x.std(0).clamp_min(1e-6), torch.ones(len(x), 1, dtype=torch.double)], 1)
        half = len(x) // 2                                   # fit on the first half, score on the second
        w = torch.linalg.solve(x[:half].T @ x[:half] + 1e-3 * torch.eye(x.shape[1], dtype=torch.double), x[:half].T @ y[:half])
        res = y[half:] - x[half:] @ w
        out[str(lag)] = float(1 - res.pow(2).sum() / (y[half:] - y[half:].mean(0)).pow(2).sum())
    best = max(out.values())
    return {"r2_by_lag": out, "best": best, "passed": bool(best > 0.02 and out["0"] >= 0.9 * best), "rows": len(items)}


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--repa-weight", type=float, default=0.2)
    ap.add_argument("--repa-layer", type=int, default=12, help="teacher layer")
    ap.add_argument("--repa-backbone-layer", type=int, default=12, help="backbone states after this many layers")
    ap.add_argument("--repa-teacher", type=Path, required=True)
    ap.add_argument("--repa-shuffle", action="store_true")
    ap.add_argument("--repa-pca-rows", type=int, default=300)
    mine, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    base = T.parse()
    out_dir, seed = Path(base.out), int(base.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    STATE.update(layer=mine.repa_layer, calls=0)
    (out_dir / "repa_config.json").write_text(json.dumps(
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(mine).items()}, "sub_frames": SUB, "rank": RANK,
         "source_sha256": T.sha256(Path(__file__))}, indent=1) + "\n")

    import train_cpe_distill as legacy
    original_cache, original_make, original_collate = legacy.cache_audio_rows, T.make_model, T.collate

    def make_model(model_dir, pocket_root, batch_size, device):
        model, mimi = original_make(model_dir, pocket_root, batch_size, device)
        model.repa_proj = ScaledLinear(model.flow_lm.dim, SUB * RANK, gain=base.lr_encoder / base.lr_backbone).to(device)
        STATE["captured"] = None
        STATE["proj_ids"] = {id(p) for p in model.repa_proj.parameters()}
        model.flow_lm.transformer.layers[mine.repa_backbone_layer - 1].register_forward_hook(
            lambda mod, inp, out: STATE.__setitem__("captured", out[0] if isinstance(out, tuple) else out))
        return model, mimi

    def cache_audio_rows(rows, mimi, tokenizer, convert_audio, device, max_s, prompt_s):
        import soundfile as sf
        from transformers import Wav2Vec2Model
        items, dropped = original_cache(rows, mimi=mimi, tokenizer=tokenizer, convert_audio=convert_audio, device=device,
                                        max_s=max_s, prompt_s=prompt_s)
        first = "pca_basis" not in STATE
        if "teacher" not in STATE:
            STATE["teacher"] = Wav2Vec2Model.from_pretrained(str(mine.repa_teacher)).to(device).eval()
        frames = []
        for it in items:
            x, sr = sf.read(str(it["audio"]), dtype="float32", always_2d=True)
            wav = legacy.trim_edges(convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1), 24000)
            frames.append(teacher_frames(wav, convert_audio, device))
        if first:                                             # first call = training rows: fit or reload the projection
            pca_file = out_dir / "repa_pca.pt"
            if pca_file.exists():
                saved = torch.load(pca_file)
                STATE["pca_mean"], STATE["pca_basis"] = saved["mean"], saved["basis"]
            else:
                g = torch.Generator().manual_seed(seed)
                pick = torch.randperm(len(frames), generator=g)[:mine.repa_pca_rows].tolist()
                stack = torch.cat([frames[i] for i in pick]).double()
                mean = stack.mean(0)
                cov = (stack - mean).T @ (stack - mean) / (len(stack) - 1)
                vals, vecs = torch.linalg.eigh(cov)
                STATE["pca_mean"], STATE["pca_basis"] = mean.float(), vecs[:, -RANK:].flip(1).float().contiguous()
                torch.save({"mean": STATE["pca_mean"], "basis": STATE["pca_basis"],
                            "explained": float(vals[-RANK:].sum() / vals.sum())}, pca_file)
        g = torch.Generator().manual_seed(seed + 7)
        for it, h in zip(items, frames):
            it["repa"], it["repa_ok"] = to_targets(h, int(it["latents"].shape[0]))
        if first:
            gate = alignment_gate(items[:400])
            (out_dir / "repa_alignment.json").write_text(json.dumps(gate, indent=1) + "\n")
            if not gate["passed"]:
                (out_dir / "results.json").write_text(json.dumps({"status": "ALIGNMENT_FAILED", "gate": gate}, indent=1) + "\n")
                raise SystemExit(f"alignment gate failed: {gate}")
        if mine.repa_shuffle:
            for it in items:
                perm = torch.randperm(it["repa"].shape[0], generator=g)
                it["repa"], it["repa_ok"] = it["repa"][perm], it["repa_ok"][perm]
        return items, dropped

    def collate(items, device):
        batch = original_collate(items, device)
        if "repa" in items[0]:
            t_max = batch["latents"].shape[1]
            tgt = torch.zeros(len(items), t_max, SUB, RANK)
            ok = torch.zeros(len(items), t_max, SUB, dtype=torch.bool)
            for i, it in enumerate(items):
                n = it["repa"].shape[0]
                tgt[i, :n], ok[i, :n] = it["repa"], it["repa_ok"]
            batch["repa"], batch["repa_ok"] = tgt.to(device), ok.to(device)
        return batch

    def native_loss(model, enc, batch, *, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1, force_null=False):
        # identical to train.native_loss up to `total`; the alignment term is added only when gradients are on
        fl = model.flow_lm
        normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
        B, Tn, _ = normalized.shape
        text_emb = enc(batch["pack"])
        if force_null:
            keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
        else:
            keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
            keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
        x, prefix = T.assemble(fl, normalized, text_emb, batch["pack"]["lengths"], batch["voice"], batch["voice_frames"],
                               keep_text, keep_voice)
        out = fl.out_norm(fl.transformer(x, model_state=None))
        if fl.z_proj is not None:
            out = fl.z_proj(out)
        idx = prefix[:, None] + torch.arange(Tn, device=out.device)[None, :]
        z = out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))
        mask = batch["mask"]
        shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
        is_eos = ~mask
        is_eos[:, 0] = False
        eos_logits = fl.out_eos(z).squeeze(-1)
        eos_loss = ((is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)) * shifted).sum() / shifted.sum().clamp_min(1)
        sel_z, target = z[mask].float(), normalized[mask].float()
        if fbm > 1:
            sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
        vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
        flow_loss = vec.mean()
        total = flow_loss + eos_weight * eos_loss
        m = {"total": float(total.detach()), "flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
             "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
        if torch.is_grad_enabled() and mine.repa_weight > 0 and "repa" in batch and not force_null:
            h = STATE["captured"]
            hz = h.gather(1, idx[:, :, None].expand(-1, -1, h.shape[-1])).float()
            pred = model.repa_proj(hz).view(B, Tn, SUB, RANK)
            ok = batch["repa_ok"] & mask[:, :, None] & keep_text.to(mask.device)[:, None, None]
            cos = F.cosine_similarity(pred, batch["repa"], dim=-1)
            repa = ((1 - cos) * ok).sum() / ok.sum().clamp_min(1)
            total = total + mine.repa_weight * repa
            STATE["calls"] += 1
            if STATE["calls"] % 50 == 0 or STATE["calls"] <= 5:
                with (out_dir / "repa_telemetry.jsonl").open("a") as f:
                    f.write(json.dumps({"call": STATE["calls"], "repa": float(repa.detach()), "flow": m["flow"],
                                        "positions": int(ok.sum()),
                                        "head_grad_norm_previous_step": STATE.get("proj_gn")}) + "\n")
        return total, m

    real_clip = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *args, **kw):
        """The alignment head sits in the backbone optimiser group, but its gradient (scaled by the head's gain)
        must not enter the backbone's clipping norm: with it, an aligned arm would clip the backbone harder than
        the matched baseline does. The head is clipped separately; the value returned (and logged by the
        trainer) is the backbone's own norm, comparable with a run without the head."""
        params = list(params)
        head = [p for p in params if id(p) in STATE.get("proj_ids", ())]
        if not head:
            return real_clip(params, max_norm, *args, **kw)
        STATE["proj_gn"] = float(real_clip(head, max_norm, *args, **kw))
        return real_clip([p for p in params if id(p) not in STATE["proj_ids"]], max_norm, *args, **kw)

    torch.nn.utils.clip_grad_norm_ = clip
    legacy.cache_audio_rows, T.make_model, T.collate, T.native_loss = cache_audio_rows, make_model, collate, native_loss
    rc = T.main()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
