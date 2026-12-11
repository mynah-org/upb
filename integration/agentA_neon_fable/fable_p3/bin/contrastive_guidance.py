#!/usr/bin/env python3
"""P3b - Contrastive phonetic guidance and relabelling, free-running, no training.

The serving sampler combines a conditioned and an unconditional branch:
    z = z_u + cfg * (z_c - z_u)
This script adds a third branch conditioned on the minimal-pair twin of the text (the same
sentence with one segment replaced) and pushes away from it:
    z = z_u + cfg * (z_c - z_u) + gamma * (z_c - z_twin)
Only the direction that separates the two phones is amplified.

Conditions per item (same seed, prompt and decoder settings)
  plain            gamma = 0                      the serving behaviour
  twin_g<gamma>    target-vs-twin guidance        the intervention
  control_g<max>   guidance against a twin that differs at an *unrelated* segment
                   (does any extra guidance term change the target? it should not)
  relabel:<name>   gamma = 0, the target segment written with another symbol
                   (does the capability exist under a different label?)

Sampler: full recomputation of the sequence at every frame through the same non-streaming forward
the trainer uses (transformer(x, model_state=None)); slow but free of KV-cache state. ``--parity N``
compares it with PhonemeBatchTTS.latents on N items at gamma = 0 and aborts on a mismatch.

Each record also stores trace[t] = |z_c - z_twin|^2 per generated frame and its window
concentration: where, in generated time, the model separates the two transcripts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from upb_iface import edits  # noqa: E402
from upb_iface.data import assign_prompts, file_sha256, read_manifest  # noqa: E402
from upb_iface.ipa import SegmentationConfig  # noqa: E402
from upb_iface.metrics import window_concentration  # noqa: E402
from upb_iface.vocab import ContractError  # noqa: E402


class Sampler:
    def __init__(self, tts):
        self.tts, self.fl = tts, tts.flow

    def prefix(self, ipa: str | None, voice: torch.Tensor | None) -> torch.Tensor:
        """[L, D]. ``ipa=None`` is the unconditional prefix of the serving sampler: bos_before_voice only."""
        fl = self.fl
        parts = [fl.bos_before_voice[0]]
        if ipa is not None:
            parts.append(F.linear(voice[None].to(fl.bos_emb.device, fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)[0])
            parts.append(fl.conditioner(self.tts.tokens(ipa)[None].to(fl.bos_emb.device))[0])
        return torch.cat(parts, dim=0)

    def z(self, prefix: torch.Tensor, history: list[torch.Tensor]) -> torch.Tensor:
        fl = self.fl
        audio = torch.stack([fl.bos_emb.view(-1)] + [h.to(fl.bos_emb.dtype) for h in history])  # [t + 1, C]
        x = torch.cat([prefix.to(fl.bos_emb.dtype), fl.input_linear(audio)], dim=0)[None]
        out = fl.out_norm(fl.transformer(x, model_state=None))
        if fl.z_proj is not None:
            out = fl.z_proj(out)
        return out[0, -1].float()

    @torch.no_grad()
    def generate(self, ipa: str, voice: torch.Tensor, seed: int, twin: str | None, gamma: float,
                 trace_against: str | None) -> dict:
        tts, fl = self.tts, self.fl
        p_c, p_u = self.prefix(ipa, voice), self.prefix(None, None)
        p_t = self.prefix(twin, voice) if twin is not None else None
        p_trace = self.prefix(trace_against, voice) if trace_against is not None and trace_against != twin else p_t
        use_cfg = tts.cfg != 1.0
        torch.manual_seed(seed)  # the serving sampler seeds the global generator and draws once per step
        history: list[torch.Tensor] = []
        trace: list[float] = []
        countdown, hit_max = -1, True
        for _ in range(tts.max_frames):
            z_c = self.z(p_c, history)
            z = z_c
            if use_cfg:
                z_u = self.z(p_u, history)
                z = z_u + tts.cfg * (z_c - z_u)
            z_t = self.z(p_t, history) if p_t is not None else None
            if z_t is not None and gamma:
                z = z + gamma * (z_c - z_t)
            if p_trace is not None:
                z_tr = z_t if p_trace is p_t else self.z(p_trace, history)
                trace.append(float((z_c - z_tr).square().mean()))
            noise = tts.temp ** 0.5 * torch.randn(1, fl.ldim, device=z.device, dtype=z.dtype)
            latent = tts._decode(partial(fl.flow_net, z[None]), noise, tts.n_steps)[0]
            if countdown < 0 and float(fl.out_eos(z[None]).squeeze()) > tts.eos_threshold:
                countdown = tts.eos_countdown
            if countdown > 0:
                countdown -= 1
            if countdown == 0:  # the frame on which the countdown expires is not kept
                hit_max = False
                break
            history.append(latent)
        return {"latents": history, "trace": trace, "hit_max_frames": hit_max}

    @torch.no_grad()
    def decode(self, history: list[torch.Tensor]) -> np.ndarray:
        from pocket_tts.modules.stateful_module import init_states
        tts, fl = self.tts, self.fl
        if not history:
            return np.zeros(0, np.float32)
        x = torch.stack(history)[None] * fl.emb_std + fl.emb_mean
        state = init_states(tts.mimi, 1, (len(history) + 2) * tts.ratio)
        audio = tts.mimi.decode_from_latent(x.to(fl.bos_emb.dtype), state)
        return np.asarray(audio.float().cpu().numpy()[0, 0, : len(history) * tts.samples_per_frame], np.float32)


def build_items(rows, contrast, cfg, max_items):
    """One item per utterance containing contrast['a']: the text, its twin, an unrelated-edit twin."""
    out = []
    ctrl_a, ctrl_b = contrast.get("control_a", "a"), contrast.get("control_b", "e")
    for row in rows:
        if contrast.get("languages") and row["language"] not in contrast["languages"]:
            continue
        occ = edits.occurrences(row["ipa"], cfg, contrast["a"])
        if not occ:
            continue
        pos = occ[len(occ) // 2]
        text = edits.canonical(row["ipa"], cfg)
        far = [p for p in edits.occurrences(row["ipa"], cfg, ctrl_a) if p[0] != pos[0]]  # another word
        item = {"id": f"{contrast['name']}__{row['filename']}", "filename": row["filename"], "language": row["language"],
                "speaker": str(row["speaker"]), "ipa": text, "twin": edits.substitute(row["ipa"], cfg, pos, contrast["b"]),
                "control_twin": edits.substitute(row["ipa"], cfg, far[0], ctrl_b) if far else None,
                "prompt_audio": row["prompt_audio"], "audio": row["audio"], "contrast": contrast["name"],
                "relabels": {name: edits.substitute(row["ipa"], cfg, pos, sym)
                             for name, sym in (contrast.get("relabels") or {}).items()}}
        idx = edits.phone_index(row["ipa"], cfg, pos)
        want, avoid = edits.base_phone(contrast["a"]), edits.base_phone(contrast["b"])
        if idx is not None and want and avoid and want != avoid:
            item["target"] = {"ref_index": idx, "want": want, "avoid": avoid}
        out.append(item)
        if len(out) >= max_items:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--contrasts", type=Path, required=True,
                    help='JSON list: {"name","a","b","languages":[..],"relabels":{"label":"symbol"},"control_a","control_b"}')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gamma", type=float, action="append")
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--max-items", type=int, default=16, help="per contrast")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--parity", type=int, default=2, help="items compared with the serving sampler (0 = skip, flagged)")
    ap.add_argument("--parity-tol", type=float, default=1e-3)
    ap.add_argument("--n-bins", type=int, required=True)
    ap.add_argument("--max-frames", type=int, default=250)
    for name in ("temp", "cfg", "eos_threshold"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=float)
    args = ap.parse_args()
    gammas, seeds = args.gamma or [0.5, 1.0, 2.0], args.seed or [11, 29]
    cfg = SegmentationConfig()

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving

    overrides = {k: getattr(args, k) for k in ("temp", "cfg", "eos_threshold") if getattr(args, k) is not None}
    tts = serving.PhonemeBatchTTS.load(args.model_dir, device="cuda", tokenizer=str(args.model_dir / "tokenizer.json"),
                                       n_bins=args.n_bins, max_frames=args.max_frames, **overrides)
    sampler = Sampler(tts)
    effective = {k: getattr(tts, k) for k in ("temp", "cfg", "eos_threshold", "eos_countdown", "n_steps", "max_frames",
                                              "voice_sec")}
    rows = read_manifest(args.manifest, 0, [tuple(x.split("=", 1)) for x in args.path_map])
    rows, _ = assign_prompts(rows, rows, 20261201)
    contrasts = json.loads(args.contrasts.read_text(encoding="utf-8"))
    items = [it for c in contrasts for it in build_items(rows, c, cfg, args.max_items)]
    if not items:
        raise ContractError("no utterance contains any contrast segment")

    parity = {"checked": 0, "status": "SKIPPED"}
    if args.parity:
        worst, same_len = 0.0, True
        for it in items[: args.parity]:
            voice = tts.voice_latents(str(it["prompt_audio"]))
            ref = tts.latents([(it["ipa"], voice)], seed=seeds[0])[0]
            mine = sampler.generate(it["ipa"], voice, seeds[0], None, 0.0, None)["latents"]
            same_len &= len(ref) == len(mine)
            n = min(len(ref), len(mine))
            if n:
                worst = max(worst, float((torch.stack(ref[:n]).float() - torch.stack(mine[:n]).float()).abs().max()))
        parity = {"checked": args.parity, "max_abs_latent_diff": worst, "same_length": same_len,
                  "status": "PASS" if same_len and worst <= args.parity_tol else "FAIL"}
        if parity["status"] == "FAIL":
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "parity_failure.json").write_text(json.dumps(parity, indent=2) + "\n")
            raise ContractError(f"sampler parity with the serving decoder failed: {parity}")

    import soundfile as sf
    wav_root = args.out / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)
    records = []
    for it in items:
        voice = tts.voice_latents(str(it["prompt_audio"]))
        plan = [("plain", it["ipa"], None, 0.0, it["twin"])]
        plan += [(f"twin_g{g:g}", it["ipa"], it["twin"], g, it["twin"]) for g in gammas]
        if it["control_twin"]:
            plan.append((f"control_g{max(gammas):g}", it["ipa"], it["control_twin"], max(gammas), it["twin"]))
        plan += [(f"relabel:{name}", text, None, 0.0, None) for name, text in it["relabels"].items()]
        for condition, text, twin, gamma, trace_against in plan:
            for seed in seeds:
                started = time.time()
                res = sampler.generate(text, voice, int(seed), twin, gamma, trace_against)
                wave = sampler.decode(res["latents"])
                rel = f"wav/{condition.replace(':', '-')}__{it['id']}__s{seed}.wav"
                sf.write(args.out / rel, wave, tts.sr)
                rec = {"condition": condition, "filename": it["id"], "source_row": it["filename"],
                       "language": it["language"], "speaker": it["speaker"], "contrast": it["contrast"],
                       # scoring reference: the phone sequence that should be heard is always that of the target text
                       "ipa": it["ipa"], "text_given": text, "twin": twin, "gamma": gamma, "seed": int(seed),
                       "file": rel, "frames": len(res["latents"]), "hit_max_frames": res["hit_max_frames"],
                       "duration_s": len(wave) / tts.sr, "elapsed_s": time.time() - started}
                if "target" in it:
                    rec["target"] = it["target"]
                if res["trace"]:
                    rec["trace"] = res["trace"]
                    rec["trace_locality"] = window_concentration(res["trace"], args.window)
                records.append(rec)
    refs = {it["filename"]: {"filename": it["filename"], "language": it["language"], "ipa": it["ipa"], "audio": it["audio"]}
            for it in items}
    out = {"status": "COMPLETE", "schema": "upb-contrastive-guidance/1", "effective_config": effective,
           "serving_defaults": dict(serving.DEFAULTS), "sampler": "full recomputation, non-streaming forward",
           "parity_with_serving_sampler": parity, "gammas": gammas, "seeds": seeds, "contrasts": contrasts,
           "base_model_sha256": file_sha256(args.model_dir / "model.safetensors"), "items": len(items),
           "references": list(refs.values()), "records": records}
    (args.out / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "items": len(items), "records": len(records), "parity": parity,
                      "effective_config": effective}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
