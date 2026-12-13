#!/usr/bin/env python3
"""Standalone inference for a UPB-native release (no research tree, no evaluator, no training code).

Needs: torch, numpy, soundfile, pyyaml, safetensors, `pocket-tts==4.0.1` (the upstream package), this repository's
`upbn` encoder package (three files: encoder.py, schema_v3.py, phonetics_v2.py) and two directories:
  RELEASE     model.safetensors ("model.flow_lm.*" backbone + "cpe.*" phonetic encoder, EMA weights),
              cpe_config.json, model.yaml (architecture, no paths)
  FOUNDATION  the Kyutai English 24-layer Pocket TTS files (`model.safetensors`, `tokenizer.json`) from
              `kyutai/pocket-tts`, languages/english_2026-09_24l: they give the Mimi codec. The backbone weights of
              the foundation are replaced by the release's.
Input is IPA (one string per utterance, words separated by spaces), a language code the model was trained with (or
None: the null language) and a reference recording for the voice (its first 5 s).

    tts = UPBTTS.load("releases/v0.2.0-preview.1", "english24l", device="cuda")
    wav, info = tts.synthesize("bwɔnˈdʒorno a tˈutti", language="it", voice=tts.voice("ref.wav"))

The sampling loop is the one of the reference evaluator (same prefix layout, guidance, noise draw and stop rule), so
a fixed seed gives the evaluator's audio; `python inference/upb_tts.py --help` for the command line."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

DEFAULTS = {"cfg": 2.0, "temp": 0.3, "eos_threshold": -1.0, "eos_countdown": 1, "max_frames": 240, "voice_sec": 5.0, "seed": 11}


class UPBTTS:
    def __init__(self, model, encoder, languages):
        self.model, self.flow, self.mimi, self.encoder, self.languages = model, model.flow_lm, model.mimi, encoder, list(languages)
        self.sr = int(model.config.mimi.sample_rate) if hasattr(model, "config") else 24000

    @classmethod
    def load(cls, release, foundation, device: str = "cuda", dtype: str = "float32"):
        import torch
        import yaml
        from pocket_tts import TTSModel
        from safetensors.torch import load_file
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from upbn.encoder import build_encoder
        release, foundation = Path(release), Path(foundation)
        if dtype not in ("float32", "bfloat16"):
            raise ValueError(f"dtype {dtype!r}: float32 (the validated precision) or bfloat16 (changes the generation)")
        weights = load_file(str(release / "model.safetensors"))
        flow_state = {k[len("model.flow_lm."):]: v for k, v in weights.items() if k.startswith("model.flow_lm.")}
        cpe_state = {k[len("cpe."):]: v for k, v in weights.items() if k.startswith("cpe.")}
        if not flow_state or not cpe_state:
            raise ValueError("model.safetensors holds no backbone or no encoder tensors")
        cfg = yaml.safe_load((release / "model.yaml").read_text())
        cfg["weights_path"] = str(foundation / "model.safetensors")
        cfg.pop("weights_path_without_voice_cloning", None)
        lt = cfg["flow_lm"]["lookup_table"]
        lt["tokenizer_path"], lt["tokenizer"] = str(foundation / "tokenizer.json"), "tokenizers"
        lt["n_bins"] = int(flow_state["conditioner.embed.weight"].shape[0]) - 1
        cfg["capitalize_first_letter"] = False
        with tempfile.TemporaryDirectory(prefix="upb_tts_") as d:      # the configuration file is only needed while loading
            tmp = Path(d) / "model.yaml"
            tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
            model = TTSModel.load_model(config=str(tmp))
        model.flow_lm.load_state_dict(flow_state, strict=True)          # every backbone tensor comes from the release
        encoder = build_encoder(json.loads((release / "cpe_config.json").read_text()), cpe_state)
        dev = torch.device(device)
        model.to(dev).eval(); encoder.to(dev).eval()
        if dtype != "float32":                                           # optional deployment precision (backbone only; codec and encoder stay float32)
            model.flow_lm.to(getattr(torch, dtype))
        if not getattr(model.flow_lm, "insert_bos_before_voice", False):
            raise ValueError("this release needs a 24-layer Pocket TTS configuration (insert_bos_before_voice)")
        return cls(model, encoder, encoder.cfg.languages)

    def voice(self, path, seconds: float = DEFAULTS["voice_sec"]):
        """Mimi latents of the first `seconds` of a reference recording."""
        import soundfile as sf
        import torch
        from pocket_tts.data.audio_utils import convert_audio
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(x.T.copy()).mean(0, keepdim=True)
        wav = convert_audio(wav, sr, self.sr, 1)[..., : int(seconds * self.sr)]
        with torch.no_grad():
            return self.mimi.encode_to_latent(wav[None].to(self.flow.bos_emb.device).float())[0]

    def synthesize(self, ipa: str, voice, language: str | None = None, *, cfg: float = DEFAULTS["cfg"], temp: float = DEFAULTS["temp"],
                   seed: int | None = DEFAULTS["seed"], max_frames: int = DEFAULTS["max_frames"], eos_threshold: float = DEFAULTS["eos_threshold"],
                   eos_countdown: int = DEFAULTS["eos_countdown"], n_steps: int = 1):
        """-> (float32 waveform at self.sr, info). `language` must be one of self.languages or None (null language)."""
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states
        if eos_countdown < 0 or max_frames < 1:
            raise ValueError("eos_countdown must be >= 0 (0 and 1 both stop at the first frame over the threshold, as the reference evaluator does) and max_frames >= 1")
        if language is not None and language not in self.languages:
            raise ValueError(f"language {language!r} is not one of {self.languages}; pass None for the null language")
        fl, mimi = self.flow, self.mimi
        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode, "pointwise": F.pointwise_decode}[fl.flow_type]
        dev, dtype = fl.bos_emb.device, fl.bos_emb.dtype
        if seed is not None:
            torch.manual_seed(int(seed))
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
        t0 = time.perf_counter(); first_at = None
        with torch.no_grad():
            emb, lens = self.encoder.encode_texts([ipa], languages=[language])
            n_seg = int(lens[0])
            t_emb = emb[0, :n_seg].to(dev, dtype)
            v_emb = Fn.linear(voice[None].to(dev, fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)[0]
            row_cond = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)
            use_cfg = cfg != 1.0
            rows = [row_cond, fl.bos_before_voice[0]] if use_cfg else [row_cond]
            width = max(r.shape[0] for r in rows)
            R = len(rows)
            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r
            state = init_states(fl, R, width + max_frames + 2)
            pad_t = torch.tensor([width - r.shape[0] for r in rows], device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)
            x_lat = fl.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            first, countdown, kept, ended = True, -1, [], False
            for _ in range(max_frames):
                inp = fl.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                out = fl.out_norm(fl.transformer(inp, state))
                if fl.z_proj is not None:
                    out = fl.z_proj(out)
                increment_steps(fl, state, increment=inp.shape[1])
                z_all = out[:, -1].float()
                z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                noise = (temp ** 0.5) * torch.randn(1, fl.ldim, device=dev, dtype=z.dtype)
                if dtype != z.dtype:                             # reduced-precision backbone: guidance in float32, heads in the backbone's type
                    z, noise = z.to(dtype), noise.to(dtype)
                latent = decode(partial(fl.flow_net, z), noise, n_steps)
                eos_val = float(fl.out_eos(z).squeeze().item())
                if eos_val > eos_threshold and countdown < 0:
                    countdown = int(eos_countdown)
                if countdown > 0:
                    countdown -= 1
                if countdown == 0:
                    ended = True
                    break
                if first_at is None:
                    first_at = time.perf_counter() - t0
                kept.append(latent[0].detach().cpu())
                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
            t_lm = time.perf_counter() - t0
            if kept:
                lat = torch.stack(kept, dim=0).float() * fl.emb_std.detach().float().cpu() + fl.emb_mean.detach().float().cpu()
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                mstate = init_states(mimi, 1, (lat.shape[0] + 2) * ratio)
                audio = mimi.decode_from_latent(lat[None].to(dev, next(mimi.parameters()).dtype), mstate)
                wav = audio[0, 0].detach().float().cpu().numpy().copy()
            else:
                wav = np.zeros(0, dtype=np.float32)
        total = time.perf_counter() - t0
        dur = len(wav) / self.sr
        return wav, {"frames": len(kept), "segments": n_seg, "stopped_by_eos": ended, "hit_max_frames": not ended, "duration_s": dur,
                     "seconds_total": total, "seconds_backbone": t_lm, "seconds_to_first_frame": first_at,
                     "real_time_factor": (total / dur) if dur else None}


def trim_end(wav, sr: int, keep_s: float = 0.3, below_peak_db: float = 40.0, window_s: float = 0.02):
    """Cut the non-speech after the last audible window, keeping `keep_s` of it. OPTIONAL post-processing (off by
    default: the release's measurements are of the untrimmed output). A window is audible when its RMS is within
    `below_peak_db` of the loudest window. Audio with no audible window is returned unchanged."""
    import numpy as np
    wav = np.asarray(wav); n = max(1, int(round(window_s * sr)))
    if len(wav) < n:
        return wav
    k = len(wav) // n
    rms = np.sqrt((wav[:k * n].astype(np.float64).reshape(k, n) ** 2).mean(axis=1))
    peak = float(rms.max())
    if not np.isfinite(peak) or peak <= 0.0:
        return wav
    audible = np.nonzero(rms >= peak * 10.0 ** (-below_peak_db / 20.0))[0]
    end = (int(audible[-1]) + 1) * n + int(round(keep_s * sr))
    return wav[:min(len(wav), end)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", required=True); ap.add_argument("--foundation", required=True)
    ap.add_argument("--ipa", required=True); ap.add_argument("--language", default=None)
    ap.add_argument("--voice", required=True, help="reference recording (first 5 s are used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    for k in ("cfg", "temp", "eos_threshold"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=DEFAULTS[k])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"]); ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
    ap.add_argument("--trim-end", action="store_true", help="cut the non-speech after the last audible sound, keeping 0.3 s (post-processing; off by default)")
    a = ap.parse_args(argv)
    import soundfile as sf
    tts = UPBTTS.load(a.release, a.foundation, device=a.device, dtype=a.dtype)
    wav, info = tts.synthesize(a.ipa, tts.voice(a.voice), a.language, cfg=a.cfg, temp=a.temp, seed=a.seed, max_frames=a.max_frames, eos_threshold=a.eos_threshold)
    if a.trim_end:
        info["seconds_cut_at_the_end"] = round((len(wav) - len(trim_end(wav, tts.sr))) / tts.sr, 3); wav = trim_end(wav, tts.sr)
    sf.write(a.out, wav, tts.sr, subtype="PCM_16")
    print(json.dumps({"out": a.out, "languages": tts.languages, **info}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
