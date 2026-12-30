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

# Opt-in serving silence controller ("rms12v2"): stops generation after a causal
# hangover of low acoustic activity that the native EOS head missed. It never
# modifies the native path when disabled (default). Validated offline
# (exact-live replay + locked torture panels, 2026-12-30); see PLAN §13.56-13.57.
CTRL_PRESETS = {
    # Exact mirror of the fr_gen inline controller that produced the locked RMS12v2
    # verdicts (UPB_CTRL_HANGOVER=12, UPB_CTRL_EOS_VETO=-10, UPB_CTRL_RMS_FLOOR_REL=0.02,
    # defaults min_active=8/min_frames=16; no arming gate, no veto cap). Any deviation
    # from the validated mechanism must be evaluated as its own arm, not assumed.
    "rms12v2": {"hangover": 12, "eos_veto": -10.0, "floor_rel": 0.02, "min_active": 8,
                "min_frames": 16, "veto_cap_silence": None},
}


class SilenceController:
    """Causal acoustic-activity state machine (pure numpy; one instance per utterance).

    Semantics mirror the validated fr_gen inline controller exactly: activity
    reference is the winsorized (3x median-capped) p90 of ALL frame RMS so far;
    the floor is floor_rel * max(RMS so far); entry/exit ratios are 0.12/0.05
    against max(ratio * ref, floor). The EOS veto blocks stops while the guided
    EOS logit is at/below `eos_veto`; `veto_cap_silence` (None in the validated
    preset) optionally bounds that block. Stop requires active_seen >=
    min_active, frame index >= min_frames, and silence_run >= hangover, on a
    fresh frame not suppressed by a native countdown.
    """

    def __init__(self, *, hangover: int = 12, eos_veto: float | None = -10.0, floor_rel: float = 0.02,
                 min_active: int = 8, min_frames: int = 16, veto_cap_silence: int | None = None):
        import operator

        import numpy as np

        def _int_param(name, value):
            if isinstance(value, bool):
                raise ValueError(f"{name} must be an integer, not bool")
            try:
                return operator.index(value)
            except TypeError:
                raise ValueError(f"{name} must be an integer, got {value!r}") from None

        hangover = _int_param("hangover", hangover)
        min_active = _int_param("min_active", min_active)
        min_frames = _int_param("min_frames", min_frames)
        if hangover < 1 or min_active < 1 or min_frames < 0 or float(floor_rel) < 0 or not np.isfinite(floor_rel):
            raise ValueError("invalid SilenceController parameters: hangover>=1, min_active>=1, min_frames>=0, floor_rel>=0 finite required")
        if eos_veto is not None and not np.isfinite(eos_veto):
            raise ValueError("eos_veto must be finite or None")
        veto_cap_silence = _int_param("veto_cap_silence", veto_cap_silence) if veto_cap_silence is not None else None
        if veto_cap_silence is not None and veto_cap_silence <= hangover:
            raise ValueError("veto_cap_silence must exceed hangover (otherwise the veto is silently disabled)")
        self._np = np
        self.hangover, self.eos_veto, self.floor_rel = hangover, eos_veto, float(floor_rel)
        self.min_active, self.min_frames = min_active, min_frames
        self.veto_cap_silence = veto_cap_silence
        self.hist: list[float] = []
        self.act_state = False
        self.active_seen = 0
        self.silence_run = 0
        self.peak_rms = 0.0
        self.veto_blocked = 0
        self.failed = False
        self.frames_fed = 0

    def feed_frame(self, rms: float, eos_val: float, *, fresh: bool = True, suppress_stop: bool = False) -> str | None:
        """Feed one 80 ms frame's RMS (and the guided EOS logit of that frame).

        Returns "controller_silence", "failed_numerical", or None (keep going).
        Stop verdicts are issued only on fresh (just-decoded) frames and never
        while `suppress_stop` is set (a native EOS countdown is in flight)."""
        np = self._np
        if self.failed:  # latched: a failed controller never issues a later verdict
            return "failed_numerical"
        if not (np.isfinite(rms) and np.isfinite(eos_val)) or float(rms) < 0:
            self.failed = True
            return "failed_numerical"
        v = float(rms)
        self.hist.append(v)
        self.frames_fed += 1
        self.peak_rms = max(self.peak_rms, v)
        arr = np.asarray(self.hist)
        med = float(np.median(arr)) if len(arr) else 0.0
        ref = float(np.percentile(np.minimum(arr, 3.0 * med) if med > 0 else arr, 90)) if len(arr) else 0.0
        fl = self.floor_rel * float(arr.max()) if len(arr) else 0.0
        if self.act_state and v < max(0.05 * ref, fl):
            self.act_state = False
        elif not self.act_state and v > max(0.12 * ref, fl):
            self.act_state = True
        if self.act_state:
            self.active_seen += 1
            self.silence_run = 0
        else:
            self.silence_run += 1
        if not fresh or suppress_stop:
            return None
        if self.active_seen >= self.min_active and self.frames_fed - 1 >= self.min_frames and self.silence_run >= self.hangover:
            if self.eos_veto is not None and float(eos_val) <= self.eos_veto:
                if self.veto_cap_silence is None or self.silence_run < self.veto_cap_silence:
                    self.veto_blocked += 1
                    return None
            return "controller_silence"
        return None

    def _snapshot(self):
        """Copy of mutable state, for atomic 2-frame chunk commit/rollback in synthesize()."""
        return (list(self.hist), self.act_state, self.active_seen, self.silence_run,
                self.peak_rms, self.veto_blocked, self.frames_fed)

    def _restore(self, snap) -> None:
        (self.hist, self.act_state, self.active_seen, self.silence_run,
         self.peak_rms, self.veto_blocked, self.frames_fed) = snap

    @property
    def diagnostics(self) -> dict:
        return {"ctrl_active_frames": self.active_seen, "ctrl_silence_run": self.silence_run,
                "ctrl_peak_rms": self.peak_rms, "ctrl_veto_blocked": self.veto_blocked,
                "ctrl_frames_fed": self.frames_fed, "ctrl_failed": self.failed}


def _make_controller(controller, cfg, ctrl_hangover=None, ctrl_eos_veto=None, ctrl_veto_cap_silence=None):
    """Build the opt-in serving controller (pure; unit-testable without a model).

    Returns (SilenceController | None, veto_disabled). Fails closed: overrides
    without a controller, and an EOS-veto override under cfg=1.0 (unguided EOS
    logit), are ValueErrors instead of being silently ignored."""
    if controller is None:
        if ctrl_hangover is not None or ctrl_eos_veto is not None or ctrl_veto_cap_silence is not None:
            raise ValueError("ctrl overrides require a controller (e.g. 'rms12v2'); with controller=None they would be silently ignored")
        return None, False
    if controller not in CTRL_PRESETS:
        raise ValueError(f"unknown controller {controller!r}; choices are None (off) or {sorted(CTRL_PRESETS)}")
    preset = dict(CTRL_PRESETS[controller])
    if ctrl_hangover is not None:
        preset["hangover"] = int(ctrl_hangover)
    if ctrl_eos_veto is not None:
        preset["eos_veto"] = float(ctrl_eos_veto)
    if ctrl_veto_cap_silence is not None:
        # exposed for evaluation arms; the validated preset keeps None (uncapped)
        preset["veto_cap_silence"] = ctrl_veto_cap_silence
    veto_disabled = False
    if cfg <= 1.0:
        # cfg<=1 (incl. 0.0 = pure unconditional branch): eos_val is not the
        # guided logit the -10 veto was calibrated on, so the veto is off.
        if ctrl_eos_veto is not None:
            raise ValueError("ctrl_eos_veto override with cfg=1.0: the veto is calibrated on guided EOS only; remove the override")
        preset["eos_veto"] = None
        veto_disabled = True
    return SilenceController(**preset), veto_disabled


class UPBTTS:
    def __init__(self, model, encoder, languages):
        self.model, self.flow, self.mimi, self.encoder, self.languages = model, model.flow_lm, model.mimi, encoder, list(languages)
        self.sr = int(model.config.mimi.sample_rate) if hasattr(model, "config") else 24000

    @classmethod
    def load(cls, release, foundation, device: str = "auto", dtype: str = "float32", verify: bool = True):
        import torch
        import yaml
        from pocket_tts import TTSModel
        from safetensors.torch import load_file
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from upbn.encoder import build_encoder
        release, foundation = Path(release), Path(foundation)
        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if verify:                                                      # the files are the release's and the foundation's, by hash
            verify_files(release, foundation)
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
        have = wav.shape[-1] / self.sr
        if have < 1.0 or not bool(torch.isfinite(wav).all()) or float(wav.abs().max()) == 0.0:
            raise ValueError(f"voice prompt {path}: {have:.2f} s of usable audio (at least 1 s of finite, non-silent audio is needed; {seconds:g} s are used when present)")
        if have < seconds - 0.05:
            import warnings
            warnings.warn(f"voice prompt {path} is {have:.2f} s long: the release was evaluated with {seconds:g}-second prompts")
        with torch.no_grad():
            return self.mimi.encode_to_latent(wav[None].to(self.flow.bos_emb.device).float())[0]

    def synthesize(self, ipa: str, voice, language: str | None = None, *, cfg: float = DEFAULTS["cfg"], temp: float = DEFAULTS["temp"],
                   seed: int | None = DEFAULTS["seed"], max_frames: int = DEFAULTS["max_frames"], eos_threshold: float = DEFAULTS["eos_threshold"],
                   eos_countdown: int = DEFAULTS["eos_countdown"], n_steps: int = 1, strict_ipa: bool = False,
                   boundary_events: list[str | None] | None = None,
                   boundary_known: list[bool] | None = None,
                   controller: str | None = None, ctrl_hangover: int | None = None, ctrl_eos_veto: float | None = None,
                   ctrl_veto_cap_silence: int | None = None,
                   return_latents: bool = False):
        """-> (float32 waveform at self.sr, info). `language` must be one of self.languages or None (null language)."""
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states
        if eos_countdown < 0 or max_frames < 1:
            raise ValueError("eos_countdown must be >= 0 (0 and 1 both stop at the first frame over the threshold, as the reference evaluator does) and max_frames >= 1")
        if not np.isfinite(cfg) or float(cfg) < 0:
            raise ValueError("cfg must be finite and >= 0")
        if not np.isfinite(temp) or float(temp) < 0:
            raise ValueError("temp must be finite and >= 0")
        if not np.isfinite(eos_threshold):
            raise ValueError("eos_threshold must be finite")
        if controller is not None and controller not in CTRL_PRESETS:
            raise ValueError(f"unknown controller {controller!r}; choices are None (off) or {sorted(CTRL_PRESETS)}")
        if language is not None and language not in self.languages:
            raise ValueError(f"language {language!r} is not one of {self.languages}; pass None for the null language")
        boundary_mode = getattr(self.encoder.cfg, "boundary_mode", "none")
        if boundary_mode == "typed" and boundary_events is None:
            raise ValueError("typed release inference requires boundary_events")
        if boundary_mode == "typed" and boundary_known is None:
            raise ValueError("typed release inference requires boundary_known")
        if boundary_mode == "none" and boundary_events is not None:
            raise ValueError("boundary_events require a typed release")
        if boundary_mode == "none" and boundary_known is not None:
            raise ValueError("boundary_known requires a typed release")
        # built before seeding: a rejected controller request must not clobber global RNG state
        ctrl, ctrl_veto_disabled = _make_controller(controller, cfg, ctrl_hangover, ctrl_eos_veto, ctrl_veto_cap_silence)
        fl, mimi = self.flow, self.mimi
        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode, "pointwise": F.pointwise_decode}[fl.flow_type]
        dev, dtype = fl.bos_emb.device, fl.bos_emb.dtype
        if seed is not None:
            torch.manual_seed(int(seed))
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
        t0 = time.perf_counter(); first_at = None
        with torch.no_grad():
            if boundary_events is None:
                pack = self.encoder.featurize_texts([ipa], [language])
            else:
                pack = self.encoder.featurize_texts([ipa], [language], boundary_events=[boundary_events],
                                                    boundary_known=[boundary_known])
            emb, lens = self.encoder.forward(pack), pack["lengths"]
            n_seg = int(lens[0]); unknown = int(pack["stats"].get("unknown_symbol", 0))
            if n_seg == 0:
                raise ValueError("the IPA string holds no segment (empty, or only spaces, stress marks or punctuation)")
            if unknown and strict_ipa:
                raise ValueError(f"{unknown} of {n_seg} segments hold a symbol the parser does not know (strict_ipa)")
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
            stop_reason = None
            ctrl_state = None
            ctrl_buf, ctrl_eos_buf = [], []
            ctrl_decode_s = 0.0
            ctrl_ratio = None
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
                if ctrl is not None and not (np.isfinite(eos_val) and bool(torch.isfinite(latent).all())):
                    ctrl.failed = True
                    stop_reason = "failed_numerical"
                    break
                if eos_val > eos_threshold and countdown < 0:
                    countdown = int(eos_countdown)
                if countdown > 0:
                    countdown -= 1
                if countdown == 0:
                    ended = True
                    stop_reason = "native_eos"
                    break
                if first_at is None:
                    first_at = time.perf_counter() - t0
                kept.append(latent[0].detach().cpu())
                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
                if ctrl is not None:
                    ctrl_buf.append(latent[0].detach())  # GPU normalized latent, as fr_gen feeds the chunk decode
                    ctrl_eos_buf.append(eos_val)
                    if len(ctrl_buf) >= 2:
                        _ct0 = time.perf_counter()
                        if ctrl_state is None:
                            ctrl_ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                            ctrl_state = init_states(mimi, 1, (max_frames + 2) * ctrl_ratio)
                            _spf = int(round(getattr(mimi, "sample_rate", self.sr) / mimi.frame_rate)) or 1920
                        _chunk = (torch.stack(ctrl_buf[:2], dim=0).float() * fl.emb_std.detach() + fl.emb_mean.detach()).to(dev, next(mimi.parameters()).dtype)
                        _aud = mimi.decode_from_latent(_chunk[None], ctrl_state)[0, 0].detach().float().cpu().numpy()
                        # advance the streaming state exactly as the validated fr_gen harness did;
                        # without this the chunked RMS diverges from the locked-eval signal
                        increment_steps(mimi, ctrl_state, increment=ctrl_ratio * 2)
                        ctrl_decode_s += time.perf_counter() - _ct0
                        _snap = ctrl._snapshot()
                        _verdict = None
                        if len(_aud) < 2 * _spf or not bool(np.isfinite(_aud).all()):
                            ctrl.failed = True
                            _verdict = "failed_numerical"
                        else:
                            for _j in range(2):
                                _seg = _aud[_j * _spf:(_j + 1) * _spf]
                                _rms = float(np.sqrt(np.mean(_seg ** 2))) if len(_seg) else 0.0  # float32 mean, exactly as fr_gen
                                _verdict = ctrl.feed_frame(_rms, ctrl_eos_buf[_j], fresh=(_j == 1), suppress_stop=(countdown > 0))
                                if _verdict is not None:
                                    break
                        ctrl_buf, ctrl_eos_buf = ctrl_buf[2:], ctrl_eos_buf[2:]
                        if _verdict == "failed_numerical":
                            ctrl._restore(_snap)  # atomic chunk commit: no half-fed controller state survives
                            ctrl.failed = True
                            kept = kept[:-2]  # roll back the chunk whose decode failed; never decode non-finite latents
                        if _verdict is not None:
                            stop_reason = _verdict
                            break
            del state, ctrl_state  # free KV caches before the one-shot final decode (peak memory)
            t_lm = time.perf_counter() - t0
            if kept:
                lat = torch.stack(kept, dim=0).float() * fl.emb_std.detach().float().cpu() + fl.emb_mean.detach().float().cpu()
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                mstate = init_states(mimi, 1, (lat.shape[0] + 2) * ratio)
                audio = mimi.decode_from_latent(lat[None].to(dev, next(mimi.parameters()).dtype), mstate)
                wav = audio[0, 0].detach().float().cpu().numpy().copy()
            else:
                wav = np.zeros(0, dtype=np.float32)
            if kept and (len(wav) == 0 or not bool(np.isfinite(wav).all())):
                stop_reason = "failed_numerical"
                if ctrl is not None:
                    ctrl.failed = True
        total = time.perf_counter() - t0
        dur = len(wav) / self.sr
        if stop_reason is None:
            stop_reason = "native_eos" if ended else "max_frames"
        info = {"frames": len(kept), "segments": n_seg, "unknown_symbols": unknown, "stopped_by_eos": stop_reason == "native_eos",
                "hit_max_frames": stop_reason == "max_frames", "duration_s": dur,
                "seconds_total": total, "seconds_backbone": t_lm, "seconds_to_first_frame": first_at,
                "real_time_factor": (total / dur) if dur else None,
                "termination_reason": stop_reason, "stopped_by_controller": stop_reason == "controller_silence",
                "controller": controller, "cfg": float(cfg)}
        if ctrl is not None:
            info.update(ctrl.diagnostics)
            info["ctrl_seconds_decode"] = ctrl_decode_s
            info["ctrl_veto_disabled"] = ctrl_veto_disabled
        if return_latents:
            info["kept_latents"] = list(kept)
        return wav, info


def expected_hashes(manifest: dict) -> dict:
    """{file: sha256} that a release manifest (RELEASE.json) states for the release's and the foundation's files."""
    out = {"release/" + k: v["sha256"] for k, v in manifest.get("inference_export", {}).get("files", {}).items()}
    t = manifest.get("training", {})
    if t.get("model_sha256"):
        out["foundation/model.safetensors"] = t["model_sha256"]
    if t.get("tokenizer_sha256"):
        out["foundation/tokenizer.json"] = t["tokenizer_sha256"]
    return out


def verify_files(release, foundation) -> dict:
    """Compare the release's and the foundation's files with the hashes of RELEASE.json beside the weights.
    Raises on a difference; a directory without RELEASE.json is not checked (returns {})."""
    import hashlib
    release, foundation = Path(release), Path(foundation)
    if not (release / "RELEASE.json").is_file():
        return {}
    want = expected_hashes(json.loads((release / "RELEASE.json").read_text(encoding="utf-8")))
    got = {}
    for name, sha in want.items():
        root, rel = name.split("/", 1)
        f = (release if root == "release" else foundation) / rel
        if not f.is_file():
            if root == "release" and rel not in ("model.safetensors", "cpe_config.json"):
                continue                                                 # a file of the manifest that this directory does not carry
            raise FileNotFoundError(f"{f} is missing")
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        got[name] = h.hexdigest()
        if got[name] != sha:
            raise ValueError(f"{f}: sha256 {got[name][:16]}… is not the release manifest's {sha[:16]}… (wrong file or wrong foundation revision; verify=False loads it anyway)")
    return got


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


def warnings_of(info: dict, language) -> list:
    """What a caller should not miss in a generation's record (the audio is written all the same)."""
    w = []
    if info.get("unknown_symbols"):
        w.append(f"{info['unknown_symbols']} of {info['segments']} segments hold a symbol the parser does not know: they were generated from an 'unknown' feature, not guessed")
    if info.get("hit_max_frames"):
        w.append("the generation reached the frame cap without a stop: the audio may be cut or end in non-speech")
    if info.get("termination_reason") == "failed_numerical":
        w.append("generation stopped on a non-finite value (controller numerical failure): the audio is truncated at the last finite frame")
    if info.get("ctrl_veto_disabled"):
        w.append("cfg<=1.0: the silence-controller EOS veto was disabled (it is calibrated on guided EOS)")
    if info.get("controller") is not None and info.get("cfg") is not None and float(info["cfg"]) != DEFAULTS["cfg"]:
        w.append(f"cfg={float(info['cfg']):g} differs from the validated cfg=2.0: the controller EOS veto is calibrated at cfg=2.0")
    if not info.get("frames"):
        w.append("no audio frame was generated")
    if language is None:
        w.append("no language given: the null language row was used (not evaluated for this release)")
    return w


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", required=True); ap.add_argument("--foundation", required=True)
    ap.add_argument("--ipa", required=True); ap.add_argument("--language", default=None)
    ap.add_argument("--boundary-events", default=None,
                    help="JSON list with one null/minor/major/question/exclamation value per IPA word (typed releases)")
    ap.add_argument("--boundary-known", default=None,
                    help="JSON bool list aligned to --boundary-events; false means prosody is unannotated")
    ap.add_argument("--voice", required=True, help="reference recording (first 5 s are used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", help="auto = cuda when available, else cpu"); ap.add_argument("--strict-ipa", action="store_true", help="refuse an IPA string with a symbol the parser does not know (default: generate and report the count)"); ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    for k in ("cfg", "temp", "eos_threshold"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=DEFAULTS[k])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"]); ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
    ap.add_argument("--controller", choices=["off", *CTRL_PRESETS], default="off", help="opt-in serving silence controller (default off = native EOS only, bit-identical to the unmodified bridge)")
    ap.add_argument("--ctrl-hangover", type=int, default=None, help="override silence hangover in latent frames (preset rms12v2: 12)")
    ap.add_argument("--ctrl-eos-veto", type=float, default=None, help="override guided-EOS veto logit (preset rms12v2: -10)")
    ap.add_argument("--ctrl-veto-cap-silence", type=int, default=None, help="bound vetoed silence in frames (preset rms12v2: none; must exceed hangover)")
    ap.add_argument("--no-verify", action="store_true", help="do not compare the files with the hashes of RELEASE.json")
    ap.add_argument("--trim-end", action="store_true", help="cut the non-speech after the last audible sound, keeping 0.3 s (post-processing; off by default)")
    a = ap.parse_args(argv)
    import soundfile as sf
    tts = UPBTTS.load(a.release, a.foundation, device=a.device, dtype=a.dtype, verify=not a.no_verify)
    boundary_events = None if a.boundary_events is None else json.loads(a.boundary_events)
    boundary_known = None if a.boundary_known is None else json.loads(a.boundary_known)
    if getattr(tts.encoder.cfg, "boundary_mode", "none") == "typed" and boundary_events is None:
        raise SystemExit("typed release requires --boundary-events JSON list")
    if getattr(tts.encoder.cfg, "boundary_mode", "none") == "typed" and boundary_known is None:
        raise SystemExit("typed release requires --boundary-known JSON list")
    if boundary_events is not None and not isinstance(boundary_events, list):
        raise SystemExit("--boundary-events must decode to a JSON list")
    if boundary_known is not None and not isinstance(boundary_known, list):
        raise SystemExit("--boundary-known must decode to a JSON list")
    wav, info = tts.synthesize(a.ipa, tts.voice(a.voice), a.language, cfg=a.cfg, temp=a.temp, seed=a.seed, max_frames=a.max_frames, eos_threshold=a.eos_threshold, strict_ipa=a.strict_ipa, boundary_events=boundary_events, boundary_known=boundary_known,
                               controller=(None if a.controller == "off" else a.controller), ctrl_hangover=a.ctrl_hangover, ctrl_eos_veto=a.ctrl_eos_veto, ctrl_veto_cap_silence=a.ctrl_veto_cap_silence)
    info["warnings"] = warnings_of(info, a.language)
    for w in info["warnings"]:
        print("warning: " + w, file=sys.stderr)
    if a.trim_end:
        _trimmed = trim_end(wav, tts.sr)
        info["seconds_cut_at_the_end"] = round((len(wav) - len(_trimmed)) / tts.sr, 3)
        wav = _trimmed
        info["duration_s"] = len(wav) / tts.sr
        info["real_time_factor"] = (info["seconds_total"] / info["duration_s"]) if info["duration_s"] else None
    sf.write(a.out, wav, tts.sr, subtype="PCM_16")
    print(json.dumps({"out": a.out, "languages": tts.languages, **info}))
    return 2 if info.get("termination_reason") == "failed_numerical" else 0


if __name__ == "__main__":
    raise SystemExit(main())
