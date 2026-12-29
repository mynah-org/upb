#!/usr/bin/env python3
"""FORK (2026-12-29, reviews/20261229_night/stage0) of factorial_branch_gen.py:
adds the Track-A zero-training inference controller (brief section 4A): causal
decoded-audio activity (Mimi streaming decode, 2-frame chunks, hysteresis vs
running p90) with a silence hangover stop that does not wait for the native EOS
head. Env: UPB_CTRL=1 enables; UPB_CTRL_HANGOVER (frames, default 12),
UPB_CTRL_MIN_ACTIVE (default 8), UPB_CTRL_MIN_FRAMES (default 16). Disabled =
bit-identical to the factorial fork (no decode in the loop). Every item logs
{reason, completeness, stop_frame, silence_run, active_frames} to
diag_dir/ctrl_records.jsonl. Reasons: native_eos / controller_silence /
FAILED_BOUNDED (frame cap) / FAILED_NUMERICAL (non-finite latent or eos).
Storing the generating loop unchanged otherwise; the evaluator parity probe
still compares this loop with the serving bridge before anything is generated,
but note the probe row runs with the controller ON when enabled — a controller
stop during the probe changes frames vs the bridge and fails parity loudly
(desired: fail closed, never silently measure a different generator).

FORK (2026-12-28 night, reviews/20261229_night) of eos_factorial_gen.py:
identical recording loop plus per-branch records z_cond, z_null [frames, dim]
(float16) and eos_cond, eos_null (float32) in each diag npz, for the
cond/null/guided decomposition (FACTORIAL_D3_DESIGN.md). Branch logits are
computed in-loop with the same out_eos head; offline recompute from saved
float16 branch z must match them (guided path verified to 0.0026 on
tf_freecap captures). Everything else byte-identical to upstream fork base.

Instrumented generation for the stopping factorial: the pinned evaluator, unmodified, with a recording loop.

The evaluator file is loaded as it is (its contract, journal, prompt rules and parity check all run); only its
`generate` function is replaced by a copy of the same loop that also records, per generation:

  eos      per-frame EOS logit (the evaluator's own trace, unrounded)
  lat      generated latents, normalised space [frames, ldim]
  z        guided conditioning state before the flow head [frames, dim] (the vector the EOS head reads)
  attn     per frame and layer, attention of the newest position of the conditional row, mean over heads:
           mass on [bos, voice prefix, text, generated frames], centre of the text mass in [0, 1], and the
           mass on the last text segment          -> [frames, layers, 6]
  layout   lengths of bos / voice / text in the prefix

Noise interventions (`--noise-plan PLAN.json`, inference only). A seed listed in the plan is a CONDITION, not a
stream: its per-frame noise is composed from real streams (switch at a frame, replace a block, shift the sequence,
copy a block elsewhere), each stream being drawn exactly as the unmodified loop draws it. The model, the stop rule
and every other input are untouched. A condition with no operations must reproduce the real stream frame for
frame: that identity is the validity check of the composition and is read before anything else.

The evaluator's parity check compares this loop with the serving bridge on a probe row before anything is
generated, so a recording loop that changed the output cannot produce a result. Nothing here changes the stop
rule, the threshold or the noise draw.

usage: eos_factorial_gen.py EVALUATOR.py DIAG_DIR [evaluator options...]
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path

CAPTURE = {"on": None, "prompt": None}
import os as _os
CTRL = {"on": _os.environ.get("UPB_CTRL") == "1",
        "hangover": int(_os.environ.get("UPB_CTRL_HANGOVER", "12")),
        "min_active": int(_os.environ.get("UPB_CTRL_MIN_ACTIVE", "8")),
        "min_frames": int(_os.environ.get("UPB_CTRL_MIN_FRAMES", "16")),
        "eos_veto": float(_os.environ["UPB_CTRL_EOS_VETO"]) if _os.environ.get("UPB_CTRL_EOS_VETO") else None}
PLAN = {"conditions": {}, "baseline": {}, "content": {}, "tables": {}}


def resolve(value, w, c=None):
    """A frame bound of a plan: an integer, or an anchor with an offset ("w", "w-3", "c+2") (pure). `w` is the
    item's baseline stop frame, `c` its verified content-completion frame. Returns None when the bound needs an
    anchor the item does not have."""
    if isinstance(value, int):
        return value
    v = str(value).replace(" ", "")
    if v[:1] not in ("w", "c"):
        return int(v)
    anchor = w if v[0] == "w" else c
    if anchor is None:
        return None
    return int(anchor) + (int(v[1:]) if len(v) > 1 else 0)


def noise_scales(spec, w, c, n):
    """Per frame, the factor applied to the composed noise draw (1.0 = unchanged), or None when an anchored bound
    cannot be resolved. `spec["scale_ops"]` = [{"from": a, "to": b, "scale": s}, ...]; later ops override (pure)."""
    out = [1.0] * n
    for op in spec.get("scale_ops", ()):
        a, b = resolve(op["from"], w, c), resolve(op["to"], w, c)
        if a is None or b is None:
            return None
        for t in range(max(a, 0), min(b, n)):
            out[t] = float(op["scale"])
    return out


def noise_sources(spec, w, n):
    """Per frame, (stream, index in that stream) under a plan, or None when an anchored bound cannot be resolved.

    `spec` = {"base": seed, "ops": [{"from": a, "to": b, "source": seed, "offset": k}, ...]}: frame t in [a, b)
    takes the noise the stream `source` has at frame t + k; later ops override earlier ones; every other frame takes
    the base stream's own frame (pure)."""
    out = [(int(spec["base"]), t) for t in range(n)]
    for op in spec.get("ops", ()):
        a, b = resolve(op["from"], w), resolve(op["to"], w)
        if a is None or b is None:
            return None
        k = int(op.get("offset", 0))
        if op.get("offset_to") is not None:          # copy a block that starts at an anchored frame
            start = resolve(op["offset_to"], w)
            if start is None:
                return None
            k = start - a
        for t in range(max(a, 0), min(b, n)):
            if t + k < 0:
                return None
            out[t] = (int(op["source"]), t + k)
    return out


def region_masses(w, n_b, n_v, n_t):
    """Attention weights over key positions -> [bos, voice, text, generated, text centre, last text segment].
    `w` is a 1-D sequence of non-negative weights summing to about 1 (pure, list or tensor)."""
    w = [float(x) for x in w]
    a, b, c = n_b, n_b + n_v, n_b + n_v + n_t
    text = w[b:c]
    tm = sum(text)
    centre = (sum(i * x for i, x in enumerate(text)) / tm / max(n_t - 1, 1)) if tm > 0 else 0.0
    return [sum(w[:a]), sum(w[a:b]), tm, sum(w[c:]), centre, text[-1] if text else 0.0]


def install_attention_capture(att_mod):
    """Wrap the functional namespace the attention module uses: same result, plus the weights of the newest query
    of row 0 when a capture list is active."""
    import torch
    real = att_mod.F

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, attn_mask=None, **kw):
            cap = CAPTURE["on"]
            if cap is not None:
                with torch.no_grad():
                    s = (q[0, :, -1:].float() @ k[0].float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
                    if attn_mask is not None:
                        s = s.masked_fill(~attn_mask[0, :, -1:], float("-inf"))
                    cap.append(s.softmax(-1).mean(0)[0].cpu())
            return real.scaled_dot_product_attention(q, k, v, attn_mask, **kw)

    att_mod.F = Proxy()


def make_generate(diag_dir: Path, index: dict):
    def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold, eos_countdown,
                 max_frames, seed, n_steps=1):
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
                  "pointwise": F.pointwise_decode}[flow_lm.flow_type]
        dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        zs, attn = [], []
        zcs, zns, eos_cs, eos_ns = [], [], [], []  # branch-z fork records
        name = index.get((CAPTURE["prompt"], ipa))
        spec, sources, scales = PLAN["conditions"].get(str(int(seed))), None, None
        if spec is not None:
            w = (PLAN["baseline"].get(name) or {}).get(str(spec.get("anchor_stream", spec["base"])))
            c = (PLAN.get("content", {}).get(name) or {}).get(str(spec["base"]))
            sources = noise_sources(spec, w, max_frames)
            scales = noise_scales(spec, w, c, max_frames)
            if sources is None or scales is None:    # an anchored condition on an item without that anchor
                sources = [(int(spec["base"]), t) for t in range(max_frames)]
                scales = [1.0] * max_frames
                spec = {**spec, "unanchored": True}

            def table(stream):
                # the stream exactly as the unmodified loop draws it: one draw of one frame per step after seeding
                if stream not in PLAN["tables"]:
                    torch.manual_seed(int(stream))
                    if dev.type == "cuda":
                        torch.cuda.manual_seed_all(int(stream))
                    PLAN["tables"][stream] = [torch.randn(1, flow_lm.ldim, device=dev, dtype=torch.float32)
                                              for _ in range(max_frames + 64)]
                return PLAN["tables"][stream]
            for stream in {s for s, _ in sources}:
                table(stream)
        with torch.no_grad():
            emb, lens = cpe.encode_texts([ipa], languages=[language])
            n_seg = int(lens[0])
            t_emb = emb[0, :n_seg].to(dev, dtype)
            v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
            n_b, n_v = int(flow_lm.bos_before_voice[0].shape[0]), int(v_emb.shape[0])
            row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
            use_cfg = cfg != 1.0
            rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
            width = max(r.shape[0] for r in rows)
            pads = [width - r.shape[0] for r in rows]
            R = len(rows)
            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r
            state = init_states(flow_lm, R, width + max_frames + 2)
            pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)
            x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            ctrl = {"reason": None, "stop": False, "silence_run": 0, "active_seen": 0,
                    "rms": [], "act_state": False}
            _ctrl_on = CTRL["on"] and max_frames > 60   # the 60-frame parity probe row is never controller-stopped
            if _ctrl_on:
                _ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                ctrl["mstate"] = init_states(mimi, 1, (max_frames + 2) * _ratio)
                ctrl["chunk"] = []
            first, countdown, kept, ended, trace = True, -1, [], False, []
            for _ in range(max_frames):
                inp = flow_lm.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                CAPTURE["on"] = []
                out = flow_lm.out_norm(flow_lm.transformer(inp, state))
                layers, CAPTURE["on"] = CAPTURE["on"], None
                if flow_lm.z_proj is not None:
                    out = flow_lm.z_proj(out)
                increment_steps(flow_lm, state, increment=inp.shape[1])
                z_all = out[:, -1].float()
                z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                if sources is None:
                    noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
                else:
                    st_, ix_ = sources[len(trace)]
                    noise = (temp ** 0.5) * scales[len(trace)] * PLAN["tables"][st_][ix_].to(z.dtype)
                latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
                eos_val = float(flow_lm.out_eos(z).squeeze().item())
                trace.append(eos_val)
                zs.append(z[0].detach().cpu())
                if use_cfg:
                    zcs.append(z_all[0].detach().cpu())
                    zns.append(z_all[1].detach().cpu())
                    eos_cs.append(float(flow_lm.out_eos(z_all[0:1]).squeeze().item()))
                    eos_ns.append(float(flow_lm.out_eos(z_all[1:2]).squeeze().item()))
                attn.append([region_masses(w.tolist(), n_b, n_v, n_seg) for w in layers])
                if eos_val > eos_threshold and countdown < 0:
                    countdown = int(eos_countdown)
                if countdown > 0:
                    countdown -= 1
                if countdown == 0:
                    ended = True
                    break
                if _ctrl_on:
                    import math as _math
                    if not (bool(torch.isfinite(latent).all()) and _math.isfinite(eos_val)):
                        ctrl["reason"] = "FAILED_NUMERICAL"
                        break
                    ctrl["chunk"].append(latent[0].detach())
                    if len(ctrl["chunk"]) >= 2:
                        _ch = torch.stack(ctrl["chunk"], dim=0).unsqueeze(0)  # [1,K,C] normalized
                        _raw = (_ch.float() * flow_lm.emb_std + flow_lm.emb_mean).to(dev, dtype)
                        _aud = mimi.decode_from_latent(_raw, ctrl["mstate"])
                        increment_steps(mimi, ctrl["mstate"], increment=_ratio * _raw.shape[1])
                        _pcm = _aud[0, 0].detach().float().cpu().numpy()
                        _spf = int(round(getattr(mimi, "sample_rate", 24000) / mimi.frame_rate)) or 1920
                        for _f in range(_raw.shape[1]):
                            _seg = _pcm[_f * _spf:(_f + 1) * _spf]
                            _rms = float(np.sqrt(np.mean(_seg ** 2))) if len(_seg) else 0.0
                            ctrl["rms"].append(_rms)
                            _arr = np.asarray(ctrl["rms"])
                            _med = float(np.median(_arr)) if len(_arr) else 0.0
                            # winsorized causal p90: transient loud bursts (clicks) must not
                            # inflate the activity threshold for the rest of the utterance
                            _p90 = float(np.percentile(np.minimum(_arr, 3.0 * _med) if _med > 0 else _arr, 90)) if len(_arr) else 0.0
                            if ctrl["act_state"] and _rms < 0.05 * _p90: ctrl["act_state"] = False
                            elif not ctrl["act_state"] and _rms > 0.12 * _p90: ctrl["act_state"] = True
                            if ctrl["act_state"]:
                                ctrl["active_seen"] += 1; ctrl["silence_run"] = 0
                            else:
                                ctrl["silence_run"] += 1
                        ctrl["chunk"] = []
                    _t = len(trace) - 1
                    if (ctrl["active_seen"] >= CTRL["min_active"] and _t >= CTRL["min_frames"]
                            and ctrl["silence_run"] >= CTRL["hangover"]
                            and not (CTRL["eos_veto"] is not None and eos_val <= CTRL["eos_veto"])):
                        # eos veto: a deeply negative native EOS logit is positive evidence the
                        # content is NOT complete (it10446-class genuine long pauses: eos -13);
                        # the silence stop must not override it. Replay-selected 2026-12-29.
                        ctrl["reason"] = "controller_silence"; ctrl["stop"] = True
                kept.append(latent[0].detach().cpu())
                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
                if _ctrl_on and ctrl["stop"]:
                    ended = True
                    break
            if _ctrl_on and ctrl["reason"] is None:
                ctrl["reason"] = "native_eos" if ended else "FAILED_BOUNDED"
            if _ctrl_on and name is not None:
                _comp = {"native_eos": "native_eos_unverified", "controller_silence": "controller_silence_unverified",
                         "FAILED_BOUNDED": "failed_bounded", "FAILED_NUMERICAL": "failed_numerical"}[ctrl["reason"]]
                with (diag_dir / "ctrl_records.jsonl").open("a") as _f:
                    _f.write(json.dumps({"item": name, "seed": int(seed), "reason": ctrl["reason"],
                                         "completeness": _comp, "stop_frame": len(trace),
                                         "kept_frames": len(kept), "silence_run": ctrl["silence_run"],
                                         "active_frames": ctrl["active_seen"],
                                         "eos_at_stop": round(float(trace[-1]), 3) if trace else None}) + "\n")
            if kept:
                lat_norm = torch.stack(kept, dim=0)
                lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                wav = audio[0, 0].detach().float().cpu().numpy().copy()
            else:
                lat_norm = torch.zeros(0, flow_lm.ldim)
                lat_raw = torch.zeros(0, flow_lm.ldim)
                wav = np.zeros(0, dtype=np.float32)
        if name is not None and max_frames > 60:      # the parity probe (60 frames) is not a design cell
            key = f"{name}__s{int(seed)}__cfg{cfg:g}__{'true' if language else 'null'}"
            widths = {len(a) for a in attn}
            np.savez_compressed(
                diag_dir / (key + ".npz"), eos=np.asarray(trace, dtype="float32"),
                lat=lat_norm.float().numpy().astype("float16"),
                z=torch.stack(zs).float().numpy().astype("float16"),
                z_cond=(torch.stack(zcs).float().numpy().astype("float16")
                        if zcs else np.zeros(0)),
                z_null=(torch.stack(zns).float().numpy().astype("float16")
                        if zns else np.zeros(0)),
                eos_cond=np.asarray(eos_cs, dtype="float32"),
                eos_null=np.asarray(eos_ns, dtype="float32"),
                attn=(np.asarray(attn, dtype="float16") if len(widths) == 1 and 0 not in widths else np.zeros(0)),
                layout=np.asarray([n_b, n_v, n_seg], dtype="int32"), ended=np.asarray(ended),
                unanchored=np.asarray(bool(spec and spec.get("unanchored"))))
        return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]), "hit_max_frames": not ended,
                "segment_length": n_seg, "eos_trace": [round(x, 3) for x in trace]}
    return generate


def main() -> int:
    evaluator, diag_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    argv = sys.argv[3:]
    diag_dir.mkdir(parents=True, exist_ok=True)

    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    if "--noise-plan" in argv:                       # consumed here, not passed to the evaluator
        i = argv.index("--noise-plan")
        plan = json.loads(Path(argv[i + 1]).read_text())
        PLAN["conditions"], PLAN["baseline"] = plan["conditions"], plan.get("baseline", {})
        PLAN["content"] = plan.get("content", {})
        del argv[i:i + 2]
    manifest = Path(opt("--manifest"))
    index = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            index[(str(Path(r["prompt_audio"]).resolve()), r["ipa"])] = r["filename"]
    # the evaluator's own import roots, set the same way it sets them, so the modules it imports are the ones patched
    spec = importlib.util.spec_from_file_location("eval_upb_native", evaluator)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sys.path.insert(0, str(evaluator.parent))
    sys.path.insert(0, str(opt("--cpe-root", ev.DEFAULT_CPE_ROOT)))
    sys.path.insert(0, str(opt("--phoneme-root")))
    sys.path.insert(0, str(opt("--pocket-root")))
    from hybrid.tts.phonemes import batch as serving
    import pocket_tts.modules.attention as att_mod

    install_attention_capture(att_mod)
    original = serving.PhonemeBatchTTS.voice_latents

    seen_prompts = set()

    def voice_latents(self, path, *a, **k):
        CAPTURE["prompt"] = str(Path(path).resolve())
        lat = original(self, path, *a, **k)
        if CAPTURE["prompt"] not in seen_prompts:       # what Mimi returned for this prompt, once per file
            seen_prompts.add(CAPTURE["prompt"])
            n = lat.float().norm(dim=-1)
            with (diag_dir / "prompt_latents.jsonl").open("a") as f:
                f.write(json.dumps({"prompt": CAPTURE["prompt"], "frames": int(lat.shape[0]), "dim": int(lat.shape[-1]),
                                    "norm_mean": round(float(n.mean()), 4), "norm_min": round(float(n.min()), 4),
                                    "norm_max": round(float(n.max()), 4),
                                    "mean_abs": round(float(lat.float().abs().mean()), 5)}) + "\n")
        return lat

    serving.PhonemeBatchTTS.voice_latents = voice_latents
    ev.generate = make_generate(diag_dir, index)
    (diag_dir / "instrument.json").write_text(json.dumps({
        "evaluator": str(evaluator), "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "attn_columns": ["bos", "voice", "text", "generated", "text_centre", "last_text_segment"],
        "controller": CTRL}, indent=1) + "\n")
    sys.argv = [str(evaluator)] + argv
    return int(ev.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
