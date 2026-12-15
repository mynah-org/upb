#!/usr/bin/env python3
"""CFG EOS tomography: decoupled cfg_flow/cfg_eos passes on the pinned evaluator, unmodified.

Design (reviews/20261215_research/NEON_CFG_INVESTIGATION_20261215.md sections 3-4): for a small stratified
item subset run five matched passes -- TF (teacher-forced real Mimi latents), C22, C11 (logged R=2),
C21 and C12 -- logging per frame eos_cond, eos_uncond, eos_flow (out_eos at the flow input z), eos_eos
(the decoupled EOS-path logit at cfg_eos, also written as eos_guided), delta_eos, the z-row norms and
||x_lat|| / step velocity. Free passes continue +8 shadow frames past the primary EOS crossing; shadow
frames are logged in the .npz only and never alter kept latents, the waveform or the returned record.

The deployed pinned evaluator (scripts/eval_upb_native.py at git rev 0e369e6) is never edited: it is
loaded as a module and only its `generate` is replaced, exactly as in
experiments/r9/eos/eos_factorial_gen.py (make_generate). The evaluator's own contract checks, journal
and cfg=2 generation-parity probe all run first; the parity probe (cfg=2.0, max_frames<=60, the guard
eos_factorial_gen also uses) is served as a plain coupled cfg=2 generation with no shadow and no .npz.

Pass selection in schedule mode is stateless: main() passes one sentinel --cfg value per requested pass
(PASS_SENTINEL_CFG, 9001..9006) through the evaluator's own --cfg list, so each pass gets a distinct
journal condition and wav name, and `generate` maps the sentinel back to its pass spec. Outside schedule
mode cfg_flow/cfg_eos default to the evaluator cfg argument (coupled), which keeps this loop a drop-in
replacement for the pinned one.

Algebra (out_eos is affine, w.z+b, so the identity is exact up to float rounding): with rows z_cond and
z_uncond evaluated separately, z_flow = z_uncond + cfg_flow*(z_cond-z_uncond) feeds flow_net, and
eos_eos = eos_uncond + cfg_eos*(eos_cond-eos_uncond) drives stopping. eos_flow = out_eos(z_flow) is
logged only, as the coupled counterfactual. No attention capture is installed (Neon section 3 item 5
is optional and flagged for GQA risk); CAPTURE is still reused from eos_factorial_gen for prompt
identification when that module is importable from the repo layout.

usage: cfg_tomography.py --checkpoint CKPT --panel PANEL.jsonl --items ITEMS.json
       --passes TF,C22,C11,C21,C12 --out-dir DIR --model-dir DIR --pocket-root DIR --phoneme-root DIR
       [--evaluator eval_upb_native.py] [--cpe-root DIR] [--seed 11] [--shadow-frames 8] ...
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from experiments.r9.eos import eos_factorial_gen as _eos_factorial

    CAPTURE = _eos_factorial.CAPTURE
except Exception:  # standalone deployed copy without the repo layout: prompt capture stays local
    CAPTURE = {"on": None, "prompt": None}

# ----------------------------------------------------------------------------- pure helpers (no torch)

PASS_ORDER = ("TF", "C22", "C11", "C21", "C12")
PASS_SPECS = {
    # TF: cfg values only set the logged guided columns; history is teacher-forced, nothing is decoded.
    "TF": {"cfg_flow": 2.0, "cfg_eos": 2.0, "teacher": True, "force_r2": True, "shadow_frames": 8},
    "C22": {"cfg_flow": 2.0, "cfg_eos": 2.0, "teacher": False, "force_r2": False, "shadow_frames": 8},
    "C11": {"cfg_flow": 1.0, "cfg_eos": 1.0, "teacher": False, "force_r2": True, "shadow_frames": 8},
    "C21": {"cfg_flow": 2.0, "cfg_eos": 1.0, "teacher": False, "force_r2": False, "shadow_frames": 8},
    "C12": {"cfg_flow": 1.0, "cfg_eos": 2.0, "teacher": False, "force_r2": False, "shadow_frames": 8},
    # Stage-2 decoupled arm (SUPERVISED_TRACK section 23): moderate flow guidance
    # with full EOS guidance. Opt-in via --passes; not in PASS_ORDER (the Stage-1
    # five-pass schedule is unchanged).
    "C15E2": {"cfg_flow": 1.5, "cfg_eos": 2.0, "teacher": False, "force_r2": False, "shadow_frames": 8},
}
PASS_SENTINEL_CFG = {"TF": 9001.0, "C22": 9002.0, "C11": 9003.0, "C21": 9004.0, "C12": 9005.0,
                     "C15E2": 9006.0}
SENTINEL_TO_PASS = {v: k for k, v in PASS_SENTINEL_CFG.items()}

FIELD_DESCRIPTIONS = {
    "eos_cond": "out_eos(z_cond) per logged frame",
    "eos_uncond": "out_eos(z_uncond) per logged frame (R=1: alias of eos_cond, norms are NaN)",
    "eos_flow": "out_eos(z_flow), the coupled counterfactual at cfg_flow; logged only, never stops",
    "eos_eos": "eos_uncond + cfg_eos*(eos_cond-eos_uncond); the logit that drives stopping",
    "eos_guided": "alias of eos_eos (the eos at cfg_eos)",
    "delta_eos": "eos_cond - eos_uncond",
    "z_cond_norm": "||z_cond||_2",
    "z_uncond_norm": "||z_uncond||_2 (NaN on R=1 passes)",
    "z_flow_norm": "||z_flow||_2, the vector fed to flow_net",
    "z_diff_norm": "||z_cond-z_uncond||_2 (NaN on R=1 passes)",
    "z_cos": "cos(z_cond, z_uncond) (NaN on R=1 passes)",
    "x_lat_norm": "||x_lat input at this step||_2 (bos at step 0, generated latent t-1 after)",
    "x_lat_step_norm": "||x_lat input[t]-x_lat input[t-1]||_2 (0 at step 0)",
    "lat": "kept latents, normalised space, float16 [kept_frames, ldim] (teacher: the teacher frames)",
    "layout": "[n_bos_prefix, n_voice, n_text] prefix lengths",
    "primary_stop_frame": "index of the breaking step (first countdown completion); -1 when capped; "
                          "teacher: len(teacher frames), the EOS-positive step",
    "kept_frames": "latents kept for the waveform (primary_stop_frame when stopped, else max_frames)",
    "logged_frames": "rows in the per-frame arrays, shadow/post frames included",
    "ended": "primary phase stopped inside max_frames (always True for teacher passes)",
    "hit_max_frames": "not ended within max_frames",
    "mode": "'teacher' or 'free'",
    "pass_name": "TF/C22/C11/C21/C12/custom/parity name of this pass",
    "filename": "panel filename of the item",
    "cfg_flow": "flow-path guidance used for z_flow",
    "cfg_eos": "eos-path guidance used for eos_eos",
    "force_r2": "R=2 was forced even though both cfg values are 1",
    "rows": "transformer rows R actually run",
    "shadow_frames": "shadow/post frames requested after the primary stop",
    "teacher_frames": "number of teacher frames (TF only, else -1)",
    "eos_threshold": "threshold the primary stop compares eos_eos against",
    "eos_countdown": "countdown configured on the evaluator",
    "seed": "seed reset at the start of the generation",
}


def rows_for(cfg_flow, cfg_eos, force_r2=False) -> int:
    """Transformer rows for a decoupled pass: R=2 whenever either path is guided, or R=2 is forced for
    logging (the C11 diagnostic), else R=1. Pure."""
    return 2 if (float(cfg_flow) != 1.0 or float(cfg_eos) != 1.0 or force_r2) else 1


def teacher_sequence(frames, bos, pad, n_post=0):
    """Inputs to feed a teacher-forced loop, step by step: [bos] + frames + [pad]*n_post (pure).

    Step i consumes sequence[i] and produces z_i, matching training (upbn.train.assemble /
    objective3._eos_loss): step 0 consumes bos and predicts frame 0, and the EOS-positive z is at
    index len(frames), the step that consumes the last frame (the training terminal slot). The n_post
    pads are post-EOS diagnostic continuations only. Elements are opaque (lists, tuples or tensor
    rows); this helper never inspects them."""
    if int(n_post) < 0:
        raise ValueError(f"n_post must be >= 0, got {n_post!r}")
    return [bos] + list(frames) + [pad] * int(n_post)


def first_crossing(trace, thr=-1.0):
    """First index whose value is strictly above thr (the pinned evaluator's `>` test), or None (pure)."""
    for i, v in enumerate(trace):
        if float(v) > float(thr):
            return int(i)
    return None


def countdown_stop_frame(trace, thr=-1.0, eos_countdown=1):
    """Primary breaking frame under the pinned countdown semantics, or None if the trace never completes
    the countdown (pure): a crossing above thr arms countdown=eos_countdown once, each following frame
    (crossing or not) decrements it, and the frame that brings it to 0 is the breaking frame."""
    countdown = -1
    for i, v in enumerate(trace):
        if float(v) > float(thr) and countdown < 0:
            countdown = int(eos_countdown)
        if countdown > 0:
            countdown -= 1
        if countdown == 0:
            return int(i)
    return None


def shadow_stop(trace, thr=-1.0, eos_countdown=1, shadow_frames=8):
    """(primary_stop_frame, kept_frames, logged_frames) for a trace that may include shadow frames after
    the crossing (pure). The primary stop is decided by the prefix alone, so appending shadow frames
    cannot move it; kept_frames counts the frames before the breaking step (the breaking latent is not
    kept, as in the pinned loop) and logged_frames caps the trace at primary+1+shadow_frames."""
    if int(shadow_frames) < 0:
        raise ValueError(f"shadow_frames must be >= 0, got {shadow_frames!r}")
    primary = countdown_stop_frame(trace, thr=thr, eos_countdown=eos_countdown)
    if primary is None:
        return None, len(trace), len(trace)
    return primary, primary, min(len(trace), primary + 1 + int(shadow_frames))


def _blend(z_uncond, z_cond, cfg):
    """z_uncond + cfg*(z_cond-z_uncond); identity (z_cond itself) at cfg==1. Works for tensor rows and
    for plain list/tuple rows so the helper stays torch-free."""
    if float(cfg) == 1.0:
        return z_cond
    if isinstance(z_cond, (list, tuple)) and isinstance(z_uncond, (list, tuple)):
        if len(z_cond) != len(z_uncond):
            raise ValueError(f"row length mismatch: {len(z_cond)} vs {len(z_uncond)}")
        out = [u + cfg * (c - u) for u, c in zip(z_uncond, z_cond)]
        return type(z_cond)(out) if isinstance(z_cond, tuple) else out
    return z_uncond + cfg * (z_cond - z_uncond)


def _scalar(value) -> float:
    return float(value.item()) if hasattr(value, "item") else float(value)


def eos_decompose(z_cond, z_uncond, cfg_flow, cfg_eos, out_eos_fn):
    """Split one frame's guidance into the flow path and the EOS path (pure; rows may be tensors or
    sequences, out_eos_fn(row) -> scalar).

    Returns (eos_cond, eos_uncond, z_flow, eos_flow, eos_eos): both rows are evaluated separately
    through the affine head, z_flow = z_uncond + cfg_flow*(z_cond-z_uncond) (z_cond itself at
    cfg_flow==1) feeds flow_net, eos_flow = out_eos(z_flow) is the coupled counterfactual, and
    eos_eos = eos_uncond + cfg_eos*(eos_cond-eos_uncond) is the decoupled stopping logit. The EOS path
    is never computed by evaluating out_eos on a cfg_eos-blended z."""
    eos_cond = _scalar(out_eos_fn(z_cond))
    eos_uncond = _scalar(out_eos_fn(z_uncond))
    z_flow = _blend(z_uncond, z_cond, float(cfg_flow))
    eos_flow = eos_cond if float(cfg_flow) == 1.0 else _scalar(out_eos_fn(z_flow))
    eos_eos = eos_cond if float(cfg_eos) == 1.0 else eos_uncond + float(cfg_eos) * (eos_cond - eos_uncond)
    return eos_cond, eos_uncond, z_flow, eos_flow, eos_eos


def parse_passes(spec) -> tuple:
    """Validate a --passes value ("TF,C22,..." or a sequence) against PASS_SPECS (pure)."""
    names = ([str(x).strip() for x in spec] if isinstance(spec, (list, tuple))
             else [x.strip() for x in str(spec).split(",") if x.strip()])
    if not names:
        raise ValueError("no passes given")
    unknown = [n for n in names if n not in PASS_SPECS]
    if unknown:
        raise ValueError(f"unknown passes {unknown}; known: {sorted(PASS_SPECS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate passes in {names}")
    return tuple(names)


def load_items(value) -> list:
    """--items: a JSON file path, or an inline JSON list, of panel filenames (pure)."""
    text = str(value).strip()
    data = json.loads(text) if text[:1] in ("[", "{") else json.loads(Path(text).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items")
    if not isinstance(data, list) or not all(isinstance(x, str) and x for x in data):
        raise ValueError("--items must be a JSON list of non-empty filename strings")
    return list(data)


# ----------------------------------------------------------------------------- generation loop

def make_generate_diag(diag_dir, index, rows_by_filename=None, *, cfg_flow=None, cfg_eos=None,
                       teacher_latents=None, force_r2=False, shadow_frames=8, pass_name=None,
                       schedule=False, teacher_by_filename=None):
    """Factory with the pinned evaluator's generate signature (plus optional boundary_events), adapted
    from eos_factorial_gen.make_generate.

    Fixed mode (default): cfg_flow/cfg_eos None fall back to the evaluator cfg argument (coupled),
    teacher_latents is one raw [T, ldim] tensor (normalised inside as (raw-mean)/std, as in training)
    used for every call, and pass_name defaults to "custom". Schedule mode (CLI): the evaluator cfg
    argument is a PASS_SENTINEL_CFG sentinel selecting the pass spec; TF teacher latents are encoded
    from the panel row's target audio (or taken from teacher_by_filename). The parity probe
    (cfg=2.0 with max_frames<=60) always runs coupled, shadow-free and unrecorded, in both modes."""
    diag_dir = Path(diag_dir)
    rows_by_filename = dict(rows_by_filename or {})
    by_ipa, ambiguous = {}, set()
    for fn, row in rows_by_filename.items():
        ip = str(row.get("ipa", ""))
        if ip in by_ipa and by_ipa[ip] != fn:
            ambiguous.add(ip)
        else:
            by_ipa[ip] = fn
    for ip in ambiguous:
        by_ipa.pop(ip, None)
    teacher_cache = {}

    def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold,
                 eos_countdown, max_frames, seed, n_steps=1, boundary_events=None, boundary_known=None):
        import numpy as np
        import torch
        from functools import partial
        import torch.nn.functional as Fn
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        if (boundary_events is None) != (boundary_known is None):
            raise ValueError("boundary_events and boundary_known must be supplied together")
        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
                  "pointwise": F.pointwise_decode}[flow_lm.flow_type]
        dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        # ---- resolve the pass spec (no RNG consumed here)
        name = index.get((CAPTURE.get("prompt"), ipa)) if index else None
        if name is None:
            name = by_ipa.get(str(ipa))
        is_parity = float(cfg) == 2.0 and int(max_frames) <= 60
        if is_parity:
            spec_name, c_flow, c_eos = "parity", 2.0, 2.0
            fr2, shad, teacher = False, 0, False
        elif schedule and SENTINEL_TO_PASS.get(float(cfg)) is not None:
            spec_name = SENTINEL_TO_PASS[float(cfg)]
            ps = PASS_SPECS[spec_name]
            c_flow, c_eos, fr2 = ps["cfg_flow"], ps["cfg_eos"], ps["force_r2"]
            shad, teacher = int(shadow_frames), bool(ps["teacher"])
        elif schedule:
            spec_name = f"coupled{float(cfg):g}"
            c_flow = c_eos = float(cfg)
            fr2, shad, teacher = bool(force_r2), int(shadow_frames), teacher_latents is not None
        else:
            spec_name = pass_name or "custom"
            c_flow = float(cfg) if cfg_flow is None else float(cfg_flow)
            c_eos = float(cfg) if cfg_eos is None else float(cfg_eos)
            fr2, shad = bool(force_r2), int(shadow_frames)
            teacher = teacher_latents is not None or (teacher_by_filename or {}).get(name) is not None
            if spec_name == "TF":
                teacher = True
        if shad < 0:
            raise ValueError(f"shadow_frames must be >= 0, got {shad}")
        if schedule and not is_parity and name is None:
            raise RuntimeError("cfg_tomography: cannot identify the panel row for this generation "
                               f"(ipa={ipa!r}); refusing to run an unlabelled diagnostic pass")

        def encode_teacher(row):
            """Raw Mimi latents of the row's target recording, exactly as training caches them:
            resample to the codec rate with the serving bridge's convert_audio (panel audio is
            16 kHz MLS FLAC; the codec runs at 24 kHz), then encode - same path as voice_latents."""
            import soundfile as sf
            from pocket_tts.data.audio_utils import convert_audio

            key = str(row.get("audio"))
            if key not in teacher_cache:
                wave, sr = sf.read(key, dtype="float32", always_2d=True)
                wave = torch.from_numpy(np.ascontiguousarray(wave.T.copy())).mean(0, keepdim=True)
                expected = int(getattr(mimi, "sample_rate", 24000) or 24000)
                wave = convert_audio(wave, sr, expected, 1)
                with torch.no_grad():
                    lat = mimi.encode_to_latent(wave[None].to(dev).float())
                teacher_cache[key] = lat[0].detach().cpu()
            return teacher_cache[key]

        with torch.no_grad():
            if boundary_events is None:
                emb, lens = cpe.encode_texts([ipa], languages=[language])
            else:
                try:
                    emb, lens = cpe.encode_texts([ipa], languages=[language],
                                                 boundary_events=[boundary_events],
                                                 boundary_known=[boundary_known])
                except TypeError as exc:
                    raise RuntimeError("encoder does not accept boundary events; "
                                       "this generate cannot reproduce the pinned evaluator") from exc
            n_seg = int(lens[0])
            t_emb = emb[0, :n_seg].to(dev, dtype)
            v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype),
                              flow_lm.speaker_proj_weight)[0]
            n_b, n_v = int(flow_lm.bos_before_voice[0].shape[0]), int(v_emb.shape[0])
            row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
            R = rows_for(c_flow, c_eos, fr2)
            rows = [row_cond, flow_lm.bos_before_voice[0]] if R == 2 else [row_cond]
            width = max(r.shape[0] for r in rows)
            pads = [width - r.shape[0] for r in rows]
            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r

            # ---- teacher inputs (TF / fixed teacher mode): raw -> normalised, as in training
            teacher_raw = teacher_norm = seq = None
            if teacher:
                raw = teacher_latents
                if raw is None and teacher_by_filename:
                    raw = teacher_by_filename.get(name)
                if raw is None:
                    row = rows_by_filename.get(name)
                    if row is None:
                        raise RuntimeError(f"cfg_tomography: pass {spec_name} needs teacher latents for "
                                           f"{name!r} but no panel row / teacher tensor is available")
                    raw = encode_teacher(row)
                raw = raw.detach().float().cpu()
                if raw.ndim == 3 and raw.shape[0] == 1:
                    raw = raw[0]
                if raw.ndim != 2 or raw.shape[1] != flow_lm.ldim:
                    raise ValueError(f"teacher latents must be [T, {flow_lm.ldim}], got {tuple(raw.shape)}")
                teacher_raw = raw
                mean = flow_lm.emb_mean.detach().float().cpu()
                std = flow_lm.emb_std.detach().float().cpu()
                teacher_norm = (raw - mean) / std
                bos_row = flow_lm.bos_emb.view(-1).detach().float().cpu()
                pad_row = torch.zeros(flow_lm.ldim)          # normalised-space zero (raw = emb_mean)
                seq = teacher_sequence(list(teacher_norm), bos_row, pad_row, n_post=shad)
                total_steps = len(seq)
            else:
                total_steps = int(max_frames) + shad

            state = init_states(flow_lm, R, width + total_steps + 2)
            pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)
            x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            eos_head = lambda row: float(flow_lm.out_eos(row).squeeze().item())  # noqa: E731

            logs = {k: [] for k in ("eos_cond", "eos_uncond", "eos_flow", "eos_eos", "z_cond_norm",
                                    "z_uncond_norm", "z_flow_norm", "z_diff_norm", "z_cos",
                                    "x_lat_norm", "x_lat_step_norm")}
            first, countdown, kept = True, -1, []
            ended, in_shadow, shadow_left, primary_stop, prev_x = False, False, 0, None, None
            for step in range(total_steps):
                inp = flow_lm.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                out = flow_lm.out_norm(flow_lm.transformer(inp, state))
                if flow_lm.z_proj is not None:
                    out = flow_lm.z_proj(out)
                increment_steps(flow_lm, state, increment=inp.shape[1])
                z_all = out[:, -1].float()
                z_cond = z_all[0]
                if R == 2:
                    z_uncond = z_all[1]
                    e_cond, e_uncond, z_flow, e_flow, e_eos = eos_decompose(z_cond, z_uncond, c_flow, c_eos, eos_head)
                    n_c, n_u = float(z_cond.norm()), float(z_uncond.norm())
                    n_f, n_d = float(z_flow.norm()), float((z_cond - z_uncond).norm())
                    cos = float((z_cond @ z_uncond) / (n_c * n_u)) if n_c > 0 and n_u > 0 else 0.0
                else:
                    e_cond = e_uncond = e_flow = e_eos = eos_head(z_cond)
                    z_flow = z_cond
                    n_c, n_u, n_f, n_d, cos = float(z_cond.norm()), float("nan"), float(z_cond.norm()), float("nan"), float("nan")
                x0 = x_lat[0].float()
                logs["eos_cond"].append(e_cond)
                logs["eos_uncond"].append(e_uncond)
                logs["eos_flow"].append(e_flow)
                logs["eos_eos"].append(e_eos)
                logs["z_cond_norm"].append(n_c)
                logs["z_uncond_norm"].append(n_u)
                logs["z_flow_norm"].append(n_f)
                logs["z_diff_norm"].append(n_d)
                logs["z_cos"].append(cos)
                logs["x_lat_norm"].append(float(x0.norm()))
                logs["x_lat_step_norm"].append(0.0 if prev_x is None else float((x0 - prev_x).norm()))
                prev_x = x0.detach().clone()

                if teacher:
                    if step + 1 < total_steps:
                        x_lat = seq[step + 1].to(dev, dtype).view(1, 1, -1).expand(R, 1, -1).contiguous()
                    continue
                noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z_flow.dtype)
                latent = decode(partial(flow_lm.flow_net, z_flow), noise, n_steps)
                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
                if in_shadow:                       # logged only: no kept latent, no countdown change
                    shadow_left -= 1
                    if shadow_left <= 0:
                        break
                    continue
                if e_eos > eos_threshold and countdown < 0:
                    countdown = int(eos_countdown)
                if countdown > 0:
                    countdown -= 1
                if countdown == 0:
                    ended, primary_stop = True, step
                    if shad <= 0:
                        break
                    in_shadow, shadow_left = True, shad
                    continue
                kept.append(latent[0].detach().cpu())
                if step + 1 >= int(max_frames):
                    break

            # ---- waveform: free passes from kept latents; teacher passes are a codec reconstruction
            if teacher:
                lat_norm = teacher_norm.clone()
                lat_raw = teacher_raw.clone()
                primary_stop = int(teacher_raw.shape[0])
                ended = True
            elif kept:
                lat_norm = torch.stack(kept, dim=0)
                lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
            else:
                lat_norm = torch.zeros(0, flow_lm.ldim)
                lat_raw = torch.zeros(0, flow_lm.ldim)
            if int(lat_raw.shape[0]) > 0:
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                wav = audio[0, 0].detach().float().cpu().numpy().copy()
            else:
                wav = np.zeros(0, dtype=np.float32)

        logged = len(logs["eos_eos"])
        if teacher:
            primary_logged = int(teacher_raw.shape[0]) + 1
            kept_frames = int(teacher_raw.shape[0])
        elif ended:
            primary_logged = int(primary_stop) + 1
            kept_frames = int(primary_stop)
        else:
            primary_logged = logged
            kept_frames = int(lat_raw.shape[0])
        primary_trace = logs["eos_eos"][:primary_logged]

        if not is_parity and name is not None:
            diag_dir.mkdir(parents=True, exist_ok=True)
            safe = Path(str(name)).name
            if not safe:
                raise RuntimeError(f"cfg_tomography: unusable panel filename {name!r}")
            eos_cond_a = np.asarray(logs["eos_cond"], dtype="float32")
            eos_uncond_a = np.asarray(logs["eos_uncond"], dtype="float32")
            eos_eos_a = np.asarray(logs["eos_eos"], dtype="float32")
            np.savez_compressed(
                diag_dir / f"{safe}__{spec_name}.npz",
                eos_cond=eos_cond_a, eos_uncond=eos_uncond_a,
                eos_flow=np.asarray(logs["eos_flow"], dtype="float32"),
                eos_eos=eos_eos_a, eos_guided=eos_eos_a, delta_eos=eos_cond_a - eos_uncond_a,
                z_cond_norm=np.asarray(logs["z_cond_norm"], dtype="float32"),
                z_uncond_norm=np.asarray(logs["z_uncond_norm"], dtype="float32"),
                z_flow_norm=np.asarray(logs["z_flow_norm"], dtype="float32"),
                z_diff_norm=np.asarray(logs["z_diff_norm"], dtype="float32"),
                z_cos=np.asarray(logs["z_cos"], dtype="float32"),
                x_lat_norm=np.asarray(logs["x_lat_norm"], dtype="float32"),
                x_lat_step_norm=np.asarray(logs["x_lat_step_norm"], dtype="float32"),
                lat=lat_norm.float().numpy().astype("float16"),
                layout=np.asarray([n_b, n_v, n_seg], dtype="int32"),
                primary_stop_frame=np.asarray(-1 if primary_stop is None else int(primary_stop)),
                kept_frames=np.asarray(kept_frames), logged_frames=np.asarray(logged),
                ended=np.asarray(bool(ended)), hit_max_frames=np.asarray(not ended),
                mode=np.asarray("teacher" if teacher else "free"), pass_name=np.asarray(spec_name),
                filename=np.asarray(str(name)), cfg_flow=np.asarray(float(c_flow)),
                cfg_eos=np.asarray(float(c_eos)), force_r2=np.asarray(bool(fr2)),
                rows=np.asarray(int(R)), shadow_frames=np.asarray(int(shad)),
                teacher_frames=np.asarray(int(teacher_raw.shape[0]) if teacher else -1),
                eos_threshold=np.asarray(float(eos_threshold)),
                eos_countdown=np.asarray(int(eos_countdown)), seed=np.asarray(int(seed)))
        return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]),
                "hit_max_frames": not ended, "segment_length": n_seg,
                "eos_trace": [round(x, 3) for x in primary_trace],
                "mode": "teacher" if teacher else "free", "pass_name": spec_name,
                "primary_stop_frame": -1 if primary_stop is None else int(primary_stop),
                "logged_frames": int(logged)}

    return generate


# ----------------------------------------------------------------------------- CLI

def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True, help="manifest .jsonl with filename/ipa/audio rows")
    ap.add_argument("--items", required=True, help="JSON file (or inline JSON list) of panel filenames")
    ap.add_argument("--passes", default=",".join(PASS_ORDER))
    ap.add_argument("--out-dir", type=Path, required=True, help="per item/pass .npz files + instrument.json go here; "
                                                              "evaluator outputs go to <out-dir>/evaluator")
    ap.add_argument("--evaluator", type=Path, default=Path(__file__).resolve().parents[2] / "scripts" / "eval_upb_native.py",
                    help="pinned evaluator module to monkeypatch (never edited)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--cpe-root", type=Path, default=None)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--eos-threshold", type=float, default=-1.0)
    ap.add_argument("--eos-countdown", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--shadow-frames", type=int, default=8)
    ap.add_argument("--lang-mode", choices=("true", "null"), default="true")
    ap.add_argument("--weights", choices=("raw", "ema"), default="raw")
    ap.add_argument("--unknown-language", choices=("error", "null"), default="error")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.shadow_frames < 0:
        ap.error("--shadow-frames must be >= 0")
    passes = parse_passes(args.passes)
    items = load_items(args.items)
    out_dir, evaluator = Path(args.out_dir), Path(args.evaluator).resolve()

    panel_rows = [json.loads(x) for x in Path(args.panel).read_text(encoding="utf-8").splitlines() if x.strip()]
    by_filename = {}
    for row in panel_rows:
        fn = str(row.get("filename", ""))
        if fn in by_filename:
            raise SystemExit(f"cfg_tomography: duplicate panel filename {fn!r}")
        by_filename[fn] = row
    missing = [x for x in items if x not in by_filename]
    if missing:
        raise SystemExit(f"cfg_tomography: items not in panel: {missing}")
    if len(set(items)) != len(items):
        raise SystemExit("cfg_tomography: duplicate filenames in --items")
    selected = [by_filename[x] for x in items]
    index = {(str(Path(r["prompt_audio"]).resolve()), str(r["ipa"])): str(r["filename"])
             for r in selected if r.get("prompt_audio")}
    rows_by_filename = {str(r["filename"]): r for r in selected}

    out_dir.mkdir(parents=True, exist_ok=True)
    filtered = out_dir / "panel_items.jsonl"
    filtered.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    eval_out = out_dir / "evaluator"

    spec = importlib.util.spec_from_file_location("eval_upb_native", evaluator)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sys.path.insert(0, str(evaluator.parent))
    sys.path.insert(0, str(args.cpe_root or getattr(ev, "DEFAULT_CPE_ROOT", "")))
    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving

    original = serving.PhonemeBatchTTS.voice_latents

    def voice_latents(self, path, *a, **k):
        CAPTURE["prompt"] = str(Path(path).resolve())
        return original(self, path, *a, **k)

    serving.PhonemeBatchTTS.voice_latents = voice_latents
    ev.generate = make_generate_diag(out_dir, index, rows_by_filename, schedule=True,
                                     shadow_frames=args.shadow_frames)

    script_sha = _sha256(Path(__file__))
    (out_dir / "instrument.json").write_text(json.dumps({
        "status": "DIAGNOSTIC",
        "script": str(Path(__file__).resolve()), "script_sha256": script_sha, "wrapper_sha256": script_sha,
        "evaluator": str(evaluator), "evaluator_sha256": _sha256(evaluator),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "panel": str(Path(args.panel).resolve()), "panel_sha256": _sha256(Path(args.panel)),
        "items": items, "passes": list(passes),
        "pass_specs": {p: {**PASS_SPECS[p], "shadow_frames": args.shadow_frames,
                           "evaluator_cfg_sentinel": PASS_SENTINEL_CFG[p]} for p in passes},
        "fields": FIELD_DESCRIPTIONS,
        "shadow_semantics": "primary stop, kept latents, waveform and returned eos_trace are decided before "
                            "any shadow frame; shadow frames only extend the logged per-frame arrays in each .npz",
        "teacher_semantics": "TF feeds raw target Mimi latents normalised as (raw-mean)/std, with no decode, "
                             "noise draw or countdown; its waveform is the codec reconstruction of the target",
        "evaluator_outputs": str(eval_out),
        "note": "evaluator --cfg values are PASS_SENTINEL_CFG sentinels intercepted by the monkeypatched "
                "generate; the evaluator parity probe (cfg=2.0, max_frames<=60) runs coupled and unrecorded",
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    ev_argv = [str(evaluator), "--checkpoint", str(args.checkpoint), "--model-dir", str(args.model_dir),
               "--pocket-root", str(args.pocket_root), "--phoneme-root", str(args.phoneme_root),
               "--manifest", str(filtered), "--out", str(eval_out),
               "--seed", str(args.seed), "--lang-mode", args.lang_mode, "--temp", str(args.temp),
               "--eos-threshold", str(args.eos_threshold), "--eos-countdown", str(args.eos_countdown),
               "--max-frames", str(args.max_frames), "--voice-sec", str(args.voice_sec),
               "--weights", args.weights, "--unknown-language", args.unknown_language,
               "--device", args.device]
    if args.cpe_root is not None:
        ev_argv += ["--cpe-root", str(args.cpe_root)]
    for p in passes:
        ev_argv += ["--cfg", f"{PASS_SENTINEL_CFG[p]:g}"]
    sys.argv = ev_argv
    return int(ev.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
