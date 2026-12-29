"""Opt-in M-R2 serving wrapper around the CPE bridge loop (2026-12-29 prep).

This module copies the production-relevant loop of
``serving_bridge.generate_with_cpe`` (which mirrors ``PhonemeBatchTTS.stream``:
right-aligned CFG prefix, per-step ``input_linear``/transformer/out_norm/
``z_proj``, ``increment_steps``, guided ``z``, one ``torch.randn`` noise draw,
flow decode, ``out_eos(z)`` countdown) and inserts the M-R2 per-frame control
points. It does NOT fork ``pocket_tts`` and adds no second inference path:

- ``mr2=None`` (default): delegates to ``serving_bridge.generate_with_cpe``
  unchanged, so behaviour is bit-exact by construction (no added RNG draws,
  no added tensor ops, no controller/head/verifier calls). The receipt is
  derived from the bridge return dict only.
- ``mr2=Mr2Config(...)``: runs the copied loop with per-frame collection
  (native EOS logit, ``r_cap``/``r_frac`` progress hooks, ending hook,
  post-decode RMS, verifier aggregate), steps a ``StreamingController``
  (``reviews/20261229_c3/controller.py`` presets R/M2) once per emitted
  frame, breaks on ``should_stop``, flushes the streaming Mimi decode,
  and returns ``(waveform, receipt)``.

Causal indexing (controller serving contract): progress/ending/EOS signals
for frame ``t`` are computed from ``z`` BEFORE latent ``t`` is sampled;
``rms_db``/verifier signals for frame ``t`` exist only AFTER latent ``t``
is Mimi-decoded. Because streaming decode is quantised to
``Mr2Config.chunk_latents`` latents (default 2, Track-A harness parity),
the controller step for frame ``t`` happens after frame ``t`` (and up to
``chunk_latents - 1`` later frames) has been sampled. A stop verdict
truncates kept latents and chunk audio to ``StepResult.frame`` inclusive;
the discarded frames' compute is spent but never emitted.

Heads and verifier are callback protocols (LAN Stage-3 plugs trained nets
in without restructuring): ``ProgressHeads`` (``r_cap`` feeds the
controller; ``r_frac`` is divergence-audit only), ``EndingHead``,
``Verifier``. Callbacks MUST NOT draw from the global torch RNG (use a
private ``torch.Generator`` or deterministic compute): the wrapper never
reseeds after the bridge-identical seeding at request start.

Batching: the mirrored loop is single-utterance (internal CFG batch
R in {1, 2} only), exactly like the bridge and upstream
``TTSModel.generate_audio_stream`` (batch size 1, not thread-safe).
``generate_batch_with_cpe_mr2`` is a documented sequential per-row loop
with a fresh controller/verifier/state per row; there is no padded
multi-utterance tensor batching (LAN item, see SERVING_AUDIT.md).
"""
from __future__ import annotations

import importlib.util
import math
import os
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Iterator, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as Fn

__all__ = [
    "FrameSignals",
    "StepResult",
    "StreamingController",
    "ControllerConfig",
    "preset_config",
    "ProgressHeads",
    "EndingHead",
    "VerifierFrame",
    "Verifier",
    "Mr2Config",
    "generate_with_cpe_mr2",
    "stream_with_cpe_mr2",
    "generate_batch_with_cpe_mr2",
]

# --------------------------------------------------------------------------
# Controller types (reviews/20261229_c3/controller.py, promoted later by LAN)
# --------------------------------------------------------------------------
_CTRL_MOD = None


def _load_controller_module():
    """Load controller.py under the CANONICAL name "controller" (shared
    FrameSignals/Enum identity with any other loader in the process).
    Fail closed: an explicit UPB_MR2_CONTROLLER_PATH that does not exist
    is an error, never a silent fallback (Neon review 2026-12-29)."""
    global _CTRL_MOD
    if _CTRL_MOD is not None:
        return _CTRL_MOD
    import sys as _sys

    existing = _sys.modules.get("controller")
    if existing is not None and hasattr(existing, "StreamingController"):
        _CTRL_MOD = existing
        return existing
    here = Path(__file__).resolve().parent
    env = os.environ.get("UPB_MR2_CONTROLLER_PATH")
    if env:
        cand = Path(env)
        if not cand.is_file():
            raise ImportError(f"UPB_MR2_CONTROLLER_PATH set but not found: {cand}")
        candidates = [cand]
    else:
        candidates = [here / "controller.py"]  # future LAN promotion target
        parents = Path(__file__).resolve().parents
        if len(parents) > 3:
            candidates.append(parents[3] / "reviews" / "20261229_c3" / "controller.py")
    for cand in candidates:
        if not cand.is_file():
            continue
        spec = importlib.util.spec_from_file_location("controller", cand)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        _sys.modules["controller"] = mod
        _sys.modules.setdefault("upb_mr2_controller", mod)
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            _sys.modules.pop("controller", None)
            raise
        _CTRL_MOD = mod
        return mod
    raise ImportError(
        "M-R2 StreamingController not found; searched: "
        + ", ".join(str(c) for c in candidates)
        + ". Set UPB_MR2_CONTROLLER_PATH or promote controller.py next to serving_mr2.py."
    )


def __getattr__(name):
    # Lazy re-export of controller types so OFF-only importers never pay/load.
    if name in ("FrameSignals", "StepResult", "StreamingController", "ControllerConfig", "preset_config"):
        return getattr(_load_controller_module(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --------------------------------------------------------------------------
# Callback protocols (Stage-3 plug points)
# --------------------------------------------------------------------------
@runtime_checkable
class ProgressHeads(Protocol):
    """Per-frame progress heads on ``z_cond.float()`` (CFG cond row; the only
    row when CFG is off). ``r_cap`` MUST be post-sigmoid remaining fraction
    in [0, 1] (training semantics; raw logits fail closed in the controller).
    ``r_frac`` is collected for divergence audit only and never fed to the
    controller. Return None when a head is unavailable (fail-closed path:
    the controller latches uncertain for presets that require progress)."""

    def r_cap(self, z_cond: torch.Tensor) -> float | None: ...
    def r_frac(self, z_cond: torch.Tensor) -> float | None: ...


@runtime_checkable
class EndingHead(Protocol):
    """Acoustic-ending head: raw (pre-sigmoid) logit on ``z_cond.float()``."""

    def __call__(self, z_cond: torch.Tensor) -> float | None: ...


@dataclass
class VerifierFrame:
    """One frame of Tier-2 verifier aggregate (mirrors FrameSignals fields).
    All-None means verifier unavailable -> controller fail-closed when the
    preset uses the verifier."""

    ver_completed: bool | None = None
    ver_llr_ok: bool | None = None
    ver_llr_win: float | None = None
    ver_repeat: bool = False
    ver_oov_frac: float | None = None
    ver_vad_active: bool | None = None


@runtime_checkable
class Verifier(Protocol):
    """Known-text Tier-2 verifier, fed decoded audio continuously from
    frame 0 (DP prefix state: late starts are invalid, MR2_PROTOCOL.md).
    One instance per request (or sequential reuse: wrapper calls
    ``reset()`` at request start when present). ``close()`` when present
    is called exactly once at request exit (normal, cancel, or error)."""

    def observe_audio(self, pcm: np.ndarray, first_frame: int) -> None: ...
    def frame_signals(self, frame_index: int) -> VerifierFrame | None: ...


@dataclass
class Mr2Config:
    """Opt-in M-R2 configuration. ``controller`` must be a fresh
    ``StreamingController`` per request (terminal latch)."""

    controller: object
    progress: ProgressHeads | None = None
    ending: EndingHead | None = None
    verifier: Verifier | None = None
    collect_branch_eos: bool = False  # extra out_eos(z_cond/z_null) diags (ON only, no RNG)
    streaming_waveform: bool = True   # True: waveform = concat of streaming chunks incl. flush
    chunk_latents: int = 2            # harness parity; verdict delay = chunk_latents-1 frames
    on_cleanup: object = None         # callable(receipt) invoked exactly once after validation

    def __post_init__(self):
        if self.controller is None:
            raise ValueError("Mr2Config.controller is required (fresh StreamingController per request)")
        if self.chunk_latents < 1:
            raise ValueError("chunk_latents must be >= 1")


# --------------------------------------------------------------------------
# pocket_tts helpers (same lazy imports as serving_bridge; injectable seam)
# --------------------------------------------------------------------------
class _PocketHelpers:
    """Default helper bundle resolved from pocket_tts, mirroring
    ``serving_bridge._decode_fn`` + stateful_module imports. Tests/LAN may
    inject any object with ``decode_fn(flow_type)``, ``init_states`` and
    ``increment_steps`` attributes via the ``helpers=`` keyword."""

    @staticmethod
    def decode_fn(flow_type: str):
        from pocket_tts.models import flow_lm as F

        return {
            "lsd": F.lsd_decode,
            "flow_matching": F.ot_decode,
            "drifting": F.drifting_decode,
            "pointwise": F.pointwise_decode,
        }[flow_type]

    @staticmethod
    def init_states(model, batch_size, sequence_length):
        from pocket_tts.modules.stateful_module import init_states

        return init_states(model, batch_size, sequence_length)

    @staticmethod
    def increment_steps(model, state, increment=1):
        from pocket_tts.modules.stateful_module import increment_steps

        increment_steps(model, state, increment=increment)


def _right_align(widths):
    w = max(widths)
    return w, [w - x for x in widths]


def _rms_db(pcm: np.ndarray, j: int, spf: int) -> float:
    seg = pcm[j * spf:(j + 1) * spf]
    if len(seg) == 0:
        return -80.0
    r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    if r == 0.0:
        return -80.0  # finite silence encoding (controller contract); NaN propagates
    return 20.0 * math.log10(r) if math.isfinite(r) else float("nan")


def _completeness(reason: str, source: str) -> str:
    if source == "native_eos":
        return "native_eos_unverified"
    if reason.startswith("COMPLETE"):
        return "complete"
    if reason == "CANCELLED":
        return "cancelled"
    return "failed"


def _off_receipt(bridge_ret: dict, max_frames: int) -> dict:
    frames = int(bridge_ret["frames"])
    ended = not bool(bridge_ret["hit_max_frames"])
    reason = "COMPLETE_NATIVE_EOS" if ended else "FAILED_BOUNDED"
    return {
        "termination_reason": reason,
        "termination_source": "legacy_bridge",
        "completeness": "native_eos_unverified" if ended else "failed",
        "unstepped_frames": 0,
        "controller_state": None,
        "controller_frame": None,
        "stop_frame": frames - 1,
        "frames": frames,
        "hit_max_frames": bool(bridge_ret["hit_max_frames"]),
        "segment_length": bridge_ret["segment_length"],
        "cpe_prefill_ms": bridge_ret["cpe_prefill_ms"],
        "decode_ms": bridge_ret["decode_ms"],
        "latents_raw": bridge_ret["latents_raw"],
        "waveform": bridge_ret["waveform"],
        "trail": [],
        "eos_trace": [],
        "native_eos_frame": None,
        "overhead_ms": {"heads": 0.0, "rms_decode": 0.0, "controller_step": 0.0},
        "mr2_enabled": False,
        "preset": None,
        "resources_released": True,
        "cancelled": False,
    }


def _core_gen(
    flow_lm,
    cpe,
    ipa,
    voice_latents,
    *,
    language,
    mimi,
    cfg,
    temp,
    eos_threshold,
    eos_countdown,
    n_steps,
    max_frames,
    seed,
    boundary_events,
    boundary_known,
    mr2: Mr2Config,
    helpers,
    receipt_out,
    native_eos_authority: bool = False,
):
    """Copied bridge loop with M-R2 control points. Yields decoded audio
    chunks (``np.ndarray`` float32 mono) in emission order; returns receipt.
    With ``streaming_waveform=False`` chunks are sensing-only (the sync
    caller re-decodes single-shot); streaming callers must not use that mode.
    """
    ctrl_mod = _load_controller_module()
    FrameSignals = ctrl_mod.FrameSignals
    controller = mr2.controller
    ctrl_cfg = controller.config
    receipt: dict = {
        "termination_reason": "FAILED_BOUNDED",
        "termination_source": "initializing",
        "completeness": "failed",
        "controller_state": None,
        "controller_frame": None,
        "stop_frame": -1,
        "frames": 0,
        "hit_max_frames": True,
        "segment_length": 0,
        "cpe_prefill_ms": 0.0,
        "decode_ms": 0.0,
        "waveform": None,
        "trail": [],
        "eos_trace": [],
        "native_eos_frame": None,
        "unstepped_frames": 0,
        "overhead_ms": {"heads": 0.0, "rms_decode": 0.0, "controller_step": 0.0, "verifier": 0.0},
        "mr2_enabled": True,
        "preset": getattr(ctrl_cfg, "name", None),
        "resources_released": False,
        "cancelled": False,
    }
    kept: list = []
    pending: list = []
    chunk_lat: list = []
    state = None
    mstate_stream = None
    entered = False
    cleaned = False
    cancelled = False
    try:
        # Fail-closed validation BEFORE seeding (no RNG consumed on error).
        if int(ctrl_cfg.max_frames) > int(max_frames):
            raise ValueError(
                f"controller max_frames ({ctrl_cfg.max_frames}) exceeds generation "
                f"max_frames ({max_frames}); set them equal (controller must bound the loop)"
            )
        if getattr(ctrl_cfg, "use_rms", False) and mimi is None:
            raise ValueError("controller preset uses RMS but mimi=None (no decoded audio)")
        if mr2.verifier is not None and mimi is None:
            raise ValueError("verifier requires decoded audio but mimi=None")
        entered = True

        init_states = helpers.init_states
        increment_steps = helpers.increment_steps
        decode = helpers.decode_fn(flow_lm.flow_type)
        dev = flow_lm.bos_emb.device
        dtype = flow_lm.bos_emb.dtype

        if (boundary_events is None) != (boundary_known is None):
            raise ValueError("boundary_events and boundary_known must be supplied together")
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        with torch.no_grad():
            t0 = time.perf_counter()
            if boundary_events is None:
                t_emb_batch, t_lens = cpe.encode_texts([ipa], languages=[language])
            else:
                t_emb_batch, t_lens = cpe.encode_texts(
                    [ipa], languages=[language], boundary_events=[boundary_events],
                    boundary_known=[boundary_known],
                )
            receipt["cpe_prefill_ms"] = (time.perf_counter() - t0) * 1000.0
            n_seg = int(t_lens[0].item())
            receipt["segment_length"] = n_seg
            t_emb = t_emb_batch[0, :n_seg].to(dev, dtype)

            v_emb = Fn.linear(
                voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype),
                flow_lm.speaker_proj_weight,
            )[0]
            row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)

            use_cfg = cfg != 1.0
            rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
            width, pads = _right_align([r.shape[0] for r in rows])
            R = len(rows)

            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r

            state = init_states(flow_lm, R, width + max_frames + 2)
            pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)

            if mr2.verifier is not None and callable(getattr(mr2.verifier, "reset", None)):
                mr2.verifier.reset()

            ratio = 0
            spf = 0
            if mimi is not None:
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                spf = int(round(getattr(mimi, "sample_rate", 24000) / mimi.frame_rate)) or 1920
                mstate_stream = init_states(mimi, 1, (max_frames + 2) * ratio)

            overhead = receipt["overhead_ms"]
            trail = receipt["trail"]
            eos_trace = receipt["eos_trace"]
            last_result = None
            ended_native = False
            native_frame = None
            numerical = False
            broke = False

            def _decode_chunk(latents_list, first_frame):
                t_d0 = time.perf_counter()
                ch = torch.stack(latents_list, dim=0).unsqueeze(0)
                raw = (ch.float() * flow_lm.emb_std + flow_lm.emb_mean).to(dev, dtype)
                aud = mimi.decode_from_latent(raw, mstate_stream)
                increment_steps(mimi, mstate_stream, increment=ratio * raw.shape[1])
                pcm = aud[0, 0].detach().float().cpu().numpy().copy()
                overhead["rms_decode"] += (time.perf_counter() - t_d0) * 1000.0
                # NOTE (Neon B4): verifier audio is fed per-frame inside
                # _step_pending, never whole-chunk here — a causal verifier
                # must not see frames ahead of the decision for frame t,
                # nor frames discarded after a stop.
                return pcm, [_rms_db(pcm, j, spf) for j in range(len(latents_list))]

            def _step_pending(entries, rms_list, pcm=None, first_frame=None):
                """Step controller once per entry; returns (last_result, stop_frame|None).

                Per-frame verifier feeding (Neon B4): for each entry the
                verifier observes exactly that frame's samples immediately
                before frame_signals(t). A StepResult whose frame is not
                the entry being stepped is a controller-contract violation
                (stale/reused controller): fail closed as FAILED_NUMERICAL
                with stop before the offending frame (Neon B3)."""
                nonlocal last_result, numerical
                stop_at = None
                if first_frame is None:
                    first_frame = int(entries[0]["frame"]) if entries else 0
                for p, rms_j in zip(entries, rms_list):
                    ver = VerifierFrame()
                    if mr2.verifier is not None:
                        t_v0 = time.perf_counter()
                        if pcm is not None and spf > 0:
                            j = int(p["frame"]) - int(first_frame)
                            mr2.verifier.observe_audio(
                                pcm[j * spf:(j + 1) * spf].copy(), int(p["frame"]))
                        got = mr2.verifier.frame_signals(int(p["frame"]))
                        overhead["verifier"] += (time.perf_counter() - t_v0) * 1000.0
                        if got is not None:
                            ver = got
                    sig = FrameSignals(
                        eos_logit=p["eos"],
                        progress_remaining=p["r_cap"],
                        ending_logit=p["ending"],
                        rms_db=float(rms_j),
                        frame_index=int(p["frame"]),
                        ver_completed=ver.ver_completed,
                        ver_llr_ok=ver.ver_llr_ok,
                        ver_llr_win=ver.ver_llr_win,
                        ver_repeat=bool(ver.ver_repeat),
                        ver_oov_frac=ver.ver_oov_frac,
                        ver_vad_active=ver.ver_vad_active,
                    )
                    t_s0 = time.perf_counter()
                    res = controller.step(sig)
                    overhead["controller_step"] += (time.perf_counter() - t_s0) * 1000.0
                    last_result = res
                    entry = {
                        "frame": int(p["frame"]),
                        "eos_logit": p["eos"],
                        "r_cap": p["r_cap"],
                        "r_frac": p["r_frac"],
                        "ending_logit": p["ending"],
                        "rms_db": float(rms_j),
                        "controller_state": res.state.value,
                        "should_stop": bool(res.should_stop),
                    }
                    if mr2.collect_branch_eos:
                        entry["eos_cond"] = p.get("eos_cond")
                        entry["eos_null"] = p.get("eos_null")
                    if mr2.verifier is not None:
                        entry["ver_completed"] = ver.ver_completed
                        entry["ver_llr_ok"] = ver.ver_llr_ok
                        entry["ver_llr_win"] = ver.ver_llr_win
                        entry["ver_repeat"] = bool(ver.ver_repeat)
                        entry["ver_oov_frac"] = ver.ver_oov_frac
                        entry["ver_vad_active"] = ver.ver_vad_active
                    trail.append(entry)
                    if res.should_stop:
                        if int(res.frame) != int(p["frame"]):
                            # Controller-contract violation (Neon B3): never
                            # emit a negative/retroactive slice. Fail closed:
                            # stop BEFORE this frame, mark numerical failure.
                            numerical = True
                            stop_at = int(p["frame"]) - 1
                            del kept[int(p["frame"]):]
                            break
                        stop_at = int(p["frame"])
                        # Inclusive semantics: emit through stop frame only.
                        del kept[stop_at + 1:]
                        break
                return last_result, stop_at

            x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            first = True
            countdown = -1
            t_dec0 = time.perf_counter()
            for frame in range(max_frames):
                inp = flow_lm.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                out = flow_lm.out_norm(flow_lm.transformer(inp, state))
                if flow_lm.z_proj is not None:
                    out = flow_lm.z_proj(out)
                increment_steps(flow_lm, state, increment=inp.shape[1])

                z_all = out[:, -1].float()
                z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                z_cond = z_all[0:1].clone()  # never alias z for head callbacks

                t_h0 = time.perf_counter()
                r_cap = r_frac = ending = None
                if mr2.progress is not None:
                    v = mr2.progress.r_cap(z_cond)
                    r_cap = None if v is None else float(v)
                    v = mr2.progress.r_frac(z_cond)
                    r_frac = None if v is None else float(v)
                if mr2.ending is not None:
                    v = mr2.ending(z_cond)
                    ending = None if v is None else float(v)
                overhead["heads"] += (time.perf_counter() - t_h0) * 1000.0

                noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
                latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
                eos_val = float(flow_lm.out_eos(z).squeeze().item())
                eos_trace.append(eos_val)
                eos_cond = eos_null = None
                if mr2.collect_branch_eos and use_cfg:
                    eos_cond = float(flow_lm.out_eos(z_all[0:1]).squeeze().item())
                    eos_null = float(flow_lm.out_eos(z_all[1:2]).squeeze().item())

                # Finiteness BEFORE any EOS logic (Neon B6): a +inf EOS
                # must never classify as COMPLETE_NATIVE_EOS.
                if not (bool(torch.isfinite(latent).all()) and math.isfinite(eos_val)):
                    numerical = True
                    broke = True
                    break  # harness parity: non-finite frame is not kept/stepped

                # Native EOS authority (Neon B1): with M-R2 ON the legacy
                # countdown break is DISABLED by default so the controller
                # observes every frame (including would-be EOS frames) and
                # no frame is silently preempted unstepped. Opt-in only.
                if native_eos_authority:
                    if eos_val > eos_threshold and countdown < 0:
                        countdown = int(eos_countdown)
                    if countdown > 0:
                        countdown -= 1
                    if countdown == 0:
                        ended_native = True
                        native_frame = int(frame)
                        broke = True
                        break  # bridge parity: EOS-break latent is not kept

                kept.append(latent[0].detach().cpu())
                pending.append({
                    "frame": int(frame), "eos": eos_val, "r_cap": r_cap,
                    "r_frac": r_frac, "ending": ending,
                    "eos_cond": eos_cond, "eos_null": eos_null,
                })
                chunk_lat.append(latent[0].detach())
                nxt = latent[:, None, :].to(dtype)
                x_lat = nxt.expand(R, 1, -1).contiguous()

                if mimi is None:
                    # No decoded audio (valid only when preset does not use
                    # RMS and no verifier — enforced in validation): step
                    # the controller IN the loop per frame (Neon B2) so it
                    # can actually stop early. rms_db is the silence code
                    # and is ignored by non-RMS presets.
                    _res, stop_at = _step_pending(list(pending), [-80.0] * len(pending))
                    pending.clear()
                    chunk_lat.clear()
                    if stop_at is not None:
                        broke = True
                        break
                if mimi is not None and len(chunk_lat) >= mr2.chunk_latents:
                    first_frame = int(pending[0]["frame"])
                    entries = list(pending)
                    pcm, rms_list = _decode_chunk(list(chunk_lat), first_frame)
                    chunk_lat.clear()
                    _res, stop_at = _step_pending(entries, rms_list, pcm, first_frame)
                    pending.clear()
                    if stop_at is not None:
                        emit_n = max(0, (stop_at + 1) - first_frame)
                        audio = pcm[:emit_n * spf] if spf > 0 else pcm
                        if len(audio) > 0:
                            yield audio
                        broke = True
                        break
                    if len(pcm) > 0:
                        yield pcm
            else:
                broke = False
            receipt["decode_ms"] = (time.perf_counter() - t_dec0) * 1000.0
            receipt["native_eos_frame"] = native_frame

            # Drain: flush-decode the pending partial chunk (normal/native/
            # bounded exits). Cancelled requests never reach here. On
            # numerical failure the unstepped tail is DISCARDED, never
            # yielded unverified (Neon B7).
            if pending:
                entries = list(pending)
                pending.clear()
                if numerical:
                    receipt["unstepped_frames"] = len(entries)
                    if entries and kept:
                        del kept[len(kept) - len(entries):]
                    chunk_lat.clear()
                else:
                    if mimi is not None and chunk_lat:
                        first_frame = int(entries[0]["frame"])
                        pcm, rms_list = _decode_chunk(list(chunk_lat), first_frame)
                        chunk_lat.clear()
                    else:
                        pcm, rms_list = None, [-80.0] * len(entries)
                        first_frame = int(entries[0]["frame"])
                    _res, stop_at = _step_pending(entries, rms_list, pcm, first_frame)
                    if pcm is not None and len(pcm) > 0:
                        if stop_at is not None and spf > 0:
                            emit_n = max(0, (stop_at + 1) - int(entries[0]["frame"]))
                            pcm = pcm[:emit_n * spf]
                        if len(pcm) > 0:
                            yield pcm

            # Termination precedence: numerical > controller > native > bounded.
            if numerical:
                receipt["termination_reason"] = "FAILED_NUMERICAL"
                receipt["termination_source"] = "wrapper_numerical_check"
            elif last_result is not None and last_result.should_stop:
                receipt["termination_reason"] = last_result.reason.value
                receipt["termination_source"] = "controller"
                receipt["controller_state"] = last_result.state.value
                receipt["controller_frame"] = int(last_result.frame)
            elif ended_native:
                receipt["termination_reason"] = "COMPLETE_NATIVE_EOS"
                receipt["termination_source"] = "native_eos"
            else:
                receipt["termination_reason"] = "FAILED_BOUNDED"
                receipt["termination_source"] = "max_frames"
            if last_result is not None and receipt["controller_state"] is None:
                receipt["controller_state"] = last_result.state.value
                receipt["controller_frame"] = int(last_result.frame)
            receipt["completeness"] = _completeness(
                receipt["termination_reason"], receipt["termination_source"])
            # hit_max_frames is decided AFTER drain (Neon B2): true only
            # when the loop genuinely exhausted the frame budget.
            receipt["hit_max_frames"] = receipt["termination_reason"] == "FAILED_BOUNDED"
            return receipt
    except GeneratorExit:
        cancelled = True
        receipt["termination_reason"] = "CANCELLED"
        receipt["termination_source"] = "cancelled"
        receipt["completeness"] = "cancelled"
        receipt["cancelled"] = True
        raise
    except Exception:
        receipt["termination_reason"] = "FAILED_EXECUTION"
        receipt["termination_source"] = "exception"
        receipt["completeness"] = "failed"
        raise
    finally:
        state = None
        mstate_stream = None
        chunk_lat.clear()
        pending.clear()
        receipt["resources_released"] = True
        receipt["cancelled"] = bool(cancelled or receipt.get("cancelled"))
        receipt["frames"] = len(kept)
        receipt["stop_frame"] = len(kept) - 1
        if "latents_raw" not in receipt:
            if kept:
                lat_norm = torch.stack(kept, dim=0)
                receipt["latents_raw"] = (
                    lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu())
            else:
                receipt["latents_raw"] = torch.zeros(0, flow_lm.ldim, dtype=torch.float32)
        if entered and not cleaned:
            cleaned = True
            if mr2.on_cleanup is not None:
                try:
                    mr2.on_cleanup(receipt)
                except Exception as e:  # hook failure must not mask the request outcome
                    receipt["cleanup_error"] = repr(e)
            # Verifier lifecycle is CALLER-owned (Neon review): the wrapper
            # calls reset() at request start and never close(), so a
            # verifier may be reused sequentially across requests/batch
            # rows. The caller closes resources when done.
        if receipt_out is not None:
            receipt_out.clear()
            receipt_out.update(receipt)


# --------------------------------------------------------------------------
# Public APIs
# --------------------------------------------------------------------------
def _bridge_kwargs(language, mimi, cfg, temp, eos_threshold, eos_countdown,
                   n_steps, max_frames, seed, boundary_events, boundary_known):
    return dict(language=language, mimi=mimi, cfg=cfg, temp=temp,
                eos_threshold=eos_threshold, eos_countdown=eos_countdown,
                n_steps=n_steps, max_frames=max_frames, seed=seed,
                boundary_events=boundary_events, boundary_known=boundary_known)


def generate_with_cpe_mr2(
    flow_lm,
    cpe,
    ipa,
    voice_latents,
    *,
    language=None,
    mimi=None,
    cfg=2.0,
    temp=0.3,
    eos_threshold=-1.0,
    eos_countdown=1,
    n_steps=1,
    max_frames=375,
    seed=11,
    boundary_events=None,
    boundary_known=None,
    mr2: Mr2Config | None = None,
    helpers=None,
    native_eos_authority: bool = False,
) -> tuple[np.ndarray | None, dict]:
    """Single-utterance generation. Returns ``(waveform, receipt)`` where
    waveform matches ``generate_with_cpe(...)["waveform"]`` (None when
    ``mimi is None``). OFF (``mr2=None``) delegates to the bridge unchanged.
    ON receipt keys are documented in the module docstring/audit; legacy
    bridge keys (``latents_raw``, ``frames``, ``hit_max_frames``,
    ``segment_length``, ``cpe_prefill_ms``, ``decode_ms``) are mirrored."""
    kw = _bridge_kwargs(language, mimi, cfg, temp, eos_threshold, eos_countdown,
                        n_steps, max_frames, seed, boundary_events, boundary_known)
    if mr2 is None:
        if helpers is not None:
            raise ValueError("helpers are only supported with mr2 enabled (OFF delegates unchanged)")
        from .serving_bridge import generate_with_cpe

        ret = generate_with_cpe(flow_lm, cpe, ipa, voice_latents, **kw)
        return ret["waveform"], _off_receipt(ret, max_frames)

    gen = _core_gen(
        flow_lm, cpe, ipa, voice_latents,
        language=language, mimi=mimi, cfg=cfg, temp=temp,
        eos_threshold=eos_threshold, eos_countdown=eos_countdown,
        n_steps=n_steps, max_frames=max_frames, seed=seed,
        boundary_events=boundary_events, boundary_known=boundary_known,
        mr2=mr2, helpers=helpers if helpers is not None else _PocketHelpers,
        receipt_out=None,
        native_eos_authority=native_eos_authority,
    )
    chunks = []
    receipt = None
    while True:
        try:
            chunk = next(gen)
        except StopIteration as stop:
            receipt = stop.value
            break
        if mr2.streaming_waveform:
            chunks.append(chunk)  # sensing-only mode discards chunks (no accumulation)
    if mimi is None:
        audio = None
    elif mr2.streaming_waveform:
        audio = (np.concatenate(chunks).astype(np.float32, copy=False)
                 if chunks else np.zeros(0, dtype=np.float32))
    else:
        # Sensing-only streaming decode; waveform from one single-shot
        # decode over kept latents (controller_gen behaviour, double cost).
        t_f0 = time.perf_counter()
        lat_raw = receipt["latents_raw"]
        if lat_raw.shape[0] == 0:
            audio = np.zeros(0, dtype=np.float32)
        else:
            h = helpers if helpers is not None else _PocketHelpers
            dev = flow_lm.bos_emb.device
            dtype = flow_lm.bos_emb.dtype
            ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
            with torch.no_grad():
                mstate = h.init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                aud = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                h.increment_steps(mimi, mstate, increment=ratio * lat_raw.shape[0])
            audio = aud[0, 0].detach().float().cpu().numpy().copy()
        receipt["overhead_ms"]["final_decode"] = (time.perf_counter() - t_f0) * 1000.0
    receipt["waveform"] = audio
    return audio, receipt


def stream_with_cpe_mr2(
    flow_lm,
    cpe,
    ipa,
    voice_latents,
    *,
    language=None,
    mimi=None,
    cfg=2.0,
    temp=0.3,
    eos_threshold=-1.0,
    eos_countdown=1,
    n_steps=1,
    max_frames=375,
    seed=11,
    boundary_events=None,
    boundary_known=None,
    mr2: Mr2Config,
    helpers=None,
    receipt_out: dict | None = None,
    native_eos_authority: bool = False,
) -> Iterator[np.ndarray]:
    """Streaming variant: yields one audio chunk per decoded chunk
    (``chunk_latents`` frames; default 2 = 160 ms at 12.5 fps), including
    the trimmed flush chunk on normal termination. The receipt is the
    generator return value (``StopIteration.value`` when driven manually)
    and is ALSO written into ``receipt_out`` on every exit path — use
    ``receipt_out`` after ``gen.close()``, where the return value is lost.
    Pull-based backpressure: generation pauses while the consumer does
    not pull; at most one chunk is ever in flight. Closing the generator
    discards the pending partial chunk (<= chunk_latents-1 frames, never
    decoded/emitted) and runs cleanup exactly once."""
    if mr2 is None:
        raise ValueError("stream_with_cpe_mr2 requires mr2=Mr2Config(...); use generate_with_cpe_mr2 for OFF")
    if not mr2.streaming_waveform:
        raise ValueError("streaming requires streaming_waveform=True (single-shot waveform cannot stream)")
    yield from _core_gen(
        flow_lm, cpe, ipa, voice_latents,
        language=language, mimi=mimi, cfg=cfg, temp=temp,
        eos_threshold=eos_threshold, eos_countdown=eos_countdown,
        n_steps=n_steps, max_frames=max_frames, seed=seed,
        boundary_events=boundary_events, boundary_known=boundary_known,
        mr2=mr2, helpers=helpers if helpers is not None else _PocketHelpers,
        receipt_out=receipt_out,
        native_eos_authority=native_eos_authority,
    )


def generate_batch_with_cpe_mr2(
    flow_lm,
    cpe,
    requests,
    *,
    mr2_for_row,
    helpers=None,
    **gen_kwargs,
) -> list[tuple[np.ndarray | None, dict]]:
    """Sequential per-row batch (NOT tensor-batched). ``requests`` is a list
    of dicts with keys ``ipa``, ``voice_latents`` and optional ``language``
    (per-request ``cfg/temp/eos_*/max_frames/seed`` may ride in
    ``gen_kwargs`` only, shared by all rows). ``mr2_for_row(row_index)``
    must return a FRESH ``Mr2Config`` (fresh controller/verifier) per row
    or None for OFF rows. Row i's receipt/result is fully independent of
    row j's (own state, mimi state, controller, RNG seed per row).
    True padded batching with per-row retirement is a LAN item: the
    mirrored loop (bridge + upstream) is batch-size-1 per utterance."""
    results = []
    for i, req in enumerate(requests):
        kw = dict(gen_kwargs)
        kw["language"] = req.get("language", kw.get("language"))
        results.append(generate_with_cpe_mr2(
            flow_lm, cpe, req["ipa"], req["voice_latents"],
            mr2=mr2_for_row(i), helpers=helpers, **kw))
    return results
