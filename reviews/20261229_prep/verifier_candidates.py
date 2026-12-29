"""Tiny causal emission-net candidates for the G-50Hz-v2 verifier.

Computational-feasibility prototypes only — untrained (random init),
no recognition-accuracy claim anywhere in this file or its benchmark.

Contract (consumer: ``reviews/20261229_arch/g50_dp.py``):

- Input: causal log-mel features at 50 Hz, ``[B, T, n_mel]``
  (design target 24 kHz -> STFT 25 ms window / 20 ms hop -> 64 mel bins;
  see :class:`LogMel`).
- Output per subframe: CTC log-probs ``logp[B, T, P+1]`` with index 0 =
  blank and ``1+phone_id`` for phones (P = 64 by default), plus a binary
  VAD logit ``vad[B, T]``. The DP consumes one logp row + one VAD flag
  per subframe; the emission net must therefore be causal and stream.
- Every candidate exposes a batch ``forward`` and a streaming
  ``step(state, chunk)`` with a fixed-size state (``init_state`` /
  state bytes do not grow with T). All candidates are strictly causal:
  output at frame t depends only on frames <= t (tested).

No torchaudio: the mel filterbank is constructed in code (HTK mel
scale, triangular filters) and framing uses ``torch.stft`` with
``center=False`` so frame t covers samples [t*hop, t*hop+window) —
no lookahead beyond the current analysis window.

Candidates:
  1. ``LinearMLPVerifier``   — per-frame MLP, receptive field 1 frame.
  2. ``CausalConvVerifier``  — dilated causal conv stack (k=3,
     dilations 1/2/4/8, receptive field 31 frames = 620 ms of hops).
  3. ``TinyGRUVerifier``     — single-layer GRUCell, hidden 64 or 128;
     unbounded (state-carried) context.
  4. ``ConvGRUHybridVerifier`` — causal conv frontend (RF 7 frames)
     feeding a GRUCell (hidden 64); unbounded context via the GRU.

MAC counting (``macs_per_frame``) is an analytic manual count of
multiply-accumulates in total across the batch (macs_per_frame(batch=B) multiplies the per-element count by B): Linear
in*out, rigid conv Cout*Cin*k, GRU 3*(in*h + h*h), plus the shared
heads. Biases, norms, activations, elementwise GRU gates and the
log-softmax are excluded (they are not MACs); this is stated wherever
the numbers are reported.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
WIN_LENGTH = 600          # 25 ms at 24 kHz
HOP_LENGTH = 480          # 20 ms at 24 kHz -> 50 Hz subframes
N_FFT = 600  # == WIN_LENGTH: segment == window support (no zero-pad offset)
N_MEL = 64
N_PHONES = 64             # P; emission width is P+1 (blank + phones)
LOG_FLOOR = 1e-6


def _hz_to_mel(f: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def _mel_to_hz(m: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mel: int = N_MEL,
                   fmin: float = 20.0, fmax: float | None = None) -> torch.Tensor:
    """HTK triangular mel filterbank, shape [n_mel, n_fft//2 + 1].

    Constructed from first principles (no torchaudio). Filters are
    unit-peak triangles between mel-spaced anchor points; no area
    normalisation is applied (documented, deterministic).
    """
    if fmax is None:
        fmax = sr / 2.0
    fft_freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_pts = _mel_to_hz(torch.linspace(
        _hz_to_mel(torch.tensor(float(fmin))),
        _hz_to_mel(torch.tensor(float(fmax))), n_mel + 2))
    fb = torch.zeros(n_mel, n_fft // 2 + 1)
    for i in range(n_mel):
        left, centre, right = mel_pts[i], mel_pts[i + 1], mel_pts[i + 2]
        up = (fft_freqs - left) / (centre - left).clamp_min(1e-12)
        down = (right - fft_freqs) / (right - centre).clamp_min(1e-12)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def expected_frames(n_samples: int, win_length: int = WIN_LENGTH,
                    hop_length: int = HOP_LENGTH) -> int:
    """Frames produced by center=False STFT framing of n_samples."""
    if n_samples < win_length:
        return 0
    return 1 + (n_samples - win_length) // hop_length


class LogMel(nn.Module):
    """Causal batch log-mel: waveform [B, N] -> [B, T, n_mel] at 50 Hz.

    center=False framing: frame t uses samples [t*hop, t*hop+win), so
    no future samples beyond the current window are ever consumed.
    Batch framing only — a streaming wrapper would buffer the last
    win_length-1 samples; that wrapper is out of scope here.
    """

    def __init__(self, sr: int = SR, win_length: int = WIN_LENGTH,
                 hop_length: int = HOP_LENGTH, n_fft: int = N_FFT,
                 n_mel: int = N_MEL, fmin: float = 20.0):
        super().__init__()
        self.sr, self.win_length = sr, win_length
        self.hop_length, self.n_fft, self.n_mel = hop_length, n_fft, n_mel
        self.register_buffer("mel_fb", mel_filterbank(sr, n_fft, n_mel, fmin))
        self.register_buffer("window", torch.hann_window(win_length))

    def extra_repr(self) -> str:
        return (f"sr={self.sr}, win={self.win_length}, hop={self.hop_length}, "
                f"n_fft={self.n_fft}, n_mel={self.n_mel}")

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.dim() != 2:
            raise ValueError(f"LogMel expects [N] or [B, N], got {tuple(wav.shape)}")
        if wav.shape[1] < self.win_length:
            raise ValueError(f"waveform shorter than one window "
                             f"({wav.shape[1]} < {self.win_length})")
        spec = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop_length,
                          win_length=self.win_length, window=self.window,
                          center=False, return_complex=True)
        power = spec.real ** 2 + spec.imag ** 2          # [B, F, T]
        mel = torch.matmul(self.mel_fb.unsqueeze(0).to(power.dtype), power)
        return torch.log(mel + LOG_FLOOR).transpose(1, 2)  # [B, T, n_mel]


def extract_logmel(wav: torch.Tensor, sr: int = SR, **kw) -> torch.Tensor:
    """One-shot causal log-mel with plain linear resampling to 24 kHz.

    Resampling (only when sr != 24000) is a documented convenience for
    the benchmark, not a production frontend claim.
    """
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if sr != SR:
        n_out = max(1, round(wav.shape[1] * SR / sr))
        wav = F.interpolate(wav.unsqueeze(1), size=n_out, mode="linear",
                            align_corners=False).squeeze(1)
    feat = LogMel(sr=SR, **kw).to(wav.device, wav.dtype)
    return feat(wav)


class SharedHeads(nn.Module):
    """CTC log-probs (blank-first) + VAD logit, shared by all candidates."""

    def __init__(self, hidden: int, n_phones: int = N_PHONES):
        super().__init__()
        self.ctc = nn.Linear(hidden, n_phones + 1)
        self.vad = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor):
        logp = F.log_softmax(self.ctc(h), dim=-1)   # [B, T, P+1], row 0 = blank
        vad_logit = self.vad(h).squeeze(-1)          # [B, T]
        return logp, vad_logit

    def macs_per_frame(self) -> int:
        return self.ctc.in_features * self.ctc.out_features + self.vad.in_features


def _state_bytes(state) -> int:
    if state is None:
        return 0
    if isinstance(state, torch.Tensor):
        return state.numel() * state.element_size()
    if isinstance(state, dict):
        return sum(_state_bytes(v) for v in state.values())
    if isinstance(state, (list, tuple)):
        return sum(_state_bytes(v) for v in state)
    return 0


class BaseVerifier(nn.Module):
    """Common contract: forward(x) batch, step(state, chunk) streaming.

    ``x`` / ``chunk`` are [B, T, n_mel] (a [B, n_mel] single frame is
    also accepted by step and treated as T=1). Outputs are
    (logp [B, T, P+1], vad_logit [B, T], new_state) for step and
    (logp, vad_logit) for forward.
    """

    def __init__(self, n_mel: int = N_MEL, n_phones: int = N_PHONES, hidden: int = 64):
        super().__init__()
        self.n_mel, self.n_phones, self.hidden = n_mel, n_phones, hidden
        self.heads = SharedHeads(hidden, n_phones)

    # -- contract to implement per candidate --
    def init_state(self, batch_size: int, device=None, dtype=None):
        raise NotImplementedError

    def forward(self, x: torch.Tensor):
        raise NotImplementedError

    def step(self, state, chunk: torch.Tensor):
        raise NotImplementedError

    def macs_per_frame(self, batch: int = 1) -> int:
        raise NotImplementedError

    @property
    def receptive_field_frames(self):
        """Frames of input context per output frame; None = unbounded."""
        raise NotImplementedError

    # -- shared helpers --
    def _param_device_dtype(self, device, dtype):
        p = next(self.parameters())
        return (device or p.device), (dtype or p.dtype)

    def reset_state(self, batch_size: int, device=None, dtype=None):
        """Fresh zero state — identical to init_state (state-reset path)."""
        return self.init_state(batch_size, device=device, dtype=dtype)

    def state_bytes(self, state) -> int:
        return _state_bytes(state)

    def state_numel(self, batch: int = 1) -> int:
        st = self.init_state(batch)
        def count(s):
            if isinstance(s, torch.Tensor):
                return s.numel()
            if isinstance(s, dict):
                return sum(count(v) for v in s.values())
            if isinstance(s, (list, tuple)):
                return sum(count(v) for v in s)
            return 0
        return count(st)

    def _check(self, x: torch.Tensor, name: str = "x", allow_2d: bool = False) -> torch.Tensor:
        if x.dim() == 2 and allow_2d:          # single frame [B, D] -> [B, 1, D] (step only)
            x = x.unsqueeze(1)
        elif x.dim() == 2:
            raise ValueError(
                f"{name} expects [B, T, {self.n_mel}] in forward(); a 2D [B, D] single "
                "frame is only accepted by step() (Neon B9)")
        if x.dim() != 3:
            raise ValueError(f"{name} expects [B, T, {self.n_mel}], got {tuple(x.shape)}")
        if x.shape[-1] != self.n_mel:
            raise ValueError(f"{name} feature dim {x.shape[-1]} != n_mel {self.n_mel}")
        return x

    def _heads_out(self, h: torch.Tensor):
        return self.heads(h)


class CausalConvStack(nn.Module):
    """Dilated causal conv stack with per-layer left-context buffers.

    Each layer is Conv1d(k, dilation, padding=0) applied to an input
    left-padded with exactly (k-1)*dilation frames, then a per-frame
    LayerNorm over channels (streaming-safe: no cross-time statistics)
    and ReLU. Batch forward pads with zeros; streaming step carries,
    per layer, the last (k-1)*dilation input frames — the two paths
    compute the same function.
    """

    def __init__(self, in_ch: int, channels: list[int], dilations: list[int],
                 kernel: int = 3):
        super().__init__()
        if len(channels) != len(dilations) or not channels:
            raise ValueError("channels and dilations must be non-empty and aligned")
        self.kernel = kernel
        self.dilations = list(dilations)
        convs, norms = [], []
        cin = in_ch
        for cout, dil in zip(channels, dilations):
            convs.append(nn.Conv1d(cin, cout, kernel, dilation=dil, padding=0))
            norms.append(nn.LayerNorm(cout))
            cin = cout
        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList(norms)
        self.out_ch = cin
        self.buf_lens = [(kernel - 1) * d for d in dilations]

    @property
    def receptive_field_frames(self) -> int:
        return 1 + sum(self.buf_lens)

    def macs_per_frame(self) -> int:
        total = 0
        for conv in self.convs:
            total += conv.out_channels * conv.in_channels * conv.kernel_size[0]
        return total

    def init_state(self, batch_size: int, device=None, dtype=None):
        state = []
        cin = self.convs[0].in_channels
        for conv, blen in zip(self.convs, self.buf_lens):
            state.append(torch.zeros(batch_size, conv.in_channels, blen,
                                     device=device, dtype=dtype))
            cin = conv.out_channels
        return state

    def _norm_relu(self, y_time: torch.Tensor, idx: int) -> torch.Tensor:
        # y_time: [B, C, T] -> per-frame LayerNorm over C -> [B, C, T]
        y = self.norms[idx](y_time.transpose(1, 2))
        return F.relu(y.transpose(1, 2))

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, Cin] -> [B, T, Cout], zero left-context."""
        if x.shape[1] == 0:
            return x.new_zeros((x.shape[0], 0, self.convs[-1].out_channels))
        h = x.transpose(1, 2)                       # [B, C, T]
        for i, conv in enumerate(self.convs):
            h = F.pad(h, (self.buf_lens[i], 0))
            h = self._norm_relu(conv(h), i)
        return h.transpose(1, 2)

    def step_seq(self, x: torch.Tensor, state):
        """x [B, Tc, Cin] + per-layer buffers -> (y [B, Tc, Cout], new_state)."""
        if len(state) != len(self.convs):
            raise ValueError("conv state depth mismatch")
        if x.shape[1] == 0:
            return x.new_zeros((x.shape[0], 0, self.convs[-1].out_channels)), state
        h = x.transpose(1, 2)
        new_state = []
        for i, conv in enumerate(self.convs):
            blen = self.buf_lens[i]
            buf = state[i]
            if buf.dim() != 3 or tuple(buf.shape) != (h.shape[0], h.shape[1], blen):
                raise ValueError(f"conv buffer {i} shape {tuple(buf.shape)} "
                                 f"incompatible with input {tuple(h.shape[:2])} + blen {blen}")
            ext = torch.cat([buf, h], dim=2) if blen > 0 else h
            y = self._norm_relu(conv(ext), i)
            if blen > 0:
                new_state.append(ext[:, :, -blen:].contiguous())
            else:
                new_state.append(buf)
            h = y
        return h.transpose(1, 2), new_state


class LinearMLPVerifier(BaseVerifier):
    """Candidate 1: per-frame MLP (no cross-frame context, RF = 1)."""

    def __init__(self, n_mel: int = N_MEL, n_phones: int = N_PHONES, hidden: int = 128):
        super().__init__(n_mel, n_phones, hidden)
        self.fc1 = nn.Linear(n_mel, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

    @property
    def receptive_field_frames(self) -> int:
        return 1

    def macs_per_frame(self, batch: int = 1) -> int:
        per = (self.n_mel * self.hidden + self.hidden * self.hidden
               + self.heads.macs_per_frame())
        return per * batch

    def init_state(self, batch_size: int, device=None, dtype=None):
        return {}

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        return F.relu(self.fc2(h))

    def forward(self, x: torch.Tensor):
        return self._heads_out(self._encode(self._check(x)))

    def step(self, state, chunk: torch.Tensor):
        chunk = self._check(chunk, "chunk", allow_2d=True)
        logp, vad = self.forward(chunk)
        return logp, vad, {}


class CausalConvVerifier(BaseVerifier):
    """Candidate 2: dilated causal conv stack, RF 31 frames (k=3,
    dilations 1/2/4/8 -> 1 + 2*(1+2+4+8) = 31 frames = 620 ms of hops)."""

    def __init__(self, n_mel: int = N_MEL, n_phones: int = N_PHONES,
                 channels: int = 64, dilations=(1, 2, 4, 8), kernel: int = 3):
        super().__init__(n_mel, n_phones, channels)
        self.stack = CausalConvStack(n_mel, [channels] * len(dilations),
                                     list(dilations), kernel)

    @property
    def receptive_field_frames(self) -> int:
        return self.stack.receptive_field_frames

    def macs_per_frame(self, batch: int = 1) -> int:
        return (self.stack.macs_per_frame() + self.heads.macs_per_frame()) * batch

    def init_state(self, batch_size: int, device=None, dtype=None):
        device, dtype = self._param_device_dtype(device, dtype)
        return {"conv": self.stack.init_state(batch_size, device, dtype)}

    def forward(self, x: torch.Tensor):
        x = self._check(x)
        return self._heads_out(self.stack.forward_seq(x))

    def step(self, state, chunk: torch.Tensor):
        chunk = self._check(chunk, "chunk", allow_2d=True)
        if state is None:
            state = self.init_state(chunk.shape[0], chunk.device, chunk.dtype)
        y, new_conv = self.stack.step_seq(chunk, state["conv"])
        logp, vad = self._heads_out(y)
        return logp, vad, {"conv": new_conv}


def _gru_macs(in_dim: int, hidden: int) -> int:
    return 3 * (in_dim * hidden + hidden * hidden)


class TinyGRUVerifier(BaseVerifier):
    """Candidate 3: single-layer GRUCell (hidden 64/128), unbounded context.

    Batch forward loops the same GRUCell as streaming step, so the two
    paths are the same computation by construction.
    """

    def __init__(self, n_mel: int = N_MEL, n_phones: int = N_PHONES, hidden: int = 64):
        super().__init__(n_mel, n_phones, hidden)
        self.cell = nn.GRUCell(n_mel, hidden)

    @property
    def receptive_field_frames(self):
        return None  # unbounded: carried in the recurrent state

    def macs_per_frame(self, batch: int = 1) -> int:
        return (_gru_macs(self.n_mel, self.hidden)
                + self.heads.macs_per_frame()) * batch

    def init_state(self, batch_size: int, device=None, dtype=None):
        device, dtype = self._param_device_dtype(device, dtype)
        return {"h": torch.zeros(batch_size, self.hidden, device=device, dtype=dtype)}

    def _run(self, x: torch.Tensor, h: torch.Tensor):
        outs = []
        for t in range(x.shape[1]):
            h = self.cell(x[:, t], h)
            outs.append(h)
        return (torch.stack(outs, dim=1) if outs
                else torch.empty(x.shape[0], 0, self.hidden, device=x.device, dtype=x.dtype)), h

    def forward(self, x: torch.Tensor):
        x = self._check(x)
        device, dtype = self._param_device_dtype(None, None)
        h0 = torch.zeros(x.shape[0], self.hidden, device=x.device, dtype=x.dtype)
        h_seq, _ = self._run(x, h0)
        return self._heads_out(h_seq)

    def step(self, state, chunk: torch.Tensor):
        chunk = self._check(chunk, "chunk", allow_2d=True)
        if state is None:
            state = self.init_state(chunk.shape[0], chunk.device, chunk.dtype)
        h_seq, h_new = self._run(chunk, state["h"])
        logp, vad = self._heads_out(h_seq)
        return logp, vad, {"h": h_new}


class ConvGRUHybridVerifier(BaseVerifier):
    """Candidate 4: causal conv frontend (RF 7 frames: k=3, dilations
    1/2) feeding a GRUCell. Overall context unbounded via the GRU;
    frontend-only context is 7 frames (140 ms of hops)."""

    def __init__(self, n_mel: int = N_MEL, n_phones: int = N_PHONES,
                 channels: int = 64, hidden: int = 64):
        super().__init__(n_mel, n_phones, hidden)
        self.frontend = CausalConvStack(n_mel, [channels, channels], [1, 2], kernel=3)
        self.cell = nn.GRUCell(channels, hidden)
        self.channels = channels

    @property
    def receptive_field_frames(self):
        return None  # unbounded via GRU

    @property
    def frontend_receptive_field_frames(self) -> int:
        return self.frontend.receptive_field_frames

    def macs_per_frame(self, batch: int = 1) -> int:
        per = (self.frontend.macs_per_frame() + _gru_macs(self.channels, self.hidden)
               + self.heads.macs_per_frame())
        return per * batch

    def init_state(self, batch_size: int, device=None, dtype=None):
        device, dtype = self._param_device_dtype(device, dtype)
        return {"conv": self.frontend.init_state(batch_size, device, dtype),
                "h": torch.zeros(batch_size, self.hidden, device=device, dtype=dtype)}

    def _run_gru(self, y: torch.Tensor, h: torch.Tensor):
        outs = []
        for t in range(y.shape[1]):
            h = self.cell(y[:, t], h)
            outs.append(h)
        seq = (torch.stack(outs, dim=1) if outs else
               torch.empty(y.shape[0], 0, self.hidden, device=y.device, dtype=y.dtype))
        return seq, h

    def forward(self, x: torch.Tensor):
        x = self._check(x)
        y = self.frontend.forward_seq(x)
        h0 = torch.zeros(x.shape[0], self.hidden, device=x.device, dtype=x.dtype)
        h_seq, _ = self._run_gru(y, h0)
        return self._heads_out(h_seq)

    def step(self, state, chunk: torch.Tensor):
        chunk = self._check(chunk, "chunk", allow_2d=True)
        if state is None:
            state = self.init_state(chunk.shape[0], chunk.device, chunk.dtype)
        y, new_conv = self.frontend.step_seq(chunk, state["conv"])
        h_seq, h_new = self._run_gru(y, state["h"])
        logp, vad = self._heads_out(h_seq)
        return logp, vad, {"conv": new_conv, "h": h_new}


CANDIDATE_NAMES = ("mlp", "conv", "gru64", "gru128", "hybrid")


def make_candidate(name: str, n_mel: int = N_MEL, n_phones: int = N_PHONES) -> BaseVerifier:
    """Deterministic factory; caller seeds torch before construction."""
    key = name.lower()
    if key == "mlp":
        return LinearMLPVerifier(n_mel, n_phones, hidden=128)
    if key == "conv":
        return CausalConvVerifier(n_mel, n_phones, channels=64)
    if key == "gru64":
        return TinyGRUVerifier(n_mel, n_phones, hidden=64)
    if key == "gru128":
        return TinyGRUVerifier(n_mel, n_phones, hidden=128)
    if key == "hybrid":
        return ConvGRUHybridVerifier(n_mel, n_phones, channels=64, hidden=64)
    raise ValueError(f"unknown candidate {name!r}; expected one of {CANDIDATE_NAMES}")


__all__ = [
    "SR", "WIN_LENGTH", "HOP_LENGTH", "N_FFT", "N_MEL", "N_PHONES",
    "mel_filterbank", "expected_frames", "LogMel", "extract_logmel",
    "SharedHeads", "BaseVerifier", "CausalConvStack",
    "LinearMLPVerifier", "CausalConvVerifier", "TinyGRUVerifier",
    "ConvGRUHybridVerifier", "CANDIDATE_NAMES", "make_candidate",
]
