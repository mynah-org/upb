"""Mac CPU/MPS feasibility benchmark for tiny causal verifier candidates.

Computational feasibility ONLY: modules are untrained (fixed seed),
inputs are synthetic random tensors, and latencies measure the
streaming ``step`` API — no recognition accuracy is claimed or measured.

Usage (from repo root):
    python3 reviews/20261229_prep/bench_b.py

Writes BENCH.md next to this script and prints the table to stdout.
Zero SSH/GPU, no training, no torchaudio.
"""
from __future__ import annotations

import glob
import os
import platform
import statistics
import sys
import time
import wave
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verifier_candidates as vc  # noqa: E402

SEED = 0
BUDGET_MS = 2.0          # stated single-stream CPU budget per 20 ms subframe
HOP_S = vc.HOP_LENGTH / vc.SR   # 0.020 s -> 50 Hz
WAV_GLOB = os.environ.get("UPB_BENCH_WAV_GLOB", "")  # optional; default synthetic (sanitized, reproducible)


def time_steps(module, frames: torch.Tensor, warmup: int = 25):
    """Median per-step wall time (ms) for chunk-[B,1,D] streaming steps.

    frames: [N, B, D] pre-generated; step i consumes frames[i].
    MPS callers must not rely on async launch: we synchronise per step
    when the module lives on MPS.
    """
    is_mps = next(module.parameters()).device.type == "mps"

    def run_one(state, chunk):
        if is_mps:
            torch.mps.synchronize()
        t0 = time.perf_counter()
        out = module.step(state, chunk)
        if is_mps:
            torch.mps.synchronize()
        return out[2], (time.perf_counter() - t0) * 1000.0  # step -> (logp, vad, state)

    state = module.init_state(frames.shape[1])
    chunks = [frames[i].unsqueeze(1) for i in range(frames.shape[0])]
    for i in range(min(warmup, len(chunks))):
        state, _ = run_one(state, chunks[i])
    times = []
    for i in range(warmup, len(chunks)):
        state, ms = run_one(state, chunks[i])
        times.append(ms)
    return statistics.median(times), times


def bench_candidate(name: str, mps_available: bool) -> dict:
    torch.manual_seed(SEED)
    mod = vc.make_candidate(name).eval()
    gen = torch.Generator().manual_seed(1234 + len(name))

    def frames(n, b):
        return torch.randn(n, b, vc.N_MEL, generator=gen)

    with torch.no_grad():
        med1, _ = time_steps(mod, frames(325, 1))
        med8, _ = time_steps(mod, frames(225, 8))
        med32, _ = time_steps(mod, frames(225, 32))
        if mps_available:
            torch.manual_seed(SEED)
            mps_mod = vc.make_candidate(name).eval().to("mps")
            mps_frames = frames(225, 1).to("mps")
            med_mps, _ = time_steps(mps_mod, mps_frames, warmup=25)
            mps_ms = med_mps
        else:
            mps_ms = None

    rf = mod.receptive_field_frames
    if rf is None:
        fe = getattr(mod, "frontend_receptive_field_frames", None)
        context = f"unbounded (GRU state)" + (f"; conv FE {fe} fr" if fe else "")
    else:
        context = f"{rf} fr ({rf * 20:.0f} ms of hops)"
    return {
        "name": name,
        "params": sum(p.numel() for p in mod.parameters()),
        "macs_per_frame": mod.macs_per_frame(),
        "macs_per_sec": mod.macs_per_frame() / HOP_S,
        "cpu_ms": med1,
        "cpu_ms_b8": med8,
        "cpu_ms_b32": med32,
        "mps_ms": mps_ms,
        "state_bytes": mod.state_bytes(mod.init_state(1)),
        "context": context,
        "rf": rf,
    }


def load_one_wav():
    """First readable wav under WAV_GLOB, else (None, synthetic)."""
    import numpy as np

    for path in sorted(glob.glob(str(Path(WAV_GLOB).expanduser()))):
        try:
            with wave.open(path) as w:
                n, sr, ch, width = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
                raw = w.readframes(n)
            if width != 2 or n == 0:
                continue
            audio = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
            if ch > 1:
                audio = audio.reshape(-1, ch)[:, 0].copy()
            return path, torch.from_numpy(audio), sr
        except Exception:
            continue
    g = torch.Generator().manual_seed(SEED)
    return None, torch.randn(int(4.8 * vc.SR), generator=g) * 0.05, vc.SR


def bench_features():
    path, wav, sr = load_one_wav()
    duration = wav.shape[0] / sr
    feat = vc.LogMel().eval()
    with torch.no_grad():
        for _ in range(5):
            out = _logmel(feat, wav, sr)
        times = []
        reps = 50
        for _ in range(reps):
            t0 = time.perf_counter()
            out = _logmel(feat, wav, sr)
            times.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times)
    return {
        "path": path, "sr": sr, "duration_s": duration,
        "frames": int(out.shape[1]), "ms_per_file": med,
        "ms_per_sec_audio": med / duration,
        "ms_per_frame_equiv": med / max(1, int(out.shape[1])),
        "synthetic": path is None,
    }


def _logmel(feat, wav, sr):
    orig_sr = vc.SR
    if sr != orig_sr:
        import torch.nn.functional as F
        n_out = max(1, round(wav.shape[0] * orig_sr / sr))
        wav = F.interpolate(wav.unsqueeze(0).unsqueeze(0), size=n_out,
                            mode="linear", align_corners=False).squeeze()
    return feat(wav.unsqueeze(0))


def fmt_ms(v):
    return "n/a" if v is None else f"{v:.3f}"


def main() -> int:
    torch.manual_seed(SEED)
    mps_available = torch.backends.mps.is_available()
    rows = [bench_candidate(n, mps_available) for n in vc.CANDIDATE_NAMES]
    feat = bench_features()

    eligible = [r for r in rows if r["cpu_ms"] < BUDGET_MS]
    contextual = [r for r in eligible if r["rf"] is None or r["rf"] > 1]
    cheapest = min(eligible, key=lambda r: r["macs_per_sec"]) if eligible else None
    cheapest_ctx = min(contextual, key=lambda r: r["macs_per_sec"]) if contextual else None

    def verdict_line(r, label):
        if r is None:
            return f"{label}: none meets the {BUDGET_MS:.1f} ms CPU budget."
        return (f"{label}: **{r['name']}** — {r['macs_per_sec']/1e6:.2f}M MACs/s, "
                f"{r['cpu_ms']:.3f} ms/subframe CPU (B=1), context: {r['context']}, "
                f"state {r['state_bytes']} B/stream, {r['params']:,} params.")

    lines = []
    lines.append("# Track B — tiny acoustic verifier candidates: Mac feasibility benchmark")
    lines.append("")
    lines.append("Computational feasibility ONLY. All modules are untrained (seed "
                 f"{SEED} random init), timing inputs are synthetic random tensors, "
                 "and no recognition accuracy is claimed or measured. Zero SSH/GPU, "
                 "no training, no torchaudio; the DP consumer contract is "
                 "`reviews/20261229_arch/g50_dp.py` (logp rows [blank, phones...] "
                 "plus a VAD flag per 50 Hz subframe).")
    lines.append("")
    lines.append("## Machine and method")
    lines.append("")
    lines.append(f"- Platform: {platform.platform()}; torch {torch.__version__}; "
                 f"CPU threads (torch default): {torch.get_num_threads()}; "
                 f"MPS available: {mps_available}.")
    lines.append("- Input: log-mel [B, T, 64] at 50 Hz (24 kHz, STFT 25 ms window / "
                 "20 ms hop, n_fft = window = 600, center=False, in-code HTK mel "
                 "filterbank). Output: CTC log-probs [B, T, 65] (index 0 = blank) "
                 "+ VAD logit [B, T], shared heads for every candidate.")
    lines.append("- Latency: streaming `step(state, chunk)` with chunk = 1 frame; "
                 "25 warmup steps, then median of 300 steps (B=1) / 200 steps "
                 "(B=8, B=32), `time.perf_counter` per step, eval + no_grad. "
                 "MPS (when present) synchronises per step.")
    lines.append("- MACs: analytic manual count per output frame per batch element "
                 "(Linear in*out; conv Cout*Cin*k; GRU 3*(in*h+h*h); heads included; "
                 "biases/norms/activations/elementwise gates/log-softmax excluded), "
                 "scaled by 50 frames/s. This is a FLOP-side estimate, not a "
                 "profiler measurement.")
    lines.append(f"- Budget tested: < {BUDGET_MS:.1f} ms per subframe, CPU, single stream (B=1).")
    lines.append("- Algorithmic latency: 0 lookahead frames for every candidate "
                 "(strictly causal; future-perturbation invariance is unit-tested). "
                 "The framing itself needs the 25 ms analysis window to close "
                 "before frame t exists, then one frame per 20 ms hop.")
    lines.append("")
    lines.append("## Feature extraction (STFT + mel, whole file, batch framing)")
    lines.append("")
    if feat["synthetic"]:
        lines.append(f"- No readable wav under `{WAV_GLOB}`; synthetic noise used "
                     f"({feat['duration_s']:.2f} s at {feat['sr']} Hz).")
    else:
        lines.append(f"- File: `{feat['path']}` — {feat['duration_s']:.2f} s at "
                     f"{feat['sr']} Hz, {feat['frames']} log-mel frames.")
    lines.append(f"- Median of 50 runs: {feat['ms_per_file']:.3f} ms/file = "
                 f"{feat['ms_per_sec_audio']:.3f} ms per second of audio "
                 f"({feat['ms_per_frame_equiv']:.4f} ms per 20 ms frame equivalent).")
    lines.append("- Batch framing only (`center=False`); a streaming framing "
                 "wrapper (buffer last window-1 samples) is future work, not "
                 "measured here.")
    lines.append("")
    lines.append("## Candidates")
    lines.append("")
    lines.append("| Candidate | Params | MACs/s audio | CPU ms/subframe B=1 | "
                 "CPU B=8 | CPU B=32 | MPS ms/subframe B=1 | State B/stream | Context |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['params']:,} | {r['macs_per_sec']/1e6:.2f}M | "
            f"{r['cpu_ms']:.3f} | {r['cpu_ms_b8']:.3f} | {r['cpu_ms_b32']:.3f} | "
            f"{fmt_ms(r['mps_ms'])} | {r['state_bytes']:,} | {r['context']} |")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"- {verdict_line(cheapest, 'Cheapest candidate under budget (any context)')}")
    lines.append(f"- {verdict_line(cheapest_ctx, 'Cheapest contextual candidate under budget (context > 1 frame)')}")
    lines.append("- Context cost honesty: the MLP's 1-frame context is almost "
                 "certainly too little for phone recognition in practice; that is "
                 "an accuracy question this benchmark deliberately does not answer. "
                 "Among contextual candidates the cheapest by MACs is the verdict "
                 "above; its context is carried state (GRU) or a fixed 620 ms "
                 "receptive field (conv — see table), at the stated state bytes.")
    lines.append("- All candidates are far below the ~1.3M-param emission-net "
                 "target in the M-R2 protocol, so parameter count is not the "
                 "binding constraint at this scale; per-step overhead (kernel "
                 "launch / op count) dominates the measured latency.")
    lines.append("")
    lines.append("## Limits")
    lines.append("")
    lines.append("- Untrained weights; synthetic Gaussian features. Real log-mel "
                 "distributions change numerics (denormals, saturation) only "
                 "marginally, but no accuracy/recall/false-alarm claim follows.")
    lines.append("- Single machine, single run; medians over >=200 steps after "
                 "warmup, but absolute ms will vary with load/thermals/threads.")
    lines.append("- MPS numbers are per-step synchronised wall times on tiny "
                 "tensors and mostly measure launch overhead, not compute.")
    lines.append("- MACs exclude elementwise/norm/bias/log-softmax work. The conv "
                 "streaming step additionally copies (buffer+chunk) tensors to "
                 "build each layer's extended input; that copy/launch overhead "
                 "is included in the measured latency, not in the MAC count.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 reviews/20261229_prep/bench_b.py")
    lines.append("python3 -m pytest -q tests/test_verifier_candidates.py")
    lines.append("```")
    lines.append("")

    text = "\n".join(lines)
    out_path = HERE / "BENCH.md"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"[bench_b] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
