"""Class-blind acoustic phonetic cues and outer-carrier preservation metrics.

Pure NumPy/SciPy (CPU-runnable, zero CTC forced-alignment occupancy fallacy).
All target cues can be evaluated either on the whole utterance or inside a
model-localized window (derived from deterministic `z_diff_norm` peak, NOT from
target-label forced alignment).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import signal


def _frame_signal(wav: np.ndarray, sr: int, win_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    win = max(16, int(round(sr * win_ms / 1000.0)))
    hop = max(8, int(round(sr * hop_ms / 1000.0)))
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    n_frames = 1 + (x.size - win) // hop
    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    return x[idx] * np.hanning(win)[None, :]


def log_mel_features(wav: np.ndarray, sr: int = 24000, n_mels: int = 32, hop_ms: float = 20.0) -> np.ndarray:
    """Compact log-mel spectrogram [T, n_mels] for DTW outer-carrier preservation."""
    frames = _frame_signal(wav, sr, win_ms=40.0, hop_ms=hop_ms)
    n_fft = 1 << int(math.ceil(math.log2(frames.shape[1])))
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(np.array(60.0)), hz_to_mel(np.array(min(8000.0, sr * 0.49))), n_mels + 2)
    hz = mel_to_hz(mels)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    mel = np.maximum(spec @ fb.T, 1e-10)
    return np.log(mel)


def slice_window(wav: np.ndarray, sr: int, center_s: float | None, half_width_s: float = 0.16) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size == 0 or center_s is None:
        return x
    lo = max(0, int(round((center_s - half_width_s) * sr)))
    hi = min(x.size, int(round((center_s + half_width_s) * sr)))
    if hi - lo < max(64, int(0.04 * sr)):
        return x
    return x[lo:hi]


def localize_peak_seconds(z_diff_norm: Sequence[float], frame_rate: float = 12.5) -> float | None:
    """Return center time (seconds) of the strongest z-divergence peak."""
    arr = np.asarray(z_diff_norm, dtype=np.float64)
    if arr.size == 0 or float(arr.max()) <= 1e-9:
        return None
    idx = int(np.argmax(arr))
    return (idx + 0.5) / frame_rate


def trill_modulation_score(wav: np.ndarray, sr: int = 24000, center_s: float | None = None) -> dict[str, float]:
    """Class-blind alveolar trill vs tap DSP cue.

    Alveolar trills exhibit periodic 20-38 Hz amplitude modulation (2-4 apical
    closures spaced ~30-45 ms apart), whereas a single tap has at most one brief
    energy dip and low 20-38 Hz modulation power relative to total envelope variance.
    """
    seg = slice_window(wav, sr, center_s, half_width_s=0.18)
    if seg.size < int(0.05 * sr):
        return {"trill_mod_ratio": 0.0, "trill_dip_count": 0.0, "score": 0.0}
    # Bandpass voiced speech core 150-3500 Hz before Hilbert/rectified envelope
    nyq = 0.5 * sr
    sos = signal.butter(4, [150.0 / nyq, min(3500.0, nyq * 0.95) / nyq], btype="bandpass", output="sos")
    bp = signal.sosfiltfilt(sos, seg)
    # 5 ms smoothed RMS envelope at 400 Hz
    hop = max(1, int(round(sr / 400.0)))
    env_sr = sr / hop
    sq = bp * bp
    win = max(3, int(round(0.008 * sr)))
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.sqrt(np.maximum(np.convolve(sq, kernel, mode="same")[::hop], 1e-12))
    env = env - env.mean()
    if env.size < 16 or float(np.std(env)) < 1e-8:
        return {"trill_mod_ratio": 0.0, "trill_dip_count": 0.0, "score": 0.0}

    n_fft = max(256, 1 << int(math.ceil(math.log2(env.size * 2))))
    mod_spec = np.abs(np.fft.rfft(env * np.hanning(env.size), n=n_fft)) ** 2
    mod_freqs = np.fft.rfftfreq(n_fft, d=1.0 / env_sr)
    trill_band = (mod_freqs >= 18.0) & (mod_freqs <= 38.0)
    total_band = (mod_freqs >= 4.0) & (mod_freqs <= 60.0)
    mod_ratio = float(mod_spec[trill_band].sum() / max(float(mod_spec[total_band].sum()), 1e-12))

    # Count distinct amplitude dips spaced by 22-55 ms (characteristic of 2-4 trill contacts)
    norm_env = (env + env.mean()) / max(float(np.max(env + env.mean())), 1e-8)
    dips, _ = signal.find_peaks(-norm_env, prominence=0.15, distance=max(1, int(round(0.020 * env_sr))))
    dip_count = float(min(len(dips), 6))
    # Composite class-blind score: modulation ratio + saturating multi-dip bonus
    score = mod_ratio + 0.15 * max(0.0, dip_count - 1.0)
    return {"trill_mod_ratio": mod_ratio, "trill_dip_count": dip_count, "score": float(score)}


def r_caron_frication_score(wav: np.ndarray, sr: int = 24000, center_s: float | None = None) -> dict[str, float]:
    """Class-blind Czech ř vs r cue: spectral centroid & 2.5-8 kHz frication ratio (P4 cue)."""
    seg = slice_window(wav, sr, center_s, half_width_s=0.16)
    if seg.size < int(0.04 * sr):
        return {"centroid_hz": 0.0, "hf_ratio": 0.0, "score": 0.0}
    frames = _frame_signal(seg, sr, win_ms=25.0, hop_ms=10.0)
    n_fft = 1 << int(math.ceil(math.log2(frames.shape[1])))
    mag = np.abs(np.fft.rfft(frames, n=n_fft, axis=-1))
    power = mag * mag
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    centroids = (mag * freqs[None, :]).sum(axis=-1) / np.maximum(mag.sum(axis=-1), 1e-12)
    hf = (freqs >= 2500.0) & (freqs <= min(8000.0, sr * 0.49))
    lf = (freqs >= 100.0) & (freqs < 2500.0)
    hf_ratios = power[:, hf].sum(axis=-1) / np.maximum(power[:, lf].sum(axis=-1) + power[:, hf].sum(axis=-1), 1e-12)
    # Use top-quartile frication frames in the target window (avoids dilution by flanking vowels)
    q75_cent = float(np.percentile(centroids, 80))
    q75_hf = float(np.percentile(hf_ratios, 80))
    return {"centroid_hz": q75_cent, "hf_ratio": q75_hf, "score": float(q75_cent / 1000.0 + 2.0 * q75_hf)}


def stop_voicing_score(wav: np.ndarray, sr: int = 24000, center_s: float | None = None) -> dict[str, float]:
    """Class-blind stop voicing cue: low-frequency (70-450 Hz) voicing periodicity & low/high ratio."""
    seg = slice_window(wav, sr, center_s, half_width_s=0.14)
    if seg.size < int(0.04 * sr):
        return {"low_band_ratio": 0.0, "periodicity": 0.0, "score": 0.0}
    frames = _frame_signal(seg, sr, win_ms=24.0, hop_ms=8.0)
    energies = (frames * frames).mean(axis=-1)
    # Focus on the lower-energy closure/onset frames (stops have lower energy than adjacent vowels)
    order = np.argsort(energies)
    sel = frames[order[: max(2, len(order) // 2)]]
    n_fft = 1 << int(math.ceil(math.log2(sel.shape[1])))
    power = np.abs(np.fft.rfft(sel, n=n_fft, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low = (freqs >= 70.0) & (freqs <= 450.0)
    high = (freqs > 1000.0) & (freqs <= min(6000.0, sr * 0.49))
    low_ratio = float(
        np.median(power[:, low].sum(axis=-1) / np.maximum(power[:, low].sum(axis=-1) + power[:, high].sum(axis=-1), 1e-12))
    )
    # Normalized autocorrelation peak in human F0 lag range (75-350 Hz)
    min_lag = max(2, int(round(sr / 350.0)))
    max_lag = min(sel.shape[1] - 2, int(round(sr / 75.0)))
    per_vals = []
    for fr in sel:
        ac = np.correlate(fr, fr, mode="full")[fr.size - 1 :]
        if ac[0] > 1e-12 and max_lag > min_lag:
            per_vals.append(float(np.max(ac[min_lag:max_lag]) / ac[0]))
    periodicity = float(np.median(per_vals)) if per_vals else 0.0
    return {"low_band_ratio": low_ratio, "periodicity": periodicity, "score": float(low_ratio + periodicity)}


def active_duration_metrics(wav: np.ndarray, sr: int = 24000, db_rel: float = -30.0) -> dict[str, float]:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return {"total_s": 0.0, "active_s": 0.0, "trailing_silence_s": 0.0, "rms": 0.0, "peak": 0.0}
    frames = _frame_signal(x, sr, win_ms=25.0, hop_ms=10.0)
    rms_f = np.sqrt((frames * frames).mean(axis=-1) + 1e-12)
    thresh = float(rms_f.max()) * (10.0 ** (db_rel / 20.0))
    active = rms_f > max(thresh, 1e-5)
    active_s = float(active.sum() * 0.01)
    last_active = int(np.where(active)[0][-1]) if active.any() else 0
    trailing_s = max(0.0, float((len(rms_f) - 1 - last_active) * 0.01))
    return {
        "total_s": float(x.size / sr),
        "active_s": active_s,
        "trailing_silence_s": trailing_s,
        "rms": float(np.sqrt(np.mean(x * x) + 1e-12)),
        "peak": float(np.max(np.abs(x))),
    }


def evaluate_acoustic_cue(
    metric: str,
    wav: np.ndarray,
    sr: int = 24000,
    center_s: float | None = None,
) -> dict[str, float]:
    """Dispatch class-blind acoustic measurement by contrast metric name."""
    if metric == "trill_modulation":
        return trill_modulation_score(wav, sr=sr, center_s=center_s)
    if metric == "r_caron_centroid":
        return r_caron_frication_score(wav, sr=sr, center_s=center_s)
    if metric == "stop_voicing":
        return stop_voicing_score(wav, sr=sr, center_s=center_s)
    if metric == "duration_ratio":
        dur = active_duration_metrics(wav, sr=sr)
        return {"active_s": dur["active_s"], "total_s": dur["total_s"], "score": dur["active_s"]}
    raise ValueError(f"unknown acoustic_metric={metric!r}")


def _banded_dtw_distance(a: np.ndarray, b: np.ndarray, band: int = 12) -> tuple[float, float]:
    """Return (mean_l1, mean_cosine_sim) along banded DTW path between [Ta, F] and [Tb, F]."""
    ta, tb = a.shape[0], b.shape[0]
    if ta == 0 or tb == 0:
        return 0.0, 1.0
    inf = 1e18
    dp = np.full((ta + 1, tb + 1), inf, dtype=np.float64)
    ptr = np.zeros((ta + 1, tb + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    b_eff = max(band, abs(ta - tb) + 2)
    for i in range(1, ta + 1):
        j_lo = max(1, int(round(i * tb / ta)) - b_eff)
        j_hi = min(tb, int(round(i * tb / ta)) + b_eff)
        for j in range(j_lo, j_hi + 1):
            cost = float(np.abs(a[i - 1] - b[j - 1]).mean())
            c0, c1, c2 = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if c0 <= c1 and c0 <= c2:
                dp[i, j] = c0 + cost
                ptr[i, j] = 0
            elif c1 <= c2:
                dp[i, j] = c1 + cost
                ptr[i, j] = 1
            else:
                dp[i, j] = c2 + cost
                ptr[i, j] = 2
    i, j = ta, tb
    l1s, coss = [], []
    while i > 0 and j > 0:
        va, vb = a[i - 1], b[j - 1]
        l1s.append(float(np.abs(va - vb).mean()))
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        coss.append(float(np.dot(va, vb) / max(denom, 1e-12)))
        step = ptr[i, j]
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return float(np.mean(l1s)), float(np.mean(coss))


def outer_carrier_preservation(
    cand_wav: np.ndarray,
    ref_wav: np.ndarray,
    sr: int = 24000,
    target_center_s: float | None = None,
    target_half_width_s: float = 0.16,
) -> dict[str, float]:
    """Compare candidate against reference OUTSIDE the target window vs INSIDE it.

    Separates genuinely localized phonetic edits from global drift/garbling.
    """
    cand_mel = log_mel_features(cand_wav, sr=sr, hop_ms=20.0)
    ref_mel = log_mel_features(ref_wav, sr=sr, hop_ms=20.0)
    n_c, n_r = cand_mel.shape[0], ref_mel.shape[0]
    if n_c < 6 or n_r < 6:
        return {"outer_mel_l1": 0.0, "outer_mel_cos": 1.0, "inner_mel_l1": 0.0, "locality_ratio": 1.0}

    if target_center_s is None:
        c_idx = n_r // 2
    else:
        c_idx = int(np.clip(round(target_center_s / 0.02), 1, n_r - 2))
    hw = max(2, int(round(target_half_width_s / 0.02)))
    r_lo = max(0, c_idx - hw)
    r_hi = min(n_r, c_idx + hw)
    # Map proportionally into candidate length
    c_lo = max(0, int(round(r_lo * n_c / n_r)))
    c_hi = min(n_c, max(c_lo + 1, int(round(r_hi * n_c / n_r))))

    outer_parts_l1, outer_parts_cos = [], []
    if r_lo >= 2 and c_lo >= 2:
        l1, cs = _banded_dtw_distance(cand_mel[:c_lo], ref_mel[:r_lo])
        outer_parts_l1.append(l1)
        outer_parts_cos.append(cs)
    if (n_r - r_hi) >= 2 and (n_c - c_hi) >= 2:
        l1, cs = _banded_dtw_distance(cand_mel[c_hi:], ref_mel[r_hi:])
        outer_parts_l1.append(l1)
        outer_parts_cos.append(cs)

    inner_l1, _ = _banded_dtw_distance(cand_mel[c_lo:c_hi], ref_mel[r_lo:r_hi])
    outer_l1 = float(np.mean(outer_parts_l1)) if outer_parts_l1 else inner_l1
    outer_cos = float(np.mean(outer_parts_cos)) if outer_parts_cos else 1.0
    locality_ratio = float(inner_l1 / max(outer_l1, 1e-6))
    return {
        "outer_mel_l1": outer_l1,
        "outer_mel_cos": outer_cos,
        "inner_mel_l1": inner_l1,
        "locality_ratio": locality_ratio,
    }


def paired_unit_bootstrap(
    deltas: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, float]:
    """Paired bootstrap CI and directional win-rate over independent (carrier, voice) units."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "positive_rate": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "positive_rate": float((arr > 0).mean()),
    }
