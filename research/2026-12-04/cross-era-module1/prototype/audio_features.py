"""Bounded real-audio pilot features; beat regularity is not beat correctness.

Recipe choices are recorded in the 2026-12-05 pilot ledger P-004--P-009.
Primary API references (librosa 0.11):
https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_strength.html
https://librosa.org/doc/0.11.0/generated/librosa.beat.beat_track.html
https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_stft.html
"""

import numpy as np
import librosa
from scipy import signal


SR = 24000
N_FFT = 1024
HOP = 256
CONTEXT_SECONDS = 8.0
FEATURE_RECIPE = "mert-last24k4s-low6-librosa011-clip-pilot-v1"
feature_recipe = FEATURE_RECIPE
LOW_NAMES = ["rms_jump_db", "centroid_delta_norm", "flux_at_seam",
             "onset_phase_gap", "bpm_log_ratio", "chroma_cosine_distance"]
_EPS = 1e-12


def _check_sr(sr):
    if sr != SR:
        raise ValueError(f"this recipe requires {SR} Hz, received {sr}")


def _audio(y, name="audio", min_samples=1):
    value = np.asarray(y)
    if value.ndim != 1 or not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a real mono one-dimensional waveform")
    if value.size < min_samples:
        raise ValueError(f"{name} needs at least {min_samples} samples")
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite samples")
    return value


def _rms(y):
    return float(np.sqrt(np.mean(np.square(y))))


def rms_jump_db(left, right, sr=SR, window_seconds=0.2):
    """RMS ratio in dB over the left tail and right head (not LUFS)."""
    _check_sr(sr)
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be positive and finite")
    count = int(round(window_seconds * sr))
    if count < 1:
        raise ValueError("RMS window is shorter than one sample")
    left = _audio(left, "left", count)
    right = _audio(right, "right", count)
    l_rms, r_rms = _rms(left[-count:]), _rms(right[:count])
    if min(l_rms, r_rms) <= _EPS:
        raise ValueError("missing RMS: a seam window is silent")
    return float(20.0 * np.log10((r_rms + _EPS) / (l_rms + _EPS)))


def bandlimit(y):
    """Apply the declared full-clip zero-phase lowpass mixture and RMS match."""
    y = _audio(y, min_samples=N_FFT)
    original_rms = _rms(y)
    if original_rms <= _EPS:
        raise ValueError("cannot RMS-match silent audio")
    sos = signal.butter(4, 4500, btype="lowpass", fs=SR, output="sos")
    filtered = signal.sosfiltfilt(sos, y)
    mixed = 0.5 * y + 0.5 * filtered
    mixed_rms = _rms(mixed)
    if mixed_rms <= _EPS or not np.isfinite(mixed_rms):
        raise ValueError("bandlimit produced invalid RMS")
    return np.asarray(mixed * (original_rms / mixed_rms), dtype=np.float32)


def render_sides(left, right, fade_ms=25):
    """Fade each side to/from zero without overlap, truncation, or time shift."""
    left, right = _audio(left, "left"), _audio(right, "right")
    if not np.isfinite(fade_ms) or fade_ms <= 0:
        raise ValueError("fade_ms must be positive and finite")
    count = int(round(fade_ms * SR / 1000.0))
    if count < 2 or min(len(left), len(right)) < count:
        raise ValueError("fade needs at least two samples and must fit both sides")
    l_out, r_out = left.copy(), right.copy()
    angles = np.linspace(0.0, np.pi / 2.0, count)
    l_out[-count:] *= np.cos(angles) ** 2
    r_out[:count] *= np.sin(angles) ** 2
    # Set mathematical endpoints exactly, so artifact diagnostics see actual zeros.
    l_out[-1], r_out[0] = 0.0, 0.0
    return l_out.astype(np.float32), r_out.astype(np.float32)


def estimate_grid(y, sr=SR):
    """Return a regular estimated grid, or reject; no calibrated confidence claim.

    ``period`` is the median detected inter-beat interval and ``bpm`` is 60/period,
    with no half/double-time folding. The tracker tempo is a separate diagnostic.
    """
    _check_sr(sr)
    y = _audio(y, min_samples=N_FFT)
    if _rms(y) <= 1e-10:
        raise ValueError("beat estimate rejected: silent audio")
    envelope = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP, n_fft=N_FFT,
        win_length=N_FFT, window="hann", center=True,
    )
    if not np.isfinite(envelope).all() or np.max(envelope, initial=0.0) <= 1e-10:
        raise ValueError("beat estimate rejected: missing onset strength")
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=envelope, sr=sr, hop_length=HOP,
        start_bpm=120.0, tightness=100.0, trim=True, units="frames",
    )
    tempo = np.asarray(tempo, dtype=float).reshape(-1)
    if tempo.size != 1 or not np.isfinite(tempo[0]) or tempo[0] <= 0:
        raise ValueError("beat estimate rejected: invalid raw BPM")
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)
    if len(beats) < 4:
        raise ValueError(f"beat estimate rejected: fewer than four beats ({len(beats)})")
    intervals = np.diff(beats)
    period = float(np.median(intervals))
    if not np.isfinite(period) or not 0.28 <= period <= 1.2:
        raise ValueError(f"beat estimate rejected: median period {period:.6f} outside [0.28, 1.2]")
    regularity = float(np.median(np.abs(intervals - period)) / period)
    if not np.isfinite(regularity) or regularity > 0.12:
        raise ValueError(f"beat estimate rejected: interval MAD/median {regularity:.6f} > 0.12")
    return {"bpm": float(60.0 / period), "period": period,
            "bpm_definition": "60/medianbeatinterval", "tracker_tempo_bpm": float(tempo[0]),
            "beats_seconds": [float(b) for b in beats],
            "regularity_mad": regularity, "n_beats": int(len(beats))}


def _magnitude(y):
    return np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP,
                              win_length=N_FFT, window="hann", center=False))


def centroid_delta_norm(left, right, sr=SR):
    """Mean magnitude-weighted 1024-FFT centroid over each 200 ms seam window."""
    _check_sr(sr)
    count = int(round(0.2 * sr))
    left, right = _audio(left, "left", count), _audio(right, "right", count)
    frequencies = np.fft.rfftfreq(N_FFT, d=1.0 / sr)
    centroids = []
    for window in (left[-count:], right[:count]):
        magnitudes = _magnitude(window)
        mass = magnitudes.sum(axis=0)
        if np.any(mass <= _EPS):
            raise ValueError("missing centroid: a spectral frame is silent")
        centroids.append(float(np.mean((frequencies[:, None] * magnitudes).sum(axis=0) / mass)))
    return float((centroids[1] - centroids[0]) / (sr / 2.0))


def _seam_flux(left, right):
    joined = np.concatenate([left, right])
    magnitude = _magnitude(joined)
    centers = np.arange(magnitude.shape[1]) * HOP + N_FFT / 2.0
    # Adjacent frame centers bracket the seam; equality belongs to right frame.
    r_index = int(np.searchsorted(centers, len(left), side="left"))
    l_index = r_index - 1
    if l_index < 0 or r_index >= magnitude.shape[1]:
        raise ValueError("not enough audio for STFT frames bracketing seam")
    pair = magnitude[:, [l_index, r_index]]
    mass = pair.sum(axis=0)
    if np.any(mass <= _EPS):
        raise ValueError("missing seam flux: a spectral frame is silent")
    normalized = pair / mass[None, :]
    flux = float(np.maximum(normalized[:, 1] - normalized[:, 0], 0).sum())
    return flux, {"left_frame": l_index, "right_frame": r_index,
                  "left_center_seconds": float(centers[l_index] / SR),
                  "right_center_seconds": float(centers[r_index] / SR)}


def chroma_cosine_distance(left, right, left_period, right_period, sr=SR):
    """Cosine distance between mean unnormalized power-STFT chroma, one beat each."""
    _check_sr(sr)
    vectors = []
    for name, waveform, period, tail in (("left", left, left_period, True),
                                         ("right", right, right_period, False)):
        if not np.isfinite(period) or period <= 0:
            raise ValueError("chroma period must be finite and positive")
        count = int(round(period * sr))
        if count < N_FFT:
            raise ValueError("one-beat chroma window is shorter than FFT size")
        waveform = _audio(waveform, name, count)
        segment = waveform[-count:] if tail else waveform[:count]
        power = _magnitude(segment) ** 2
        chroma = librosa.feature.chroma_stft(
            S=power, sr=sr, n_fft=N_FFT, hop_length=HOP,
            tuning=0.0, norm=None, n_chroma=12,
        )
        vector = chroma.mean(axis=1)
        if not np.isfinite(vector).all() or np.linalg.norm(vector) <= _EPS:
            raise ValueError(f"missing chroma: {name} window has no usable energy")
        vectors.append(vector)
    cosine = float(np.dot(*vectors) / (np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])))
    return float(1.0 - np.clip(cosine, 0.0, 1.0))


def low_features(left, right, left_context, right_context, sr=SR):
    """Extract six actual audio proxies plus JSON-serializable estimator details.

    ``left``/``right`` are already-rendered sides. Contexts are supplied in each
    side's production view before the seam fade, with the seam at left end and
    right start. Only the last/first eight seconds are used for beat estimation.
    """
    _check_sr(sr)
    left, right = _audio(left, "left", N_FFT), _audio(right, "right", N_FFT)
    context_count = int(round(CONTEXT_SECONDS * sr))
    lc = _audio(left_context, "left_context", context_count)[-context_count:]
    rc = _audio(right_context, "right_context", context_count)[:context_count]
    l_grid, r_grid = estimate_grid(lc, sr), estimate_grid(rc, sr)
    l_phase = float(((len(lc) / sr - l_grid["beats_seconds"][-1]) / l_grid["period"]) % 1.0)
    r_phase = float((-r_grid["beats_seconds"][0] / r_grid["period"]) % 1.0)
    phase_difference = abs(l_phase - r_phase)
    phase_gap = float(min(phase_difference, 1.0 - phase_difference))
    flux, flux_details = _seam_flux(left, right)
    values = np.asarray([
        rms_jump_db(left, right, sr),
        centroid_delta_norm(left, right, sr), flux, phase_gap,
        np.log(r_grid["bpm"] / l_grid["bpm"]),
        chroma_cosine_distance(left, right, l_grid["period"], r_grid["period"], sr),
    ], dtype=np.float32)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("low feature extraction produced invalid values")
    details = {"recipe": FEATURE_RECIPE, "sample_rate": int(sr),
               "n_fft": N_FFT, "hop_length": HOP,
               "context_seconds": CONTEXT_SECONDS,
               "left_grid": l_grid, "right_grid": r_grid,
               "left_phase_at_seam": l_phase, "right_phase_at_seam": r_phase,
               "flux_frames": flux_details,
               "low": {name: float(value) for name, value in zip(LOW_NAMES, values)}}
    return values, details


def artifact_features(left, right, sr=SR):
    """Single-sample jump, ±20 ms difference energy, ±10 ms exact-zero fraction."""
    _check_sr(sr)
    half20, half10 = int(round(0.020 * sr)), int(round(0.010 * sr))
    left = _audio(left, "left", half20)
    right = _audio(right, "right", half20)
    seam_window = np.concatenate([left[-half20:], right[:half20]])
    zero_window = np.concatenate([left[-half10:], right[:half10]])
    return np.asarray([abs(float(right[0] - left[-1])),
                       float(np.mean(np.diff(seam_window) ** 2)),
                       float(np.mean(zero_window == 0.0))], dtype=np.float64)
