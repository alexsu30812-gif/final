"""Bandwidth extension: AudioSR fills in the band above a recording's cutoff, the rest stays as it was.

The chorus vocals come from 24 kHz vocoders (SoulX-Singer, SoulX-Singer-SVC) and the original backing,
moved down 7 semitones, stops near 10.7 kHz, while ACE-Step writes the verse and the outro at 48 kHz:
the chorus sounded duller than the parts around it (12 kHz and up: chorus -45 to -57 dB of the vocal
stem's energy against -26 to -34 dB in the verse and outro). AudioSR (haoheliu/audiosr_basic, versatile
audio super-resolution, 48 kHz out) runs on pieces of 10.24 s that overlap by 1 s; it scales each piece
to a peak of 0.5, so its output is scaled back by the piece's peak. Only the band above "crossover" is
taken from it (8th-order Butterworth, zero-phase, at 48 kHz): below that the result is the input
itself. The pieces join with equal-power crossfades over the overlap. Each channel runs on its own.
Writes the result at the input's sample rate. AudioSR's band came out too strong on the original
backing (12-16 kHz 9 dB above 8-10 kHz, where ACE's verse falls by about 3 dB per band) and on the
vocals, so --above-12k-db scales the added band until the energy above 12 kHz is that share of the
whole (ACE's verse: vocal stem -30 to -34 dB, accompaniment -28 to -33 dB); rebalance() does the same
on a file made before, the added band being the result less the input's band below the crossover.
Run from final/ with the AudioSR environment:
  .venv-audiosr\\Scripts\\python.exe midisag_eval\\bwe.py in.wav out.wav --crossover 11500 --above-12k-db -32
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
RATE = 48000
PIECE_S, OVERLAP_S = 10.24, 1.0


def extend(model, x, crossover, steps, seed, guidance):
    """One channel at 48 kHz, band above crossover from AudioSR."""
    import audiosr
    from scipy.signal import butter, sosfiltfilt
    low = butter(8, crossover, btype="lowpass", fs=RATE, output="sos")
    high = butter(8, crossover, btype="highpass", fs=RATE, output="sos")
    piece, hop = round(PIECE_S * RATE), round((PIECE_S - OVERLAP_S) * RATE)
    fade = round(OVERLAP_S * RATE)
    out = np.zeros(len(x) + piece, dtype=np.float64)
    weight = np.zeros_like(out)
    starts = list(range(0, max(1, len(x) - fade - RATE // 10), hop))  # no piece that lies wholly in the last overlap
    for k, start in enumerate(starts):
        chunk = x[start:start + piece]
        peak = float(np.abs(chunk).max())
        if peak < 1e-5:  # silence: nothing to extend
            generated = np.zeros(len(chunk))
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "piece.wav"
                sf.write(path, chunk.astype(np.float32), RATE, subtype="FLOAT")
                generated = np.asarray(audiosr.super_resolution(model, str(path), seed=seed, ddim_steps=steps, guidance_scale=guidance,
                                                                latent_t_per_second=12.8)).reshape(-1)[:len(chunk)]
            generated = np.pad(generated, (0, len(chunk) - len(generated))) * (peak / .5)
        # equal-power ramps where pieces overlap
        w = np.ones(len(chunk))
        if k > 0:
            w[:fade] = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
        if k < len(starts) - 1 and len(chunk) > fade:
            w[-fade:] = np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
        out[start:start + len(chunk)] += w * generated
        weight[start:start + len(chunk)] += w
        print(f"  piece {k + 1}/{len(starts)}", flush=True)
    generated = out[:len(x)] / np.maximum(weight[:len(x)], 1e-6)
    return sosfiltfilt(low, x) + sosfiltfilt(high, generated)


def share_above(y, sr, f=12000):
    """Energy above f as a share of the whole (dB), y (samples,) or (samples, channels)."""
    import librosa
    mono = y.mean(axis=1) if y.ndim == 2 else y
    spec = np.abs(librosa.stft(mono.astype(np.float32), n_fft=4096, hop_length=2048)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    return 10 * np.log10(spec[freqs >= f].sum() / spec.sum() + 1e-12)


def rebalance(source, extended, output, crossover, above_12k_db):
    """Scale the band bwe.py added (extended less source's band below crossover) to above_12k_db."""
    from scipy.signal import butter, sosfiltfilt
    x, sr = sf.read(source, dtype="float64", always_2d=True)
    y, sr_y = sf.read(extended, dtype="float64", always_2d=True)
    if sr != sr_y:
        raise ValueError("source and extended rates differ")
    n = min(len(x), len(y))
    low = sosfiltfilt(butter(8, crossover, btype="lowpass", fs=sr, output="sos"), x[:n], axis=0)
    added = y[:n] - low
    gain = 1.0
    for _ in range(4):  # the share depends on the gain only through the added band
        gain *= 10 ** ((above_12k_db - share_above(low + gain * added, sr)) / 20)
    result = low + gain * added
    sf.write(output, result[:, 0] if result.shape[1] == 1 else result, sr, subtype="FLOAT")
    return round(20 * np.log10(gain), 1), round(share_above(result, sr), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crossover", type=float, required=True, help="Hz; below it the input is kept")
    parser.add_argument("--above-12k-db", type=float, help="scale the added band to this share of the energy above 12 kHz")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import audiosr
    import librosa
    model = audiosr.build_model(model_name="basic", device="cuda")
    x, sr = sf.read(args.input, dtype="float64", always_2d=True)
    channels = []
    for c in range(x.shape[1]):
        y = librosa.resample(x[:, c], orig_sr=sr, target_sr=RATE) if sr != RATE else x[:, c]
        print(f"channel {c + 1}/{x.shape[1]}", flush=True)
        y = extend(model, y, args.crossover, args.steps, args.seed, args.guidance)
        channels.append(librosa.resample(y, orig_sr=RATE, target_sr=sr) if sr != RATE else y)
    n = min(len(ch) for ch in channels)
    result = np.stack([ch[:n] for ch in channels], axis=1)
    result = np.pad(result, ((0, max(0, len(x) - n)), (0, 0)))[:len(x)]
    sf.write(args.output, result[:, 0] if x.shape[1] == 1 else result, sr, subtype="FLOAT")
    if args.above_12k_db is not None:
        print("added band", rebalance(args.input, args.output, args.output, args.crossover, args.above_12k_db), flush=True)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    sys.exit(main())
