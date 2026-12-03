"""Mix a dry synthetic vocal over a generated backing.

Steps: per-section timing correction from the sung onsets, high-frequency restoration
for a band-limited vocal, vocal EQ and compression, reverb and delay sends, backing EQ,
a fixed vocal-to-backing balance, loudness matched to a reference mix, and a look-ahead
peak limiter.
"""
import json
from pathlib import Path

import librosa
import mido
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

SR = 44100
VOCAL_OVER_BACKING_DB = 2.0   # RMS of the dry vocal over the backing while singing
REVERB_SEND_DB = -13.0
DELAY_SEND_DB = -20.0
MAX_SHIFT_S = 0.08


def biquad(kind, f0, q=0.707, gain_db=0.0, sr=SR):
    """Coefficients from the RBJ audio EQ cookbook."""
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / sr
    cos, alpha = np.cos(w), np.sin(w) / (2 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cos, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cos, 1 - alpha / A]
    elif kind == "highshelf":
        s = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cos + s), -2 * A * ((A - 1) + (A + 1) * cos), A * ((A + 1) + (A - 1) * cos - s)]
        a = [(A + 1) - (A - 1) * cos + s, 2 * ((A - 1) - (A + 1) * cos), (A + 1) - (A - 1) * cos - s]
    elif kind == "highpass":
        b = [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]
        a = [1 + alpha, -2 * cos, 1 - alpha]
    elif kind == "lowpass":
        b = [(1 - cos) / 2, 1 - cos, (1 - cos) / 2]
        a = [1 + alpha, -2 * cos, 1 - alpha]
    else:
        raise ValueError(kind)
    return np.array(b) / a[0], np.array(a) / a[0]


def eq(x, bands):
    for kind, *params in bands:
        b, a = biquad(kind, *params)
        x = signal.lfilter(b, a, x, axis=0)
    return x


HF_TARGET_DB = -35.0  # energy above 12 kHz relative to the whole vocal; the original singer of 小手拉大手: -34.5 dB


def hf_level(x, low=12000):
    """Share of the energy above `low` Hz, in dB, from one FFT (an IIR high-pass would
    leak the strong low-mid energy of a voice into this measurement)."""
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return float(10 * np.log10(power[freqs >= low].sum() / (power.sum() + 1e-12) + 1e-12))


def fir(cutoff, pass_zero):
    """Linear-phase FIR with about 100 dB of stop-band rejection."""
    return signal.firwin(2047, cutoff, pass_zero=pass_zero, fs=SR, window=("kaiser", 10.0))


def excite(vocal):
    """Restore the top octave of a band-limited vocal (SoulX-Singer renders at 24 kHz).

    Rectifying the 5.5-11 kHz band creates components at twice those frequencies; the part
    above 12 kHz is added at the original singer's level. A vocal that already has this
    band is left alone. Returns the vocal and its level above 12 kHz before and after (dB)."""
    before = hf_level(vocal)
    if before > HF_TARGET_DB - 10:
        return vocal, round(before, 1), round(before, 1)
    band = signal.fftconvolve(vocal, fir([5500, 11000], False), mode="same")
    air = signal.fftconvolve(np.abs(band), fir(12000, False), mode="same")
    air *= np.sqrt(10 ** (HF_TARGET_DB / 10) * np.sum(vocal ** 2) / (np.sum(air ** 2) + 1e-12))
    out = vocal + air
    return out, round(before, 1), round(hf_level(out), 1)


def active_mask(x, floor_db=-35.0, window=.05):
    """Samples within floor_db of the loudest 50 ms window."""
    mono = x if x.ndim == 1 else x.mean(axis=1)
    power = uniform_filter1d(mono ** 2, size=int(window * SR))
    level = 10 * np.log10(power + 1e-12)
    return level > level.max() + floor_db


def rms_db(x, mask):
    return 10 * np.log10(np.mean(x[mask] ** 2) + 1e-12)


def compress(x, threshold_db, ratio=3.0, attack=.005, release=.12, hop=64):
    """Feed-forward RMS compressor; returns the signal and the largest gain reduction in dB."""
    mono = x if x.ndim == 1 else x.mean(axis=1)
    level = 10 * np.log10(uniform_filter1d(mono ** 2, size=int(.01 * SR)) + 1e-12)[::hop]
    target = -np.maximum(level - threshold_db, 0) * (1 - 1 / ratio)
    a_att, a_rel = np.exp(-hop / (attack * SR)), np.exp(-hop / (release * SR))
    smooth = np.empty_like(target)
    cur = 0.0
    for i, t in enumerate(target):
        coef = a_att if t < cur else a_rel
        cur = coef * cur + (1 - coef) * t
        smooth[i] = cur
    gain = 10 ** (np.interp(np.arange(len(mono)), np.arange(len(smooth)) * hop, smooth) / 20)
    return x * (gain if x.ndim == 1 else gain[:, None]), float(-smooth.min())


def reverb_ir(rt60=1.6, predelay=.025, seed=7):
    """Decaying stereo noise, band-limited so the tail stays out of the low mids."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * rt60 * 1.1)) / SR
    ir = rng.standard_normal((len(t), 2)) * np.exp(-6.91 * t / rt60)[:, None]
    ir = eq(ir, [("highpass", 300), ("lowpass", 6000)])
    ir = np.vstack([np.zeros((int(predelay * SR), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def ping_pong(x, delay_s, feedback=.3, taps=4):
    d = round(delay_s * SR)
    src = eq(x, [("highpass", 400), ("lowpass", 4000)])
    out = np.zeros((len(x) + d * taps, 2))
    for k in range(1, taps + 1):
        out[k * d:k * d + len(x), (k - 1) % 2] += src * feedback ** (k - 1)
    return out[:len(x)]


def limit(x, ceiling_db=-1.0, lookahead=.005, release=.08):
    """Look-ahead peak limiter with instant attack and exponential release."""
    ceiling = 10 ** (ceiling_db / 20)
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(x).max(axis=1), 1e-9))
    L = int(lookahead * SR)
    need = uniform_filter1d(minimum_filter1d(need, size=2 * L + 1), size=L)
    a = np.exp(-1 / (release * SR))
    gain = np.empty_like(need)
    cur = 1.0
    for i, n in enumerate(need):
        cur = n if n < cur else n - (n - cur) * a
        gain[i] = cur
    return np.clip(x * gain[:, None], -ceiling, ceiling), float(-20 * np.log10(gain.min()))


def loudness(x):
    import torch
    import torchaudio.functional as af
    return float(af.loudness(torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32)), SR))


def midi_notes(path):
    mid = mido.MidiFile(str(path))
    tempo, t, active, notes = 500000, 0.0, {}, []
    for msg in mido.merge_tracks(mid.tracks):
        t += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity:
            active[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in active:
            notes.append((active.pop(msg.note), t, msg.note))
    return sorted(notes)


F0_RATE, F0_HOP = 22050, 256
# The original singer of 小手拉大手 reaches each annotated pitch before the annotated onset:
# chorus -23 ms (79 notes), verse -32 ms (134 notes), measured with pitch_arrival below on
# example_input/小手拉大手-梁靜茹-130-C大调.wav. A synthetic vocal is aligned to arrive like the chorus.
ON_TIME_ARRIVAL_S = -0.023


def f0_track(vocal):
    y = librosa.resample(vocal, orig_sr=SR, target_sr=F0_RATE)
    f0, voiced, _ = librosa.pyin(y, sr=F0_RATE, fmin=70, fmax=1000, hop_length=F0_HOP, frame_length=2048)
    return np.where(voiced, librosa.hz_to_midi(f0), np.nan)


def pitch_arrival(midi, notes):
    """Median time from each scored onset until the voice is within 60 cents of the scored pitch."""
    frame = F0_HOP / F0_RATE
    lags = []
    for start, end, pitch in notes:
        i0, i1 = int(max(0, start - .2) / frame), int(min(end, start + .4) / frame)
        hit = np.flatnonzero(np.isfinite(midi[i0:i1]) & (np.abs(midi[i0:i1] - pitch) < .6))
        if len(hit):
            lags.append((i0 + hit[0]) * frame - start)
    return (float(np.median(lags)), len(lags)) if lags else (ON_TIME_ARRIVAL_S, 0)


def align_vocal(vocal, notes, sections):
    """Move each sung section earlier until it reaches pitch as the original singer does.

    A region runs from one sung section to the next, so notes held past a section end
    move with their phrase. Each region moves into the silence before it; sung sections
    are assumed to start after a rest or after an instrumental section.
    """
    n = len(vocal)
    sung = [s for s in sections if s["tag"] in ("verse", "chorus")]
    if not sung:
        return vocal, []
    midi = f0_track(vocal)
    out = np.zeros(n)
    first = round(sung[0]["start"] * SR)
    out[:first] = vocal[:first]
    timing = []
    for k, s in enumerate(sung):
        a = round(s["start"] * SR)
        b = round(sung[k + 1]["start"] * SR) if k + 1 < len(sung) else n
        arrival, count = pitch_arrival(midi, [x for x in notes if a / SR <= x[0] < b / SR])
        late = arrival - ON_TIME_ARRIVAL_S
        shift = min(round(min(max(late, 0.0), MAX_SHIFT_S) * SR), a)
        out[a - shift:b - shift] += vocal[a:b]
        timing.append(dict(section=s["tag"], at_s=round(s["start"], 2), pitch_arrival_ms=round(1000 * arrival),
                           notes=count, late_vs_original_singer_ms=round(1000 * late),
                           applied_shift_ms=round(1000 * shift / SR)))
    return out, timing


def mix_song(run, sections, bpm, reference_mix=None):
    run = Path(run)
    vocal = sf.read(run / "vocal.wav", dtype="float64", always_2d=True)[0][:, 0]
    backing = sf.read(run / "backing.wav", dtype="float64", always_2d=True)[0]
    n = min(len(vocal), len(backing))
    vocal, backing = vocal[:n], backing[:n]
    notes = midi_notes(run / "vocal.mid")

    vocal, timing = align_vocal(vocal, notes, sections)
    vocal, hf_before, hf_after = excite(vocal)

    # Vocal chain.
    mask = active_mask(vocal)
    vocal = eq(vocal, [("highpass", 90), ("peak", 300, 1.0, -2.0), ("peak", 3500, 1.0, 2.0), ("highshelf", 7000, .707, 1.5)])
    vocal, vocal_gr = compress(vocal, threshold_db=rms_db(vocal, mask) + 2.0, ratio=3.0)
    backing = eq(backing, [("highpass", 30), ("peak", 250, .8, -2.0), ("highshelf", 5000, .707, 4.0)])

    # Balance while the voice is present, then add the effect sends.
    gain_db = VOCAL_OVER_BACKING_DB + rms_db(backing.mean(axis=1), mask) - rms_db(vocal, mask)
    vocal *= 10 ** (gain_db / 20)
    wet = np.column_stack([signal.fftconvolve(vocal, ch)[:n] for ch in reverb_ir().T]) * 10 ** (REVERB_SEND_DB / 20)
    wet += ping_pong(vocal, 60 / bpm) * 10 ** (DELAY_SEND_DB / 20)
    mix = backing + vocal[:, None] + wet

    # Loudness: match the reference mix so A/B listening is not biased by level.
    target = loudness(sf.read(str(reference_mix), dtype="float32", always_2d=True)[0]) if reference_mix else -16.0
    mix *= 10 ** ((target - loudness(mix)) / 20)
    mix, limiter_gr = limit(mix)
    fade = round(2 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    mix[:round(.005 * SR)] *= np.linspace(0, 1, round(.005 * SR))[:, None]
    mix = mix.astype(np.float32)
    sf.write(run / "song_mix.wav", mix, SR, subtype="PCM_16")
    sf.write(run / "song_mix.mp3", mix, SR, compression_level=.15, bitrate_mode="VARIABLE")
    report = dict(timing=timing, vocal_above_12khz_db=dict(before=hf_before, after=hf_after, target=HF_TARGET_DB),
                  vocal_over_backing_db=VOCAL_OVER_BACKING_DB, vocal_gain_db=round(gain_db, 1),
                  vocal_compression_max_db=round(vocal_gr, 1), reverb_send_db=REVERB_SEND_DB, delay_send_db=DELAY_SEND_DB,
                  delay="quarter-note ping-pong", loudness_reference=str(reference_mix) if reference_mix else None,
                  target_lufs=round(target, 2), output_lufs=round(loudness(mix), 2),
                  limiter_max_db=round(limiter_gr, 1), peak_dbfs=round(float(20 * np.log10(np.abs(mix).max())), 2),
                  vocal_eq="HP 90 Hz, -2 dB at 300 Hz, +2 dB at 3.5 kHz, +1.5 dB shelf at 7 kHz",
                  backing_eq="HP 30 Hz, -2 dB at 250 Hz, +4 dB shelf at 5 kHz")
    (run / "mix_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run folder with vocal.wav, backing.wav, vocal.mid and plan.json")
    parser.add_argument("--match", type=Path, help="mix whose loudness to match (default: the run's song_midi_sag.wav)")
    args = parser.parse_args()
    plan = json.loads((args.run / "plan.json").read_text(encoding="utf-8"))
    ref = args.match or args.run / "song_midi_sag.wav"
    print(json.dumps(mix_song(args.run, plan["sections"], plan["bpm"], ref if ref.is_file() else None),
                     indent=2, ensure_ascii=False))
