"""Gate 1 checks for repainted songs: chorus preservation, key, beat, vocals and seams.

Every seed folder made by repaint.py is compared with the real song laid out the same
way: CCMusic's own 12 s before the chorus, the same chorus and what follows it, mixed
with the same gains. For each: whether the chorus is unchanged, whether the new regions
stay in key and on the chorus's 80 BPM grid, whether they are sung (Hybrid Demucs vocal
stem), their loudness, and how large the change in sound is at the two seams compared
with ordinary bar lines inside the chorus. Writes check.json and an MP3 per version.

Run with the project environment from final/:  .venv\\Scripts\\python.exe ace_step\\check.py
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "midi_sag"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_source import CHORUS_DIR, loudness  # noqa: E402
from chorus_to_song import separate  # noqa: E402  Hybrid Demucs, 44.1 kHz

RUN = ROOT / "outputs/yueding_acestep_gate1"
DATA = ROOT / "third_party/yueding"
VOCAL_OFFSET, BACKING_OFFSET = -29.54, -0.46  # file time minus score time (midi_sag/yueding_ab.py)
CHORUS_SCORE_START = 78.0
RATE = 22050
NAMES = "C C# D D# E F F# G G# A A# B".split()
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
E_MAJOR_PCS = [4, 6, 8, 9, 11, 1, 3]


def read_span(path, start, seconds, rate):
    with sf.SoundFile(path) as f:
        f.seek(round(start * f.samplerate))
        x = f.read(round(seconds * f.samplerate), dtype="float32", always_2d=True)
        sr = f.samplerate
    x = np.repeat(x[:, :1], 2, axis=1) if x.shape[1] == 1 else x
    return librosa.resample(x.T, orig_sr=sr, target_sr=rate).T


def original_song(plan):
    """The real song laid out like the Gate 1 timeline, with the gains of build_source.py."""
    rate, span = plan["sample_rate"], plan["duration_s"]
    v, vr = sf.read(CHORUS_DIR / "vocal.wav", dtype="float32", always_2d=True)
    b, br = sf.read(CHORUS_DIR / "reference_backing.wav", dtype="float32", always_2d=True)
    v = np.repeat(v[:, :1], 2, axis=1)
    gv, gb = 10 ** ((-18 - loudness(v, vr)) / 20), 10 ** ((-21 - loudness(b, br)) / 20)
    master = min(1.0, 10 ** (-2 / 20) / np.abs(gv * v + gb * b).max())
    start = CHORUS_SCORE_START - plan["chorus_s"][0]
    mix = gv * read_span(DATA / "source_vocal.wav", start + VOCAL_OFFSET, span, rate)
    mix = mix + gb * read_span(DATA / "source_backing.wav", start + BACKING_OFFSET, span, rate)[:len(mix)]
    return (master * mix).astype(np.float32)


def key_of(chroma):
    v = chroma.mean(axis=1)
    scores = {f"{NAMES[k]} {mode}": float(np.corrcoef(v, np.roll(prof, k))[0, 1])
              for k in range(12) for mode, prof in (("major", MAJOR), ("minor", MINOR))}
    best = max(scores, key=scores.get)
    return best, round(scores[best], 2)


def beat_offset(y, lo, hi, bpm, anchor):
    perc = librosa.effects.percussive(y[int(lo * RATE):int(hi * RATE)], margin=2)
    env = librosa.onset.onset_strength(y=perc, sr=RATE, hop_length=256)
    t = lo + np.arange(len(env)) * 256 / RATE
    beat = 60 / bpm
    grid = np.arange(anchor + np.ceil((lo - anchor) / beat) * beat, hi - 1e-6, beat)
    offsets = np.arange(-beat / 2, beat / 2, .005)
    score = np.array([np.interp(grid + d, t, env).mean() for d in offsets])
    tempo = float(librosa.feature.tempo(onset_envelope=env, sr=RATE, hop_length=256, start_bpm=bpm)[0])
    return dict(offset_ms=round(1000 * float(offsets[score.argmax()])), tempo=round(tempo, 1))


def analyse(out, sr, plan):
    a, b = plan["chorus_s"]
    regions = {"new before": (0.0, a), "chorus": (a, b), "new after": (b, plan["duration_s"])}
    mono = librosa.resample(out.mean(axis=1), orig_sr=sr, target_sr=RATE)
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(mono, margin=2), sr=RATE, hop_length=512)
    vocal = separate(np.ascontiguousarray(librosa.resample(out.T, orig_sr=sr, target_sr=44100).T)).mean(axis=1)
    v22 = librosa.resample(vocal, orig_sr=44100, target_sr=RATE)
    f0, voiced, _ = librosa.pyin(v22, sr=RATE, fmin=120, fmax=1000, hop_length=512)
    stats = {}
    for name, (lo, hi) in regions.items():
        fr = slice(int(lo * RATE / 512), int(hi * RATE / 512))
        pcs = np.round(librosa.hz_to_midi(f0[fr][voiced[fr]])).astype(int) % 12
        key, r = key_of(chroma[:, fr])
        stats[name] = dict(lufs=round(loudness(out[int(lo * sr):int(hi * sr)], sr), 1), key=key, key_r=r,
                           vocal_db=10 * np.log10(np.mean(v22[int(lo * RATE):int(hi * RATE)] ** 2) + 1e-12),
                           sung_notes_in_e_major=round(float(np.isin(pcs, E_MAJOR_PCS).mean()), 2) if len(pcs) > 20 else None,
                           beat=beat_offset(mono, lo, hi, plan["bpm"], a))
    chorus_vocal = stats["chorus"]["vocal_db"]
    for s in stats.values():
        s["vocal_vs_chorus_db"] = round(float(s.pop("vocal_db") - chorus_vocal), 1)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=mono, sr=RATE, hop_length=512, n_mels=64))
    w = int(RATE / 512)

    def jump(t):
        i = int(t * RATE / 512)
        return float(np.linalg.norm(mel[:, i - w:i].mean(1) - mel[:, i:i + w].mean(1)))

    bars = np.array([jump(t) for t in np.arange(a + 3, b - 1, 3.0)])
    seams = {f"{t:.1f}s": dict(jump=round(jump(t), 1), above_chorus_bar_lines_pct=round(100 * float(np.mean(bars < jump(t)))))
             for t in (a, b)}
    return dict(regions=stats, seams=seams)


def main():
    plan = json.loads((RUN / "plan.json").read_text(encoding="utf-8"))
    source, sr = sf.read(RUN / "source.wav", dtype="float64", always_2d=True)
    a, b = plan["chorus_s"]
    i0, i1 = int((a + .03) * sr), int((b - .03) * sr)
    reference = original_song(plan)
    sf.write(RUN / "original_song.mp3", reference, sr, compression_level=.15, bitrate_mode="VARIABLE")
    report = {"original_song": analyse(reference, sr, plan)}
    for folder in sorted(RUN.glob("seed*")):
        out = sf.read(folder / "final.wav", dtype="float64", always_2d=True)[0]
        s, o = source[i0:i1], out[i0:i1]
        gain = float(np.sum(o * s) / np.sum(s * s))
        residual = 10 * np.log10(np.sum((gain * s) ** 2) / (np.sum((o - gain * s) ** 2) + 1e-30))
        report[folder.name] = dict(chorus_gain_db=round(20 * np.log10(gain), 2), chorus_residual_db=round(float(residual), 1),
                                   **analyse(out.astype(np.float32), sr, plan))
        sf.write(RUN / f"{folder.name}.mp3", out.astype(np.float32), sr, compression_level=.15, bitrate_mode="VARIABLE")
    (RUN / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
