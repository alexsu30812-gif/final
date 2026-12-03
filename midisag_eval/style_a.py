"""Singer A's way of holding and joining notes, measured on his previews, for SoulX-Singer's melody mode.

Measures, on 50 fps F0 curves and their note segmentation:
- vibrato on notes of at least 0.4 s: from 0.10 s after the onset to 0.06 s before the end, cents
  around a straight-line fit; its standard deviation and the strongest rate between 3 and 9 Hz
- glides between adjacent notes at least a semitone apart (each note 0.15 s or longer): the time
  the pitch takes from 20 % to 80 % of the interval, with crossings interpolated between frames
Sources: singer A's phrases (profile_a.py's SoulX annotation: ROSVOT notes and RMVPE F0), and for
comparison the 約定 singer (analysis/check_tools.py's annotation). midi_sag/soulx_melody.expressive_f0
then draws curves with trial parameters, measured the same way, to find the vibrato amplitude,
rate and glide time whose curves measure like singer A. Writes outputs/midisag_eval/singer_a/style.json.

With --vocals WAV..., measures those vocals instead (RMVPE, score notes of the config's window and
key as the segmentation) and adds them to style.json under "vocals".
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\style_a.py
  .venv-prep\\Scripts\\python.exe midisag_eval\\style_a.py --config midisag_eval\\stage2c.json --vocals a.wav b.wav
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "midi_sag"))
sys.path.insert(0, str(ROOT / "analysis"))
import soulx_melody as sm  # noqa: E402
from yueding_score import score_notes  # noqa: E402

FPS = 50
OUT = ROOT / "outputs/midisag_eval/singer_a/style.json"
A_ANNOTATIONS = ROOT / "outputs/midisag_eval/singer_a/soulx"
B_ANNOTATION = ROOT / "outputs/analysis_check/soulx/metadata.json"


def annotated_notes(path):
    """(notes, f0) per annotated segment: notes as (start, end, midi) in seconds from the segment start."""
    out = []
    for seg in json.loads(Path(path).read_text(encoding="utf-8")):
        f0 = np.array([float(x) for x in seg["f0"].split()])
        notes, t = [], 0.0
        for pitch, kind, d in zip(seg["note_pitch"].split(), seg["note_type"].split(), seg["duration"].split()):
            if kind != "1" and int(pitch) > 0:
                notes.append((t, t + float(d), int(pitch)))
            t += float(d)
        out.append((notes, f0))
    return out


def vibrato(notes, f0):
    stds, rates = [], []
    freqs = np.fft.rfftfreq(1024, 1 / FPS)
    band = (freqs >= 3) & (freqs <= 9)
    for s, e, _ in notes:
        if e - s < .4:
            continue
        seg = f0[int((s + .10) * FPS):int((e - .06) * FPS)]
        if len(seg) < 12 or not (seg > 0).all():
            continue
        cents = 1200 * np.log2(seg / 440.0)
        t = np.arange(len(cents)) / FPS
        resid = cents - np.polyval(np.polyfit(t, cents, 1), t)
        stds.append(float(resid.std()))
        spectrum = np.abs(np.fft.rfft(resid * np.hanning(len(resid)), n=1024))
        rates.append(float(freqs[band][np.argmax(spectrum[band])]))
    return stds, rates


def glides(notes, f0):
    times = []
    for (s0, e0, m0), (s1, e1, m1) in zip(notes, notes[1:]):
        if s1 - e0 > .03 or abs(m1 - m0) < 1 or e0 - s0 < .15 or e1 - s1 < .15:
            continue
        a, b = int((e0 - .15) * FPS), int((s1 + .15) * FPS)
        seg = f0[a:b]
        if len(seg) < 10 or not (seg > 0).all():
            continue
        frac = (librosa.hz_to_midi(seg) - m0) / (m1 - m0)
        def crossing(level):
            for k in range(1, len(frac)):
                if frac[k - 1] < level <= frac[k]:
                    return (k - 1 + (level - frac[k - 1]) / (frac[k] - frac[k - 1])) / FPS
            return None
        t20, t80 = crossing(.2), crossing(.8)
        if t20 is not None and t80 is not None and 0 < t80 - t20 < .3:
            times.append(t80 - t20)
    return times


def summarize(pairs):
    stds, rates, glide = [], [], []
    for notes, f0 in pairs:
        s, r = vibrato(notes, f0)
        stds += s
        rates += r
        glide += glides(notes, f0)
    return dict(vibrato_cents=round(float(np.median(stds)), 1) if stds else None,
                vibrato_hz=round(float(np.median(rates)), 2) if rates else None,
                glide_ms=round(1000 * float(np.median(glide)), 1) if glide else None,
                long_notes=len(stds), glides=len(glide))


def drawn(amplitude, rate, glide_s, seed=0):
    """Measure a curve drawn by soulx_melody.expressive_f0 with these parameters on a test melody."""
    sm.VIBRATO_SEMITONES, sm.VIBRATO_HZ, sm.GLIDE_S = amplitude, rate, glide_s
    pitches = [57, 59, 61, 59, 62, 61, 59, 57, 0, 64, 62, 61, 59, 61, 0] * 3
    durations = [.75, .375, .75, .375, 1.5, .375, .75, 1.125, .375, .75, .375, .75, .375, 1.5, .75] * 3
    f0 = sm.expressive_f0(pitches, durations, seed)
    starts = np.concatenate([[0.0], np.cumsum(durations)[:-1]])
    notes = [(s, s + d, p) for s, d, p in zip(starts, durations, pitches) if p > 0]
    return summarize([(notes, f0)])


def calibrate(target):
    """expressive_f0 parameters whose drawn curves measure like the target (vibrato cents and Hz, glide ms)."""
    amplitude, rate, glide_s = sm.VIBRATO_SEMITONES, target["vibrato_hz"], target["glide_ms"] / 1000
    for _ in range(4):  # the measures respond almost linearly to their own parameter
        got = drawn(amplitude, rate, glide_s)
        amplitude *= target["vibrato_cents"] / got["vibrato_cents"]
        rate *= target["vibrato_hz"] / got["vibrato_hz"]
        glide_s *= target["glide_ms"] / got["glide_ms"]
    check = drawn(amplitude, rate, glide_s, seed=1)
    return dict(VIBRATO_SEMITONES=round(amplitude, 4), VIBRATO_HZ=round(rate, 3), GLIDE_S=round(glide_s, 4),
                check_on_another_seed=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="stage config (score window and transpose) for --vocals")
    parser.add_argument("--vocals", type=Path, nargs="*", default=[])
    parser.add_argument("--targets", type=Path, nargs="*", default=[],
                        help="the SoulX target each vocal was sung from, for its own note timing (else the score's)")
    args = parser.parse_args()
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if args.vocals:
        sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
        from preprocess.tools import F0Extractor
        config = json.loads(args.config.read_text(encoding="utf-8"))
        lo, hi = config["score_window"]
        score = [(s - lo, min(e, hi) - lo, m + config["transpose"]) for s, e, m, _ in score_notes() if lo <= s < hi]
        extractor = F0Extractor(model_path=str(ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"),
                                device="cuda", verbose=False)
        report.setdefault("vocals", {})
        for k, path in enumerate(args.vocals):
            if k < len(args.targets):
                items = json.loads(args.targets[k].read_text(encoding="utf-8"))
                notes = []
                for item in items:
                    t = item["time"][0] / 1000
                    for pitch, kind, d in zip(item["note_pitch"].split(), item["note_type"].split(), item["duration"].split()):
                        if kind != "1" and int(pitch) > 0:
                            notes.append((t, t + float(d), int(pitch)))
                        t += float(d)
            else:
                notes = score
            f0 = extractor.process(str(path), verbose=False)
            report["vocals"][str(path.resolve().relative_to(ROOT))] = summarize([(notes, f0)])
            print(path.name, report["vocals"][str(path.resolve().relative_to(ROOT))], flush=True)
    else:
        songs = {p.parent.name: summarize(annotated_notes(p)) for p in sorted(A_ANNOTATIONS.glob("*/metadata.json"))}
        pooled = summarize([pair for p in sorted(A_ANNOTATIONS.glob("*/metadata.json")) for pair in annotated_notes(p)])
        report.update(singer_a=pooled, singer_a_songs=songs, b_singer=summarize(annotated_notes(B_ANNOTATION)),
                      soulx_melody_defaults=dict(VIBRATO_SEMITONES=round(sm.VIBRATO_SEMITONES, 4), VIBRATO_HZ=sm.VIBRATO_HZ,
                                                 GLIDE_S=sm.GLIDE_S),
                      expressive_f0_for_singer_a=calibrate(pooled))
        print(json.dumps({k: v for k, v in report.items() if k != "singer_a_songs"}, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
