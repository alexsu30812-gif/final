"""How far a sung vocal's note changes land from the note boundaries it was asked to sing, and how
often its voice cuts out inside a note.

For each pair of adjacent notes in the SoulX target at least a semitone apart, the moment the sung
pitch (RMVPE, 50 fps) crosses halfway between them is found within 0.25 s of the target boundary,
interpolated between frames. Reports, per vocal, the median deviation (positive = late), its spread
(middle 80 %), the share of changes more than 60 ms early or late, and how much the deviation jumps
from one change to the next (median absolute difference), which is what makes a line sound like it
rushes and drags. Dropouts: the share of notes of 0.2 s or more whose pitch track has a gap of at
least 40 ms between 0.10 s after the onset (past any voiceless consonant) and 0.03 s before the end.
Syllable landing: where each syllable is heard to start, against its note start in --beats (the
score's notes; default the vocal's own target). For a syllable with an initial consonant, the first
voiced frame after a break in voicing from 0.2 s before the note start, i.e. the vowel after the
consonant; if the voice does not break there (nasals, liquids, and the b/d/g that SoulX voices
through), or the syllable has no initial, the pitch change into the note. Reported as median,
10-90 % spread, share within 50 ms, median jump between syllables, and the median per initial class
(fricative or affricate, aspirated stop, plain stop, nasal or liquid, none), which anticipation.py
fits SoulX-Singer's consonant timing to. Writes timing.json in the config's output folder.
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\timing.py midisag_eval\\stage2c.json --vocals a.wav ... --targets ta.json ...
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "midi_sag"))
from soulx_melody import initial  # noqa: E402

FPS = 50
CLASSES = {**dict.fromkeys(("zh", "ch", "sh", "j", "q", "x", "z", "c", "s", "f", "h"), "fricative"),
           **dict.fromkeys(("p", "t", "k"), "aspirated"), **dict.fromkeys(("b", "d", "g"), "plain"),
           **dict.fromkeys(("m", "n", "l", "r"), "nasal")}


def initial_class(phoneme):
    """fricative (incl. affricates), aspirated, plain (b d g), nasal (m n l r) or none, for a SoulX phoneme."""
    return CLASSES.get(initial(phoneme), "none")


def target_notes(path):
    notes = []
    for item in json.loads(Path(path).read_text(encoding="utf-8")):
        t = item["time"][0] / 1000
        for pitch, kind, d in zip(item["note_pitch"].split(), item["note_type"].split(), item["duration"].split()):
            if kind != "1" and int(pitch) > 0:
                notes.append((t, t + float(d), int(pitch)))
            t += float(d)
    return notes


def deviations(notes, f0):
    midi = np.where(f0 > 0, librosa.hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
    out = []
    for (s0, e0, m0), (s1, e1, m1) in zip(notes, notes[1:]):
        if s1 - e0 > .03 or abs(m1 - m0) < 1:
            continue
        half = (m0 + m1) / 2
        a, b = int((s1 - .25) * FPS), int((s1 + .25) * FPS)
        seg = midi[max(0, a):b]
        rising = m1 > m0
        found = None
        for k in range(1, len(seg)):
            x0, x1 = seg[k - 1], seg[k]
            if np.isnan(x0) or np.isnan(x1):
                continue
            if (rising and x0 < half <= x1) or (not rising and x0 > half >= x1):
                t = (max(0, a) + k - 1 + (half - x0) / (x1 - x0)) / FPS
                if found is None or abs(t - s1) < abs(found - s1):
                    found = t
        if found is not None:
            out.append(1000 * (found - s1))
    return np.array(out)


def landing(target, f0):
    """[(note start s, initial class, landing ms after the note start)] for the syllables after the first."""
    rows = []
    for item in json.loads(Path(target).read_text(encoding="utf-8")):
        t = item["time"][0] / 1000
        for ph, pitch, kind, d in zip(item["phoneme"].split(), item["note_pitch"].split(), item["note_type"].split(), item["duration"].split()):
            if kind != "1":
                rows.append((t, int(pitch), kind, ph))
            t += float(d)
    midi = np.where(f0 > 0, librosa.hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
    out = []
    for (_, m0, _, _), (t, m, kind, ph) in zip(rows, rows[1:]):
        if kind != "2":
            continue
        a = max(0, int((t - .25) * FPS))
        seg = midi[a:int((t + .25) * FPS)]
        found = None
        if initial(ph):  # the vowel after the consonant, where the voice breaks for it
            for k in range(1, len(seg)):
                if not np.isnan(seg[k]) and np.isnan(seg[k - 1]) and (a + k) / FPS >= t - .2:
                    found = (a + k) / FPS
                    break
        if found is None and abs(m - m0) >= 1:  # otherwise the pitch change into the note
            half = (m + m0) / 2
            for k in range(1, len(seg)):
                x0, x1 = seg[k - 1], seg[k]
                if not np.isnan(x0) and not np.isnan(x1) and ((m > m0 and x0 < half <= x1) or (m < m0 and x0 > half >= x1)):
                    found = (a + k - 1 + (half - x0) / (x1 - x0)) / FPS
                    break
        if found is not None:
            out.append((t, initial_class(ph), 1000 * (found - t)))
    return out


def syllable_landing(target, f0):
    rows = landing(target, f0)
    dev = np.array([d for _, _, d in rows])
    by_class = {}
    for _, cls, d in rows:
        by_class.setdefault(cls, []).append(d)
    return dict(syllables=len(dev), median_ms=round(float(np.median(dev)), 1),
                spread_10_90_ms=round(float(np.percentile(dev, 90) - np.percentile(dev, 10)), 1),
                within_50ms=round(float(np.mean(np.abs(dev) <= 50)), 3), jump_ms=round(float(np.median(np.abs(np.diff(dev)))), 1),
                by_class={c: [len(v), round(float(np.median(v)), 1)] for c, v in sorted(by_class.items())})


def dropouts(notes, f0):
    checked, cut = 0, 0
    for s, e, _ in notes:
        if e - s < .2:
            continue
        voiced = f0[int((s + .10) * FPS):int((e - .03) * FPS)] > 0
        if len(voiced) < 3:
            continue
        checked += 1
        run = longest = 0
        for v in voiced:
            run = 0 if v else run + 1
            longest = max(longest, run)
        cut += longest >= 2
    return round(cut / checked, 3) if checked else None, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--vocals", type=Path, nargs="+")
    parser.add_argument("--targets", type=Path, nargs="+", help="the SoulX target each vocal was sung from")
    parser.add_argument("--beats", type=Path, nargs="*", default=[],
                        help="per vocal, a target whose note starts are the beats (V6 is measured against V4's)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
    from preprocess.tools import F0Extractor
    extractor = F0Extractor(model_path=str(ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"),
                            device="cuda", verbose=False)
    report = {}
    for k, (vocal, target) in enumerate(zip(args.vocals, args.targets)):
        target = args.beats[k] if k < len(args.beats) else target
        notes = target_notes(target)
        f0 = extractor.process(str(vocal), verbose=False)
        dev = deviations(notes, f0)
        jumps = np.abs(np.diff(dev))
        share, checked = dropouts(notes, f0)
        report[str(vocal.resolve().relative_to(ROOT))] = dict(
            changes=len(dev), median_ms=round(float(np.median(dev)), 1),
            middle_80_ms=[round(float(np.percentile(dev, 10)), 1), round(float(np.percentile(dev, 90)), 1)],
            off_by_60ms=round(float(np.mean(np.abs(dev) > 60)), 3),
            jump_ms=round(float(np.median(jumps)), 1) if len(jumps) else None,
            notes_with_dropout=share, notes_checked=checked, syllable_landing=syllable_landing(target, f0))
        print(vocal.name, report[str(vocal.resolve().relative_to(ROOT))], flush=True)
    out = ROOT / config["out"] / "timing.json"
    previous = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    out.write_text(json.dumps({**previous, **report}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
