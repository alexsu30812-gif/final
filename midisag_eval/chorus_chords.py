"""Evidence for the 約定 chorus chords beyond the hand-estimated first half (score 78.0-104.2 s).

The hand chords of midi_sag/yueding_ab.py cover the first 26.2 s of the 17-bar chorus (score
78.0-129.0 s). For every half bar of the whole chorus this lists, from the original backing stem:
BTC's large-vocabulary label (the one covering most of the half bar), the strongest bass pitch
class (CQT, E1-D#3) and the three strongest upper pitch classes (C3-B5), next to the
hand label where there is one. midisag_eval/yueding_chorus_chords.json records the chords
chosen from this. Writes outputs/midisag_eval/stage2b/chords_review.json.
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\chorus_chords.py
"""
import json
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from check_tools import BACKING_OFFSET, DATA, GUIDE, GUIDE_START, btc_chords  # noqa: E402

CHORUS = (78.0, 129.0)
HALF_BAR = 1.5
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
OUT = ROOT / "outputs/midisag_eval/stage2b"


def main():
    with sf.SoundFile(DATA / "source_backing.wav") as f:
        rate = f.samplerate
        f.seek(round((CHORUS[0] + BACKING_OFFSET) * rate))
        backing = f.read(round((CHORUS[1] - CHORUS[0]) * rate), dtype="float32", always_2d=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "backing.wav"
        sf.write(clip, backing, rate)
        intervals, labels = btc_chords(clip)
    mono = backing.mean(1)
    def chroma(fmin_note, octaves):
        c = np.abs(librosa.cqt(mono, sr=rate, fmin=librosa.note_to_hz(fmin_note), n_bins=12 * octaves, bins_per_octave=12, hop_length=512))
        return c.reshape(octaves, 12, -1).sum(0), rate / 512
    bass, fps = chroma("E1", 2)        # E1-D#3 folded to pitch classes
    upper, _ = chroma("C3", 3)         # C3-B5
    shift_bass = NAMES.index("E")      # bass bins start at E, not C
    rows = []
    hand = {GUIDE_START - CHORUS[0] + s: label for s, label in GUIDE}
    for k in range(round((CHORUS[1] - CHORUS[0]) / HALF_BAR)):
        a, b = k * HALF_BAR, (k + 1) * HALF_BAR
        overlap = [(min(b, e) - max(a, s), lab) for (s, e), lab in zip(intervals, labels) if e > a and s < b]
        btc = max(overlap)[1] if overlap else "N"
        fa, fb = int(a * fps), int(b * fps)
        bass_pc = NAMES[(int(np.argmax(bass[:, fa:fb].sum(1))) + shift_bass) % 12]
        top = np.argsort(upper[:, fa:fb].sum(1))[::-1][:3]
        current = max((t for t in hand if t <= a + 1e-6), default=None)
        rows.append(dict(score_s=round(CHORUS[0] + a, 2), bar=k // 2 + 1, half=k % 2 + 1, btc=btc, bass=bass_pc,
                         upper=[NAMES[i] for i in top], hand=hand.get(current) if current is not None and a < 26.2 else None))
        r = rows[-1]
        print(f"{r['score_s']:6.2f} bar {r['bar']:2d}.{r['half']}  btc {r['btc']:10s} bass {r['bass']:3s} upper {' '.join(r['upper']):10s} hand {r['hand'] or ''}")
    (OUT / "chords_review.json").write_text(json.dumps(dict(chorus=list(CHORUS), half_bar_s=HALF_BAR, rows=rows),
                                                       ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
