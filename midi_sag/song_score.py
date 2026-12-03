"""Build a fixed-form pop baseline around a chorus on a 4/4 grid."""
import re

import cmudict
import librosa
import mido
import numpy as np

from chords_to_lab import spans

NAMES = "C C# D D# E F F# G G# A A# B".split()
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
DEFAULT_LINES = [
    "The street lights blink across the bay", "I count the steps we used to take",
    "A train goes by the screen door shakes", "I leave one light on for your sake",
    "The first bus cuts across the square", "I find your old blue ticket there",
    "The ink has run the date is gone", "I turn the key and walk back home",
    "If you come through this town once more", "Just leave your shoes beside my door",
]


def analyse(vocal, sr, bars, key):
    y = librosa.resample(vocal.mean(axis=1), orig_sr=sr, target_sr=16000)
    f0, voiced, _ = librosa.pyin(y, sr=16000, fmin=65, fmax=1000, hop_length=256)
    pitches = np.zeros(len(f0), dtype=int)
    pitches[voiced] = np.rint(librosa.hz_to_midi(f0[voiced])).astype(int)
    if not voiced.any():
        raise ValueError("No clear vocal pitch found in B. Supply a dry vocal or check the cut.")
    hist = np.bincount(pitches[voiced] % 12, minlength=12)
    if key:
        match = re.fullmatch(r"([A-G])([#b]?)(m?)", key)
        if not match:
            raise ValueError("Use a key such as C, Bb, F#m or Am.")
        note, accidental, minor = match.groups()
        tonic = (NAMES.index(note) + {"": 0, "#": 1, "b": -1}[accidental]) % 12
    else:
        profiles = [[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],
                    [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]]
        _, tonic, minor = max((np.corrcoef(hist, np.roll(p, t))[0, 1], t, m)
                              for m, p in enumerate(profiles) for t in range(12))
    scale = MINOR if minor else MAJOR
    triads = [tuple((tonic + scale[(d + k) % 7]) % 12 for k in (0, 2, 4)) for d in range(7)]
    chorus = []
    for i, part in enumerate(np.array_split(pitches, bars)):
        counts = np.bincount(part[part > 0] % 12, minlength=12)
        # Prefer the conventional progression only when the melody is ambiguous.
        fav = [0, 5, 3, 4][i % 4]
        chorus.append(max((0, 1, 2, 3, 4, 5, 6), key=lambda d:
                          sum(counts[list(triads[d])]) + .15 * counts[triads[d][0]] + (d == fav)))
    return tonic, scale, triads, chorus, pitches


def write_score(out, bpm, bars, analysis, lines):
    tonic, scale, triads, chorus, pitches = analysis
    beat = 60 / bpm
    form = [('intro', [0, 3, 5, 4]), ('verse', [0, 5, 3, 4, 0, 2, 3, 4]),
            ('chorus', chorus), ('verse', [5, 3, 0, 4, 5, 2, 3, 4]),
            ('bridge', [1, 5, 3, 4]), ('chorus', chorus), ('outro', [3, 4, 0, 0])]
    lexicon = cmudict.dict()
    sections, chords, phrases, events = [], [], [], []
    if len(lines) != 10:
        raise ValueError("Supply ten lyric lines: four for each verse and two for the bridge.")
    line_index = 0
    center = int(np.median(pitches[pitches > 0])) - 2
    # Compress the first voiced two-bar contour into eight guide pitches.
    first = np.flatnonzero(pitches)[0]
    opening = pitches[first:first + max(8, round(len(pitches)*2/bars))]
    motif = []
    for window in np.array_split(opening, 8):
        active = window[window > 0]
        motif.append(float(np.median(active)) if active.size else (motif[-1] if motif else center))
    motif = np.clip(motif - np.mean(motif), -6, 6)
    contour = [0, 2, 1, 4, 2, 0, -2, 0]
    for tag, degrees in form:
        bar = len(chords)
        sections.append(dict(tag=tag, bar=bar, bars=len(degrees), start=bar*4*beat))
        for degree in degrees:
            r, third, fifth = triads[degree]
            quality = "dim" if (fifth-r) % 12 == 6 else ("min" if (third-r) % 12 == 3 else "maj")
            chords.append(f"{NAMES[r]}:{quality}")
        if tag == "chorus":
            # Keep voiced runs as a MIDI transcription. The vocal stem keeps the recording.
            cuts = np.flatnonzero(np.diff(pitches)) + 1
            for run in np.split(np.arange(len(pitches)), cuts):
                pitch = int(pitches[run[0]])
                first = run[0]*.016 / beat
                end = min((run[-1]+1)*.016 / beat, 4*bars)
                if pitch and (end-first)*beat >= .06:
                    events.append((bar*4+first, end-first, pitch))
        if tag not in ("verse", "bridge"):
            continue
        for pair in range(0, len(degrees), 2):
            words = re.findall(r"[a-z]+(?:'[a-z]+)?", lines[line_index].lower())
            if not 3 <= len(words) <= 10:
                raise ValueError(f"Lyric line {line_index+1} needs 3 to 10 English words.")
            phrase_start = (bar+pair)*4
            weights = np.ones(len(words))
            weights[-1] = 1.8
            weights[0] = 1.3
            slots = weights / sum(weights) * 7.25
            offset, phones, notes, durations = 0., [], [], []
            for j, (word, slot) in enumerate(zip(words, slots)):
                if word not in lexicon:
                    raise ValueError(f"No CMU pronunciation for '{word}' on line {line_index+1}.")
                degree = degrees[pair + int(offset >= 4)]
                allowed = triads[degree] if j in (0, len(words)-1) else [(tonic+x)%12 for x in scale]
                slot_index = (j + line_index) % 8
                target = center + .6*motif[slot_index] + contour[slot_index] + (3 if tag == "bridge" else 0)
                pitch = min((p for p in range(45, 80) if p%12 in allowed), key=lambda p: abs(p-target))
                events.append((phrase_start + offset, slot, pitch))
                phones.append("en_" + "-".join(lexicon[word][0]))
                notes.append(pitch)
                durations.append(slot*beat)
                offset += slot
            phrases.append(dict(time=[round(phrase_start*beat*1000), round((phrase_start+8)*beat*1000)],
                                text=" ".join(words), phoneme=" ".join(phones+["<SP>"]),
                                duration=" ".join(f"{v:.6f}" for v in durations+[.75*beat]),
                                note_pitch=" ".join(map(str, notes+[0])),
                                note_type=" ".join(["2"]*len(words)+["1"])))
            line_index += 1
    rows = spans(chords, bpm, 4, 0)
    (out/"chords.lab").write_text("".join(f"{s:.6f} {e:.6f} {c}\n" for s,e,c in rows), encoding="ascii")
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track("Full vocal guide")
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    timed = []
    for start, length, pitch in events:
        timed.extend([(round(start*480), 1, pitch), (round((start+length)*480), 0, pitch)])
    last = 0
    for tick, on, pitch in sorted(timed):
        track.append(mido.Message("note_on" if on else "note_off", note=pitch, velocity=72*on, time=tick-last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=len(chords)*4*480-last))
    midi.save(out/"vocal.mid")
    return sections, chords, phrases
