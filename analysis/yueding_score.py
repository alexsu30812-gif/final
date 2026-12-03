"""The 約定 MusicXML score as sung notes, using only the standard library, so any environment can read it."""
import xml.etree.ElementTree as ET
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "third_party/yueding"
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def score_notes():
    """Sung notes of the MusicXML as [start, end, midi, lyric] in score seconds, ties merged."""
    part = ET.parse(DATA / "source.musicxml").find("part")
    division = int(part.findtext("measure/attributes/divisions"))
    tempo = float(part.find("measure/direction/sound").get("tempo"))
    beat, notes = 0.0, []
    for measure in part.findall("measure"):
        for note in measure.findall("note"):
            if note.find("chord") is not None or note.find("grace") is not None:
                continue
            dur = int(note.findtext("duration", "0")) / division
            pitch = note.find("pitch")
            if pitch is not None:
                midi = 12 * (1 + int(pitch.findtext("octave"))) + STEP[pitch.findtext("step")] + int(float(pitch.findtext("alter", "0")))
                ties = {t.get("type") for t in note.findall("tie")}
                start, end = beat * 60 / tempo, (beat + dur) * 60 / tempo
                if "stop" in ties and notes and notes[-1][2] == midi and abs(notes[-1][1] - start) < 1e-6:
                    notes[-1][1] = end
                else:
                    notes.append([start, end, midi, (note.findtext("lyric/text") or "").strip()])
            beat += dur
    return notes
