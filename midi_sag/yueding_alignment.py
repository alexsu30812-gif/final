"""Measure the offsets of the CCMusic vocal, score and accompaniment against the 80 BPM score."""
from pathlib import Path
import xml.etree.ElementTree as ET

import librosa
import numpy as np
import soundfile as sf


DATA = Path(__file__).resolve().parents[1] / "third_party/yueding"
RATE = 11025
HOP = 110


def notes():
    score = ET.parse(DATA / "source.musicxml")
    part = score.find("part")
    division = int(part.findtext("measure/attributes/divisions"))
    tempo = float(part.find("measure/direction/sound").get("tempo"))
    beat = 0
    pitched = []
    for measure in part.findall("measure"):
        for note in measure.findall("note"):
            dur = int(note.findtext("duration", "0")) / division
            pitch = note.find("pitch")
            if pitch is not None:
                step = {"C":0, "D":2, "E":4, "F":5, "G":7, "A":9, "B":11}[pitch.findtext("step")]
                midi = 12 * (1 + int(pitch.findtext("octave"))) + step + int(pitch.findtext("alter", "0"))
                pitched.append((beat * 60/tempo, (beat+dur) * 60/tempo, midi))
            beat += dur
    return pitched, tempo


def feature(file, f0=False):
    x, sr = sf.read(file, dtype="float32", always_2d=True)
    x = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=RATE)
    if f0:
        pitch, voiced, _ = librosa.pyin(x, sr=RATE, hop_length=HOP, frame_length=1024, fmin=80, fmax=850)
        return np.where(voiced, librosa.hz_to_midi(pitch), np.nan)
    return librosa.onset.onset_strength(y=x, sr=RATE, hop_length=HOP)


def pitch_lag(pitch, score, window):
    """Estimate audio_time - score_time with chromatic and voicing evidence."""
    offsets = np.arange(-35, 6, .01)
    t = np.arange(*window, .04)
    expected = np.full(len(t), np.nan)
    for start, end, note in score:
        expected[(t >= start+.05) & (t < end-.03)] = note
    results = []
    for offset in offsets:
        idx = np.rint((t+offset)*RATE/HOP).astype(int)
        ok = (idx>=0) & (idx<len(pitch))
        obs = pitch[np.clip(idx, 0, len(pitch)-1)]
        pitched = np.isfinite(expected)
        differences = np.abs((obs-expected+6)%12-6)
        matched = np.where(pitched, np.nan_to_num(np.exp(-differences**2/2)), (~np.isfinite(obs))*.5)
        results.append(np.mean(matched*ok))
    i = int(np.argmax(results))
    return round(float(offsets[i]), 3), round(float(results[i]), 3)


def harmonic_lags(score, offsets):
    audio, sr = sf.read(DATA/"source_backing.wav", dtype="float32", always_2d=True)
    mono = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=22050)
    spectrum = np.abs(librosa.cqt(mono, sr=22050, hop_length=512, n_bins=84))
    chroma = librosa.util.normalize(spectrum.reshape(7,12,-1)[2:6].sum(axis=0),norm=2,axis=0)
    for left,right in [(30,75),(76,105),(105,128)]:
        time = np.arange(left,right,.04)
        midi = np.full(len(time),-1)
        for start,end,pitch in score:
            midi[(time>=start+.06)&(time<end-.03)] = pitch
        voiced = midi>=0
        candidates = []
        for offset in offsets:
            samples = np.rint((time[voiced]+offset)*22050/512).astype(int)
            values = chroma[midi[voiced]%12,np.clip(samples,0,chroma.shape[1]-1)]
            candidates.append((round(float(np.mean(values)),3),round(float(offset),3)))
        print("backing ranked beat-aligned score offsets",left,sorted(candidates,reverse=True)[:3])


if __name__ == "__main__":
    score, tempo = notes()
    for name in ["source_vocal", "source_score"]:
        pitch = feature(DATA / f"{name}.wav", f0=True)
        print(name, sf.info(DATA / f"{name}.wav").duration,
              [pitch_lag(pitch, score, w) for w in [(35, 65), (75, 101), (101, 127)]], flush=True)
    onset = feature(DATA / "source_backing.wav")
    t = np.arange(len(onset)) * HOP/RATE
    for low, high in [(6,32), (32,65), (71,103), (103,127)]:
        beat = 60/tempo
        offsets = np.arange(0,beat,.005)
        scores = [np.mean(np.interp(np.arange(low,high,beat)+delta,t,onset)) for delta in offsets]
        print("backing beat onset peak",low,round(float(offsets[np.argmax(scores)]),3),flush=True)
    # The onset-strength envelope peaks ~20 ms after the sonic attack.
    # Long sections share the same measured attack phase of about 0.29 s at 80 BPM.
    harmonic_lags(score,.29+np.arange(-10,10)*60/tempo)
