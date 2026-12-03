"""Inputs for SoulX-Singer's melody mode: natural pitch curves instead of bare notes.

In score mode SoulX-Singer receives an all-zero pitch curve and invents its own pitch
movement. On 小手拉大手 that came out as a slow 3-4 Hz wobble of about 24 cents on long
notes, against the original singer's 5.9 Hz, 13.5-cent vibrato. Melody mode follows a
frame-level F0 curve (50 frames per second), taken here from the original singer where
she sang the passage, and otherwise drawn from the notes with her measured vibrato and
glide speed.
"""
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

FPS = 50  # SoulX-Singer frames: 24 kHz audio, hop 480
# Measured on the original singer's chorus (example_input/小手拉大手-梁靜茹-130-C大调.wav),
# notes of 0.4 s or longer: pitch std 13.5 cents at 5.9 Hz; note-to-note glides take
# 35 ms from 20 % to 80 % of the interval.
VIBRATO_HZ = 5.9
# Vibrato starts 0.10 s into a note and fades in over 0.15 s. The amplitude is calibrated so
# that the same long-note measurement on a drawn curve gives the singer's 13.5 cents
# (a plain 13.5-cent sine measures about 11.6 because of the fade-in).
VIBRATO_ONSET_S, VIBRATO_RAMP_S = .10, .15
VIBRATO_SEMITONES = 0.135 * np.sqrt(2) * 1.17
GLIDE_S = 0.035
# A continuous pitch curve makes SoulX voice straight through voiceless consonants and the
# words run together. The original singer's F0 drops out at syllables with fricative or
# affricate initials (87 % of them, a median 40 ms starting about 40 ms into the note) and
# with aspirated stops (62 %, about 20 ms starting 20 ms in); plain stops and voiced
# initials mostly stay voiced. Values: (delay after the note start, length) in seconds.
CONSONANT_GAP = {**dict.fromkeys(("zh", "ch", "sh", "j", "q", "x", "z", "c", "s", "f", "h"), (.04, .04)),
                 **dict.fromkeys(("p", "t", "k"), (.02, .02))}
INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s")
KEYS = ("text", "phoneme", "note_pitch", "note_type", "duration")


def initial(phoneme):
    """Pinyin initial of a SoulX Mandarin phoneme such as zh_qi3 ("" for none or a rest)."""
    if not phoneme.startswith("zh_"):
        return ""
    syllable = phoneme[3:].rstrip("012345")
    return next((i for i in INITIALS if syllable.startswith(i)), "")


def span(time):
    """Start and end in seconds from a metadata "time" field (list or "start end" string)."""
    a, b = time.split() if isinstance(time, str) else time
    return float(a) / 1000, float(b) / 1000


def prepare_prompt(reference, folder):
    """Copy a SoulX prompt so that its audio starts where its metadata starts.

    The metadata F0 and durations begin at meta["time"][0], but SoulX reads the audio from
    zero, so an untrimmed prompt is offset by that amount (320 ms for zh_prompt)."""
    reference = Path(reference)
    meta = json.loads(reference.with_suffix(".json").read_text(encoding="utf-8"))
    start, end = span(meta[0]["time"])
    y, sr = librosa.load(str(reference), sr=None, mono=True)
    y = y[round(start * sr):round(end * sr)]
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / "prompt.wav"
    sf.write(wav, y, sr)
    meta[0]["time"] = [0, round((end - start) * 1000)]
    wav.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return wav


def expressive_f0(pitches, durations, seed=0, phonemes=None, kinds=None):
    """Frame-level F0 in Hz (0 = unvoiced) for a note sequence (pitch 0 = rest).

    Legato notes glide into each other at the original singer's speed, slightly ahead of
    the boundary; phrases scoop up from 50 cents below and fall 30 cents at their end;
    notes of 0.35 s or more get her vibrato; a slow 4-cent drift keeps held pitches from
    sounding fixed. With phonemes and note types, syllables with voiceless initials get
    the unvoiced gap she leaves there (CONSONANT_GAP)."""
    rng = np.random.default_rng(seed)
    durations = np.asarray(durations, dtype=float)
    n = int(durations.sum() * FPS)
    t = (np.arange(n) + .5) / FPS
    starts = np.concatenate([[0.0], np.cumsum(durations)[:-1]])
    ends = starts + durations
    midi = np.full(n, np.nan)
    tau = GLIDE_S / (2 * np.log(4))
    i = 0
    while i < len(pitches):
        if pitches[i] <= 0:
            i += 1
            continue
        j = i
        while j + 1 < len(pitches) and pitches[j + 1] > 0:
            j += 1
        a, b = starts[i], ends[j]
        inside = (t >= a) & (t < b)
        tt = t[inside]
        curve = np.full(len(tt), float(pitches[i]))
        for k in range(i, j):
            step = pitches[k + 1] - pitches[k]
            if step:
                curve += step / (1 + np.exp(-np.clip((tt - (ends[k] - .015)) / tau, -60, 60)))
        curve -= .5 * np.exp(-(tt - a) / .04)
        curve -= .3 / (1 + np.exp(-np.clip((tt - (b - .06)) / .02, -60, 60)))
        for k in range(i, j + 1):
            if durations[k] < .35:
                continue
            m = (tt >= starts[k]) & (tt < ends[k])
            u = tt[m] - starts[k]
            envelope = np.clip((u - VIBRATO_ONSET_S) / VIBRATO_RAMP_S, 0, 1) * np.clip((ends[k] - tt[m]) / .06, 0, 1)
            depth = VIBRATO_SEMITONES * rng.uniform(.8, 1.2)
            curve[m] += depth * envelope * np.sin(2 * np.pi * VIBRATO_HZ * rng.uniform(.95, 1.05) * u)
        midi[inside] = curve
        i = j + 1
    drift = np.convolve(rng.normal(size=n), np.ones(15) / 15, mode="same")
    drift *= .04 / (drift.std() + 1e-9)
    hz = np.where(np.isfinite(midi), 440 * 2 ** ((np.nan_to_num(midi) + drift - 69) / 12), 0.0)
    if phonemes is not None:
        for k, (ph, kind) in enumerate(zip(phonemes, kinds)):
            delay, length = CONSONANT_GAP.get(initial(ph), (0, 0))
            if kind == "2" and pitches[k] > 0 and length:
                a = starts[k] + delay
                hz[(t >= a) & (t < min(a + length, ends[k]))] = 0.0
    return hz


def melody_section(phrases, seed=0):
    """Merge a section's SoulX phrases into one melody-mode item, so the section is sung in
    one pass, with an F0 curve drawn from its notes."""
    merged = {k: [] for k in KEYS}
    cursor = span(phrases[0]["time"])[0]
    for p in phrases:
        start = span(p["time"])[0]
        if start - cursor > .001:  # keep gaps between phrases as rests
            for k, v in zip(KEYS, ("<SP>", "<SP>", "0", "1", f"{start - cursor:.6f}")):
                merged[k].append(v)
        for k in KEYS:
            merged[k].extend(p[k].split())
        cursor = start + sum(float(x) for x in p["duration"].split())
    pitches = [0 if kind == "1" else int(p) for p, kind in zip(merged["note_pitch"], merged["note_type"])]
    f0 = expressive_f0(pitches, [float(x) for x in merged["duration"]], seed,
                       phonemes=merged["phoneme"], kinds=merged["note_type"])
    begin = span(phrases[0]["time"])[0]
    return [dict(index="section", language=phrases[0].get("language", "Mandarin"),
                 time=[round(begin * 1000), round(cursor * 1000)],
                 **{k: " ".join(v) for k, v in merged.items()}, f0=" ".join(f"{x:.1f}" for x in f0))]


def _tokens(item):
    start = span(item["time"])[0]
    rows, t = [], start
    for text, ph, pitch, kind, d in zip(*(item[k].split() for k in KEYS)):
        rows.append(dict(text=text, phoneme=ph, pitch=int(pitch), kind=kind, start=t, end=t + float(d)))
        t += float(d)
    return rows


def original_melody(annotation, clip_start, first_note, end):
    """Melody-mode items that re-sing a passage with the original singer's timing and F0.

    annotation: the singer's SoulX metadata (segments with real durations and F0).
    clip_start: source time (s) at the start of the output clip; silence until first_note.
    end: source time (s) after which annotation segments are ignored.
    A rest whose F0 stays voiced for 0.2 s or more is a held note mislabelled as a rest;
    it becomes a continuation of the previous syllable."""
    items = []
    for seg in json.loads(Path(annotation).read_text(encoding="utf-8")):
        seg_start, seg_end = span(seg["time"])
        if seg_end <= first_note or seg_start >= end:
            continue
        f0 = np.array([float(x) for x in seg["f0"].split()])
        rows = [r for r in _tokens(seg) if r["start"] >= first_note - 1e-3 and r["start"] < end]
        fixed = []
        for r in rows:
            if r["phoneme"] == "<SP>" and fixed and fixed[-1]["pitch"] > 0:
                k0 = int((r["start"] - seg_start) * FPS)
                voiced = f0[k0:int((r["end"] - seg_start) * FPS)] > 0
                held = int(np.argmin(voiced)) if not voiced.all() else len(voiced)
                if held >= .2 * FPS:
                    hz = f0[k0:k0 + held]
                    prev = fixed[-1]
                    fixed.append(dict(prev, kind="3", start=r["start"], end=r["start"] + held / FPS,
                                      pitch=int(round(np.median(librosa.hz_to_midi(hz))))))
                    r = dict(r, start=r["start"] + held / FPS)
                    if r["end"] - r["start"] < 1 / FPS:
                        continue
            fixed.append(r)
        begin = max(clip_start, seg_start) if not items else seg_start
        if fixed[0]["start"] - begin > 1e-3:
            fixed.insert(0, dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=begin, end=fixed[0]["start"]))
        stop = fixed[-1]["end"]
        frames = int(sum(r["end"] - r["start"] for r in fixed) * FPS)
        times = begin + (np.arange(frames) + .5) / FPS
        k = np.clip(np.floor((times - seg_start) * FPS).astype(int), 0, len(f0) - 1)
        curve = f0[k].copy()
        if fixed[0]["phoneme"] == "<SP>":
            curve[times < fixed[0]["end"]] = 0.0  # silence until the first note (the source may still be singing)
        items.append(dict(index=f"original_{round(begin * 1000)}", language="Mandarin",
                          time=[round((begin - clip_start) * 1000), round((stop - clip_start) * 1000)],
                          text=" ".join(r["text"] for r in fixed), phoneme=" ".join(r["phoneme"] for r in fixed),
                          note_pitch=" ".join(str(r["pitch"]) for r in fixed),
                          note_type=" ".join(r["kind"] for r in fixed),
                          duration=" ".join(f"{r['end'] - r['start']:.6f}" for r in fixed),
                          f0=" ".join(f"{x:.1f}" for x in curve)))
    return items
