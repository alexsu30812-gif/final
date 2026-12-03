"""Render the annotated 小手拉大手 chorus and a Mandarin verse with one singing voice.

Melody mode (default) sings the chorus with the original singer's annotated timing and
pitch curve, and the verse with a pitch curve drawn from its notes (soulx_melody.py).
Score mode sings bare notes, as on 11/28."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import mido
import numpy as np
import soundfile as sf

from chords_to_lab import spans
from chorus_to_song import REPO, ROOT, SR, save_json, sing
from mixdown import mix_song
from soulx_melody import melody_section, original_melody, prepare_prompt

BPM = 130
BEAT = 60 / BPM
EXAMPLES = REPO / "example_input"
SOURCE_MIDI = next(EXAMPLES.glob("*130*.mid"))
# zh_prompt sings C4-A4, the range of this melody (A3-C5). zh_target, used on 11/28,
# is a low male voice (D3-G#3) and had to be pushed almost an octave above its range.
REFERENCE = "zh_prompt.mp3"
DEFAULT_RUN = ROOT / "outputs/xiaoshou_mandarin_rnb_v3"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def chorus_score():
    """Read the published Mandarin score, including melismas and the final held note."""
    source = next(EXAMPLES.glob("*130*.mid"))
    midi = mido.MidiFile(source, charset="utf-8")
    phones = {}
    for part in read_json(source.with_suffix(".json")):
        phones.update(zip(part["text"].split(), part["phoneme"].split()))
    lyrics, pitches, ends = {}, {}, {}
    for track in midi.tracks:
        tick, active = 0, {}
        for msg in track:
            tick += msg.time
            if msg.type == "lyrics":
                lyrics[tick] = msg.text.strip(".")
            elif msg.type == "note_on" and msg.velocity:
                pitches[tick] = msg.note
                active[msg.note] = tick
            elif msg.type == "note_off" or (msg.type == "note_on" and not msg.velocity):
                ends[active.pop(msg.note)] = tick

    # Beat 160 carries the tail of the previous verse. B enters at beat 161.5.
    # Cuts are at lyric phrase boundaries, including the two-bar resolutions.
    boundaries = (160, 169.5, 178.5, 187.5, 193.5, 201.5, 210.5, 219.5, 228)
    phrases = []
    for left, right in zip(boundaries, boundaries[1:]):
        pos = left
        items = []
        for tick, pitch in sorted(pitches.items()):
            start, end = tick / midi.ticks_per_beat, ends[tick] / midi.ticks_per_beat
            if not max(left, 161.5) <= start < right:
                continue
            if start > pos:
                items.append(("<SP>", "<SP>", 0, 1, start-pos))
            lyric = lyrics[tick]
            # The accompanying vocal annotation gives 牵 here. The MIDI lyric
            # track has 像, copied from the second half of the chorus.
            if start == 165.5 and lyric == "像":
                lyric = "牵"
            if lyric == "*":
                items.append((last_word, phones[last_word], pitch, 3, end-start))
            else:
                last_word = lyric
                items.append((lyric, phones[lyric], pitch, 2, end-start))
            pos = end
        if pos > right:
            raise ValueError("Chorus phrase boundary cuts through a note.")
        if pos < right:
            items.append(("<SP>", "<SP>", 0, 1, right-pos))
        phrases.append(dict(language="Mandarin",
                            time=[round((left-160)*BEAT*1000), round((right-160)*BEAT*1000)],
                            text=" ".join(x[0] for x in items), phoneme=" ".join(x[1] for x in items),
                            note_pitch=" ".join(str(x[2]) for x in items),
                            note_type=" ".join(str(x[3]) for x in items),
                            duration=" ".join(f"{x[4]*BEAT:.8f}" for x in items)))
    return phrases


def finish_phrases(samples, score):
    """Ease the edges where SoulX joins separately synthesized phrases."""
    for phrase in score:
        start, end = (round(ms*SR/1000) for ms in phrase["time"])
        end = min(end, len(samples))
        width = min(round(.008*SR), (end-start)//2)
        if width > 0:
            ramp = np.linspace(0, 1, width, dtype="float32")
            samples[start:start+width] *= ramp
            samples[end-width:end] *= ramp[::-1]
        if phrase["phoneme"].split()[0] == "<SP>":
            leading = float(phrase["duration"].split()[0])
            if leading > .25:
                breath = min(end, start + round((leading-.1)*SR))
                samples[start:breath] = 0
                attack = min(width, end-breath)
                if attack:
                    samples[breath:breath+attack] *= np.linspace(0, 1, attack)
    return samples


def render_voice(folder, score, reference, control):
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder/"score.json", score)
    samples = sing(folder, reference=reference, control=control)
    if not np.isfinite(samples).all() or np.max(abs(samples)) < .01:
        raise RuntimeError("Singer produced an empty or invalid vocal.")
    finish_phrases(samples, score)
    sf.write(folder/"vocal.wav", samples, SR, subtype="PCM_24")
    return samples


def write_midi(file, placements, bars):
    midi = mido.MidiFile(ticks_per_beat=480, charset="utf-8")
    track = midi.add_track("Mandarin lead")
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    track.append(mido.MetaMessage("key_signature", key="C"))
    events = []
    for bar, score in placements:
        for phrase in score:
            pos = phrase["time"][0]/1000
            for token, label, pitch, duration in zip(phrase["text"].split(), phrase["note_type"].split(),
                                                     phrase["note_pitch"].split(), phrase["duration"].split(), strict=True):
                duration, pitch = float(duration), int(pitch)
                if pitch:
                    start = round((bar*4 + pos/BEAT)*480)
                    end = round((bar*4 + (pos+duration)/BEAT)*480)
                    events.extend([(start, 1, "*" if label == "3" else token), (start, 2, pitch), (end, 0, pitch)])
                pos += duration
    last = 0
    for tick, kind, value in sorted(events):
        if kind == 1:
            msg = mido.MetaMessage("lyrics", text=value)
        else:
            msg = mido.Message("note_on" if kind else "note_off", note=value, velocity=80 if kind else 0)
        track.append(msg.copy(time=tick-last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=bars*4*480-last))
    midi.save(file)


def assemble(run, verse_path, reference, prompt, control, reuse_backing=None):
    verse_score = read_json(verse_path)
    # Melody mode sings the whole verse in one pass with a drawn pitch curve.
    sung_verse = verse_score if control == "score" else melody_section(verse_score, seed=7)
    verse = render_voice(run/"verse", sung_verse, prompt, control)
    bfolder = run/"chorus"
    # vocal.mid keeps the notated grid; the sung chorus may follow the original timing.
    grid = bfolder/"grid_score.json"
    bscore = read_json(grid if grid.is_file() else bfolder/"score.json")
    chorus, rate = sf.read(bfolder/"vocal.wav", dtype="float32")
    if rate != SR:
        raise ValueError("Use the chorus built by the chorus command.")
    verse_bars = max(8, math.ceil((verse_score[-1]["time"][1]/1000 - .002)/(4*BEAT)))
    intro = ["C:maj7", "A:min7", "D:min7", "G:7"]
    verse_chords = ["C:maj7", "G:maj", "A:min7", "E:min7", "F:maj7", "C:maj", "D:min7", "G:7"]
    verse_chords = [verse_chords[i%8] for i in range(verse_bars-1)] + ["G:7"]
    # Bars 8 and 16 of the chorus carry a sung C, which clashes with the B of G7: use Gsus4 there.
    bchords = ["F:maj7", "C:maj7", "G:maj", "A:min7", "C:maj7", "D:min7", "F:maj7", "G:sus4",
               "F:maj7", "C:maj7", "G:7", "A:min7", "C:maj7", "D:min7", "F:maj7", "G:sus4"]
    # "warm", "mellow" and "soft" gave a muffled backing (about 10 dB less energy above 2 kHz
    # than a produced backing). Keep the genre and groove, ask for a clearer sound.
    base = "Mandopop R&B ballad, half-time pocket, tight punchy bass, clear bright electric piano, crisp modern studio mix"
    form = [
        ("intro", intro, "intimate instrumental pickup, electric piano and clean muted guitar"),
        ("verse", verse_chords, "sparse Rhodes chords, crisp snare, airy hi-hats and fingerpicked guitar under the lead"),
        ("chorus", bchords, "wider keys, flowing bass, tight live drums with bright hi-hats, light strings"),
        ("break", ["C:maj7", "A:min7", "D:min7", "G:7"], "short instrumental response on clean guitar and electric piano"),
        ("chorus", bchords, "lift the refrain with full drums, bright hi-hats, open guitar, wide piano and strings"),
        ("outro", ["C:maj7", "F:maj7", "C:maj7", "C:maj7"], "return to solo electric piano, resolve the final chord and fade"),
    ]
    chords, sections, placements = [], [], []
    bars = sum(len(c) for _, c, _ in form)
    vocal = np.zeros(round(bars*4*BEAT*SR), dtype="float32")
    for tag, progression, description in form:
        bar = len(chords)
        start = bar*4*BEAT
        sections.append(dict(tag=tag, bar=bar, bars=len(progression), start=start, prompt=f"{base}, {description}"))
        chords.extend(progression)
        if tag in ("verse", "chorus"):
            score, clip = (verse_score, verse) if tag == "verse" else (bscore, chorus)
            placements.append((bar, score))
            at = round(start*SR)
            vocal[at:at+len(clip)] = clip
    sf.write(run/"vocal.wav", np.column_stack((vocal, vocal)), SR, subtype="PCM_24")
    write_midi(run/"vocal.mid", placements, bars)
    (run/"chords.lab").write_text("".join(f"{a:.6f} {b:.6f} {chord}\n"
        for a,b,chord in spans(chords, BPM, 4, 0)), encoding="ascii")
    singing = ("SoulX-Singer melody mode: chorus with the original singer's annotated timing and F0, "
               "verse in one pass with a drawn F0" if control == "melody" else "SoulX-Singer score mode")
    save_json(run/"plan.json", dict(bpm=BPM, key="C", dry=True, style=base, sections=sections,
        total_bars=bars, verse_score=str(verse_path), singer_reference=reference.name,
        prompt="trimmed to its metadata window (soulx_melody.prepare_prompt)", control=control, singing=singing,
        source_midi=SOURCE_MIDI.name, chorus_source_beats=[161.5,228],
        harmony="hand-arranged seventh chords, Gsus4 under the sung C in chorus bars 8 and 16",
        method="fixed annotated chorus, Mandarin singing",
        backing=f"reused from {reuse_backing}" if reuse_backing else "MIDI-SAG full_song (render_sag.py)",
        mix="midi_sag/mixdown.py: song_mix.wav; song_midi_sag.wav keeps the upstream MIDI-SAG mix"))
    if reuse_backing:
        # Swap the voice only: same form and chords, same generated backing.
        old = read_json(reuse_backing/"plan.json")
        same_form = [(s["tag"], s["bars"]) for s in old["sections"]] == [(s["tag"], s["bars"]) for s in sections]
        if not same_form or (reuse_backing/"chords.lab").read_text() != (run/"chords.lab").read_text():
            raise ValueError(f"{reuse_backing} has a different form or chords; render a new backing instead.")
        shutil.copy2(reuse_backing/"backing.wav", run/"backing.wav")
        reference_mix = reuse_backing/"song_midi_sag.wav"
    else:
        subprocess.run([sys.executable, str(Path(__file__).with_name("render_sag.py")), str(run)], check=True)
        mix, rate = sf.read(run/"song_midi_sag.wav", dtype="float32", always_2d=True)
        fade = round(2*rate)
        mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
        sf.write(run/"song_midi_sag.wav", mix, rate, subtype="PCM_16")
        sf.write(run/"song_midi_sag.mp3", mix, rate, compression_level=.15, bitrate_mode="VARIABLE")
        reference_mix = run/"song_midi_sag.wav"
    report = mix_song(run, sections, BPM, reference_mix=reference_mix if reference_mix.is_file() else None)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["chorus", "song"])
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--verse", type=Path, help="Mandarin verse in SoulX score JSON format")
    parser.add_argument("--reference", default=REFERENCE,
                        help="SoulX prompt audio: a file name in example_input or a path, with a matching .json")
    parser.add_argument("--control", choices=["melody", "score"], default="melody",
                        help="melody: follow a pitch curve (default); score: bare notes, as on 11/28")
    parser.add_argument("--reuse-backing", type=Path,
                        help="run folder whose backing.wav to reuse instead of rendering MIDI-SAG again")
    args = parser.parse_args()
    run = args.out.resolve()
    reference = Path(args.reference)
    reference = (reference if reference.is_file() else EXAMPLES/args.reference).resolve()
    if not reference.with_suffix(".json").is_file():
        parser.error(f"Missing prompt audio or metadata: {reference}")
    if args.reuse_backing and not (args.reuse_backing/"backing.wav").is_file():
        parser.error(f"No backing.wav in {args.reuse_backing}")
    voice = dict(reference=str(reference), control=args.control)
    recorded = run/"chorus/voice.json"
    if args.stage == "chorus":
        prompt = prepare_prompt(reference, run/"prompt")
        grid = chorus_score()
        sung = grid if args.control == "score" else original_melody(
            SOURCE_MIDI.with_suffix(".json"), clip_start=160*BEAT, first_note=161.5*BEAT - .2, end=228*BEAT + .5)
        chorus = render_voice(run/"chorus", sung, prompt, args.control)
        save_json(run/"chorus/grid_score.json", grid)
        sf.write(run/"chorus/vocal.mp3", chorus, SR, compression_level=.15, bitrate_mode="VARIABLE")
        save_json(recorded, voice)
    elif args.verse:
        # Verse and chorus must use the same voice and control mode.
        if recorded.is_file() and read_json(recorded) != voice:
            parser.error(f"The chorus in {run} was sung with {read_json(recorded)}. "
                         "Pass the same --reference and --control, or re-run the chorus stage.")
        prompt = prepare_prompt(reference, run/"prompt")
        assemble(run, args.verse.resolve(), reference, prompt, args.control,
                 args.reuse_backing.resolve() if args.reuse_backing else None)
    else:
        parser.error("song requires --verse")
