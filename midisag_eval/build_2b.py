"""Stage 2b sources: the whole 17-bar 約定 chorus in singer A's key, one vocal over three backings.

- vocal: SoulX-Singer re-sings the chorus with singer A's voice prompt (the V2 route of stage 2a)
  on the original singer's timing and pitch curve moved by "transpose", in two passes that meet at
  the second half's first note (score "split_score"). One mislabelled syllable of the annotation
  is corrected (LYRIC_FIXES).
- R: the original backing transposed with Rubber Band (pedalboard).
- M<seed>: MIDI-SAG continuation (Stable Audio Open + MuseControlLite) conditioned on that vocal,
  the transposed score melody with the 80 BPM grid (vocal MIDI), the chorus chords
  (yueding_chorus_chords.json, transposed) and a_profile.json's prompt. Two windows meet at the
  bar line "midisag_split" seconds in. MIDI-SAG seeds its sampler with 42 inside main(); the
  pipeline call is wrapped to pass a generator seeded with each of "midisag_seeds" instead
  (42 reproduces the upstream render).
- S: the same chords played plainly (piano half-note chords, bass roots, kick/snare/hi-hat) from
  a MIDI file, rendered by FluidSynth with AccoMontage2's General MIDI sound font.
Each backing is mixed with the vocal as in midi_sag/yueding_ab.py (vocal -18 LUFS, backing -21 LUFS,
15/95 ms fades, one master gain for all sources); a config "vocal_reverb" (pedalboard.Reverb
parameters) first puts the vocal in a stereo room. Steps: vocal, midisag, synth, mix (default all).
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\build_2b.py midisag_eval\\stage2b.json [steps...]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import librosa
import mido
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_2a import ANNOTATION, ANNOTATION_ORIGIN, ROOT, SR, loudness, sing, transpose  # noqa: E402
from soulx_melody import _tokens, original_melody  # noqa: E402  (build_2a puts midi_sag on the path)
from yueding_alignment import DATA, notes as score_notes  # noqa: E402

REPO = ROOT / "third_party/MIDI-SAG"
FLUIDSYNTH = ROOT / "third_party/fluidsynth/v2.6.3/fluidsynth-v2.6.3-win10-x64-cpp11/bin/fluidsynth.exe"
SOUND_FONT = REPO / "AccoMontage2/chorderator/static/default_sound_font.sf2"
BACKING_OFFSET = -0.46  # source_backing.wav time minus score time (midi_sag/yueding_ab.py)
BPM = 80
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
QUALITIES = {"maj": (0, 4, 7), "min": (0, 3, 7), "min7": (0, 3, 7, 10), "7": (0, 4, 7, 10), "sus4": (0, 5, 7)}
# Paraformer heard 不计计较 where the score has 不去计较: the first 计 (score 122.72 s) is 去.
LYRIC_FIXES = {122.72: ("去", "zh_qu4")}


def chords(config):
    """[(start_s, end_s, root_pc, intervals, bass_pc, label)] of the chorus, transposed."""
    data = json.loads((ROOT / config["chords"]).read_text(encoding="utf-8"))
    rows, end = data["chords"], data["score_end"] - data["score_start"]
    out = []
    for (start, label), stop in zip(rows, [r[0] for r in rows[1:]] + [end]):
        name, _, quality = label.partition(":")
        quality, _, inversion = quality.partition("/")
        root = (NAMES.index(name) + config["transpose"]) % 12
        intervals = QUALITIES[quality]
        bass = (root + {"3": intervals[1]}[inversion]) % 12 if inversion else root
        out.append((start, stop, root, intervals, bass, f"{NAMES[root]}:{quality}" + (f"/{inversion}" if inversion else "")))
    return out


def soulx_target(config):
    """Two melody-mode items: score start to the second half's first note, and from there to the end."""
    semitones, (score_start, score_end) = config["transpose"], config["score_window"]
    tokens = [r for seg in json.loads(ANNOTATION.read_text(encoding="utf-8")) for r in _tokens(seg)]
    clip_start = score_start - ANNOTATION_ORIGIN
    first = min(r["start"] for r in tokens if r["start"] >= clip_start and r["phoneme"] != "<SP>")
    split = min(r["start"] for r in tokens if r["start"] >= config["split_score"] - ANNOTATION_ORIGIN - .1 and r["phoneme"] != "<SP>")
    end = score_end - ANNOTATION_ORIGIN
    items = original_melody(ANNOTATION, clip_start, first, split)
    offset = round((split - clip_start) * 1000)
    for item in original_melody(ANNOTATION, split, split, end):
        item["time"] = [item["time"][0] + offset, item["time"][1] + offset]
        items.append(item)
    factor = 2 ** (semitones / 12)
    for item in items:
        text, phoneme = item["text"].split(), item["phoneme"].split()
        t = clip_start + item["time"][0] / 1000
        for k, d in enumerate(item["duration"].split()):
            fix = next((v for s, v in LYRIC_FIXES.items() if abs(s - ANNOTATION_ORIGIN - t) < .02), None)
            if fix:
                text[k], phoneme[k] = fix
            t += float(d)
        item["text"], item["phoneme"] = " ".join(text), " ".join(phoneme)
        item["note_pitch"] = " ".join(str(int(p) + semitones if int(p) > 0 else 0) for p in item["note_pitch"].split())
        item["f0"] = " ".join(f"{float(f) * factor:.1f}" for f in item["f0"].split())
    return items


def make_vocal(config, work, n):
    target = work / "soulx_target.json"
    target.write_text(json.dumps(soulx_target(config), ensure_ascii=False), encoding="utf-8")
    sung = sing(target, ROOT / config["a_prompt"], work / "soulx_vocal")
    vocal = np.pad(sung[:n], (0, max(0, n - len(sung))))
    sf.write(work / "vocal.wav", vocal, SR, subtype="FLOAT")
    # MIDI-SAG reads 47.55 s windows of the vocal; one spare second keeps the last window whole.
    sf.write(work / "vocal_for_midisag.wav", np.pad(vocal, (0, SR)), SR, subtype="FLOAT")


def original_backing(config, n):
    with sf.SoundFile(DATA / "source_backing.wav") as f:
        rate = f.samplerate
        f.seek(round((config["score_window"][0] + BACKING_OFFSET) * rate))
        x = f.read(round(n / SR * rate), dtype="float32", always_2d=True)
    x = librosa.resample(x, orig_sr=rate, target_sr=SR, axis=0)[:n]
    return transpose(x, config["transpose"], False)


def write_vocal_midi(config, work):
    """The transposed score melody on the 80 BPM, 4/4 grid of the chorus (ticks from score_start)."""
    start, stop = config["score_window"]
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    cursor = 0
    for a, b, pitch in score_notes()[0]:
        a, b = max(0, a - start), min(stop - start, b - start)
        if b <= a:
            continue
        on, off = [round(t * BPM / 60 * 480) for t in (a, b)]
        track.append(mido.Message("note_on", note=pitch + config["transpose"], velocity=82, time=on - cursor))
        track.append(mido.Message("note_off", note=pitch + config["transpose"], velocity=0, time=off - on))
        cursor = off
    track.append(mido.MetaMessage("end_of_track", time=round((stop - start) * BPM / 60 * 480) - cursor))
    path = work / "vocal.mid"
    midi.save(path)
    return path


def render_midisag(config, work, n):
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "third_party/mpl-cache"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "third_party/numba-cache"))
    sys.path.insert(0, str(REPO / "MuseControlLite"))
    import MuseControlLite_inference_continuation as sag
    from pipeline.stable_audio_multi_cfg_pipe_free import StableAudioPipeline

    lab = work / "chords.lab"
    lab.write_text("".join(f"{a:.3f} {b:.3f} {label}\n" for a, b, _, _, _, label in chords(config)), encoding="ascii")
    vocal_midi = write_vocal_midi(config, work)
    prompt = json.loads((ROOT / config["a_profile"]).read_text(encoding="utf-8"))["midi_sag_prompt"]
    checkpoints = REPO / "MIDI-SAG_checkpoints"
    sag.RMVPE_CKPT, sag.F0_MELODY_CKPT = [str(checkpoints / f) for f in ("rmvpe_model.pt", "melody_encoder.pt")]
    starts = [0.0, float(config["midisag_split"])]
    log = []
    for seed in config["midisag_seeds"]:
        stems, upstream_mix, upstream_call = {}, sag.mix_audio, StableAudioPipeline.__call__
        generator = torch.Generator().manual_seed(seed)

        def keep_backing(vocal, backing, **kwargs):
            stems["backing"] = backing.detach().T.float().cpu().numpy()
            return upstream_mix(vocal, backing, **kwargs)

        def seeded_call(self, *args, **kwargs):
            kwargs["generator"] = generator  # one generator across the windows, as upstream does
            return upstream_call(self, *args, **kwargs)

        started = time.monotonic()
        with tempfile.TemporaryDirectory(dir=work) as tmp, patch.object(sag, "mix_audio", keep_backing), \
                patch.object(StableAudioPipeline, "__call__", seeded_call):
            config_sag = sag.get_config()
            config_sag.update(vocal_audio_file=str(work / "vocal_for_midisag.wav"), vocal_midi_file=str(vocal_midi),
                              chord_info=str(lab), checkpoint_path=str(checkpoints / "MuseControlLite_checkpoint"),
                              output_dir=tmp + os.sep, structure_duration=n / SR, structure_starts=starts,
                              structure_tags=["chorus"] * len(starts), structure_prompts=[prompt] * len(starts))
            sag.main(config_sag)
        backing = stems["backing"]
        if backing.ndim != 2 or abs(len(backing) - n) > SR // 10 or not np.isfinite(backing).all() or not np.any(backing):
            raise RuntimeError(f"Invalid MIDI-SAG backing {backing.shape} for seed {seed}")
        backing = np.pad(backing[:n], ((0, max(0, n - len(backing))), (0, 0)))
        sf.write(work / f"backing_M{seed}.wav", backing, SR, subtype="FLOAT")
        log.append(dict(seed=seed, render_s=round(time.monotonic() - started, 1), windows=starts, prompt=prompt,
                        steps=config_sag["denoise_step"], peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        print(json.dumps(log[-1], ensure_ascii=False), flush=True)
        torch.cuda.empty_cache()
    (work / "midisag_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


def render_synth(config, work, n):
    """Plain backing: half-note piano chords near middle C, bass roots on beats 1 and 3, a basic beat."""
    midi = mido.MidiFile(ticks_per_beat=480)
    beat = 480
    tick = lambda s: round(s * BPM / 60 * beat)  # noqa: E731
    events = []  # (tick, message)
    for channel, program in ((0, 0), (1, 33)):
        events.append((0, mido.Message("program_change", channel=channel, program=program)))
    for a, b, root, intervals, bass, _ in chords(config):
        for half in np.arange(a, b - 1e-6, 1.5):
            end = min(half + 1.5, b)
            voicing = sorted(55 + (root + i - 55) % 12 for i in intervals)  # close position from G3
            for pitch in voicing:
                events += [(tick(half), mido.Message("note_on", channel=0, note=int(pitch), velocity=62)),
                           (tick(end) - 10, mido.Message("note_off", channel=0, note=int(pitch), velocity=0))]
            low = 36 + (bass - 36) % 12  # C2-B2
            events += [(tick(half), mido.Message("note_on", channel=1, note=int(low), velocity=80)),
                       (tick(end) - 20, mido.Message("note_off", channel=1, note=int(low), velocity=0))]
    total = n / SR
    for k in range(int(total / (60 / BPM) * 2)):  # eighth notes
        t = k * 30 / BPM
        drums = [42] + ([36] if k % 8 in (0, 4) else []) + ([38] if k % 8 in (2, 6) else [])
        for note in drums:
            velocity = 70 if note == 42 else 90
            events += [(tick(t), mido.Message("note_on", channel=9, note=note, velocity=velocity)),
                       (tick(t) + 60, mido.Message("note_off", channel=9, note=note, velocity=0))]
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    cursor = 0
    for t, message in sorted(events, key=lambda e: (e[0], e[1].type == "note_on")):
        track.append(message.copy(time=t - cursor))
        cursor = t
    path = work / "synth.mid"
    midi.save(path)
    wav = work / "synth_raw.wav"
    subprocess.run([str(FLUIDSYNTH), "-ni", "-q", "-g", "0.6", "-r", str(SR), "-F", str(wav), str(SOUND_FONT), str(path)], check=True)
    x = sf.read(wav, dtype="float32", always_2d=True)[0]
    x = np.pad(x[:n], ((0, max(0, n - len(x))), (0, 0)))
    sf.write(work / "backing_S.wav", x, SR, subtype="FLOAT")


def mix(config, work, n):
    vocal = sf.read(work / "vocal.wav", dtype="float32")[0]
    stereo = np.repeat(vocal[:n, None], 2, axis=1)
    if config.get("vocal_reverb"):  # pedalboard.Reverb parameters: the dry synthesized vocal against ACE's produced one
        import pedalboard
        stereo = pedalboard.Reverb(**config["vocal_reverb"])(np.ascontiguousarray(stereo.T), SR).T
    stereo *= 10 ** ((-18 - loudness(stereo)) / 20)
    envelope = np.ones((n, 1), np.float32)
    envelope[:round(.015 * SR), 0] = np.linspace(0, 1, round(.015 * SR))
    envelope[-round(.095 * SR):, 0] = np.linspace(1, 0, round(.095 * SR))
    mixes = {}
    for name in config["sources"]:
        backing = sf.read(work / f"backing_{name}.wav", dtype="float32", always_2d=True)[0][:n]
        backing = backing * 10 ** ((-21 - loudness(backing)) / 20)
        mixes[name] = (stereo + backing) * envelope
    gain = min(1.0, 10 ** (-2 / 20) / max(np.abs(x).max() for x in mixes.values()))
    report = dict(master_gain_db=round(float(20 * np.log10(gain)), 2), outputs={})
    for name, x in mixes.items():
        path = ROOT / config["sources"][name]
        sf.write(path, x * gain, SR, subtype="PCM_24")
        report["outputs"][name] = dict(file=str(path.relative_to(ROOT)), integrated_lufs=round(loudness(x * gain), 2))
    sf.write(work / "vocal_mixed_level.wav", stereo[:, 0] * gain, SR, subtype="FLOAT")
    (work / "build_2b.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("steps", nargs="*", default=["vocal", "midisag", "synth", "mix"])
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    work = ROOT / config["out"] / "sources"
    work.mkdir(parents=True, exist_ok=True)
    n = round((config["score_window"][1] - config["score_window"][0]) * SR)
    if "vocal" in args.steps:
        make_vocal(config, work, n)
        sf.write(work / "backing_R.wav", original_backing(config, n), SR, subtype="FLOAT")
    if "midisag" in args.steps:
        render_midisag(config, work, n)
    if "synth" in args.steps:
        render_synth(config, work, n)
    if "mix" in args.steps:
        mix(config, work, n)


if __name__ == "__main__":
    main()
