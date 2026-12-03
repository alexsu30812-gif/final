"""Reproduce the matched-vocal CCMusic Yue Ding chorus comparison."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import librosa
import mido
import numpy as np
import soundfile as sf

from yueding_alignment import DATA, notes


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/yueding_rnb"
REPO = ROOT / "third_party/MIDI-SAG"
SR = 44100
BPM = 80
SCORE_START = 78.0     # measure 27, with the pickup into 28
DURATION = 26.20       # end during the rest before the next pickup
VOCAL_START = SCORE_START - 29.54
BACKING_START = SCORE_START - .46
PROMPT = ("Instrumental Mandarin R&B ballad accompaniment. Warm Rhodes electric piano, "
          "round electric bass, restrained syncopated kick and rimshot, soft hi-hats, "
          "gentle guitar fills in the vocal rests, intimate warm studio recording.")
# Half-bar harmonic guide estimated from the original bass and upper chroma, in E major.
GUIDE = [(0, "B:maj"), (3, "E:maj"), (4.5, "B:maj/3"), (6, "C#:min7"),
         (9, "A:maj"), (10.5, "F#:min7"), (12, "B:sus4"), (13.5, "B:maj"),
         (15, "G#:min7"), (16.5, "C#:min7"), (18, "G#:min7"), (19.5, "C#:min7"),
         (21, "F#:min7"), (24, "B:7")]


def clip(path, start):
    with sf.SoundFile(path) as f:
        f.seek(round(start*f.samplerate))
        x = f.read(round(DURATION*f.samplerate), dtype="float32", always_2d=True)
        if len(x) != round(DURATION*f.samplerate):
            raise ValueError(f"Truncated input: {path}")
        return librosa.resample(x, orig_sr=f.samplerate, target_sr=SR, axis=0)[:round(DURATION*SR)]


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    vocal = clip(DATA/"source_vocal.wav", VOCAL_START)
    sf.write(RUN/"vocal.wav", vocal, SR, subtype="PCM_24")
    sf.write(RUN/"reference_backing.wav", clip(DATA/"source_backing.wav", BACKING_START), SR, subtype="PCM_24")
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    cursor = 0
    for start, end, pitch in notes()[0]:
        start, end = max(0, start-SCORE_START), min(DURATION, end-SCORE_START)
        if end <= start:
            continue
        on, off = [round(t*BPM/60*480) for t in (start, end)]
        track.append(mido.Message("note_on", note=pitch, velocity=82, time=on-cursor))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=off-on))
        cursor = off
    track.append(mido.MetaMessage("end_of_track", time=round(DURATION*BPM/60*480)-cursor))
    midi.save(RUN/"vocal.mid")
    rows = [f"{start:.3f} {end:.3f} {chord}\n" for (start,chord), (end,_) in
            zip(GUIDE, GUIDE[1:]+[(DURATION, "")])]
    (RUN/"chords.lab").write_text("".join(rows), encoding="ascii")


def render():
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT/"checkpoints/hf-hub"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"third_party/mpl-cache"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT/"third_party/numba-cache"))
    sys.path.insert(0, str(REPO/"MuseControlLite"))
    import MuseControlLite_inference_continuation as sag
    import torch

    ckpt = REPO/"MIDI-SAG_checkpoints"
    sag.RMVPE_CKPT, sag.F0_MELODY_CKPT = [str(ckpt/f) for f in ("rmvpe_model.pt","melody_encoder.pt")]
    config = sag.get_config()
    config.update(vocal_midi_file=str(RUN/"vocal.mid"), chord_info=str(RUN/"chords.lab"),
                  checkpoint_path=str(ckpt/"MuseControlLite_checkpoint"), structure_duration=DURATION,
                  structure_starts=[0.,15.], structure_tags=["chorus","chorus"], structure_prompts=[PROMPT,PROMPT])
    original_mix = sag.mix_audio

    def keep_instrumental(vocal, instrumental, **kwargs):
        wave = instrumental.detach().T.cpu().numpy()
        expected = round(DURATION*SR)
        if (wave.ndim != 2 or wave.shape[1] != 2 or abs(len(wave)-expected) > 2
                or not np.isfinite(wave).all() or not np.any(wave)):
            raise ValueError(f"Invalid backing {wave.shape}")
        # The upstream renderer truncates each section's floating-point end time.
        wave = np.pad(wave[:expected],((0,max(0,expected-len(wave))),(0,0)))
        sf.write(RUN/"generated_backing.wav", wave, SR, subtype="FLOAT")
        return original_mix(vocal, instrumental, **kwargs)

    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=RUN) as temp, patch.object(sag, "mix_audio", keep_instrumental):
        config["output_dir"] = temp+os.sep
        # The melody encoder interpolates its entire analysis window to 1024 frames.
        # Preserve the model's 47.55 s time scale when conditioning on this shorter excerpt.
        singer = sf.read(RUN/"vocal.wav", dtype="float32")[0]
        analysis_path = Path(temp)/"analysis.wav"
        sf.write(analysis_path, np.pad(singer, (0,2097152-len(singer))), SR, subtype="PCM_24")
        config["vocal_audio_file"] = str(analysis_path)
        sag.main(config)
    return {"device":torch.cuda.get_device_name(), "steps":config["denoise_step"],
            "seed":42, "render_seconds":round(time.monotonic()-start, 2), "prompt":PROMPT}


def loudness(x):
    import torch
    import torchaudio.functional as af
    return float(af.loudness(torch.from_numpy(np.ascontiguousarray(x.T)), SR))


def export(render_info):
    vocal = sf.read(RUN/"vocal.wav", dtype="float32", always_2d=True)[0].repeat(2, axis=1)
    vocal *= 10**((-18-loudness(vocal))/20)
    stems = {}
    for name, path in [("A_original","reference_backing.wav"),("B_midi_sag_rnb","generated_backing.wav")]:
        x = sf.read(RUN/path, dtype="float32", always_2d=True)[0]
        stems[name] = x * 10**((-21-loudness(x))/20)
    envelope = np.ones((len(vocal),1),np.float32)
    for span, flip in [(.015, False),(.095, True)]:
        n = round(span*SR)
        if flip:
            envelope[-n:,0] = np.linspace(1,0,n)
        else:
            envelope[:n,0] = np.linspace(0,1,n)
    mixes = {name:(vocal+x)*envelope for name,x in stems.items()}
    gain = min(1,10**(-2/20)/max(np.abs(x).max() for x in mixes.values()))
    results = {}
    for name, x in mixes.items():
        out = x*gain
        for suffix, subtype in [(".wav","PCM_16"),(".mp3","MPEG_LAYER_III")]:
            dest = RUN/(name+suffix)
            sf.write(dest, out, SR, subtype=subtype)
            data, rate = sf.read(dest, dtype="float32", always_2d=True)
            if data.shape != out.shape or rate != SR or not np.isfinite(data).all() or np.max(np.abs(data)) >= 1:
                raise ValueError(f"Readback failed: {dest}, shape {data.shape}")
            results[dest.name] = {"frames":len(data), "channels":data.shape[1], "sample_rate":rate,
                                  "peak_dbfs":round(float(20*np.log10(np.max(np.abs(data)))),2),
                                  "integrated_lufs":round(loudness(data),2)}
    verification = {"title":"約定", "source":"CCMusic", "source_url":"https://ccmusic-database.github.io/database/cpop.html",
                    "repository_record":"https://zenodo.org/records/5676893", "source_files":["约定vocal.wav","约定 伴奏.wav","《约定》.musicxml"],
                    "bpm":BPM,"key":"E major","duration_s":DURATION,"score_start_s":SCORE_START,
                    "source_vocal_start_s":VOCAL_START,"source_backing_start_s":BACKING_START,
                    "alignment":"Score F0 matching of the raw singer and beat-phase/chroma alignment of the instrumental, with independent offsets.",
                    "chord_source":"Approximate hand-constructed guide from original bass and pitch-class energy; no reference chord labels.",
                    "method":"Identical dry vocal waveform, gain, edge fades and master gain in A and B; instrumental stems individually matched to -21 LUFS before summing.",
                    "master_gain_db":round(float(20*np.log10(gain)),2),"render":render_info,"outputs":results}
    (RUN/"manifest.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare","render","mix"], default="render", nargs="?")
    mode = parser.parse_args().mode
    if mode == "prepare":
        prepare()
    elif mode == "render":
        prepare()
        info = render()
        (RUN/"render.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        export(info)
    else:
        export(json.loads((RUN/"render.json").read_text(encoding="utf-8")))
