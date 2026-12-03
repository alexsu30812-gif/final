"""Stage 2a sources: the 約定 chorus excerpt moved into singer A's range, with four ways to a male voice.

All four put a vocal over the same original backing, transposed by the config's "transpose"
with Rubber Band (pedalboard.time_stretch), and differ only in the vocal:
- V1a: the original singer transposed with Rubber Band, formants preserved
- V1b: the same with the formants moved down too (a larger vocal tract, closer to a male voice)
- V2: SoulX-Singer re-sings the excerpt with singer A's voice prompt (pick_prompt_a.py)
- V3: SoulX-Singer with its own male example voice (example/audio/zh_target) as the prompt
SoulX-Singer runs in melody mode on the original singer's timing and pitch curve
(midi_sag/soulx_melody.original_melody on her SoulX annotation from analysis/check_tools.py),
moved by the same interval. Mixing follows midi_sag/yueding_ab.py: vocal at -18 LUFS, backing at
-21 LUFS, 15 ms fade-in and 95 ms fade-out, one master gain for all sources (peak -2 dBFS).
Writes the config's sources plus the vocal stems and SoulX inputs beside them.
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\build_2a.py midisag_eval\\stage2a.json
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import pedalboard
import soundfile as sf
import torch
import torchaudio.functional as af

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "midi_sag"))
from soulx_melody import _tokens, original_melody, prepare_prompt  # noqa: E402

SOULX = ROOT / "third_party/MIDI-SAG/SoulX-Singer"
SR = 44100
EXCERPT = ROOT / "outputs/yueding_rnb"            # 26.2 s from score 78.0 s (midi_sag/yueding_ab.py)
ANNOTATION = ROOT / "outputs/analysis_check/soulx/metadata.json"
ANNOTATION_ORIGIN = 75.0                          # score time of the annotation's zero (check_tools WINDOW)
MALE_EXAMPLE = SOULX / "example/audio/zh_target.mp3"


def loudness(x):
    return float(af.loudness(torch.from_numpy(np.ascontiguousarray(x.T)), SR))


def transpose(x, semitones, preserve_formants):
    """Rubber Band pitch shift of a (samples, channels) array, length kept."""
    y = pedalboard.time_stretch(np.ascontiguousarray(x.T, dtype=np.float32), SR, pitch_shift_in_semitones=float(semitones),
                                preserve_formants=preserve_formants).T
    return np.pad(y[:len(x)], ((0, max(0, len(x) - len(y))), (0, 0)))


def soulx_target(semitones, score_start, duration):
    """SoulX melody-mode items re-singing the excerpt, pitch moved by semitones."""
    clip_start = score_start - ANNOTATION_ORIGIN
    first_note = min(r["start"] for seg in json.loads(ANNOTATION.read_text(encoding="utf-8"))
                     for r in _tokens(seg) if r["start"] >= clip_start and r["phoneme"] != "<SP>")
    items = original_melody(ANNOTATION, clip_start, first_note, clip_start + duration)
    factor = 2 ** (semitones / 12)
    for item in items:
        item["note_pitch"] = " ".join(str(int(p) + semitones if int(p) > 0 else 0) for p in item["note_pitch"].split())
        item["f0"] = " ".join(f"{float(f) * factor:.1f}" for f in item["f0"].split())
    return items


def sing(target, prompt_wav, folder, control="melody"):
    """SoulX-Singer with seed 42, as midi_sag/chorus_to_song.py runs it; melody mode follows the targets'
    f0 curves, score mode invents the pitch movement."""
    launcher = "import runpy,torch; torch.manual_seed(42); runpy.run_module('cli.inference',run_name='__main__')"
    environment = {**os.environ, "PYTHONUTF8": "1"}
    environment.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
    subprocess.run([sys.executable, "-c", launcher, "--device", "cuda", "--control", control,
                    "--model_path", str(ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer/model.pt"),
                    "--prompt_wav_path", str(prompt_wav), "--prompt_metadata_path", str(prompt_wav.with_suffix(".json")),
                    "--target_metadata_path", str(target), "--save_dir", str(folder)],
                   cwd=SOULX, check=True, env=environment)
    data, rate = sf.read(folder / "generated.wav", dtype="float32")
    return librosa.resample(data, orig_sr=rate, target_sr=SR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    shift = config["transpose"]
    score_start, score_end = config["score_window"]
    work = ROOT / config["out"] / "sources"
    work.mkdir(parents=True, exist_ok=True)

    singer = sf.read(EXCERPT / "vocal.wav", dtype="float32", always_2d=True)[0][:, :1]
    backing = sf.read(EXCERPT / "reference_backing.wav", dtype="float32", always_2d=True)[0]
    n = len(backing)
    vocals = {"V1a": transpose(singer, shift, True)[:, 0], "V1b": transpose(singer, shift, False)[:, 0]}
    backing = transpose(backing, shift, False)

    target = work / "soulx_target.json"
    target.write_text(json.dumps(soulx_target(shift, score_start, n / SR), ensure_ascii=False), encoding="utf-8")
    prompts = {"V2": ROOT / config["a_prompt"], "V3": prepare_prompt(MALE_EXAMPLE, work / "male_example_prompt")}
    for name, prompt in prompts.items():
        sung = sing(target, prompt, work / f"soulx_{name}")
        vocals[name] = np.pad(sung[:n], (0, max(0, n - len(sung))))

    envelope = np.ones((n, 1), np.float32)
    envelope[:round(.015 * SR), 0] = np.linspace(0, 1, round(.015 * SR))
    envelope[-round(.095 * SR):, 0] = np.linspace(1, 0, round(.095 * SR))
    bed = backing * 10 ** ((-21 - loudness(backing)) / 20)
    mixes = {}
    for name, vocal in vocals.items():
        stereo = np.repeat(vocal[:, None], 2, axis=1)
        stereo *= 10 ** ((-18 - loudness(stereo)) / 20)
        sf.write(work / f"{name}_vocal.wav", stereo[:, 0], SR, subtype="FLOAT")
        mixes[name] = (stereo + bed) * envelope
    gain = min(1.0, 10 ** (-2 / 20) / max(np.abs(x).max() for x in mixes.values()))
    report = dict(transpose=shift, master_gain_db=round(float(20 * np.log10(gain)), 2), outputs={})
    for name, x in mixes.items():
        path = ROOT / config["sources"][name]
        sf.write(path, x * gain, SR, subtype="PCM_24")
        report["outputs"][name] = dict(file=str(path.relative_to(ROOT)), integrated_lufs=round(loudness(x * gain), 2))
    sf.write(work / "backing_transposed.wav", bed * gain, SR, subtype="PCM_24")
    (work / "build_2a.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
