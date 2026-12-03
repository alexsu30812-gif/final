"""Generate a song with the supplied chorus appearing twice on a fixed 4/4 grid."""
import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from song_score import DEFAULT_LINES, NAMES, analyse, write_score

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party/MIDI-SAG"
SR = 44100


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def read_chorus(args):
    if args.demo:
        args.audio = next((REPO/"example_input").glob("*130*.mid")).with_suffix(".wav")
        args.bpm, args.bars, args.start, args.key, args.dry = 130., 8, 40*240/130, "C", True
    with sf.SoundFile(args.audio) as source:
        rate = source.samplerate
        start = round(args.start * rate)
        end = len(source)
        if args.bars and args.bpm:
            end = start + round(rate*args.bars*240/args.bpm)
        if not 0 <= start < end <= len(source):
            raise ValueError("The chorus bounds exceed the recording. Check start, bars and bpm.")
        source.seek(start)
        raw = source.read(end-start, dtype="float32", always_2d=True)
    if raw.shape[1] not in (1, 2):
        raise ValueError("Use mono or stereo audio.")
    audio = librosa.resample(raw, orig_sr=rate, target_sr=SR, axis=0)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    duration = len(audio)/SR
    if args.bpm:
        bars = args.bars or round(duration*args.bpm/240)
        bpm = args.bpm
    else:
        # A clip alone admits half/double-tempo interpretations. Record this assumption.
        bars = args.bars or min((2, 4, 8, 16, 32), key=lambda n: abs(math.log(n*240/duration/100)))
        bpm = 240 * bars / duration
    if bars < 1 or not 35 <= bpm <= 250 or abs(duration-bars*240/bpm) > .025:
        raise ValueError("B must span whole 4/4 bars. Supply the downbeat --start, --bpm and --bars.")
    return audio, bpm, bars


def separate(audio):
    import torch
    import torchaudio
    os.environ.setdefault("TORCH_HOME", str(ROOT/"third_party/torch"))
    model = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model().cuda()
    stereo = torch.from_numpy(audio.T.copy()).cuda()
    mean = stereo.mean()
    std = stereo.std().clamp_min(1e-6)
    normalized = (stereo-mean)/std
    pieces = []
    # Discard context on both sides of an internal cut.
    with torch.inference_mode():
        for i in range(0, len(audio), SR*6):
            left, right = max(0, i-SR), min(len(audio), i+SR*7)
            n = min(SR*6, len(audio)-i)
            stems = model(normalized[:, left:right].unsqueeze(0))
            voice = stems[0, model.sources.index("vocals"), :, i-left:i-left+n]
            pieces.append((voice*std+mean).T.cpu().numpy())
    return np.concatenate(pieces)


def sing(out, reference=None, control="score"):
    """Run SoulX-Singer on out/score.json. "score" sings bare notes; "melody" follows the
    f0 curve stored with each segment (see soulx_melody.py)."""
    soul = REPO/"SoulX-Singer"
    example = soul/"example/audio"
    reference = reference or example/"en_prompt.mp3"
    checkpoint = REPO/"MIDI-SAG_checkpoints/SoulX-Singer/model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    # Upstream CLI samples noise without exposing a seed argument.
    launcher = ("import runpy,torch; torch.manual_seed(42); "
                "runpy.run_module('cli.inference',run_name='__main__')")
    environment = {**os.environ, "PYTHONUTF8": "1"}
    environment.setdefault("HF_HUB_CACHE", str(ROOT/"checkpoints/hf-hub"))
    subprocess.run([sys.executable, "-c", launcher, "--device", "cuda", "--control", control,
                    "--model_path", str(checkpoint), "--prompt_wav_path", str(reference),
                    "--prompt_metadata_path", str(reference.with_suffix(".json")),
                    "--target_metadata_path", str(out/"score.json"), "--save_dir", str(out/"singer")],
                   cwd=soul, check=True, env=environment)
    data, rate = sf.read(out/"singer/generated.wav", dtype="float32")
    return librosa.resample(data, orig_sr=rate, target_sr=SR)


def score_backing(chords, bpm, sections):
    """Audition the plan with electric keys, bass and percussion before diffusion."""
    beat = 60/bpm
    song = np.zeros((round(len(chords)*4*beat*SR), 2), dtype="float32")
    rng = np.random.default_rng(42)
    def add(bar, pos, duration, sound, gain, pan=.5):
        start = round((bar*4+pos)*beat*SR)
        t = np.arange(min(round(duration*beat*SR), len(song)-start)) / SR
        if not len(t):
            return
        env = np.minimum(t/.008, 1) * np.minimum((t[-1]-t)/.04, 1)
        y = sound(t)*env*gain
        song[start:start+len(t)] += np.column_stack((y*np.sqrt(1-pan), y*np.sqrt(pan)))
    for bar, chord in enumerate(chords):
        tag = next(s["tag"] for s in reversed(sections) if s["bar"] <= bar)
        name, quality = chord.split(":")
        root = NAMES.index(name)
        third = 4 if quality=="maj" else 3
        fifth = 6 if quality=="dim" else 7
        for pos, step in enumerate((0, third, fifth, 12)):
            hz = 440*2**((60+root+step-69)/12)
            add(bar, pos*.5, 2.1, lambda t: (np.sin(2*np.pi*hz*t)+.25*np.sin(4*np.pi*hz*t))
                *np.exp(-2.2*t), .14, .25+.15*pos)
        for pos, step in [(0, 0), (2, fifth)]:
            hz = 440*2**((36+root+step-69)/12)
            add(bar, pos, 1.7, lambda t: np.sin(2*np.pi*hz*t)*np.exp(-1.8*t), .23)
        if tag not in ("intro", "outro"):
            for pos in (0, 2):
                add(bar, pos, .42, lambda t: np.sin(2*np.pi*(46*t+2*(1-np.exp(-45*t))))*np.exp(-18*t), .32)
            for pos in (1, 3):
                add(bar, pos, .35, lambda t: rng.normal(size=len(t))*np.exp(-24*t), .095)
            for pos in np.arange(0, 4, .5 if tag=="chorus" else 1):
                add(bar, pos, .15, lambda t: np.diff(rng.normal(size=len(t)+1))*np.exp(-70*t), .045, .7)
    fade = min(len(song), SR)
    song[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return song


def protect_mix(mix, source, sections, bpm):
    for section in sections:
        if section["tag"] == "chorus":
            start = round(section["start"]*SR)
            target = round((section["bar"]+section["bars"])*240/bpm*SR)-start
            n = min(len(source), target)
            mix[start:start+n] = source[:n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="chorus clip, or a recording plus --start --bpm --bars")
    source.add_argument("--demo", action="store_true", help="8 bars from the upstream annotated chorus")
    parser.add_argument("--start", type=float, default=0., help="first downbeat in seconds")
    parser.add_argument("--bpm", type=float)
    parser.add_argument("--bars", type=int)
    parser.add_argument("--key", help="optional, e.g. C or F#m")
    parser.add_argument("--dry", action="store_true", help="input is an isolated vocal")
    parser.add_argument("--lyrics", type=Path, help="ten English lines: verse 1, verse 2, bridge")
    parser.add_argument("--style", default="warm pop with electric piano, bass and steady drums")
    parser.add_argument("--backing", choices=["midi-sag", "score"], default="midi-sag")
    parser.add_argument("--out", type=Path, help="new output directory")
    args = parser.parse_args()
    if (args.bpm is not None and not 35 <= args.bpm <= 250) or (args.bars is not None and args.bars < 1):
        parser.error("Check --bpm (35..250) and --bars (positive).")
    audio, bpm, bars = read_chorus(args)
    out = (args.out or ROOT/"outputs"/datetime.now().strftime("chorus_%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    voice = audio
    if not args.dry:
        import torch
        voice = separate(audio)
        # Release separator memory before the singer and diffusion subprocesses run.
        torch.cuda.empty_cache()
    analysis = analyse(voice, SR, bars, args.key)
    lines = DEFAULT_LINES if not args.lyrics else args.lyrics.read_text(encoding="utf-8-sig").splitlines()
    sections, chords, phrases = write_score(out, bpm, bars, analysis, lines)
    plan = dict(source=str(args.audio.resolve()), source_start=args.start, dry=args.dry, bpm=bpm,
                estimated_grid=args.bpm is None, key=NAMES[analysis[0]]+("m" if analysis[1][2]==3 else ""),
                style=args.style, sections=sections, total_bars=len(chords), method="fixed_form",
                singer="SoulX-Singer, official English prompt", lyrics=lines)
    save_json(out/"plan.json", plan)
    save_json(out/"score.json", phrases)
    sf.write(out/"chorus.wav", audio, SR, subtype="FLOAT")
    generated = sing(out)
    backing = score_backing(chords, bpm, sections)
    vocals = np.zeros_like(backing)
    vocals[:len(generated)] = generated[:, None]
    protect_mix(vocals, voice, sections, bpm)
    sf.write(out/"vocal.wav", vocals, SR, subtype="FLOAT")
    mix = vocals + .72*backing
    mix *= .94/max(.94, np.abs(mix).max())
    if not args.dry:
        protect_mix(mix, audio, sections, bpm)
    sf.write(out/"song_score.wav", mix, SR, subtype="PCM_24")
    print(f"Score mix: {out/'song_score.wav'}", flush=True)
    if args.backing == "midi-sag":
        subprocess.run([sys.executable, str(Path(__file__).with_name("render_sag.py")), str(out)], check=True)


if __name__ == "__main__":
    main()
