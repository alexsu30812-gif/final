"""Stage 2c, SVC: the 約定 singer's own chorus, converted to singer A's voice by SoulX-Singer-SVC.

V2-V8c re-sing the chorus with SoulX-Singer (synthesis): it lays out the consonants itself, and the
lines rushed and dragged until the leads were fitted (V8b), with a few words still off. Singing voice
conversion keeps her performance (its timing, consonants and breaths) and changes the voice:
SoulX-Singer-SVC (Soul-AILab, Apache-2.0, model-svc.pt, released 2026-03-16) reads the content of the
target with a Whisper encoder, sings it on the given pitch curve (50 fps, in 20-cent steps) and takes
the timbre from the prompt, the same singer-A prompt the synthesis used.
- S1: her pitch curve moved by "transpose" (-7) into singer A's range
- S2: S1 with the vibrato on held notes swapped for singer A's (style.json: 4.9 Hz, 0.36 semitone at
  the peak, against her 6.5 Hz). Held notes are voiced stretches of 0.4 s or more whose pitch,
  averaged over 0.16 s (one cycle of her vibrato), stays within half a semitone; there the averaged
  curve plus singer A's vibrato (after 0.10 s, ramped over 0.15 s, out over the last 60 ms) replaces
  hers, blended over the first and last frames. Everything else, glides included, stays as she sang.
The listener preferred the conversions, but they keep her push and pull: where she runs ahead of the
beat or holds back over a phrase. Versions with "rubato_removed" move her syllables before the
conversion: per syllable, d = her start (her annotation, "singer_timing", which matches her
recording: V2's pitch, sung on it, lines up with hers at 0 ms) minus the score's start; her push and
pull is the median of d over the syllable and its two neighbours on each side within a phrase (a rest
of 0.25 s or more ends one), less the median over the whole chorus. Each syllable moves back by that
share of it, so her consonant leads and her overall lead stay; "lag": "singer_a" then delays all of
them by how much later singer A lands on the beat than she does (the lag step). Rubber Band
(pedalboard) stretches her recording between the syllable starts in one pass, at a rate that changes
from one syllable to the next; DTW of the two recordings checks where the syllables came out.
Steps:
  lag      (analysis environment) where each singer's voice starts after a break (RMVPE, 50 fps)
           falls against the 16th-note grid of Beat This!'s beats on the mix: singer A's six previews
           (stems from profile_a.py) and her chorus (her vocal over the original backing)
  warp     (project environment) her chorus moved as above, svc_source_<timing>.wav
  prep     (analysis environment) her chorus from "source_vocal" (score time + "source_offset_s"),
           RMVPE pitch of it, of the moved ones and of the prompt (SoulX preprocessing, 50 fps), and
           each version's curve
  convert  (project environment) SoulX-Singer-SVC with the config's steps, cfg and seed, no automatic
           shift; <name>_vocal.wav, 44.1 kHz, the length of the chorus
Then build_2c.py --only S1 mixes them with V8b over the stage-2c backing, and cover.py, measure.py,
embed.py and timing.py compare them (stage2c_svc.json). Run from final/ (warp before prep):
  .venv-prep\\Scripts\\python.exe midisag_eval\\build_svc.py prep midisag_eval\\stage2c_svc.json
  .venv-prep\\Scripts\\python.exe midisag_eval\\build_svc.py lag midisag_eval\\stage2c_svc.json
  .venv\\Scripts\\python.exe midisag_eval\\build_svc.py warp midisag_eval\\stage2c_svc.json
  .venv-prep\\Scripts\\python.exe midisag_eval\\build_svc.py prep midisag_eval\\stage2c_svc.json
  .venv\\Scripts\\python.exe midisag_eval\\build_svc.py convert midisag_eval\\stage2c_svc.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess"
SR = 44100  # as build_2a.py
FPS = 50
ONSET_S, RAMP_S = .10, .15  # soulx_melody.py's vibrato onset and ramp


def swap_vibrato(f0, rate_hz, depth, min_s=.4, band=.5, window=8):
    """f0 (Hz, 0 unvoiced) with the vibrato on held notes replaced; also the held notes (frames)."""
    voiced = f0 > 0
    midi = np.where(voiced, librosa.hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
    out = midi.copy()
    held = []
    i, n = 0, len(f0)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        run = midi[i:j]
        if j - i >= window:
            smooth = np.convolve(np.pad(run, (window // 2, window - 1 - window // 2), mode="edge"), np.ones(window) / window, mode="valid")
            a = 0
            while a < len(run):
                b = a + 1
                while b < len(run) and abs(smooth[b] - np.median(smooth[a:b])) < band:
                    b += 1
                if (b - a) / FPS >= min_s:
                    held.append((i + a, i + b))
                    u = np.arange(b - a) / FPS
                    envelope = np.clip((u - ONSET_S) / RAMP_S, 0, 1) * np.clip(((b - a) / FPS - u) / .06, 0, 1)
                    new = smooth[a:b] + depth * envelope * np.sin(2 * np.pi * rate_hz * u)
                    weight = np.ones(b - a)
                    edge = min(3, (b - a) // 4)
                    weight[:edge] = np.linspace(0, 1, edge + 2)[1:-1]
                    weight[b - a - edge:] = np.linspace(1, 0, edge + 2)[1:-1]
                    out[i + a:i + b] = weight * new + (1 - weight) * run[a:b]
                a = b
        i = j
    return np.where(voiced, librosa.midi_to_hz(np.nan_to_num(out)), 0.0).astype(np.float32), held


def vibrato_rate(f0, held):
    """Median vibrato rate on held notes (Hz): zero crossings of the pitch around its 0.16 s average."""
    rates = []
    for a, b in held:
        midi = librosa.hz_to_midi(f0[a:b])
        detrended = midi - np.convolve(np.pad(midi, (4, 3), mode="edge"), np.ones(8) / 8, mode="valid")
        crossings = np.sum(np.diff(np.sign(detrended[int(ONSET_S * FPS):])) != 0)
        if (b - a) / FPS > .5 and crossings >= 2:
            rates.append(crossings / 2 / ((b - a) / FPS - ONSET_S))
    return round(float(np.median(rates)), 2) if rates else None


def timing_key(version):
    """None for her recording as sung, else the name of the moved one (svc_source_<key>.wav)."""
    if not version.get("rubato_removed"):
        return None
    return f"r{round(version['rubato_removed'] * 100)}" + ("_lag" if version.get("lag") else "")


def source_clip(work, version):
    key = timing_key(version)
    return work / ("svc_source.wav" if key is None else f"svc_source_{key}.wav")


def voice_starts(f0, gap=3):
    """Times (s) where the voice starts after at least gap unvoiced frames."""
    out, silent = [], gap
    for i, v in enumerate(f0 > 0):
        if v and silent >= gap:
            out.append(i / FPS)
        silent = 0 if v else silent + 1
    return np.array(out)


def grid_offsets(times, beats, division=4):
    """Offsets (ms) of times from the nearest line of the grid that divides each beat by division,
    and the grid's step (ms)."""
    grid = np.concatenate([np.linspace(a, b, division, endpoint=False) for a, b in zip(beats, beats[1:])] + [beats[-1:]])
    inside = times[(times > beats[0]) & (times < beats[-1])]
    nearest = grid[np.abs(inside[:, None] - grid[None, :]).argmin(axis=1)]
    return 1000 * (inside - nearest), 1000 * float(np.median(np.diff(grid)))


def lag(config, work):
    """How much later singer A's voice comes in against the beat than hers, by one method for both."""
    import glob
    sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
    from beat_this.inference import File2Beats
    from preprocess.tools import F0Extractor
    extractor = F0Extractor(model_path=str(PRE / "rmvpe/rmvpe.pt"), device="cuda", verbose=False)
    tracker = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)
    stems = Path(glob.glob(str(ROOT / config["a_vocals"]))[0]).parent
    pairs = [(Path(mix), stems / f"{Path(mix).stem}_vocal.wav") for mix in sorted(glob.glob(str(ROOT / config["a_mixes"])))]
    # her chorus over the original backing (source_backing.wav time = score time - 0.46 s, build_2b.py)
    lo, hi = config["score_window"]
    vocal, sr = sf.read(work / "svc_source.wav", dtype="float32")
    with sf.SoundFile(ROOT / "third_party/yueding/source_backing.wav") as f:
        f.seek(round((lo - .46) * f.samplerate))
        backing = librosa.resample(f.read(round((hi - lo) * f.samplerate), dtype="float32", always_2d=True).mean(axis=1),
                                   orig_sr=f.samplerate, target_sr=sr)
    n = min(len(vocal), len(backing))
    sf.write(work / "svc_b_chorus_mix.wav", .5 * (vocal[:n] + backing[:n]), sr, subtype="FLOAT")
    report = {"singer_a": {}, "b_singer": {}}
    for who, mix, stem in [("singer_a", m, s) for m, s in pairs if s.exists()] + [("b_singer", work / "svc_b_chorus_mix.wav", None)]:
        beats, _ = tracker(str(mix))
        f0 = np.load(work / "svc_source_f0.npy") if stem is None else extractor.process(str(stem), verbose=False)
        offsets, step = grid_offsets(voice_starts(f0), beats)
        report[who][mix.stem] = dict(starts=len(offsets), mean_ms=round(float(np.mean(offsets)), 1),
                                     median_ms=round(float(np.median(offsets)), 1), grid_ms=round(step), offsets=[round(x) for x in offsets])
        print(who, mix.stem, {k: v for k, v in report[who][mix.stem].items() if k != "offsets"}, flush=True)
    pooled = {who: np.concatenate([r["offsets"] for r in songs.values()]) for who, songs in report.items()}
    summary = {who: dict(starts=len(x), mean_ms=round(float(np.mean(x)), 1), median_ms=round(float(np.median(x)), 1)) for who, x in pooled.items()}
    delay = round(summary["singer_a"]["mean_ms"] - summary["b_singer"]["mean_ms"])
    (work / "svc_lag.json").write_text(json.dumps(dict(summary=summary, delay_ms=delay, songs=report), ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print("summary", summary, "delay_ms", delay, flush=True)


def syllable_times(config):
    """Each sung syllable's start in the score and her span as she sang it (chorus seconds)."""
    sys.path.insert(0, str(ROOT / "midisag_eval"))
    from build_2c import tokens
    score = np.array([t["start"] for t in tokens(config) if t["kind"] == "2"])
    spans = []
    for item in json.loads((ROOT / config["singer_timing"]).read_text(encoding="utf-8")):
        t = item["time"][0] / 1000
        for kind, d in zip(item["note_type"].split(), item["duration"].split()):
            if kind == "2":
                spans.append([t, t + float(d)])
            elif kind == "3" and spans:
                spans[-1][1] = t + float(d)
            t += float(d)
    spans = np.array(spans)
    if len(spans) != len(score):
        raise ValueError(f"{len(score)} score syllables against {len(spans)} sung ones")
    return score, spans


def push_pull(score, spans, rest_s=.25, reach=2):
    """Her offset from the score per syllable, and its push and pull: the median offset over the
    syllable and up to reach neighbours on each side in the same phrase, less the chorus median."""
    d = spans[:, 0] - score
    phrase = np.concatenate([[0], np.cumsum(spans[1:, 0] - spans[:-1, 1] >= rest_s)])
    local = []
    for k in range(len(d)):
        near = np.arange(max(0, k - reach), min(len(d), k + reach + 1))
        local.append(np.median(d[near[phrase[near] == phrase[k]]]))
    return d, np.array(local) - np.median(d)


def realized(a, b, sr, times, hop=882):
    """Where times in recording a come out in recording b: DTW on log-mel spectra (20 ms frames)."""
    feature = lambda y: librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=64))  # noqa: E731
    _, path = librosa.sequence.dtw(X=feature(a), Y=feature(b), metric="cosine")
    path = path[::-1]
    ta, tb = path[:, 0] * hop / sr, path[:, 1] * hop / sr
    frames = np.unique(ta)
    return np.interp(times, frames, [tb[ta == f].mean() for f in frames])


def warp(config, work):
    import pedalboard
    svc = config["svc"]
    score, spans = syllable_times(config)
    d, pull = push_pull(score, spans)
    y, sr = sf.read(work / "svc_source.wav", dtype="float32")
    total = len(y) / sr
    lag_path = work / "svc_lag.json"
    delay = json.loads(lag_path.read_text(encoding="utf-8"))["delay_ms"] / 1000 if lag_path.exists() else None
    report = dict(syllables=len(d), her_offset_ms=dict(median=round(1000 * float(np.median(d)), 1)),
                  push_pull_ms=dict(p10=round(1000 * float(np.percentile(pull, 10)), 1), p90=round(1000 * float(np.percentile(pull, 90)), 1),
                                    max_abs=round(1000 * float(np.abs(pull).max()), 1)), moved={})
    for name, version in svc["versions"].items():
        key = timing_key(version)
        if key is None or key in report["moved"]:
            continue
        if version.get("lag") and delay is None:
            raise SystemExit("Run the lag step first")
        shift = -version["rubato_removed"] * pull + (delay if version.get("lag") else 0.0)
        src = np.concatenate([[0.0], spans[:, 0], [total]])
        dst = np.concatenate([[0.0], spans[:, 0] + shift, [total]])
        if np.any(np.diff(dst) <= .02):
            raise ValueError(f"{key}: moved syllables would overlap")
        factor = np.diff(src) / np.diff(dst)  # pedalboard: above 1 shortens
        per_sample = np.ones(len(y))
        for a, b, f in zip(src, src[1:], factor):
            per_sample[round(a * sr):round(b * sr)] = f
        out = pedalboard.time_stretch(y[None, :], sr, stretch_factor=per_sample)[0]
        out = np.pad(out[:len(y)], (0, max(0, len(y) - len(out)))).astype(np.float32)
        sf.write(work / f"svc_source_{key}.wav", out, sr, subtype="FLOAT")
        error = 1000 * (realized(y, out, sr, spans[:, 0]) - dst[1:-1])
        report["moved"][key] = dict(shift_ms=dict(median=round(1000 * float(np.median(shift)), 1), max_abs=round(1000 * float(np.abs(shift).max()), 1)),
                                    stretch=[round(float(factor.min()), 2), round(float(factor.max()), 2)],
                                    landed_vs_intended_ms=dict(median=round(float(np.median(error)), 1),
                                                               p90_abs=round(float(np.percentile(np.abs(error), 90)), 1)))
        print(key, report["moved"][key], flush=True)
    (work / "svc_warp.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "moved"}, flush=True)


def prep(config, work):
    sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
    from preprocess.tools import F0Extractor
    svc = config["svc"]
    lo, hi = config["score_window"]
    y, sr = sf.read(ROOT / svc["source_vocal"], dtype="float32", always_2d=True)
    start, length = round((lo + svc["source_offset_s"]) * sr), round((hi - lo) * sr)
    y = y.mean(axis=1)[start:start + length]
    y = np.pad(y, (0, max(0, length - len(y))))
    sf.write(work / "svc_source.wav", y, sr, subtype="FLOAT")
    extractor = F0Extractor(model_path=str(PRE / "rmvpe/rmvpe.pt"), device="cuda", verbose=False)
    np.save(work / "svc_prompt_f0.npy", extractor.process(str(ROOT / config["a_prompt"]), verbose=False).astype(np.float32))
    style = json.loads((ROOT / config["a_style"]).read_text(encoding="utf-8"))["expressive_f0_for_singer_a"]
    pitch = {}  # her pitch per recording, moved by "transpose"
    report = {}
    for name, version in svc["versions"].items():
        clip = source_clip(work, version)
        if not clip.exists():
            print(name, "skipped:", clip.name, "not made yet (warp step)", flush=True)
            continue
        if clip.name not in pitch:
            f0 = extractor.process(str(clip), verbose=False).astype(np.float32)
            np.save(work / f"{clip.stem}_f0.npy", f0)
            pitch[clip.name] = np.where(f0 > 0, f0 * 2 ** (config["transpose"] / 12), 0).astype(np.float32)
        moved = pitch[clip.name]
        curve, held = moved, []
        if version.get("vibrato"):
            curve, held = swap_vibrato(moved, style["VIBRATO_HZ"], style["VIBRATO_SEMITONES"])
        np.save(work / f"svc_f0_{name}.npy", curve)
        _, notes = swap_vibrato(moved, style["VIBRATO_HZ"], 0.0)  # the held notes, for the rates
        report[name] = dict(recording=clip.name, frames=len(curve), voiced_s=round(float(np.sum(curve > 0)) / FPS, 1),
                            held_notes=len(held) or len(notes), vibrato_hz_on_held_notes=vibrato_rate(curve, notes),
                            median_note=librosa.midi_to_note(float(np.median(librosa.hz_to_midi(curve[curve > 0]))), unicode=False))
        print(name, report[name], flush=True)
    (work / "svc_prep.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def convert(config, work, only=None):
    svc = config["svc"]
    repo = ROOT / svc["repo"]
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))  # openai/whisper-base is there
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(repo))
    import torch
    from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
    from soulxsinger.utils.audio_utils import load_wav
    from soulxsinger.utils.file_utils import load_config
    cfg = load_config(str(repo / "soulxsinger/config/soulxsinger.yaml"))
    model = SoulXSingerSVC(cfg).to("cuda")
    model.load_state_dict(torch.load(ROOT / svc["model"], weights_only=False, map_location="cpu")["state_dict"], strict=True)
    model.eval()
    rate = cfg.audio.sample_rate
    pt_wav = load_wav(str(ROOT / config["a_prompt"]), rate).to("cuda")
    pt_f0 = torch.from_numpy(np.load(work / "svc_prompt_f0.npy")).unsqueeze(0).to("cuda")
    lo, hi = config["score_window"]
    n = round((hi - lo) * SR)
    for name, version in svc["versions"].items():
        if only and name not in only:
            continue
        gt_wav = load_wav(str(source_clip(work, version)), rate).to("cuda")
        gt_f0 = torch.from_numpy(np.load(work / f"svc_f0_{name}.npy")).unsqueeze(0).to("cuda")
        torch.manual_seed(svc["seed"])
        with torch.no_grad():
            audio, shift = model.infer(pt_wav=pt_wav, gt_wav=gt_wav, pt_f0=pt_f0, gt_f0=gt_f0, auto_shift=False, pitch_shift=0,
                                       n_steps=svc["n_steps"], cfg=svc["cfg"], use_fp16=False)
        y = librosa.resample(audio.squeeze().float().cpu().numpy(), orig_sr=rate, target_sr=SR)
        y = np.pad(y[:n], (0, max(0, n - len(y))))
        sf.write(work / f"{name}_vocal.wav", y, SR, subtype="FLOAT")
        print(name, f"{len(y) / SR:.2f} s, peak {20 * np.log10(np.abs(y).max() + 1e-9):.1f} dBFS, shift {shift}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prep", "lag", "warp", "convert"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--only", nargs="+", help="convert only these versions")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    work = ROOT / config["out"] / "sources"
    work.mkdir(parents=True, exist_ok=True)
    if args.step == "convert":
        convert(config, work, args.only)
    else:
        {"prep": prep, "lag": lag, "warp": warp}[args.step](config, work)


if __name__ == "__main__":
    main()
