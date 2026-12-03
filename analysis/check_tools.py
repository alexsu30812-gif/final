"""Check the chorus-B analysis tools (steps 1-4) on 60 s of 約定, where the answers are known.

CCMusic gives the 約定 singer and the backing as separate stems, aligned to the MusicXML score
(80 BPM, 4/4, a bar line every 3 s, a lyric on every sung note). The excerpt is score 75-135 s:
one bar before the chorus, the whole chorus and what follows. The two stems are mixed the way
ace_step/build_source.py mixes them, and every tool runs on that mix, as it would on a release:

1. Beat This! (final0, no DBN): beat and downbeat F-measure against the score grid (70 ms).
2. Mel-Band RoFormer karaoke, then dereverb (SoulX-Singer preprocessing) against Hybrid Demucs:
   SI-SDR of the vocal estimate against the singer's own stem.
3. SoulX-Singer preprocessing on the separated vocal (RMVPE, VAD, Paraformer, ROSVOT): lyric
   character error rate and note F-measure (pitch within 50 cents; onset within 50, 100 or
   150 ms) against the score. GAME runs on the same vocal for comparison. The singer does not
   follow the score exactly, so part of the onset error is the singer's, not the tool's.
4. BTC, large vocabulary, on the separated accompaniment: agreement with the hand-estimated
   chords of midi_sag/yueding_ab.py, which cover the first 26.2 s of the chorus. The song has
   no chord annotations, so this is a consistency check rather than an accuracy.

Also runs Whisper large-v2, the English lyric model, on SoulX-Singer's English prompt; Whisper
reads audio files through ffmpeg, which is in third_party/ffmpeg.
Writes outputs/analysis_check/check.json and the intermediate audio.

Run from final/ with the analysis environment:  .venv-prep\\Scripts\\python.exe analysis\\check_tools.py
"""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import editdistance
import librosa
import mir_eval
import numpy as np
import pyloudnorm
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "third_party/torch"))
os.environ["PATH"] = f"{ROOT / 'third_party/ffmpeg/bin'}{os.pathsep}{os.environ['PATH']}"  # Whisper reads files through ffmpeg
DATA = ROOT / "third_party/yueding"
MIDI_SAG = ROOT / "third_party/MIDI-SAG"
SOULX = MIDI_SAG / "SoulX-Singer"
GAME = MIDI_SAG / "GAME"
BTC = ROOT / "third_party/BTC-ISMIR19"
OUT = ROOT / "outputs/analysis_check"
VOCAL_OFFSET, BACKING_OFFSET = -29.54, -0.46  # file time minus score time (midi_sag/yueding_ab.py)
WINDOW = (75.0, 135.0)                         # score seconds; 75 s is the bar line before the chorus
SR = 44100
BEAT, BAR = 0.75, 3.0
GUIDE_START = 78.0                             # score time of the hand-estimated chords
GUIDE = [(0, "B:maj"), (3, "E:maj"), (4.5, "B:maj/3"), (6, "C#:min7"), (9, "A:maj"), (10.5, "F#:min7"),
         (12, "B:sus4"), (13.5, "B:maj"), (15, "G#:min7"), (16.5, "C#:min7"), (18, "G#:min7"),
         (19.5, "C#:min7"), (21, "F#:min7"), (24, "B:7")]
GUIDE_END = 26.2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from yueding_score import score_notes  # noqa: E402  (also importable without this module's dependencies)


def read_span(path, start, seconds):
    with sf.SoundFile(path) as f:
        f.seek(round(start * f.samplerate))
        x = f.read(round(seconds * f.samplerate), dtype="float32", always_2d=True)
        rate = f.samplerate
    x = np.repeat(x[:, :1], 2, axis=1) if x.shape[1] == 1 else x[:, :2]
    return librosa.resample(x.T, orig_sr=rate, target_sr=SR).T


def build_mix():
    lo, hi = WINDOW
    meter = pyloudnorm.Meter(SR)
    vocal = read_span(DATA / "source_vocal.wav", lo + VOCAL_OFFSET, hi - lo)
    backing = read_span(DATA / "source_backing.wav", lo + BACKING_OFFSET, hi - lo)
    n = min(len(vocal), len(backing))
    vocal = vocal[:n] * 10 ** ((-18 - meter.integrated_loudness(vocal[:n])) / 20)
    backing = backing[:n] * 10 ** ((-21 - meter.integrated_loudness(backing[:n])) / 20)
    master = min(1.0, 10 ** (-2 / 20) / np.abs(vocal + backing).max())
    sf.write(OUT / "mix.wav", master * (vocal + backing), SR, subtype="FLOAT")
    sf.write(OUT / "true_vocal.wav", master * vocal, SR, subtype="FLOAT")
    return (master * vocal).mean(axis=1)


def si_sdr(reference, estimate):
    n = min(len(reference), len(estimate))
    r, e = reference[:n] - reference[:n].mean(), estimate[:n] - estimate[:n].mean()
    target = np.dot(e, r) / np.dot(r, r) * r
    return round(float(10 * np.log10(np.sum(target ** 2) / np.sum((e - target) ** 2))), 2)


def hdemucs_vocal(path):
    model = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model().cuda().eval()
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.T).cuda()
    mean, std = x.mean(), x.std()
    with torch.inference_mode():
        stems = model(((x - mean) / std).unsqueeze(0))[0]
    vocal = (stems[model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return vocal


def note_scores(ref, est):
    """Note F-measure (pitch within 50 cents, offsets ignored) at three onset tolerances, the
    pitch heard at the middle of each score note, and the median onset offset from the score.
    The reference is the score, so the singer's own departures from it count as errors too."""
    if not est:
        return dict(notes=0)
    ref_i = np.array([[s, e] for s, e, _ in ref])
    est_i = np.array([[s, max(e, s + 1e-3)] for s, e, _ in est])
    ref_hz, est_hz = librosa.midi_to_hz(np.array([m for *_, m in ref])), librosa.midi_to_hz(np.array([m for *_, m in est]))
    out = dict(notes=len(est))
    for tolerance in (0.05, 0.10, 0.15):
        _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_i, ref_hz, est_i, est_hz, onset_tolerance=tolerance, pitch_tolerance=50.0, offset_ratio=None)
        out[f"f1_onset_{round(tolerance * 1000)}ms"] = round(f, 3)
    middles = [[p for a, b, p in est if a <= (s + e) / 2 < b] for s, e, _ in ref]
    out["pitch_right_at_score_note_middles"] = round(float(np.mean([bool(c) and c[0] == m for c, (_, _, m) in zip(middles, ref)])), 3)
    onsets = np.array([s for s, _, _ in est])
    nearest = [onsets[np.argmin(np.abs(onsets - s))] - s for s, _, _ in ref]
    out["median_onset_vs_score_ms"] = round(1000 * float(np.median([d for d in nearest if abs(d) < 0.2])))
    return out


def hanzi(text):
    return "".join(ch for ch in text if "一" <= ch <= "鿿")  # drops the score's "-" melisma marks


def metadata_notes(path):
    """Notes and lyric characters from SoulX-Singer metadata, in seconds of the vocal file."""
    notes, chars = [], []
    for item in json.loads(Path(path).read_text(encoding="utf-8")):
        t = item["time"][0] / 1000
        for word, dur, pitch, kind in zip(item["text"].split(), map(float, item["duration"].split()),
                                          map(int, item["note_pitch"].split()), map(int, item["note_type"].split())):
            if pitch > 0:
                notes.append((t, t + dur, pitch))
            if not word.startswith("<") and kind != 3:
                chars.append(word)
            t += dur
    return notes, "".join(chars)


def game_notes(vocal_path):
    out = OUT / "game"
    out.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "infer.py", "extract", str(vocal_path), "-m", str(GAME / "GAME-1.0-medium/model.pt"),
                    "-l", "zh", "--output-formats", "csv", "--pitch-format", "number", "--output-dir", str(out)],
                   cwd=GAME, check=True, env={**os.environ, "PYTHONUTF8": "1"})
    table = next(out.glob("*.csv"))
    with open(table, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def btc_chords(audio_path):
    """BTC large-vocabulary chords as (intervals, labels), following BTC-ISMIR19/test.py."""
    cwd = os.getcwd()
    sys.path.insert(0, str(BTC))
    os.chdir(BTC)
    # BTC (2019) uses np.float / np.int / np.bool, which NumPy removed; alias them while it runs.
    aliases = {name: alias for name, alias in (("float", float), ("int", int), ("bool", bool)) if name not in np.__dict__}
    for name, alias in aliases.items():
        setattr(np, name, alias)
    try:
        import yaml
        from btc_model import BTC_model
        from utils.hparams import HParams
        from utils.mir_eval_modules import audio_file_to_features, idx2voca_chord
        with open("run_config.yaml", encoding="utf-8") as f:
            config = HParams(**yaml.safe_load(f))  # HParams.load calls yaml.load without a Loader, which PyYAML 6 rejects
        config.feature["large_voca"] = True
        config.model["num_chords"] = 170
        checkpoint = torch.load("test/btc_model_large_voca.pt", map_location="cuda", weights_only=False)
        model = BTC_model(config=config.model).cuda().eval()
        model.load_state_dict(checkpoint["model"])
        feature, frame_s, _ = audio_file_to_features(str(audio_path), config)
        feature = (feature.T - checkpoint["mean"]) / checkpoint["std"]
        steps = config.model["timestep"]
        pad = steps - feature.shape[0] % steps
        x = torch.tensor(np.pad(feature, ((0, pad), (0, 0))), dtype=torch.float32).unsqueeze(0).cuda()
        labels = []
        with torch.no_grad():
            for t in range(x.shape[1] // steps):
                hidden, _ = model.self_attn_layers(x[:, steps * t:steps * (t + 1)])
                prediction, _ = model.output_layer(hidden)
                labels += prediction.squeeze().tolist()
        labels = labels[:feature.shape[0]]
        names = idx2voca_chord()
        intervals, chords, start = [], [], 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[start]:
                intervals.append([start * frame_s, i * frame_s])
                chords.append(names[labels[start]])
                start = i
        del model
        torch.cuda.empty_cache()
        return np.array(intervals), chords
    finally:
        for name in aliases:
            delattr(np, name)
        os.chdir(cwd)
        sys.path.remove(str(BTC))


def chord_agreement(est_intervals, est_labels, offset=GUIDE_START - WINDOW[0], transpose=0, guide=None, guide_end=None):
    """Agreement with the hand-estimated chords; offset is where they start in the audio (s),
    transpose moves their roots (semitones) for transposed audio. guide/guide_end replace the
    first-half GUIDE, e.g. with midisag_eval/yueding_chorus_chords.json for the whole chorus."""
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    guide, guide_end = (guide, guide_end) if guide else (GUIDE, GUIDE_END)
    ref_intervals = np.array([[offset + s, offset + e] for (s, _), e in zip(guide, [g[0] for g in guide[1:]] + [guide_end])])
    ref_labels = [names[(names.index(label.split(":")[0]) + transpose) % 12] + ":" + label.split(":", 1)[1] for _, label in guide]
    est_intervals, est_labels = mir_eval.util.adjust_intervals(
        est_intervals, est_labels, ref_intervals.min(), ref_intervals.max(), mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)
    intervals, ref, est = mir_eval.util.merge_labeled_intervals(ref_intervals, ref_labels, est_intervals, est_labels)
    durations = mir_eval.util.intervals_to_durations(intervals)
    return dict(root=round(float(mir_eval.chord.weighted_accuracy(mir_eval.chord.root(ref, est), durations)), 3),
                majmin=round(float(mir_eval.chord.weighted_accuracy(mir_eval.chord.majmin(ref, est), durations)), 3),
                sevenths=round(float(mir_eval.chord.weighted_accuracy(mir_eval.chord.sevenths(ref, est), durations)), 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report, timing = {}, {}
    lo, hi = WINDOW
    ref_notes = [(s - lo, e - lo, m) for s, e, m, _ in score_notes() if lo <= s < hi]
    ref_text = hanzi("".join(lyric for s, _, _, lyric in score_notes() if lo <= s < hi))
    true_vocal = build_mix()
    mix = OUT / "mix.wav"

    # 1. Beats and downbeats
    t = time.monotonic()
    from beat_this.inference import File2Beats
    beats, downbeats = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)(str(mix))
    timing["beat_this_s"] = round(time.monotonic() - t, 1)
    grid = np.arange(0, hi - lo, BEAT)
    report["1_beats"] = dict(
        tempo_bpm=round(60 / float(np.median(np.diff(beats))), 1), true_tempo_bpm=80,
        beat_f=round(float(mir_eval.beat.f_measure(grid, beats)), 3),
        downbeat_f=round(float(mir_eval.beat.f_measure(grid[::4], downbeats)), 3))
    torch.cuda.empty_cache()

    # 2. Separation: RoFormer (karaoke + dereverb) and Hybrid Demucs against the singer's stem
    sys.path.insert(0, str(SOULX))
    from preprocess.pipeline import PreprocessPipeline
    t = time.monotonic()
    pipeline = PreprocessPipeline(device="cuda", language="Mandarin", save_dir=str(OUT / "soulx"), vocal_sep=True)
    timing["soulx_load_s"] = round(time.monotonic() - t, 1)
    t = time.monotonic()
    separated = pipeline.vocal_separator.process(str(mix))
    timing["roformer_s"] = round(time.monotonic() - t, 1)
    sf.write(OUT / "roformer_vocal.wav", separated.vocals.T, separated.sample_rate)
    sf.write(OUT / "roformer_vocal_dereverb.wav", separated.vocals_dereverbed.T, separated.sample_rate)
    sf.write(OUT / "roformer_accompaniment.wav", separated.accompaniment.T, separated.sample_rate)
    t = time.monotonic()
    demucs = hdemucs_vocal(mix)
    timing["hdemucs_s"] = round(time.monotonic() - t, 1)
    sf.write(OUT / "hdemucs_vocal.wav", demucs, SR)
    report["2_separation_si_sdr_db"] = dict(
        hybrid_demucs=si_sdr(true_vocal, demucs),
        roformer_karaoke=si_sdr(true_vocal, separated.vocals.mean(0)),
        roformer_karaoke_dereverb=si_sdr(true_vocal, separated.vocals_dereverbed.mean(0)),
        # the CCMusic vocal is dry, so dereverb should change little here
        dereverb_output_vs_input=si_sdr(separated.vocals.mean(0), separated.vocals_dereverbed.mean(0)))

    # 3. Lyrics and notes from the separated vocal
    t = time.monotonic()
    pipeline.run(audio_path=str(OUT / "roformer_vocal_dereverb.wav"), vocal_sep=False, language="Mandarin")
    timing["soulx_transcription_s"] = round(time.monotonic() - t, 1)
    del pipeline, separated
    torch.cuda.empty_cache()
    soulx_notes, soulx_text = metadata_notes(OUT / "soulx/metadata.json")
    t = time.monotonic()
    rows = game_notes(OUT / "roformer_vocal_dereverb.wav")
    timing["game_s"] = round(time.monotonic() - t, 1)
    keys = list(rows[0]) if rows else []
    game = [(float(r[keys[0]]), float(r[keys[1]]), round(float(r[keys[2]]))) for r in rows if r[keys[2]] not in ("", "rest")] if rows else []
    report["3_transcription"] = dict(
        score_notes=len(ref_notes), lyric_chars=len(ref_text),
        lyrics_reference=ref_text, lyrics_paraformer=hanzi(soulx_text),
        lyric_cer=round(editdistance.eval(ref_text, hanzi(soulx_text)) / max(1, len(ref_text)), 3),
        rosvot=note_scores(ref_notes, soulx_notes), game=note_scores(ref_notes, game), game_csv_columns=keys)

    # 4. Chords from the separated accompaniment
    t = time.monotonic()
    intervals, labels = btc_chords(OUT / "roformer_accompaniment.wav")
    timing["btc_s"] = round(time.monotonic() - t, 1)
    with open(OUT / "btc_chords.lab", "w", encoding="utf-8") as f:
        f.writelines(f"{s:.3f} {e:.3f} {c}\n" for (s, e), c in zip(intervals, labels))
    report["4_chords_vs_hand_estimate"] = chord_agreement(intervals, labels)

    # English lyrics model used by the same preprocessing
    import whisper
    t = time.monotonic()
    model = whisper.load_model("large-v2", device="cuda")
    english = model.transcribe(str(SOULX / "example/audio/en_prompt.mp3"), language="en")["text"].strip()
    timing["whisper_s"] = round(time.monotonic() - t, 1)
    report["whisper_large_v2_on_en_prompt"] = english
    del model

    report["timing"] = timing
    report["peak_cuda_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    (OUT / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
