"""Singer A profile measurements from the previews in third_party/singer_a (fetch_singer_a.py).

For each preview:
- Mel-Band RoFormer karaoke + dereverb (SoulX-Singer preprocessing): lead vocal and accompaniment
- RMVPE F0 of the lead vocal: A's sung range (5th, 50th and 95th percentile of voiced frames)
- Beat This! on the mix: tempo
- SoulX-Singer transcription of the vocal (Paraformer lyrics, ROSVOT notes, F0) cut into phrases of
  at most 12 s, the candidates for the SoulX-Singer voice prompt

Then compares A's range with the 約定 chorus (score 78.0-129.0 s, duration-weighted) and proposes the
transposition that puts the chorus's median pitch on A's. Writes
outputs/midisag_eval/singer_a/profile_measure.json, stems/ and soulx/<song>/metadata.json.
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\profile_a.py
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from check_tools import SOULX, score_notes  # noqa: E402

sys.path.insert(0, str(SOULX))
A_DIR = ROOT / "third_party/singer_a"
OUT = ROOT / "outputs/midisag_eval/singer_a"
PREPROCESS = ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess"
CHORUS = (78.0, 129.0)


def note_name(midi):
    return librosa.midi_to_note(float(midi), unicode=False)


def main():
    from beat_this.inference import File2Beats
    from preprocess.pipeline import PreprocessPipeline
    from preprocess.tools import F0Extractor

    sources = json.loads((A_DIR / "sources.json").read_text(encoding="utf-8"))["songs"]
    stems = OUT / "stems"
    stems.mkdir(parents=True, exist_ok=True)
    pipeline = PreprocessPipeline(device="cuda", language="Mandarin", save_dir=str(OUT / "soulx"), vocal_sep=True)
    f0_extractor = F0Extractor(model_path=str(PREPROCESS / "rmvpe/rmvpe.pt"), device="cuda", verbose=False)
    beats = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)

    songs, pooled = {}, []
    for key, song in sources.items():
        mix = A_DIR / song["wav"]
        separated = pipeline.vocal_separator.process(str(mix))
        vocal, acc = stems / f"{key}_vocal.wav", stems / f"{key}_acc.wav"
        sf.write(vocal, separated.vocals_dereverbed.T, separated.sample_rate)
        sf.write(acc, separated.accompaniment.T, separated.sample_rate)
        f0 = f0_extractor.process(str(vocal), verbose=False)
        midi = librosa.hz_to_midi(f0[f0 > 0])
        pooled.append(midi)
        beat_times, downbeat_times = beats(str(mix))
        bpm = 60 / float(np.median(np.diff(beat_times)))
        pipeline.save_dir = str(OUT / "soulx" / key)
        pipeline.run(audio_path=str(vocal), vocal_sep=False, max_merge_duration=12000, language="Mandarin")
        phrases = json.loads((OUT / "soulx" / key / "metadata.json").read_text(encoding="utf-8"))
        p5, p50, p95 = np.percentile(midi, [5, 50, 95])
        songs[key] = dict(title=song["title"], voiced_s=round(len(midi) * 480 / 24000, 1),
                          range_p5_p50_p95=[note_name(p5), note_name(p50), note_name(p95)],
                          range_midi=[round(float(p5), 1), round(float(p50), 1), round(float(p95), 1)],
                          beat_this_bpm=round(bpm, 1), downbeats=len(downbeat_times),
                          phrases=[dict(time=p["time"], text="".join(t for t in p["text"].split() if t != "<SP>"))
                                   for p in phrases])
        print(key, song["title"], songs[key]["range_p5_p50_p95"], songs[key]["beat_this_bpm"], flush=True)
        torch.cuda.empty_cache()

    pooled = np.concatenate(pooled)
    a5, a50, a95 = np.percentile(pooled, [5, 50, 95])
    notes = [(s, min(e, CHORUS[1]), m) for s, e, m, _ in score_notes() if CHORUS[0] <= s < CHORUS[1]]
    weights = np.array([e - s for s, e, _ in notes])
    pitches = np.array([m for _, _, m in notes], dtype=float)
    order = np.argsort(pitches)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    b50 = float(pitches[order][np.searchsorted(cumulative, .5)])
    shift = int(np.clip(round(a50 - b50), -12, 0))
    report = dict(
        songs=songs,
        a_range_pooled=dict(p5=note_name(a5), p50=note_name(a50), p95=note_name(a95),
                            midi=[round(float(a5), 1), round(float(a50), 1), round(float(a95), 1)]),
        b_chorus=dict(score_window=list(CHORUS), lowest=note_name(pitches.min()), highest=note_name(pitches.max()),
                      median_duration_weighted=note_name(b50)),
        proposed_transpose=shift,
        b_chorus_after_transpose=dict(lowest=note_name(pitches.min() + shift), highest=note_name(pitches.max() + shift),
                                      median=note_name(b50 + shift)))
    (OUT / "profile_measure.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "songs"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
