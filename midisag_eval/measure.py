"""MIDI-SAG evaluation: measure every cover output (and its sources) against the 約定 score.

For each WAV in the stage folder and each source in the stage config:
- Mel-Band RoFormer karaoke + dereverb (SoulX-Singer preprocessing) -> vocal and accompaniment stems
- melody: RMVPE F0 of the vocal stem; for every score note in the window, the median pitch over the
  middle half of the note must be within 50 cents of the score (transposed by the config's
  "transpose"). Also reported octave-free, and the share of notes that are sung at all.
- lyrics: Paraformer on the vocal stem in pieces of at most 15 s cut at score rests, character
  error rate against the score's lyrics (--lyrics-only redoes just this on the saved stems)
- harmony: BTC (large vocabulary) on the accompaniment stem against the hand-estimated chords of
  midi_sag/yueding_ab.py, which start at the excerpt's start (score 78.0 s), moved by "transpose";
  a config "chords" file (yueding_chorus_chords.json) replaces them for the whole chorus
- the vocal's median F0, as a check on the sung register

Writes measure.json and stems/ in the stage folder. embed.py adds the WavLM-SV and MERT similarities.
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\measure.py midisag_eval\\stage1.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import editdistance
import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from check_tools import GUIDE_START, SOULX, btc_chords, chord_agreement, hanzi, score_notes  # noqa: E402

sys.path.insert(0, str(SOULX))
PREPROCESS = ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess"
FRAME_S = 480 / 24000  # RMVPE grid of SoulX-Singer's F0Extractor
# Paraformer drops whole lines from long inputs. On separated vocals of the 51 s chorus, the error
# rate was 0.70-0.86 in one pass, 0.03-0.51 in pieces of up to 27 s and 0.01-0.08 in pieces of up
# to 15 s; the dry vocal was 0.03 at 15 s. Stems are read in pieces of at most this length, cut in
# the middle of a score rest of at least REST_S (so no syllable is split), else at the quietest 50 ms.
ASR_CHUNK_S = 15.0
REST_S = 0.3


def rest_cuts(notes):
    """Midpoints of the score rests of at least REST_S seconds between sung notes."""
    return [(end + nxt) / 2 for (_, end, _), (nxt, _, _) in zip(notes, notes[1:]) if nxt - end >= REST_S]


def transcribe(asr, path, folder, cuts=()):
    """Paraformer text of a vocal stem, read in pieces of at most ASR_CHUNK_S seconds. Each piece ends
    at the last of the given cut times (score rests) that leaves it at least 3 s long, or else at the
    quietest 50 ms of its last 6 s."""
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    frame, limit, start, pieces = int(.05 * sr), int(ASR_CHUNK_S * sr), 0, []
    while len(y) - start > limit:
        options = [round(c * sr) for c in cuts if start + 3 * sr < round(c * sr) <= start + limit]
        if options:
            cut = max(options)
        else:
            lo = start + limit - 6 * sr
            energy = [float(np.mean(y[i:i + frame] ** 2)) for i in range(lo, start + limit - frame, frame // 2)]
            cut = lo + int(np.argmin(energy)) * (frame // 2) + frame // 2
        pieces.append(y[start:cut])
        start = cut
    if not pieces:  # short enough: read the file itself
        return hanzi(asr.generate(str(path))[0]["text"]), 1
    pieces.append(y[start:])
    text = ""
    for k, piece in enumerate(pieces):
        part = folder / f"asr_piece_{k}.wav"
        sf.write(part, piece, sr)
        text += hanzi(asr.generate(str(part))[0]["text"])
        part.unlink()
    return text, len(pieces)


def melody(f0, notes):
    """Share of score notes sung within 50 cents (and octave-free), and of notes sung at all."""
    right, right_any_octave, sung, cents = 0, 0, 0, []
    for start, end, pitch in notes:
        a, b = start + (end - start) / 4, end - (end - start) / 4
        frames = f0[int(a / FRAME_S):max(int(a / FRAME_S) + 1, int(b / FRAME_S))]
        voiced = frames[frames > 0]
        if len(voiced) < max(1, len(frames) // 2):
            continue
        sung += 1
        error = float(np.median(librosa.hz_to_midi(voiced))) - pitch
        folded = (error + 6) % 12 - 6
        right += abs(error) <= 0.5
        right_any_octave += abs(folded) <= 0.5
        cents.append(100 * abs(folded))
    n = len(notes)
    return dict(pitch_right=round(right / n, 3), pitch_right_any_octave=round(right_any_octave / n, 3),
                notes_sung=round(sung / n, 3), median_abs_cents_any_octave=round(float(np.median(cents)), 1) if cents else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", help="folder to measure instead of the config's (relative to final/)")
    parser.add_argument("--lyrics-only", action="store_true",
                        help="only read the lyrics again, from the stems of an earlier run, keeping everything else")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / (args.out or config["out"])
    stems = out / "stems"
    stems.mkdir(exist_ok=True)
    lo, hi = config["score_window"]
    shift = config.get("transpose", 0)
    notes = [(s - lo, min(e, hi) - lo, m + shift) for s, e, m, _ in score_notes() if lo <= s < hi]
    reference_text = hanzi("".join(lyric for s, _, _, lyric in score_notes() if lo <= s < hi))
    cuts = rest_cuts(notes)

    if args.lyrics_only:
        from funasr import AutoModel
        asr = AutoModel(model=str(PREPROCESS / "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
                        disable_update=True, device="cuda")
        report = json.loads((out / "measure.json").read_text(encoding="utf-8"))
        for name, item in report["items"].items():
            text, pieces = transcribe(asr, stems / f"{name}_vocal.wav", stems, cuts)
            item.update(lyrics=text, asr_pieces=pieces,
                        lyric_cer=round(editdistance.eval(reference_text, text) / len(reference_text), 3))
            print(name, item["lyric_cer"], flush=True)
        (out / "measure.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        return

    chord_reference = dict(offset=GUIDE_START - lo, transpose=shift)
    if config.get("chords"):  # chords for the whole chorus instead of the first-half hand estimate
        chart = json.loads((ROOT / config["chords"]).read_text(encoding="utf-8"))
        chord_reference.update(offset=chart["score_start"] - lo, guide=[tuple(c) for c in chart["chords"]],
                               guide_end=chart["score_end"] - chart["score_start"])

    items = {f"source_{name}": ROOT / path for name, path in config["sources"].items()}
    items.update({wav.stem: wav for wav in sorted(out.glob("*.wav"))})

    from funasr import AutoModel
    from preprocess.tools import F0Extractor, VocalSeparator
    separator = VocalSeparator(
        sep_model_path=str(PREPROCESS / "mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt"),
        sep_config_path=str(PREPROCESS / "mel-band-roformer-karaoke/config_karaoke_becruily.yaml"),
        der_model_path=str(PREPROCESS / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"),
        der_config_path=str(PREPROCESS / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml"),
        device="cuda", verbose=False)
    f0_extractor = F0Extractor(model_path=str(PREPROCESS / "rmvpe/rmvpe.pt"), device="cuda", verbose=False)
    asr = AutoModel(model=str(PREPROCESS / "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
                    disable_update=True, device="cuda")

    report = dict(score_window=[lo, hi], transpose=shift, score_notes=len(notes), reference_lyrics=reference_text, items={})
    for name, path in items.items():
        separated = separator.process(str(path), verbose=False)
        vocal_path, acc_path = stems / f"{name}_vocal.wav", stems / f"{name}_acc.wav"
        sf.write(vocal_path, separated.vocals_dereverbed.T, separated.sample_rate)
        sf.write(acc_path, separated.accompaniment.T, separated.sample_rate)
        f0 = f0_extractor.process(str(vocal_path), verbose=False)
        text, asr_pieces = transcribe(asr, vocal_path, stems, cuts)
        intervals, labels = btc_chords(acc_path)
        voiced = f0[f0 > 0]
        report["items"][name] = dict(
            file=str(Path(path).relative_to(ROOT)), melody=melody(f0, notes), lyrics=text, asr_pieces=asr_pieces,
            lyric_cer=round(editdistance.eval(reference_text, text) / len(reference_text), 3),
            chords_vs_hand_estimate=chord_agreement(intervals, labels, **chord_reference),
            vocal_median_note=librosa.midi_to_note(float(np.median(librosa.hz_to_midi(voiced)))) if len(voiced) else None)
        print(name, json.dumps(report["items"][name]["melody"]), report["items"][name]["lyric_cer"], flush=True)
        torch.cuda.empty_cache()
    (out / "measure.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
