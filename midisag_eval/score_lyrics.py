"""Which repaint candidates sing the words they should: Paraformer on a stretch of each, error rate against the text.

stage3.py (ACE-Step's environment) calls this with the analysis environment's Python for every repaint
pass: the first run's outros mostly sang the chorus's last line again (计较功比不公平) and its verses
mostly skipped the first line, while the candidate choice looked only at vocal level. The stretch is
read in pieces of at most 12 s (Paraformer drops lines from long inputs, measure.py) straight from the
mix. Prints a JSON list of {"text", "cer"} in the order of the files.
  .venv-prep\\Scripts\\python.exe midisag_eval\\score_lyrics.py --start 0 --end 24 --text 路灯下... a.wav b.wav
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import editdistance
import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from check_tools import hanzi  # noqa: E402

PIECE_S = 12.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("wavs", type=Path, nargs="+")
    args = parser.parse_args()
    from funasr import AutoModel
    asr = AutoModel(model=str(ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess/"
                              "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
                    disable_update=True, device="cuda")
    reference = hanzi(args.text)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        piece = Path(tmp) / "piece.wav"
        for wav in args.wavs:
            y, sr = librosa.load(str(wav), sr=16000, mono=True, offset=args.start, duration=args.end - args.start)
            text = ""
            for k in range(0, len(y), int(PIECE_S * sr)):
                sf.write(piece, y[k:k + int(PIECE_S * sr)], sr)
                text += hanzi(asr.generate(str(piece))[0]["text"])
            results.append(dict(text=text, cer=round(editdistance.eval(reference, text) / len(reference), 3)))
    print("SCORES " + json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
