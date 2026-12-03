"""Pick singer A's SoulX-Singer voice prompt among the phrases profile_a.py transcribed.

SoulX-Singer aligns the prompt audio with its metadata (lyrics, notes, F0), so the prompt
should be a phrase whose automatic lyrics are right. Jay Chou's diction defeats ASR often,
so every phrase of 5-13 s is transcribed again with Whisper large-v2 and compared with
Paraformer's text (both in simplified characters); the phrase where the two agree best is
picked. Writes outputs/midisag_eval/singer_a/prompt/prompt.wav and prompt.json (time from 0),
plus prompt_candidates.json.
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\pick_prompt_a.py
"""
import json
import sys
from pathlib import Path

import editdistance
import librosa
import soundfile as sf
import whisper
from opencc import OpenCC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "midi_sag"))
from check_tools import hanzi  # noqa: E402
from soulx_melody import span  # noqa: E402

OUT = ROOT / "outputs/midisag_eval/singer_a"


def main():
    model = whisper.load_model("large-v2", device="cuda")
    to_simplified = OpenCC("t2s")
    candidates = []
    for metadata in sorted((OUT / "soulx").glob("*/metadata.json")):
        song = metadata.parent.name
        vocal, rate = librosa.load(str(metadata.parent / "vocal.wav"), sr=16000, mono=True)
        for item in json.loads(metadata.read_text(encoding="utf-8")):
            start, end = span(item["time"])
            if not 5 <= end - start <= 13:
                continue
            paraformer = hanzi("".join(item["text"].split()).replace("<SP>", ""))
            # merged melisma tokens repeat a character; Whisper writes each once
            paraformer = "".join(c for k, c in enumerate(paraformer) if k == 0 or c != paraformer[k - 1])
            heard = model.transcribe(vocal[int(start * rate):int(end * rate)], language="zh", fp16=True,
                                     condition_on_previous_text=False)["text"]
            heard = hanzi(to_simplified.convert(heard))
            cer = editdistance.eval(paraformer, heard) / max(1, len(paraformer))
            candidates.append(dict(song=song, time=item["time"], seconds=round(end - start, 2),
                                   characters=len(paraformer), asr_disagreement=round(cer, 3), item=item))
            print(song, item["time"], round(end - start, 1), "s", len(paraformer), "chars, disagreement", round(cer, 3), flush=True)
    best = min(candidates, key=lambda c: (c["asr_disagreement"], -c["characters"]))
    prompt_dir = OUT / "prompt"
    prompt_dir.mkdir(exist_ok=True)
    start, end = span(best["item"]["time"])
    audio, rate = sf.read(OUT / "soulx" / best["song"] / "vocal.wav", dtype="float32")
    sf.write(prompt_dir / "prompt.wav", audio[round(start * rate):round(end * rate)], rate)
    item = dict(best["item"], time=[0, round((end - start) * 1000)])
    (prompt_dir / "prompt.json").write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
    (OUT / "prompt_candidates.json").write_text(json.dumps(
        dict(picked=dict(song=best["song"], time=best["time"], asr_disagreement=best["asr_disagreement"]),
             candidates=[{k: v for k, v in c.items() if k != "item"} for c in candidates]),
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("picked", best["song"], best["time"], best["asr_disagreement"])


if __name__ == "__main__":
    main()
