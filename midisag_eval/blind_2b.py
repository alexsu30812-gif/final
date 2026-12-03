"""Stage 2b blind listening set: the covered chorus over each backing, under letters in random order.

Takes the cover of every source with cover seed 42 (R+C, M42+C, M43+C, M44+C, S+C), matches them
to -18 LUFS (ITU BS.1770, so loudness does not sway the ratings), encodes MP3 with the project's
ffmpeg and names them by letter in an order shuffled with a fixed seed. Writes, in
outputs/midisag_eval/stage2b/blind/: the clips, 說明.txt, rating_sheet.csv (four 1-5 ratings per
clip), pairs_sheet.csv (every pair of clips, forced choice) and key.json, which says which letter
is which and should stay closed until the ratings are in.
With --sources it does the same for the sources before the cover (R, M42, M43, M44, S), in
blind_sources/ with its own shuffle, to hear whether the backings differ before ACE-Step re-renders them.
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\blind_2b.py midisag_eval\\stage2b.json [--sources]
"""
import argparse
import csv
import itertools
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as af

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
TARGET_LUFS = -18.0
COVER_SEED = 42
# The ratings and forced choices of the evaluation design (README): style, naturalness, whether the
# chorus is still recognizable, audio quality; then every pair of clips. The first listener attended
# to the vocal, which is the same in all clips, so the instructions point at the accompaniment.
QUESTIONS = ["伴奏的編曲像周杰倫的抒情 R&B（1-5）", "整體自然度（1-5）", "副歌還認得出來（1-5）", "音質（1-5）", "備註"]
PAIR_QUESTION = "哪一個的伴奏比較像周杰倫的抒情 R&B（填字母）"
INSTRUCTIONS = """盲聽說明

1. 這幾個片段的人聲都一樣，差別在伴奏。請專心聽伴奏和編曲：用了哪些樂器、節奏、和聲、整體製作。
2. 先在 rating_sheet.csv 替每個片段評分，1 分最低、5 分最高，可以重複聽。
3. 再填 pairs_sheet.csv：每一列是兩個片段，填伴奏比較像周杰倫抒情 R&B 的那一個。
4. 全部填完之前，不要打開 key.json，也不要和其他人討論。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--sources", action="store_true", help="the sources before the cover instead of the covers")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / config["out"]
    blind = out / ("blind_sources" if args.sources else "blind")
    blind.mkdir(exist_ok=True)
    noise = config["cover_noise_strengths"][0]
    shift = float(config.get("shift", 3.0))
    tag = "" if shift == 3.0 else f"_shift{shift:g}"
    names = list(config["sources"])
    shuffle_seed = 2027 if args.sources else 2026
    random.Random(shuffle_seed).shuffle(names)
    key = {}
    for letter, name in zip("ABCDEFGH", names):
        wav = (ROOT / config["sources"][name] if args.sources
               else out / f"{name}_cs100_noise{round(noise * 100):03d}{tag}_seed{COVER_SEED}.wav")
        x, rate = sf.read(wav, dtype="float32", always_2d=True)
        lufs = float(af.loudness(torch.from_numpy(np.ascontiguousarray(x.T)), rate))
        y = x * 10 ** ((TARGET_LUFS - lufs) / 20)
        peak = float(np.abs(y).max())
        if peak > 10 ** (-1 / 20):
            raise SystemExit(f"{wav.name} would clip at {TARGET_LUFS} LUFS (peak {peak:.2f}); lower TARGET_LUFS")
        tmp = blind / f"{letter}.wav"
        sf.write(tmp, y, rate, subtype="PCM_24")
        subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(tmp), "-codec:a", "libmp3lame", "-q:a", "2",
                        str(blind / f"{letter}.mp3")], check=True)
        tmp.unlink()
        key[letter] = dict(condition=name if args.sources else f"{name}+C", source=config["sources"][name],
                           file=str(wav.relative_to(ROOT)), original_lufs=round(lufs, 2))
    (blind / "key.json").write_text(json.dumps(dict(note="Open only after all ratings are in.", target_lufs=TARGET_LUFS,
                                                    shuffle_seed=shuffle_seed, clips=key), ensure_ascii=False, indent=2), encoding="utf-8")
    letters = sorted(key)
    with open(blind / "rating_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["評分者", "片段"] + QUESTIONS)
        for letter in letters:
            writer.writerow(["", letter] + [""] * len(QUESTIONS))
    pairs = [list(p) for p in itertools.combinations(letters, 2)]
    rng = random.Random(shuffle_seed + 1)
    rng.shuffle(pairs)
    for pair in pairs:
        rng.shuffle(pair)
    with open(blind / "pairs_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["評分者", "配對", PAIR_QUESTION])
        for a, b in pairs:
            writer.writerow(["", f"{a} 對 {b}", ""])
    (blind / "說明.txt").write_text(INSTRUCTIONS, encoding="utf-8-sig")
    print(f"{len(key)} clips and {len(pairs)} pairs in {blind}")


if __name__ == "__main__":
    main()
