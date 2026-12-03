"""Stage 3 verse lyrics with Qwen3-8B, run locally: a new verse to sing before the 約定 chorus.

SongComposer copied the chorus when it saw all of it, and wrote fillers and lines cut inside words
when it saw half (verse_lyrics.py). Here a general instruction-following model is asked, in Mandarin,
for four lines of 10-12 characters on THEME that lead into the chorus, rhyme lines 2 and 4 with the
chorus (finals i, in or ing), use none of the chorus's wording and no filler syllables, plus one outro
line of 6-8 characters. Qwen3-8B (Qwen/Qwen3-8B, Apache-2.0) runs with 4-bit NF4 weights through
bitsandbytes 0.48.2 from SongComposer's pinned dependencies, with its thinking mode off and Qwen's
sampling settings for that mode (temperature 0.7, top-p 0.8, top-k 20), one candidate per seed.
Each candidate is checked by program: four verse lines and an outro, characters per line, no chorus
line, the share of its character pairs found in the chorus, and the rhyme (pypinyin finals).
Writes outputs/midisag_eval/stage3/verse_lyrics/qwen3/round<n>/: prompt.txt and candidates.json.
Round 1 (the first prompt, 8 seeds) is kept there; prompt_for says what changed after it.
Run with ACE-Step's environment (transformers 4.57) from final/:
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe midisag_eval\\verse_lyrics_llm.py midisag_eval\\stage2c.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.append(str(ROOT / "third_party/SongComposer/deps"))  # bitsandbytes 0.48.2 and pypinyin 0.55.0, appended

import torch  # noqa: E402
from pypinyin import Style, lazy_pinyin  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

MODEL = "Qwen/Qwen3-8B"
OUT = ROOT / "outputs/midisag_eval/stage3/verse_lyrics/qwen3"
THEME = "两个人在分开之前，许下照顾彼此的承诺"
RHYMES = ("i", "in", "ing")  # finals of the chorus's line ends: 提 心 己 寂 停 明 平


def hanzi(text):
    return "".join(re.findall(r"[\u4e00-\u9fff]", text))


def prompt_for(chorus):
    # First round (8 seeds): every candidate made its fourth line 「你我约定」 (read as "lead into"
    # meaning "end with"), most left out the outro, and line lengths missed 10-12. Now the verse is
    # told to stay clear of that phrase, the output format is shown, and each line carries its own
    # character count in brackets, which the check strips.
    return ("你是华语流行歌的作词人。下面是一首男声抒情 R&B 歌曲的副歌。请为它写一段新的主歌。"
            "主歌唱完之后，紧接着就是副歌，所以主歌里不要出现「你我约定」这四个字。\n"
            "要求：\n"
            "1. 主歌共 4 句，每句 9 到 12 个汉字，不含标点。\n"
            f"2. 主题：{THEME}。第 4 句要为副歌做铺垫，但不要提前唱出副歌的内容。\n"
            "3. 不要重复或改写副歌的句子，也不要用副歌里的词组。\n"
            "4. 第 2 句和第 4 句的最后一个字押韵，韵母是 i、in 或 ing，像副歌的「提、心、停、明」。\n"
            "5. 用具体的画面和口语，适合唱；不要用「啊」「哦」「呀」之类的虚字凑字数。\n"
            "6. 主歌之后再写一句 6 到 8 个汉字的尾奏句。\n"
            "7. 每句后面用括号写出这句的汉字数，例如（11）。用简体中文，不要标点或解释。\n"
            "8. 严格照这个格式输出 5 行：\n"
            "主歌第一句（字数）\n主歌第二句（字数）\n主歌第三句（字数）\n主歌第四句（字数）\n尾奏：尾奏句（字数）\n\n"
            "副歌：\n" + "\n".join(chorus))


def check(raw, chorus):
    raw = re.sub(r"[（(][^）)]*[）)]", "", raw)  # the counts the model was asked to add
    # Round 2 copied the format's labels (主歌第一句) as lines of their own, above each lyric.
    lines = [line.strip() for line in raw.strip().splitlines()
             if hanzi(line) and not re.fullmatch(r"主歌第[一二三四1-4]句[:：]?", line.strip())]
    lines = [re.sub(r"^主歌第[一二三四1-4]句[:：]", "", line).strip() for line in lines]
    outro = [hanzi(line.split("：", 1)[-1].split(":", 1)[-1]) for line in lines if line.startswith("尾奏")]
    verse = [hanzi(line) for line in lines if not line.startswith("尾奏")]
    pairs = lambda t: {t[i:i + 2] for i in range(len(t) - 1)}  # noqa: E731
    chorus_pairs = set().union(*(pairs(t) for t in chorus))
    problems = []
    if len(verse) != 4:
        problems.append(f"{len(verse)} verse lines")
    problems += [f"{line} has {len(line)} characters" for line in verse if not 9 <= len(line) <= 12]
    problems += [f"{line} sings the chorus's 你我约定" for line in verse if "你我约定" in line]
    if len(outro) != 1 or not 6 <= len(outro[0]) <= 8 or outro[0] == "尾奏句":
        problems.append("outro missing or not 6-8 characters")
    problems += [f"{line} is a chorus line" for line in verse if line in chorus]
    finals = [lazy_pinyin(line[-1], style=Style.FINALS)[0] if line else "" for line in verse]
    rhyme = len(verse) == 4 and all(finals[i] in RHYMES for i in (1, 3))
    if not rhyme:
        problems.append(f"lines 2 and 4 end in finals {finals[1:2] + finals[3:4]}")
    borrowed = sum(len(pairs(t) & chorus_pairs) for t in verse) / max(1, sum(len(pairs(t)) for t in verse))
    return dict(verse=verse, outro=outro[0] if outro else "", line_finals=finals, rhyme=rhyme,
                borrowed_pairs=round(borrowed, 3), problems=problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--round", type=int, default=2, help="output folder round<n>; round 1 used the first prompt")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    chorus = [re.sub(r"\s", "", line) for line in config["lyrics"].splitlines() if line and not line.startswith("[")]
    out = OUT / f"round{args.round}"
    out.mkdir(parents=True, exist_ok=True)
    prompt = prompt_for(chorus)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="cuda", quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    candidates = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=.7, top_p=.8, top_k=20)
        raw = tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        candidates.append(dict(seed=seed, raw=raw, **check(raw, chorus)))
        c = candidates[-1]
        print(seed, "OK" if not c["problems"] else c["problems"], "|", " / ".join(c["verse"]), "| 尾奏:", c["outro"], flush=True)
    report = dict(model=MODEL, quantization="bitsandbytes 4-bit NF4, bfloat16 compute", thinking=False,
                  sampling=dict(temperature=.7, top_p=.8, top_k=20, max_new_tokens=200), theme=THEME,
                  peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), candidates=candidates)
    (out / "candidates.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
