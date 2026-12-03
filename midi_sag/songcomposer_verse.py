"""Continue the annotated chorus, then export its new Mandarin verse for SoulX-Singer."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL_HOME = ROOT / "third_party/SongComposer"
EXAMPLES = ROOT / "third_party/MIDI-SAG/example_input"
OUTPUT = ROOT / "outputs/songcomposer_verse"
sys.path.insert(0, str(MODEL_HOME / "deps"))
os.environ.setdefault("HF_HOME", str(MODEL_HOME / "hf"))
os.environ.setdefault("HF_MODULES_CACHE", str(MODEL_HOME / "modules"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mido

KEYS = "C C# D D# E F F# G G# A A# B".split()
ORDINALS = ("first", "second", "third", "fourth")
TEMPO = 130
BAR = 4 * 60 / TEMPO
BIN_LOW, BIN_HIGH = math.log(.7), math.log(7)
NOTE_GROUP = re.compile(
    r"([\u3400-\u9fff])\s*[,，]\s*((?:<[A-G]#?-?\d+>\s*)+)[,，]\s*"
    r"((?:<\d+>\s*)+)[,，]\s*<(\d+)>"
)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def bin_id(seconds):
    return round((math.log1p(max(-.3, min(seconds, 6))) - BIN_LOW) * 511 / (BIN_HIGH - BIN_LOW))


def seconds(bin_number):
    if int(bin_number) == 79:
        return 0.
    return math.expm1(BIN_LOW + int(bin_number) * (BIN_HIGH - BIN_LOW) / 511)


def chorus_prompt():
    # Only three complete phrases within the fixed, eight-bar excerpt enter the prompt.
    source = next(p for p in EXAMPLES.glob("*130*.json") if "sliced" not in p.name)
    boundaries = [74.46, 78.18, 82.3, 86.30]
    lines = [[], [], []]
    for row in json.loads(source.read_text("utf-8")):
        onset = row["time"][0] / 1000
        for char, duration, pitch, kind in zip(*(row[k].split() for k in ("text", "duration", "note_pitch", "note_type"))):
            duration, pitch = float(duration), int(pitch)
            for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
                if a <= onset < b and pitch and kind != "1" and len(char) == 1:
                    lines[i].append((char, onset, duration, pitch, kind))
            onset += duration
    encoded = []
    for i, line in enumerate(lines):
        words = []
        for j, (char, onset, duration, pitch, kind) in enumerate(line):
            if kind != "3" or not words:
                words.append([char, [], [], 0.])
            words[-1][1].append(f"<{KEYS[pitch % 12]}{pitch // 12 - 1}>")
            words[-1][2].append(f"<{bin_id(duration)}>")
            words[-1][3] = max(0, line[j + 1][1] - (onset + duration)) if j + 1 < len(line) else 0
        tuples = [f"{c},{' '.join(p)},{''.join(d)},<{bin_id(gap)}>" for c, p, d, gap in words]
        encoded.append(f"The {ORDINALS[i]} line:" + "|".join(tuples))
    return ("Continue the existing song script by adding 4 additional lines of a new Mandarin verse. "
            "Write original lyrics about two people walking home after the rain. "
            "<bop> Total 3 lines.\n" + "\n".join(encoded) + "\n<eop>")


def generate(prompt, seed, directory):
    import torch
    from accelerate import init_empty_weights
    import bitsandbytes as bnb
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from accelerate.utils import set_module_tensor_to_device

    # SentencePiece's Windows file API needs an ASCII path; the project root can contain Chinese.
    model_path = Path(os.path.relpath(MODEL_HOME / "model"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    with init_empty_weights():
        model = AutoModel.from_config(config, trust_remote_code=True)
    # In the official implementation, PLoRA's low-rank residual is multiplied by zero
    # for a purely textual score. Keep the base projection, quantized to fit local VRAM.
    class TextProjection(bnb.nn.Linear4bit):
        def forward(self, x, im_mask=None):
            return super().forward(x)

    ignored = set()
    quantized = set()
    for name, layer in list(model.named_modules()):
        if type(layer).__name__ == "PLoRA":
            projection = TextProjection(layer.in_features, layer.out_features, bias=False,
                                        compute_dtype=torch.float16, quant_type="nf4", device="meta")
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, projection)
            quantized.add(name + ".weight")
            ignored.update({name + ".Plora_A.weight", name + ".Plora_B.weight"})
    keys_loaded = set()
    for shard in sorted(model_path.glob("pytorch_model-*.bin")):
        print("Loading", shard.name, flush=True)
        weights = torch.load(shard, map_location="cpu", weights_only=True, mmap=True)
        for key, weight in weights.items():
            if key in ignored:
                continue
            if key in quantized:
                layer = model.get_submodule(key[:-7])
                layer.weight = bnb.nn.Params4bit(weight, requires_grad=False, quant_type="nf4",
                                                 compress_statistics=True, module=layer).to("cuda")
            else:
                set_module_tensor_to_device(model, key, "cuda", value=weight, dtype=torch.float16)
            keys_loaded.add(key)
        del weights
    missing = set(dict(model.named_parameters())) - keys_loaded
    if missing:
        raise RuntimeError(f"Missing model weights: {missing}")
    for layer in model.modules():
        for name, buffer in layer.named_buffers(recurse=False):
            if buffer.device.type != "cuda":
                setattr(layer, name, buffer.to("cuda"))
    model.eval()
    inputs = tokenizer(f"[UNUSED_TOKEN_146]user\n{prompt}[UNUSED_TOKEN_145]\n", return_tensors="pt")
    outputs = []
    for i in range(3):
        torch.manual_seed(seed+i)
        with torch.inference_mode():
            generated = model.generate(inputs.input_ids.cuda(), attention_mask=inputs.attention_mask.cuda(),
                                       do_sample=True, top_k=50, top_p=.8, temperature=.9,
                                       repetition_penalty=1.005, use_cache=True, max_new_tokens=750,
                                       eos_token_id=[2, tokenizer.convert_tokens_to_ids("[UNUSED_TOKEN_145]")],
                                       pad_token_id=2)
        raw = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:].tolist(), skip_special_tokens=False)
        (directory / f"candidate_{i+1}.txt").write_text(raw, encoding="utf-8")
        outputs.append(raw)
        print("Candidate", i+1, "generated", flush=True)
    return outputs


def parse(raw):
    groups = re.split(r"(?:The\s+)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+line\s*[:：]", raw, flags=re.I)
    phrases = []
    for group in groups:
        notes = []
        for char, pitches, duration_bins, gap in NOTE_GROUP.findall(group):
            names = re.findall(r"<([A-G]#?)(-?\d+)>", pitches)
            durations = [seconds(d) for d in re.findall(r"<(\d+)>", duration_bins)]
            if len(names) != len(durations) or min(durations) <= 0:
                continue
            for n, ((name, octv), duration) in enumerate(zip(names, durations)):
                notes.append((char, 12*(int(octv)+1)+KEYS.index(name), duration, 3 if n else 2))
            silence = seconds(gap)
            if silence >= .04:
                notes.append(("<SP>", 0, silence, 1))
        if notes:
            phrases.append(notes)
    return phrases


def write_score(phrases, directory):
    from pypinyin import lazy_pinyin, Style
    phones = set(json.loads((ROOT / "third_party/MIDI-SAG/SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json").read_text("utf-8")))
    rows, csv_notes = [], []
    for index, notes in enumerate(phrases):
        words = [s for s, p, d, k in notes if k == 2]
        pronunciations = iter(lazy_pinyin("".join(words), style=Style.TONE3, neutral_tone_with_five=True))
        normalized = list(notes)
        while normalized and normalized[-1][3] == 1:
            normalized.pop()
        # Each lyric line has a two-bar slot. Leave an audible breath between lines.
        scale = (2*BAR - .26) / sum(n[2] for n in normalized)
        start = 2 * BAR * index
        events = []
        for char, pitch, duration, kind in normalized:
            if kind == 2:
                phone = "zh_" + next(pronunciations)
                if phone not in phones:
                    raise ValueError(f"Unknown SoulX pronunciation for {char}: {phone}")
            events.append((char, pitch, duration*scale, kind, "<SP>" if kind==1 else phone))
        events.append(("<SP>", 0, .26, 1, "<SP>"))
        cursor = start
        for char, pitch, duration, kind, _ in events:
            if pitch:
                csv_notes.append((cursor, duration, pitch, char, kind, index+1))
            cursor += duration
        rows.append(dict(index=f"verse_{index+1}",language="Mandarin",time=[round(1000*start),round(1000*cursor)],
                         text=" ".join(n[0] for n in events), phoneme=" ".join(n[4] for n in events),
                         note_pitch=" ".join(str(n[1]) for n in events), note_type=" ".join(str(n[3]) for n in events),
                         duration=" ".join(f"{n[2]:.8f}" for n in events)))
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track("Mandarin verse")
    tempo = mido.bpm2tempo(TEMPO)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo))
    timeline = []
    for onset, duration, pitch, char, kind, line in csv_notes:
        timeline.extend([(round(mido.second2tick(t,480,tempo)), velocity, pitch)
                         for t,velocity in [(onset,80),(onset+duration,0)]])
    last = 0
    for tick, velocity, pitch in sorted(timeline):
        track.append(mido.Message("note_on" if velocity else "note_off", note=pitch, velocity=velocity,time=tick-last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=8*4*480-last))
    midi.save(directory / "verse.mid")
    with (directory / "verse.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["start_s","duration_s","midi_pitch","lyric","note_type","line"])
        writer.writerows(csv_notes)
    dump(directory / "score.json", rows)


def curated_phrases(directory, selections):
    """Keep the source syllables, notes and melismas of each selected complete phrase."""
    phrases = []
    for item in selections:
        raw = (directory / f"candidate_{int(item['candidate'])}.txt").read_text("utf-8")
        notes = parse(raw)[int(item["line"]) - 1]
        words = [i for i,n in enumerate(notes) if n[3] == 2]
        text = "".join(notes[i][0] for i in words)
        lyric = item["lyric"]
        start = text.index(lyric)
        words.append(len(notes))
        phrases.append(notes[words[start]:words[start+len(lyric)]])
    return phrases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=803)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--from-candidate", type=Path)
    parser.add_argument("--selection", type=Path, help="Export selected phrases from previously generated candidates.")
    parser.add_argument("--prompt-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    prompt = chorus_prompt()
    (args.output / "prompt.txt").write_text(prompt, encoding="utf-8")
    if args.prompt_only:
        return
    if args.selection:
        selections = json.loads(args.selection.read_text("utf-8"))
        chosen = curated_phrases(args.output, selections)
        if len(chosen) != 4:
            raise ValueError("The eight-bar verse needs four phrases.")
        write_score(chosen, args.output)
        dump(args.output/"provenance.json", dict(model="Mar2Ding/songcomposer_sft",
             revision="75d57fddaa46ed9a54546fb612c96bc0b1b79572", base_seed=args.seed,
             seeds_by_candidate=[args.seed+i for i in range(3)], selection=selections,
             lyrics=[s["lyric"] for s in selections], duration_s=8*BAR,bpm=TEMPO,
             adaptation="Selected complete phrases from generated candidates. Preserved their pitches and relative per-line durations; fitted each to two bars with a breath. Text projections run in 4-bit NF4."))
        return
    raws = [args.from_candidate.read_text("utf-8")] if args.from_candidate else generate(prompt,args.seed,args.output)
    options = []
    for i, raw in enumerate(raws):
        lines = [line for line in parse(raw) if "".join(c for c, _, _, k in line if k==2) not in ("给你我的手牵温柔野兽","把自由交给草原的辽阔","我们小手拉大手一起郊游")]
        for j in range(len(lines)-3):
            selected = lines[j:j+4]
            lyric_lines = ["".join(c for c, p, d, k in line if k==2) for line in selected]
            if min(map(len,lyric_lines)) < 3 or len(set(lyric_lines)) != 4:
                continue
            pitches = [p for line in selected for _,p,_,k in line if k!=1]
            if any(p < 45 or p > 84 for p in pitches):
                continue
            bad_scale = sum(p%12 not in (0,2,4,5,7,9,11) for p in pitches)/len(pitches)
            timing_cost = sum(abs(math.log(sum(d for _,_,d,_ in l)/(2*BAR))) for l in selected)/4
            options.append((bad_scale+timing_cost*.35,i,j,selected,lyric_lines))
    if not options:
        raise ValueError("The candidate responses did not contain four usable new Mandarin lines")
    cost, i, j, chosen, lyrics = min(options,key=lambda o:o[0])
    write_score(chosen,args.output)
    dump(args.output/"provenance.json",dict(model="Mar2Ding/songcomposer_sft",
         revision="75d57fddaa46ed9a54546fb612c96bc0b1b79572",seed=args.seed+i,candidate=i+1,
         selected_line=j+1,lyrics=lyrics, duration_s=8*BAR,bpm=TEMPO,
         adaptation="4-bit NF4 text projections. Preserved pitches and relative per-line durations; each line fitted to two bars."))
    print("Saved",len(lyrics),"lines to",args.output,flush=True)


if __name__ == "__main__":
    main()
