"""Stage 3 verse lyrics: SongComposer continues the whole 約定 chorus with a new Mandarin verse.

SongComposer (Mar2Ding/songcomposer_sft, loaded and sampled as in midi_sag/songcomposer_verse.py:
4-bit text projections, three candidates from seeds seed..seed+2) reads the eight chorus lines of
the score as its song script. Every syllable carries its notes (transposed by the config's
"transpose", the key the chorus is sung in), each note's length and the rest after it, in the
encoding of songcomposer_verse.chorus_prompt. The instruction asks for four more lines on THEME.
Only the lyrics are kept; ACE-Step sings its own melody when it fills the verse.

--lines gives only the first chorus lines as context. Given all eight, SongComposer mostly copied
the chorus back (no usable verse); the 小手拉大手 verse came from three lines of context.

Every run of four consecutive lines in a candidate is an option if its lines are new (not a
chorus line), distinct and 6-14 characters long. Options are ranked by how far their line lengths
are from the chorus lines' and by how many of their character pairs (bigrams) come from the chorus.
Writes outputs/midisag_eval/stage3/verse_lyrics/context<lines>/: prompt.txt, candidate_*.txt,
lyrics_options.json.
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\verse_lyrics.py midisag_eval\\stage2b.json [--lines 4]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "midi_sag"))
sys.path.insert(0, str(ROOT / "analysis"))
# songcomposer_verse puts SongComposer's pinned dependencies first on the path: import it first.
import songcomposer_verse as sc  # noqa: E402
from yueding_score import score_notes  # noqa: E402

OUT = ROOT / "outputs/midisag_eval/stage3/verse_lyrics"
THEME = "two people who promise, before they part, to take care of each other"
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
LINE_LABEL = re.compile(r"(?:The\s+)?[A-Za-z-]+\s+line\s*[:：]", re.I)


def chorus_lines(config):
    """The chorus as SongComposer lines: [(char, [midi], [seconds], rest_after)] per lyric line."""
    start, stop = config["score_window"]
    texts = [re.sub(r"\s", "", line) for line in config["lyrics"].splitlines() if line and not line.startswith("[")]
    words = []
    notes = [n for n in score_notes() if start <= n[0] < stop]
    for k, (a, b, midi, lyric) in enumerate(notes):
        if lyric not in ("-", "") or not words:  # "-" (or nothing) continues the previous syllable
            words.append([lyric, [], [], 0.0])
        words[-1][1].append(midi + config["transpose"])
        words[-1][2].append(b - a)
        words[-1][3] = max(0.0, notes[k + 1][0] - b) if k + 1 < len(notes) else 0.0
    lines, cursor = [], 0
    for text in texts:
        line = words[cursor:cursor + len(text)]
        if "".join(w[0] for w in line) != text:
            raise ValueError(f"Score syllables {''.join(w[0] for w in line)} do not match the lyric line {text}")
        line[-1][3] = 0.0  # no rest inside the line after its last syllable
        lines.append(line)
        cursor += len(text)
    return texts, lines


def prompt_for(lines):
    encoded = []
    for i, line in enumerate(lines):
        tuples = [f"{c},{' '.join(f'<{sc.KEYS[m % 12]}{m // 12 - 1}>' for m in pitches)},"
                  f"{''.join(f'<{sc.bin_id(d)}>' for d in lengths)},<{sc.bin_id(gap)}>" for c, pitches, lengths, gap in line]
        encoded.append(f"The {ORDINALS[i]} line:" + "|".join(tuples))
    return (f"Continue the existing song script by adding 4 additional lines of a new Mandarin verse. "
            f"Write original lyrics about {THEME}. <bop> Total {len(lines)} lines.\n" + "\n".join(encoded) + "\n<eop>")


def lyric_lines(raw):
    """The lyric of every line SongComposer wrote, whatever ordinal it gives the line."""
    return [text for text in ("".join(m[0] for m in sc.NOTE_GROUP.findall(part)) for part in LINE_LABEL.split(raw)) if text]


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def options(raws, chorus):
    chorus_pairs = set().union(*(bigrams(t) for t in chorus))
    mean_length = sum(map(len, chorus)) / len(chorus)
    found = []
    for i, raw in enumerate(raws):
        lines = [t for t in lyric_lines(raw) if t not in chorus]
        for j in range(len(lines) - 3):
            run = lines[j:j + 4]
            if len(set(run)) != 4 or not all(6 <= len(t) <= 14 for t in run):
                continue
            borrowed = sum(len(bigrams(t) & chorus_pairs) for t in run) / sum(len(bigrams(t)) for t in run)
            length_cost = sum(abs(len(t) - mean_length) for t in run) / (4 * mean_length)
            found.append(dict(candidate=i + 1, first_line=j + 1, lines=run, borrowed_bigrams=round(borrowed, 3),
                              length_cost=round(length_cost, 3), cost=round(borrowed + length_cost, 3)))
    return sorted(found, key=lambda o: o["cost"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=803)
    parser.add_argument("--lines", type=int, default=8, help="how many chorus lines, from the first, to give as context")
    parser.add_argument("--reuse", action="store_true", help="rank the saved candidates instead of generating")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = OUT / f"context{args.lines}"
    out.mkdir(parents=True, exist_ok=True)
    texts, lines = chorus_lines(config)
    prompt = prompt_for(lines[:args.lines])
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    if args.reuse:
        raws = [p.read_text(encoding="utf-8") for p in sorted(out.glob("candidate_*.txt"))]
    else:
        raws = sc.generate(prompt, args.seed, out)
    ranked = options(raws, texts)  # copies of any chorus line are excluded, given or not
    report = dict(model="Mar2Ding/songcomposer_sft", seeds=[args.seed + i for i in range(len(raws))], theme=THEME,
                  context_lines=texts[:args.lines], transpose=config["transpose"],
                  lines_per_candidate=[lyric_lines(r) for r in raws], options=ranked)
    (out / "lyrics_options.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for i, found in enumerate(report["lines_per_candidate"], 1):
        print(f"candidate {i}: {found}", flush=True)
    for option in ranked[:6]:
        print(option["cost"], option["candidate"], option["first_line"], " / ".join(option["lines"]), flush=True)


if __name__ == "__main__":
    main()
