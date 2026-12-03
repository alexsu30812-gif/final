"""Fit how early SoulX-Singer must start each syllable, on the 約定 verse, so its vowels land on the beat.

SoulX-Singer begins a syllable's initial consonant at the note start, so the vowel comes late by
however long the consonant lasts (build_2c.py, "V6"). This fits one lead time per initial class
(fricative or affricate, aspirated stop, plain stop, nasal or liquid, none) on the verse of the
score (29.0-78.0 s, 76 syllables), so that the chorus, which was not used, can check the result.

  render  (project environment): sings the verse from the score in score mode with singer A's
          prompt and the config's transposition, every syllable started early by --table (none:
          as written). Phrases are grouped into passes of at most 20 s at rests of 0.3 s or more,
          each with up to 0.3 s of rest in front. Writes vocal.wav, sung_target.json and
          beat_target.json (the unshifted notes) in --out.
  measure (analysis environment): where the syllables land against the beats (timing.landing),
          per class. Writes landing.json and proposes, in proposed_table.json, table_s = the
          table's seconds + the median landing per class (0-0.2 s), and ratio = the table's shares
          + the median landing as a share of the syllable's note.

--mode picks which of the table file's entries is used: table_s (fixed seconds) or ratio (a share of
each syllable's note). Fixed seconds fitted on the verse came out 40 ms early on the chorus, where
more consonants sit on short notes; the shares agreed between the two (fricatives 0.175 and 0.187).

Run from final/:
  .venv\\Scripts\\python.exe midisag_eval\\anticipation.py render midisag_eval\\stage2c.json --out <folder> [--table <json> --mode ratio]
  .venv-prep\\Scripts\\python.exe midisag_eval\\anticipation.py measure midisag_eval\\stage2c.json --out <folder> [--table <json> --mode ratio]
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis"))
from yueding_score import score_notes  # noqa: E402

VERSE = (29.0, 78.0)
PASS_S = 20.0
REST_S = 0.3
CLASSES = ("fricative", "aspirated", "plain", "nasal", "none")


def verse_tokens(transpose, readings, soulx_phoneme):
    """Tokens of the verse from the score (times from VERSE[0]); lyrics read phrase by phrase."""
    lo, hi = VERSE
    notes = [n for n in score_notes() if lo <= n[0] < hi]
    phrases, current = [], []
    for k, note in enumerate(notes):
        current.append(note)
        if k + 1 == len(notes) or notes[k + 1][0] - note[1] >= REST_S:
            phrases.append(current)
            current = []
    tokens = []
    for phrase in phrases:
        text = "".join(n[3] for n in phrase if n[3] not in ("-", ""))
        read = iter(zip(text, readings(text)))
        if tokens:
            tokens.append(dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=tokens[-1]["end"], end=phrase[0][0] - lo))
        syllable = None
        for k, (a, b, midi, lyric) in enumerate(phrase):
            if lyric not in ("-", ""):
                char, reading = next(read)
                syllable = (char, soulx_phoneme(char, reading))
            elif syllable is None:
                continue
            if tokens and tokens[-1]["kind"] != "1" and a - lo - tokens[-1]["end"] > .005:
                tokens.append(dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=tokens[-1]["end"], end=a - lo))
            tokens.append(dict(text=syllable[0], phoneme=syllable[1], pitch=midi + transpose,
                               kind="2" if lyric not in ("-", "") else "3", start=a - lo, end=b - lo))
    return tokens


def passes(tokens):
    """Phrases (split at rests of REST_S or more) grouped greedily into passes of at most PASS_S,
    each led by up to REST_S of rest."""
    phrases, current = [], []
    for t in tokens:
        if t["kind"] == "1" and t["end"] - t["start"] >= REST_S - 1e-6:
            if current:
                phrases.append(current)
            current = []
        else:
            current.append(t)
    if current:
        phrases.append(current)
    groups = []
    for phrase in phrases:
        if groups and phrase[-1]["end"] - groups[-1][0]["start"] <= PASS_S:
            last = groups[-1][-1]["end"]
            groups[-1].append(dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=last, end=phrase[0]["start"]))
            groups[-1].extend(phrase)
        else:
            groups.append(list(phrase))
    out = []
    for k, group in enumerate(groups):
        while group[-1]["kind"] == "1":
            group.pop()
        before = groups[k - 1][-1]["end"] if k else 0.0
        lead = max(before, group[0]["start"] - REST_S)
        out.append([dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=lead, end=group[0]["start"])] + group)
    return out


def as_items(groups):
    return [dict(index=f"verse_{k + 1}", language="Mandarin",
                 time=[round(g[0]["start"] * 1000), round(g[-1]["end"] * 1000)],
                 text=" ".join(t["text"] for t in g), phoneme=" ".join(t["phoneme"] for t in g),
                 note_pitch=" ".join(str(t["pitch"]) for t in g), note_type=" ".join(t["kind"] for t in g),
                 duration=" ".join(f"{t['end'] - t['start']:.6f}" for t in g)) for k, g in enumerate(groups)]


def render(config, out, table):
    import numpy as np
    import soundfile as sf
    from build_2c import anticipate, readings, soulx_phoneme
    from build_2a import SR, sing

    groups = passes(verse_tokens(config["transpose"], readings, soulx_phoneme))
    (out / "beat_target.json").write_text(json.dumps(as_items(groups), ensure_ascii=False), encoding="utf-8")
    sung = [anticipate(g, table) for g in groups] if table else groups
    target = out / "sung_target.json"
    target.write_text(json.dumps(as_items(sung), ensure_ascii=False), encoding="utf-8")
    audio = sing(target, ROOT / config["a_prompt"], out / "soulx", control="score")
    sf.write(out / "vocal.wav", audio.astype(np.float32), SR, subtype="FLOAT")


def measure(out, table):
    import numpy as np
    from timing import landing
    sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
    from preprocess.tools import F0Extractor
    extractor = F0Extractor(model_path=str(ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"),
                            device="cuda", verbose=False)
    lengths = {}
    for item in json.loads((out / "beat_target.json").read_text(encoding="utf-8")):
        t = item["time"][0] / 1000
        for kind, d in zip(item["note_type"].split(), item["duration"].split()):
            if kind == "2":
                lengths[round(t, 3)] = float(d)
            t += float(d)
    rows = landing(out / "beat_target.json", extractor.process(str(out / "vocal.wav"), verbose=False))
    by_class = {c: [d for _, cls, d in rows if cls == c] for c in CLASSES}
    shares = {c: [d / 1000 / lengths[round(t, 3)] for t, cls, d in rows if cls == c] for c in CLASSES}
    medians = {c: float(np.median(v)) if v else 0.0 for c, v in by_class.items()}
    share_medians = {c: float(np.median(v)) if v else 0.0 for c, v in shares.items()}
    table = table or {}
    seconds = table if "ratio" not in table else {}
    ratio = table.get("ratio", {})
    proposed = dict(table_s={c: round(min(.2, max(0.0, seconds.get(c, 0.0) + medians[c] / 1000)), 3) for c in CLASSES},
                    ratio={c: round(min(.5, max(0.0, ratio.get(c, 0.0) + share_medians[c])), 3) for c in CLASSES})
    report = dict(table_used=table, landing_ms={c: [len(v), round(medians[c], 1)] for c, v in by_class.items()},
                  landing_share_of_note={c: round(share_medians[c], 3) for c in CLASSES},
                  all_ms=dict(median=round(float(np.median([d for *_, d in rows])), 1),
                              spread_10_90=round(float(np.percentile([d for *_, d in rows], 90) - np.percentile([d for *_, d in rows], 10)), 1),
                              within_50=round(float(np.mean(np.abs([d for *_, d in rows]) <= 50)), 3)))
    (out / "landing.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "proposed_table.json").write_text(json.dumps(dict(**proposed, fitted_on="約定 verse, score 29.0-78.0 s",
                                                             from_folder=str(out.relative_to(ROOT))), indent=1), encoding="utf-8")
    print(json.dumps(report), "\nproposed", proposed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["render", "measure"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, help="a JSON with table_s and/or ratio, or leave out for none")
    parser.add_argument("--mode", choices=["seconds", "ratio"], default="seconds")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    table = None
    if args.table:
        data = json.loads(args.table.read_text(encoding="utf-8"))
        table = {"ratio": data["ratio"]} if args.mode == "ratio" else data["table_s"]
    render(config, out, table) if args.step == "render" else measure(out, table)


if __name__ == "__main__":
    main()
