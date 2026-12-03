"""Stage 2c: the 約定 chorus re-sung from the score with singer A's voice, phrased two new ways.

V2 (the vocal of stage 2b) copies the 約定 singer's timing and pitch curve, moved down. Here
SoulX-Singer sings the score itself: its notes and lengths at 80 BPM, transposed by "transpose",
and its lyrics with pypinyin readings, in two passes that meet at the second half's first note
("split_score"), with singer A's voice prompt (pick_prompt_a.py):
- V4: score mode; SoulX-Singer invents the pitch movement
- V5: melody mode on a curve drawn from the score by soulx_melody.expressive_f0 with the vibrato
  and glide parameters fitted to singer A (style_a.py, outputs/midisag_eval/singer_a/style.json)
- V6: V4 with every syllable started ahead of its note by ANTICIPATION_S for its initial consonant.
  SoulX-Singer begins a syllable's consonant at the note start, so in V2, V4 and V5 the vowel came
  80-180 ms after the beat when the syllable had a consonant and about on it when not, which made
  the lines sound like they rush and drag. Singers start the consonant early so that the vowel
  lands on the beat; V6 borrows that time from the end of the previous note (at most half of it,
  leaving at least 80 ms) or from the rest before a phrase.
- V7: the same with the table anticipation.py fitted on the verse ("anticipation" in the config),
  so the chorus is a held-out check.
- V8: a lead in proportion to each syllable's note, with the shares fitted on the verse.
- V8b: the shares only for fricative, aspirated and plain initials; nasals, liquids and syllables
  without an initial start a fixed 30 ms early.
- V9: V8b's leads on the 約定 singer's timing instead of the score's grid (singer_tokens), keeping the
  score's pitches. The listener heard 我約定, 自己, 很快要, 透明 and 傻傻愛你 rush and drag in V8: on the
  score's grid they come later than she sang them.
Each vocal is mixed over the stage-2b MIDI-SAG backing in "backing" as build_2b.py mixes (vocal
-18 LUFS, backing -21 LUFS, 15/95 ms fades, one master gain). V2 over that backing is stage 2b's
own source, listed in the config. Also writes the dry vocals and the SoulX targets.
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\build_2c.py midisag_eval\\stage2c.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_2a import ROOT, SR, loudness, sing  # noqa: E402  (also puts midi_sag on the path)
import soulx_melody as sm  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis"))
from timing import initial_class  # noqa: E402
from yueding_score import score_notes  # noqa: E402

# pypinyin 0.55.0 as midi_sag/songcomposer_verse.py uses it for SoulX phonemes (appended: nothing else is shadowed)
sys.path.append(str(ROOT / "third_party/SongComposer/deps"))
from pypinyin import Style, lazy_pinyin, pinyin  # noqa: E402

PHONES = set(json.loads((ROOT / "third_party/MIDI-SAG/SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json").read_text("utf-8")))
READING_FIXES = {"地": "de5"}  # 好好地: the adverbial particle, which pypinyin reads di4 out of context
# V6's first estimate: how far V4's chorus vowels came after the beat (median, RMVPE voicing onset after
# the consonant) by the syllable's initial; syllables without a consonant changed pitch about 30 ms late.
# V7 uses the table anticipation.py fitted on the verse instead (the config's "anticipation").
ANTICIPATION_S = {"fricative": .11, "aspirated": .15, "plain": .10, "nasal": .03, "none": .03}


def readings(text):
    """pypinyin readings of a line, in context."""
    return lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)


def soulx_phoneme(char, reading):
    """The SoulX phoneme for a character read as reading. SoulX has no neutral tone for some
    syllables (头 in 念头 reads tou5); then the character's other readings are tried in order."""
    reading = READING_FIXES.get(char, reading)
    if "zh_" + reading in PHONES:
        return "zh_" + reading
    for other in pinyin(char, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)[0]:
        if "zh_" + other in PHONES:
            return "zh_" + other
    raise ValueError(f"No SoulX phoneme for {char} ({reading})")


def syllables(config):
    """(character, SoulX phoneme) for every sung syllable of the chorus, read line by line for context."""
    out = []
    for line in config["lyrics"].splitlines():
        text = re.sub(r"\s", "", line)
        if not text or text.startswith("["):
            continue
        out += [(char, soulx_phoneme(char, reading)) for char, reading in zip(text, readings(text))]
    return out


def tokens(config):
    """Score tokens from the window start: dicts of text, phoneme, pitch, kind (1 rest, 2 syllable,
    3 held into the next note), start and end in seconds."""
    lo, hi = config["score_window"]
    notes = [n for n in score_notes() if lo <= n[0] < hi]
    reading = iter(syllables(config))
    out, current = [], None
    for k, (a, b, midi, lyric) in enumerate(notes):
        if lyric not in ("-", ""):
            current = next(reading)
            if lyric != current[0]:
                raise ValueError(f"Score lyric {lyric} at {a:.2f} s does not match the lyrics ({current[0]})")
        if out and a - lo - out[-1]["end"] > .005:
            out.append(dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=out[-1]["end"], end=a - lo))
        out.append(dict(text=current[0], phoneme=current[1], pitch=midi + config["transpose"],
                        kind="2" if lyric not in ("-", "") else "3", start=a - lo, end=min(b, hi) - lo))
    if next(reading, None) is not None:
        raise ValueError("More lyric syllables than score notes")
    return out


def anticipate(part, table):
    """Start each syllable earlier, taking the time from the token before it. table maps the class of
    the initial to seconds, or is {"ratio": {class: share}} for a lead of that share of the syllable's
    note (at most 0.2 s): SoulX-Singer stretches a consonant with its note, so a fixed lead fitted on
    one passage overshot another with shorter notes (V7), while the share held (anticipation.py)."""
    part = [dict(t) for t in part]
    for k in range(1, len(part)):
        if part[k]["kind"] != "2":
            continue
        cls = initial_class(part[k]["phoneme"])
        if "ratio" in table:  # {"fixed": {class: seconds}} overrides the share for those classes
            fixed = table.get("fixed", {})
            want = fixed[cls] if cls in fixed else min(.2, table["ratio"][cls] * (part[k]["end"] - part[k]["start"]))
        else:
            want = table[cls]
        before = part[k - 1]["end"] - part[k - 1]["start"]
        shift = max(0.0, min(want, before / 2 if part[k - 1]["kind"] != "1" else before, before - .08))
        part[k - 1]["end"] -= shift
        part[k]["start"] -= shift
    return part


def singer_tokens(config):
    """The score's notes on the 約定 singer's timing: each syllable starts and ends where she sang it
    (her SoulX annotation as V2 used it, "singer_timing"), its notes keep their pitches and their shares
    of the syllable; rests fill the gaps. She came in about 40 ms ahead of the score's grid, and 90 ms
    ahead on notes of 0.75 s or more, which a listener who knows the song expects."""
    score = tokens(config)
    spans = []
    for item in json.loads((ROOT / config["singer_timing"]).read_text(encoding="utf-8")):
        t = item["time"][0] / 1000
        for kind, d in zip(item["note_type"].split(), item["duration"].split()):
            if kind == "2":
                spans.append([t, t + float(d)])
            elif kind == "3" and spans:
                spans[-1][1] = t + float(d)
            t += float(d)
    syllables = []
    for t in score:
        if t["kind"] == "2":
            syllables.append([t])
        elif t["kind"] == "3":
            syllables[-1].append(t)
    if len(syllables) != len(spans):
        raise ValueError(f"{len(syllables)} score syllables against {len(spans)} sung ones")
    out = []
    for k, (notes, (start, end)) in enumerate(zip(syllables, spans)):
        if k + 1 < len(spans):
            end = min(end, spans[k + 1][0])
        if out and start - out[-1]["end"] > .005:
            out.append(dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=out[-1]["end"], end=start))
        elif out:
            start = out[-1]["end"]
        length = sum(n["end"] - n["start"] for n in notes)
        cursor = start
        for n in notes:
            d = (n["end"] - n["start"]) * (end - start) / length
            out.append(dict(n, start=cursor, end=cursor + d))
            cursor += d
    return out


def items(config, with_f0, seeds=(0, 1), anticipation=None, timing="score"):
    """Two SoulX items, split at the second half's first note; the first starts with a rest at 0 and
    the second with up to 0.3 s of the rest before it (room for an early first consonant). timing
    "singer" puts the score's notes on the 約定 singer's timing (singer_tokens); its split comes after
    the first "split_syllable" syllables."""
    if timing == "singer":
        source = singer_tokens(config)
        starts = [t["start"] for t in source if t["kind"] == "2"]
        split = starts[config["split_syllable"]]
    else:
        source = tokens(config)
        split = config["split_score"] - config["score_window"][0]
    parts = [[t for t in source if t["start"] < split - 1e-6], [t for t in source if t["start"] >= split - 1e-6]]
    while parts[0] and parts[0][-1]["kind"] == "1":
        parts[0].pop()
    parts[0].insert(0, dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=0.0, end=parts[0][0]["start"]))
    if anticipation:
        lead = max(parts[0][-1]["end"], split - .3)
        parts[1].insert(0, dict(text="<SP>", phoneme="<SP>", pitch=0, kind="1", start=lead, end=parts[1][0]["start"]))
        parts = [anticipate(p, anticipation) for p in parts]
    out = []
    for index, (part, seed) in enumerate(zip(parts, seeds)):
        durations = [t["end"] - t["start"] for t in part]
        item = dict(index=f"chorus_{index + 1}", language="Mandarin",
                    time=[round(part[0]["start"] * 1000), round(part[-1]["end"] * 1000)],
                    text=" ".join(t["text"] for t in part), phoneme=" ".join(t["phoneme"] for t in part),
                    note_pitch=" ".join(str(t["pitch"]) for t in part), note_type=" ".join(t["kind"] for t in part),
                    duration=" ".join(f"{d:.6f}" for d in durations))
        if with_f0:
            f0 = sm.expressive_f0([t["pitch"] if t["kind"] != "1" else 0 for t in part], durations, seed,
                                  phonemes=[t["phoneme"] for t in part], kinds=[t["kind"] for t in part])
            item["f0"] = " ".join(f"{x:.1f}" for x in f0)
        out.append(item)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--only", nargs="+", help="sing only these versions again (the others are read from disk)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    work = ROOT / config["out"] / "sources"
    work.mkdir(parents=True, exist_ok=True)
    style = json.loads((ROOT / config["a_style"]).read_text(encoding="utf-8"))["expressive_f0_for_singer_a"]
    sm.VIBRATO_SEMITONES, sm.VIBRATO_HZ, sm.GLIDE_S = style["VIBRATO_SEMITONES"], style["VIBRATO_HZ"], style["GLIDE_S"]
    lo, hi = config["score_window"]
    n = round((hi - lo) * SR)
    prompt = ROOT / config["a_prompt"]
    vocals = {}
    fitted = json.loads((ROOT / config["anticipation"]).read_text(encoding="utf-8")) if config.get("anticipation") else {}
    ratio = {"ratio": fitted["ratio"]} if "ratio" in fitted else None
    # V8b, V9: shares only where a consonant is stretched with its note; nasals, liquids and vowel
    # onsets get a fixed 30 ms (in V8 a long vowel-initial note such as 要 came 137 ms early).
    hybrid = dict(ratio, fixed={"nasal": .03, "none": .03}) if ratio else None
    for name, control, with_f0, anticipation, timing in (
            ("V4", "score", False, None, "score"), ("V5", "melody", True, None, "score"),
            ("V6", "score", False, ANTICIPATION_S, "score"), ("V7", "score", False, fitted.get("table_s"), "score"),
            ("V8", "score", False, ratio, "score"), ("V8b", "score", False, hybrid, "score"),
            ("V9", "score", False, hybrid, "singer")):
        if name not in config["sources"]:
            continue
        if args.only and name not in args.only:
            vocals[name] = sf.read(work / f"{name}_vocal.wav", dtype="float32")[0]
            continue
        target = work / f"soulx_target_{name}.json"
        target.write_text(json.dumps(items(config, with_f0, anticipation=anticipation, timing=timing), ensure_ascii=False), encoding="utf-8")
        # the notes as intended before any lead, token for token like the sung target (a zero lead keeps
        # the rest before the second pass): what timing.py and refine_timing.py measure against
        zero = {c: 0.0 for c in ("fricative", "aspirated", "plain", "nasal", "none")} if anticipation else None
        (work / f"soulx_beats_{name}.json").write_text(json.dumps(items(config, with_f0, anticipation=zero, timing=timing),
                                                                  ensure_ascii=False), encoding="utf-8")
        sung = sing(target, prompt, work / f"soulx_{name}", control=control)
        vocals[name] = np.pad(sung[:n], (0, max(0, n - len(sung))))
        sf.write(work / f"{name}_vocal.wav", vocals[name], SR, subtype="FLOAT")

    # Sources sung elsewhere (V8c: refine_timing.py) are only mixed, from <name>_vocal.wav; V2 is stage 2b's mix.
    for name in config["sources"]:
        if name not in vocals and name != "V2":
            vocals[name] = sf.read(work / f"{name}_vocal.wav", dtype="float32")[0]
    backing = sf.read(ROOT / config["backing"], dtype="float32", always_2d=True)[0][:n]
    backing = backing * 10 ** ((-21 - loudness(backing)) / 20)
    envelope = np.ones((n, 1), np.float32)
    envelope[:round(.015 * SR), 0] = np.linspace(0, 1, round(.015 * SR))
    envelope[-round(.095 * SR):, 0] = np.linspace(1, 0, round(.095 * SR))
    mixes = {}
    for name, vocal in vocals.items():
        stereo = np.repeat(vocal[:, None], 2, axis=1)
        stereo *= 10 ** ((-18 - loudness(stereo)) / 20)
        mixes[name] = (stereo + backing) * envelope
    # One master gain for all sources; "master_gain_db" in the config freezes it, so that adding a
    # version does not rescale (and send back to the cover) the sources already made.
    gain = min(1.0, 10 ** (-2 / 20) / max(np.abs(x).max() for x in mixes.values()))
    if "master_gain_db" in config:
        gain = 10 ** (config["master_gain_db"] / 20)
        loudest = max(np.abs(x).max() for x in mixes.values()) * gain
        if loudest > 10 ** (-1 / 20):
            raise SystemExit(f"A mix peaks at {20 * np.log10(loudest):.1f} dBFS with the frozen master gain")
    report = dict(master_gain_db=round(float(20 * np.log10(gain)), 2), expressive_f0=style, outputs={})
    for name, x in mixes.items():
        path = ROOT / config["sources"][name]
        sf.write(path, x * gain, SR, subtype="PCM_24")
        report["outputs"][name] = dict(file=str(path.relative_to(ROOT)), integrated_lufs=round(loudness(x * gain), 2))
    (work / "build_2c.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
