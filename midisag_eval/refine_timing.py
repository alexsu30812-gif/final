"""Correct SoulX-Singer's timing syllable by syllable: sing, measure where each syllable lands, move it, sing again.

The class rules (build_2c.py, V8b) put each class of initial on the beat on average, but SoulX treats
syllables of one class differently: it voices through some plain stops and breaks for others, so 不
in 往事不許提 came 155 ms early while 許 came 117 ms late. Here every syllable gets its own lead:
  lead_next = lead + gain * landing,  the change capped at CHANGE_S per round, the lead kept in
  [MIN_LEAD_S, MAX_LEAD_S]
where landing is timing.landing's measure (vowel after a voice break, else pitch change) against the
beats target, and lead is how far the sung target starts the syllable before its beat. A negative
lead starts a syllable after its beat. Time comes from the token before (a note keeps at least half
its length and 80 ms, a rest 20 ms) and the syllable keeps at least 80 ms. Syllables without a
measured landing keep their lead.

  measure (analysis environment): landing of --vocal against --beats, to --out (JSON)
  build   (project environment):  next target from --beats, the current --sung target and --landing,
          then SoulX-Singer score mode with the config's prompt; writes <out>.json and <out>.wav

Run from final/, alternating, for example from V8b:
  .venv-prep\\Scripts\\python.exe midisag_eval\\refine_timing.py measure --beats B.json --vocal V8b_vocal.wav --out L1.json
  .venv\\Scripts\\python.exe midisag_eval\\refine_timing.py build midisag_eval\\stage2c.json --beats B.json --sung S.json --landing L1.json --out R1
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

GAIN, CHANGE_S, MIN_LEAD_S, MAX_LEAD_S = 0.8, 0.10, -0.06, 0.20


def flat(target):
    """Tokens with absolute start and end, and the index of their item."""
    out = []
    for i, item in enumerate(json.loads(Path(target).read_text(encoding="utf-8"))):
        t = item["time"][0] / 1000
        for txt, ph, pitch, kind, d in zip(item["text"].split(), item["phoneme"].split(), item["note_pitch"].split(),
                                           item["note_type"].split(), item["duration"].split()):
            out.append(dict(item=i, text=txt, phoneme=ph, pitch=int(pitch), kind=kind, start=t, end=t + float(d)))
            t += float(d)
    return out


def measure(beats, vocal, out):
    from timing import landing
    sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
    from preprocess.tools import F0Extractor
    extractor = F0Extractor(model_path=str(ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"),
                            device="cuda", verbose=False)
    rows = landing(beats, extractor.process(str(vocal), verbose=False))
    out.write_text(json.dumps([dict(start=round(t, 4), cls=c, landing_ms=round(d, 1)) for t, c, d in rows], indent=0), encoding="utf-8")
    import numpy as np
    dev = np.array([d for *_, d in rows])
    print(f"{vocal.name}: median {np.median(dev):+.0f} ms, spread {np.percentile(dev, 90) - np.percentile(dev, 10):.0f} ms, "
          f"within 50 ms {np.mean(np.abs(dev) <= 50) * 100:.0f}%, jump {np.median(np.abs(np.diff(dev))):.0f} ms")


def build(config, beats_path, sung_path, landing_path, out):
    from build_2a import ROOT as _root, sing  # noqa: F401
    import numpy as np
    import soundfile as sf
    beats, sung = flat(beats_path), flat(sung_path)
    landed = {round(r["start"], 3): r["landing_ms"] / 1000 for r in json.loads(Path(landing_path).read_text(encoding="utf-8"))}
    leads = {}
    for k, (b, s) in enumerate(zip(beats, sung)):
        if b["kind"] == "2":
            lead = b["start"] - s["start"]
            change = max(-CHANGE_S, min(CHANGE_S, GAIN * landed.get(round(b["start"], 3), 0.0)))
            leads[k] = max(MIN_LEAD_S, min(MAX_LEAD_S, lead + change))
    tokens = [dict(t) for t in beats]
    for k in range(1, len(tokens)):
        if k not in leads or tokens[k - 1]["item"] != tokens[k]["item"]:
            continue
        before, now = tokens[k - 1], tokens[k]
        original_before = beats[k - 1]["end"] - beats[k - 1]["start"]
        keep = .02 if before["kind"] == "1" else max(.08, original_before / 2)
        lead = min(leads[k], (before["end"] - before["start"]) - keep)   # room in the token before
        lead = max(lead, -((now["end"] - now["start"]) - .08))           # a late start leaves the syllable 80 ms
        before["end"] -= lead
        now["start"] -= lead
    items = json.loads(Path(beats_path).read_text(encoding="utf-8"))
    for i, item in enumerate(items):
        part = [t for t in tokens if t["item"] == i]
        item["duration"] = " ".join(f"{t['end'] - t['start']:.6f}" for t in part)
        item["time"] = [round(part[0]["start"] * 1000), round(part[-1]["end"] * 1000)]
    target = out.with_suffix(".json")
    target.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    audio = sing(target, ROOT / config["a_prompt"], out.parent / f"soulx_{out.name}", control="score")
    n = round((config["score_window"][1] - config["score_window"][0]) * 44100)
    sf.write(out.with_suffix(".wav"), np.pad(audio[:n], (0, max(0, n - len(audio)))).astype(np.float32), 44100, subtype="FLOAT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["measure", "build"])
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--beats", type=Path, required=True)
    parser.add_argument("--vocal", type=Path)
    parser.add_argument("--sung", type=Path)
    parser.add_argument("--landing", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.step == "measure":
        measure(args.beats, args.vocal, args.out)
    else:
        build(json.loads(args.config.read_text(encoding="utf-8")), args.beats, args.sung, args.landing, args.out.resolve())


if __name__ == "__main__":
    main()
