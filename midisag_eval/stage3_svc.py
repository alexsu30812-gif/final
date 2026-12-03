"""Stage 3 with a converted chorus vocal: a copy of stage3.json for one SoulX-Singer-SVC version.

The listener preferred the conversions (stage2c_svc.json) and chose R100 (her push and pull taken
out) and RJv (R100 24 ms earlier, singer A's vibrato on held notes). For each, this writes
midisag_eval/stage3_<version>.json (out: outputs/midisag_eval/stage3_<version>) and prepares its
sources folder as build_2b.py's vocal step would.

In the first run (run1/ in each folder) the chorus sounded worse than the verse and the outro that
ACE-Step wrote around it, and the joins into it were rougher than with V8b:
- the converted vocals come from a 24 kHz vocoder (nothing above 12 kHz) and the original backing,
  moved down 7 semitones, stops near 10.7 kHz; ACE writes 48 kHz
- the conversion flattens her dynamics: against her recording (each to its own loudest), sung frames
  came out 4.7 dB louder, breaths and consonants 8-9 dB louder, the breath before the first word 11 dB
- that breath also moved the join: stage3.py placed it before the breath, at 1.0-1.4 s into the chorus
- the vocal is dry and mono where ACE's verse is produced
So the vocal now gets, in this order: her level contour (10 ms frames: her level less her median on
sung frames, against the same for the conversion; smoothed over 30 ms, between -20 and +3 dB), its band
above 11.5 kHz from AudioSR (bwe.py, in the AudioSR environment; made once, vocal_bwe_raw.wav), scaled
to -32 dB of the energy above 12 kHz, and V8b's loudness. The original backing gets its band above
10 kHz from AudioSR, scaled to -31 dB (outputs/midisag_eval/stage3/sources/backing_R_bwe.wav; AudioSR's
own band was 9 dB brighter than the band below it).
The config gets the chorus vocal's span where its pitch is voiced (seam "vocal_span_s") and a modest
stereo reverb for the mix ("vocal_reverb", build_2b.py). MIDI-SAG's backings stay: the vocal's words,
timing and pitch did not change.
Then, per version:
  .venv\\Scripts\\python.exe midisag_eval\\build_2b.py midisag_eval\\stage3_<version>.json mix   (midisag too on a first run)
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe midisag_eval\\stage3.py midisag_eval\\stage3_<version>.json
  stage3_check.py measure and embed with the same config
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\stage3_svc.py R100 RJv
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_2a import ROOT, SR, loudness  # noqa: E402
from build_svc import FPS, source_clip  # noqa: E402
from bwe import rebalance  # noqa: E402

AUDIOSR_PYTHON = ROOT / ".venv-audiosr/Scripts/python.exe"
VOCAL_CROSSOVER_HZ, BACKING_CROSSOVER_HZ = 11500, 10000
# energy above 12 kHz as a share of the whole, as in ACE's verse (vocal stem -30 to -34 dB,
# accompaniment -28 to -33 dB); AudioSR's own band was 9 dB too strong on the backing
VOCAL_ABOVE_12K_DB, BACKING_ABOVE_12K_DB = -32.0, -31.0
REVERB = dict(room_size=.5, damping=.5, wet_level=.15, dry_level=1.0, width=1.0)


def extend(source, raw, balanced, crossover, above_12k_db):
    """AudioSR above crossover (raw, made once), the added band scaled to above_12k_db (balanced)."""
    if not raw.exists():
        subprocess.run([str(AUDIOSR_PYTHON), "-W", "ignore", "-X", "utf8", str(HERE / "bwe.py"), str(source), str(raw),
                        "--crossover", str(crossover)], check=True)
    return rebalance(source, raw, balanced, crossover, above_12k_db)


def restore_dynamics(converted, hers, sung, hop=441, smooth=3, cut_db=-20.0, boost_db=3.0):
    """converted with the level contour of hers (same timing, mono, SR): per 10 ms frame, her level less
    her median over sung frames, against the same for the conversion; smoothed, limited, interpolated."""
    def level(y):
        k = len(y) // hop
        return 10 * np.log10(np.mean(y[:k * hop].reshape(k, hop) ** 2, axis=1) + 1e-12)
    a, b = level(hers), level(converted)
    k = min(len(a), len(b))
    voiced = np.pad(np.repeat(sung, 2), (0, max(0, k - 2 * len(sung))))[:k]  # 50 fps pitch frames on 100 fps level frames
    gain = (a[:k] - np.median(a[:k][voiced])) - (b[:k] - np.median(b[:k][voiced]))
    gain = np.clip(np.convolve(gain, np.ones(smooth) / smooth, mode="same"), cut_db, boost_db)
    per_sample = np.interp(np.arange(len(converted)), (np.arange(k) + .5) * hop, 10 ** (gain / 20))
    return (converted * per_sample).astype(np.float32), gain


def voiced_span(f0, min_run=3):
    """First and last frame (s) of runs of at least min_run voiced frames."""
    voiced = f0 > 0
    runs, start = [], None
    for i, v in enumerate(np.append(voiced, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_run:
                runs.append((start, i))
            start = None
    return round(runs[0][0] / FPS, 3), round(runs[-1][1] / FPS, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="+")
    args = parser.parse_args()
    base = json.loads((HERE / "stage3.json").read_text(encoding="utf-8"))
    svc = json.loads((HERE / "stage2c_svc.json").read_text(encoding="utf-8"))
    svc_work = ROOT / svc["out"] / "sources"
    reference, _ = sf.read(ROOT / base["out"] / "sources/vocal.wav", dtype="float32")
    target_lufs = loudness(np.repeat(reference[:, None], 2, axis=1))
    shared = ROOT / base["out"] / "sources"
    backing = shared / "backing_R_bwe.wav"
    print("backing_R: added band gain and share above 12 kHz (dB)",
          extend(shared / "backing_R.wav", shared / "backing_R_bwe_raw.wav", backing, BACKING_CROSSOVER_HZ, BACKING_ABOVE_12K_DB), flush=True)
    for name in args.versions:
        version = svc["svc"]["versions"].get(name)
        if version is None:
            raise SystemExit(f"{name} is not a version in stage2c_svc.json")
        out = f"outputs/midisag_eval/stage3_{name}"
        work = ROOT / out / "sources"
        work.mkdir(parents=True, exist_ok=True)
        # her level contour, then the band above the vocoder's
        converted, rate = sf.read(svc_work / f"{name}_vocal.wav", dtype="float32")
        hers, rate_hers = sf.read(source_clip(svc_work, version), dtype="float32")
        if rate != SR or rate_hers != SR:
            raise SystemExit(f"{name}: expected {SR} Hz")
        f0 = np.load(svc_work / f"svc_f0_{name}.npy")
        shaped, gain = restore_dynamics(converted, hers, f0 > 0)
        sf.write(work / "vocal_dynamics.wav", shaped, SR, subtype="FLOAT")
        added = extend(work / "vocal_dynamics.wav", work / "vocal_bwe_raw.wav", work / "vocal_bwe.wav", VOCAL_CROSSOVER_HZ, VOCAL_ABOVE_12K_DB)
        vocal, _ = sf.read(work / "vocal_bwe.wav", dtype="float32")
        vocal = vocal * 10 ** ((target_lufs - loudness(np.repeat(vocal[:, None], 2, axis=1))) / 20)
        sf.write(work / "vocal.wav", vocal, SR, subtype="FLOAT")
        sf.write(work / "vocal_for_midisag.wav", np.pad(vocal, (0, SR)), SR, subtype="FLOAT")
        sf.write(work / "backing_R.wav", sf.read(backing, dtype="float32")[0], SR, subtype="FLOAT")
        span = voiced_span(f0)
        seam = dict(base["seam"], vocal_span_s=list(span))
        config = dict(base, stage=f"3 with the SoulX-Singer-SVC chorus vocal {name} ({svc['svc']['versions_note']}): "
                                  "8 new bars of verse, the 17-bar 約定 chorus and 4 new bars of outro, as stage3.json",
                      out=out, vocal=f"{out}/sources/vocal.wav", vocal_from=f"{svc['out']}/sources/{name}_vocal.wav",
                      vocal_processing="stage3_svc.py: her level contour, AudioSR above 11.5 kHz, V8b's loudness",
                      sources={"R": f"{out}/sources/R.wav", "M43": f"{out}/sources/M43.wav"},
                      source_notes=f"build_2b.py midisag and mix steps on {name}: R = the transposed original backing with "
                                   f"AudioSR above 10 kHz, M43 = MIDI-SAG (seed 43) conditioned on {name}.",
                      seam=seam, vocal_reverb=REVERB)
        (HERE / f"stage3_{name}.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(name, f"dynamics {np.percentile(gain, 5):+.1f}..{np.percentile(gain, 95):+.1f} dB (5-95 %), added band gain and share "
              f"above 12 kHz {added} dB, vocal at {target_lufs:.1f} LUFS, span {span}", flush=True)


if __name__ == "__main__":
    main()
