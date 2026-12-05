"""輸出待人工核對的音檔及空白評分表；不自動填聽眾結果。"""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np
import soundfile as sf

PROTOTYPE = Path(__file__).resolve().parents[3] / "research/2026-12-04/cross-era-module1/prototype"
sys.path.insert(0, str(PROTOTYPE))
import audio_features as audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path,
                        help="dataset_A root when rebuilding on a different computer")
    parser.add_argument("--out", type=Path, help="new output directory; never overwrites filled ratings")
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out.resolve() if args.out else run / "listening_audit"
    out.mkdir(parents=True, exist_ok=False)
    sources = json.loads((run / "selected_sources.json").read_text())
    source_paths = {s["record"]["sample_id"]:
                    (args.audio_root / s["record"]["audio_path"] if args.audio_root else Path(s["audio_path"]))
                    for s in sources}
    if any(not Path(p).is_file() for p in source_paths.values()):
        raise FileNotFoundError("Raw audio missing. Pass --audio-root pointing to dataset_A; existing WAVs need no rebuild.")
    rows = [json.loads(l) for l in (run / "seams.jsonl").read_text().splitlines()]
    tests = [r for r in rows if r["split"] == "test"]
    full, waveforms = {}, {}
    for row in tests:
        source = row["source_ids"][0]
        if source not in full:
            y, sr = sf.read(source_paths[source], dtype="float32", always_2d=True)
            assert sr == audio.SR
            y = y.mean(1)
            full[source] = {"clean": y, "right_bandlimit": audio.bandlimit(y)}
        l_start, l_end = [round(t * audio.SR) for t in row["left_range_seconds"]]
        r_start, r_end = [round(t * audio.SR) for t in row["right_range_seconds"]]
        left = full[source]["clean"][l_start:l_end]
        right = full[source][row["production_view"]][r_start:r_end]
        left, right = audio.render_sides(left, right)
        waveforms[row["id"]] = np.concatenate([left, right])
    peak = max(float(abs(y).max()) for y in waveforms.values())
    gain = min(1.0, 0.99 / max(peak, 1e-12))
    names = {}
    order = sorted(waveforms)
    random.Random(31).shuffle(order)
    for i, identity in enumerate(order, 1):
        filename = f"stim_{i:03d}.wav"
        sf.write(out / filename, waveforms[identity] * gain, audio.SR, subtype="FLOAT")
        names[identity] = filename
    groups = {}
    for row in tests:
        groups.setdefault((row["anchor_id"], row["production_view"]), {})[row["kind"]] = row["id"]
    preferences = [0, 1] * len(groups)
    random.Random(31).shuffle(preferences)
    records, answer_key = [], []
    index = ["# 待人工核對的接點 A/B\n",
             "這裡沒有聽眾分數。每段8秒，接點在第4秒；請比較接續是否自然，允許差不多或無法判斷。\n",
             "共16組，來自4個pilot test clips；不是16個獨立歌曲。請勿看answer_key再作答。\n",
             "在ratings_template.csv填 preference=A/B/tie/uncertain，可另填 reason 和 listener_id。\n"]
    for (anchor, view), candidates in sorted(groups.items()):
        for kind in ["native_same_clip_gap", "native_half_beat_offset"]:
            identity = f"pair_{len(records) + 1:03d}"
            pair = [candidates["natural"], candidates[kind]]
            if preferences[len(records)]:
                pair.reverse()
            a, b = [names[x] for x in pair]
            records.append({"pair_id": identity, "A": a, "B": b,
                            "preference": "", "reason": "", "listener_id": ""})
            answer_key.append({"pair_id": identity, "anchor_id": anchor, "view": view,
                               "negative_kind": kind, "A_id": pair[0], "B_id": pair[1],
                               "weak_positive_position": "A" if pair[0] == candidates["natural"] else "B"})
            index.append(f"- {identity}：[A]({a}) ／ [B]({b})\n")
    with (out / "ratings_template.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "README.md").write_text("\n".join(index))
    (out / "answer_key.json").write_text(json.dumps(answer_key, indent=2))
    receipt = {"status": "ready_for_manual_audit", "human_ratings_collected": 0,
               "pairs": len(records), "clips": len(set(r["source_ids"][0] for r in tests)),
               "wav_files": len(waveforms), "wav_seconds": 8,
               "sample_rate": audio.SR, "subtype": "FLOAT", "shared_gain": gain,
               "pre_gain_peak": peak, "candidate_order_seed": 31,
               "warning": "Weak labels may be wrong; no listening claim or formal human evaluation."}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
