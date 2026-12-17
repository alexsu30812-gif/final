r"""Module 1's seam scorer for any audio: the teammates' interface (MODULE1_GUIDE.md, section 6).

  python tools/score_cuts.py --cuts cuts.jsonl --out scores.csv [--scorer NAME] [--also NAME ...] [--beat] [--sides-only]

cuts.jsonl  one JSON object per line: {"id": "...", "wav": "path/to/file.wav", "t": 12.0}  (seam time in seconds; any sample rate,
            mono or stereo; at least 8 s of audio on each side of t, because the low features read an 8 s beat context; with --sides-only
            4 s, for short clips such as the 12 s m2a clips: then every cut of the run is scored from its two 4 s sides alone, the beat
            phase gap and tempo step take their training means and the chroma compares half a second, as tools/score_seams.py does for
            music without a steady beat, and --beat reads 4 s a side; agreement with full-context scores: MODULE1_SCORER.md)
scores.csv  id, score (the chosen scorer), one column per --also scorer, rms_jump_db (right side minus left side, .4 s next to the seam),
            with --beat also rhythm_break and beat_ok (the strict beat rule of score_seams.py, Beat This!), mode (full or sides-only),
            and note (why a cut was skipped)

score: higher = a higher learned seam score, not a calibrated naturalness rating. It is the mean of three networks (joint_attention,
joint_mlp, apart_attention), each the mean of three seeds in SDs of the seams it was calibrated on (0 = their mean). It is not a
probability; compare seams scored by the same scorer in the same mode (full or --sides-only) only. Scorers: models/seam_scorer_<name>/ (nine heads and scaling.json); the default is models/default.txt.
  v1  2026-12-07, the first listening design's scorer: also rewards a new part for sounding like the same recording as B
  v3  2026-12-12: the same recipe trained on faults between two recordings instead (research/2026-12-12/scorer-v3/)

A seam is read exactly as in training and in tools/score_seams.py: 24 kHz mono, 4 s a side, each side faded over 25 ms at the seam (every
training seam, good or bad, was rendered this way, so a generated seam is too), MERT-v1-95M layer 4 over both sides in one 8 s pass and
over each side alone, and 15 low features. The networks do not hear half- or double-time seams well; --beat adds the rule that catches them.
Needs a CUDA GPU, torch, transformers, librosa, soundfile; MERT comes from the local snapshot if there is one, else from the Hugging Face hub.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'research/2026-12-04/cross-era-module1/prototype')]
import cross_era_training as c  # noqa: E402
import score_seams  # noqa: E402

MODELS = c.ROOT / 'models'
SYSTEMS = ('joint_attention', 'joint_mlp', 'apart_attention')
MERT_REVISION = '12af15fef9d0ac838c3f475bfbbf26d2060dd4f5'  # the snapshot every scorer was trained on


class HubEncoder(c.Encoder):
    """cross_era_training.Encoder with MERT from the Hugging Face hub (same revision) when the local snapshot is missing."""

    def __init__(self):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained('m-a-p/MERT-v1-95M', revision=MERT_REVISION)
        self.model = AutoModel.from_pretrained('m-a-p/MERT-v1-95M', revision=MERT_REVISION, trust_remote_code=True).eval().cuda()


def sides_only(y, k):
    """score_seams.rendered from the two 4 s sides alone (its branch for music without a steady beat): left, right, 15 low features."""
    import audio_features as audio
    side = c.SIDE * c.SR
    left, right = audio.render_sides(y[k - side:k], y[k:k + side])
    low = [audio.rms_jump_db(left, right), audio.centroid_delta_norm(left, right), audio._seam_flux(left, right)[0], .193, 0.,
           audio.chroma_cosine_distance(left, right, .5, .5)]
    return left, right, c.with_levels(low, left, right)


def load_scorer(name):
    import torch
    folder = MODELS / f'seam_scorer_{name}'
    scaling = json.loads((folder / 'scaling.json').read_text(encoding='utf-8'))['scaling']
    heads = {p.stem: torch.load(p, map_location='cuda', weights_only=False) for p in sorted(folder.glob('*_s*.pt'))}
    assert sorted(heads) == sorted(scaling) and len(heads) == 9, (name, sorted(heads))
    return heads, scaling


def network_score(heads, scaling, frames, low):
    """identity_blind.run_head + ensemble: the mean of the systems, each the mean of its seeds in SDs of the scorer's calibration logits."""
    import seam_scorer as seam
    import torch
    low_t = torch.tensor(np.asarray(low, dtype=np.float32)).cuda()
    seam.LOW_NAMES = list(range(low_t.shape[1]))
    by = defaultdict(list)
    for key, s in heads.items():
        model = seam.Scorer(768, s['spec']['arch'], s['spec']['width']).cuda().eval()
        model.load_state_dict(s['state'])
        x_all, z = frames[s['spec']['input']], []
        for lo in range(0, len(x_all), 128):
            x = (torch.from_numpy(x_all[lo:lo + 128]).cuda().float() - s['frame_mean']) / s['frame_std']
            mask = torch.ones(len(x), c.FRAMES, dtype=torch.bool, device='cuda')
            with torch.inference_mode():
                z.append(model(dict(left=x[:, :c.FRAMES], right=x[:, c.FRAMES:], left_mask=mask, right_mask=mask,
                                    low=(low_t[lo:lo + 128] - s['low_mean']) / s['low_std'])).cpu().numpy())
        mean, sd = scaling[key]
        by[re.sub(r'_s\d+$', '', key)].append((np.concatenate(z).astype(np.float64) - mean) / sd)
    assert sorted(by) == sorted(SYSTEMS), sorted(by)
    return np.mean([np.mean(by[k], 0) for k in SYSTEMS], 0)


def main():
    import librosa
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--cuts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    default = (MODELS / 'default.txt').read_text().strip() if (MODELS / 'default.txt').exists() else 'v1'
    parser.add_argument('--scorer', default=default, help=f'default: {default}')
    parser.add_argument('--also', nargs='*', default=[], help='more scorers, one column each')
    parser.add_argument('--beat', action='store_true', help='add the strict beat rule (needs Beat This!)')
    parser.add_argument('--sides-only', action='store_true', help='score from the two 4 s sides alone (clips with less than 8 s on a side)')
    args = parser.parse_args()
    cuts = [json.loads(line) for line in args.cuts.read_text(encoding='utf-8').splitlines() if line.strip()]
    need = c.SIDE if args.sides_only else c.CONTEXT
    n = need * c.SR
    lefts, rights, low, kept, notes, clips = [], [], [], [], {}, []
    for i, cut in enumerate(cuts):
        y, _ = librosa.load(cut['wav'], sr=c.SR, mono=True)
        k = round(float(cut['t']) * c.SR)
        if k < n or k + n > len(y):
            notes[i] = f'needs {need} s of audio on each side of the seam' + ('' if args.sides_only else ' (or use --sides-only)')
            continue
        left, right, lo = sides_only(y, k) if args.sides_only else score_seams.rendered(y, k)
        lefts.append(left)
        rights.append(right)
        low.append(lo)
        kept.append(i)
        if args.beat:
            from published_measures import RATE
            yb = librosa.load(cut['wav'], sr=RATE, mono=True)[0]
            kb = round(float(cut['t']) * RATE)
            clips.append(yb[kb - need * RATE:kb + need * RATE])
    columns = {}
    if kept:
        encoder = c.Encoder() if c.MERT.exists() else HubEncoder()
        lefts, rights = np.stack(lefts), np.stack(rights)
        parts = [slice(i, i + 16) for i in range(0, len(lefts), 16)]
        frames = dict(joint=np.concatenate([encoder.joint(lefts[p], rights[p]) for p in parts]),
                      apart=np.concatenate([np.concatenate([encoder.apart(lefts[p]), encoder.apart(rights[p])], axis=1) for p in parts]))
        for name in [args.scorer] + [a for a in args.also if a != args.scorer]:
            columns[name] = network_score(*load_scorer(name), frames, low)
        if args.beat:
            from published_measures import grids
            columns['rhythm_break'] = -np.array(grids(clips)['same_tempo'], dtype=float)
    at = {i: j for j, i in enumerate(kept)}
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        names = [args.scorer] + [a for a in args.also if a != args.scorer]
        w = csv.writer(f)
        w.writerow(['id', 'score'] + names[1:] + ['rms_jump_db'] + (['rhythm_break', 'beat_ok'] if args.beat else []) + ['mode', 'note'])
        mode = 'sides-only' if args.sides_only else 'full'
        for i, cut in enumerate(cuts):
            if i not in at:
                w.writerow([cut['id'], ''] + [''] * (len(names) - 1) + [''] + (['', ''] if args.beat else []) + [mode, notes[i]])
                continue
            j = at[i]
            row = [cut['id']] + [f'{columns[name][j]:.4f}' for name in names] + [f'{low[j][6]:.2f}']
            if args.beat:
                row += [f"{columns['rhythm_break'][j]:.2f}", int(columns['rhythm_break'][j] <= score_seams.BROKEN)]
            w.writerow(row + [mode, ''])
    print(f"{len(kept)} of {len(cuts)} cuts scored with {names}, mode {'sides-only' if args.sides_only else 'full'} -> {args.out}")


if __name__ == '__main__':
    main()
