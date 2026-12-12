"""Scores any seams with the trained cross-era scorers. Scores only compare seams; they are not probabilities.

  ..\\final\\.venv\\Scripts\\python.exe tools\\score_seams.py seams.json scores.json [--models outputs/key_tempo_20261207]

seams.json: [{"id": ..., "path": ..., "seam": seconds}, ...], each with at least 8 s of audio on both sides.
scores.json: the same entries plus, for every system, the mean over its seeds in SDs of the test seams it
was measured on (0 = their mean), and "<system>_seeds" with each seed. "final" is the scorer of 2026-12-07: the mean of
joint_attention, joint_mlp and apart_attention, less 100 if one beat grid at the same tempo does not fit both sides ("rhythm_break" over 2;
Beat This!, published_measures.py), which the networks do not hear in generated parts. The rule is from 2026-12-10. From 12/8 the one grid could go
to half or double time, and a pilot listener scored such seams lowest; before 12/8 the rule was beat grids more than .1 beat apart.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import cross_era_training as c
import audio_features as audio

BROKEN = 2  # over it: 2 % of good generated seams; with 4 s a side 18 % of natural seams in real music (8 % if half and double time count as one grid)


def final(z, rhythm_break):
    """z: {system: one score per seam}"""
    return np.mean([z[k] for k in ('joint_attention', 'joint_mlp', 'apart_attention')], axis=0) - 100 * (np.asarray(rhythm_break) > BROKEN)


def rendered(y, k):
    """The two 4 s sides and 15 low features of a seam at sample k of 24 kHz audio. Training left out songs without a steady beat; here the beat's
    phase gap and tempo step then take their training means, which tells the networks nothing, and the chroma compares half a second."""
    n, side = c.CONTEXT * c.SR, c.SIDE * c.SR
    left, right = audio.render_sides(y[k - side:k], y[k:k + side])
    try:
        low = audio.low_features(left, right, y[k - n:k], y[k:k + n])[0]
    except ValueError as e:
        if 'beat estimate' not in str(e):
            raise
        low = [audio.rms_jump_db(left, right), audio.centroid_delta_norm(left, right), audio._seam_flux(left, right)[0], .193, 0., audio.chroma_cosine_distance(left, right, .5, .5)]
    return left, right, c.with_levels(low, left, right)


def score(lefts, rights, low, models):
    """{system: [seeds, seams]} for rendered 4 s sides and their 15 low features."""
    import seam_scorer as seam
    import torch
    encoder, parts = c.Encoder(), [slice(i, i + 16) for i in range(0, len(lefts), 16)]
    frames = dict(joint=np.concatenate([encoder.joint(lefts[p], rights[p]) for p in parts]),
                  apart=np.concatenate([np.concatenate([encoder.apart(lefts[p]), encoder.apart(rights[p])], axis=1) for p in parts]))
    low = torch.tensor(np.asarray(low, dtype=np.float32)).cuda()
    seam.LOW_NAMES = list(range(low.shape[1]))
    test, out = c.read_json(models / 'test_logits.json')['logits'], defaultdict(list)
    for path in sorted(models.glob('*_s*.pt')):
        saved = torch.load(path, map_location='cuda', weights_only=False)
        spec, z = saved['spec'], []
        if spec['arch'] == 'mfcc':
            continue
        model = seam.Scorer(768, spec['arch'], spec['width']).cuda().eval()
        model.load_state_dict(saved['state'])
        for p in [slice(i, i + 128) for i in range(0, len(lefts), 128)]:
            x = (torch.from_numpy(frames[spec['input']][p]).cuda().float() - saved['frame_mean']) / saved['frame_std']
            mask = torch.ones(len(x), c.FRAMES, dtype=torch.bool, device='cuda')
            with torch.inference_mode():
                z.append(model(dict(left=x[:, :c.FRAMES], right=x[:, c.FRAMES:], left_mask=mask, right_mask=mask, low=(low[p] - saved['low_mean']) / saved['low_std'])).cpu().numpy())
        out[re.sub(r'_s\d+$', '', path.stem)].append((np.concatenate(z) - np.mean(test[path.stem])) / np.std(test[path.stem]))
    return {k: np.array(v) for k, v in out.items()}


def main():
    import librosa
    from published_measures import RATE, grids
    parser = argparse.ArgumentParser()
    parser.add_argument('seams', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('--models', type=Path, default=c.ROOT / 'outputs/key_tempo_20261207')
    args = parser.parse_args()
    items, lefts, rights, low, clips = json.loads(args.seams.read_text(encoding='utf-8')), [], [], [], []
    for r in items:
        y, _ = librosa.load(c.ROOT / r['path'], sr=c.SR, mono=True)
        k, n = round(r['seam'] * c.SR), c.CONTEXT * c.SR
        if k < n or len(y) < k + n:
            raise SystemExit(f"{r['id']}: less than {c.CONTEXT} s next to the seam")
        for part, x in zip((lefts, rights, low), rendered(y, k)):
            part.append(x)
        y, k = librosa.load(c.ROOT / r['path'], sr=RATE, mono=True)[0], round(r['seam'] * RATE)
        clips.append(y[k - c.CONTEXT * RATE:k + c.CONTEXT * RATE])
    z, broken = score(np.stack(lefts), np.stack(rights), low, args.models), -np.array(grids(clips)['same_tempo'])
    best = final({k: v.mean(0) for k, v in z.items()}, broken)
    result = [dict(r, final=round(float(best[i]), 3), rhythm_break=round(float(broken[i]), 1), **{k: round(float(v[:, i].mean()), 3) for k, v in z.items()}, **{k + '_seeds': v[:, i].round(3).tolist() for k, v in z.items()})
              for i, r in enumerate(items)]
    args.scores.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(result), 'seams scored ->', args.scores)


if __name__ == '__main__':
    main()
