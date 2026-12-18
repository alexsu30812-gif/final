r"""Module 1's seam scorer for any audio: the teammates' interface (MODULE1_GUIDE.md, section 6).

  python tools/score_cuts.py --cuts cuts.jsonl --out scores.csv [--scorer NAME] [--also NAME ...] [--beat [--beat-short]] [--sides-only]

cuts.jsonl  one JSON object per line: {"id": "...", "wav": "path/to/file.wav", "t": 12.0}  (seam time in seconds; any sample rate,
            mono or stereo; at least 8 s of audio on each side of t, because the low features read an 8 s beat context; with --sides-only
            4 s, for short clips such as the 12 s m2a clips: then every cut of the run is scored from its two 4 s sides alone, the beat
            phase gap and tempo step take their training means and the chroma compares half a second, as tools/score_seams.py does for
            music without a steady beat, and --beat reads 4 s a side; agreement with full-context scores: MODULE1_SCORER.md)
            With --beat-short (full mode), a cut with 4 to 8 s on a side, such as B going back into a short outro, gets the beat rule
            alone and no seam score, read on exactly one window that natural cuts in real music were measured with: 8 s before and
            4 s after the seam when 8 s come before it, else 6 s a side, else 4 s a side. Other cuts are scored as before.
scores.csv  id, score (the chosen scorer), one column per --also scorer, rms_jump_db (right side minus left side, .4 s next to the seam),
            with --beat also rhythm_break and beat_ok (the strict beat rule of score_seams.py, Beat This!), beat_p and beat_window
            (below), mode (full or sides-only), and note (why a cut was skipped, or that it got the beat rule alone)

beat_ok is the rule the listening test froze (rhythm_break over 2 fails). On natural cuts in real music (the FMA test songs, 12/18) it fails
about 30% of the time, at 8 s a side as at 4 s, and it fails about 80% of synthetic beat faults (half a beat late, a tempo step, a skip):
a failed check means "listen to this join", not "broken". beat_p is a smoothed upper-tail rank of the break among those 597 natural cuts,
read with the same window (models/beat_reference.json): (1 + how many break at least this much) / 598. It is 1 for no break at all, about
.5 for a small break that half of the natural cuts reach, and .10 for a break that about one natural cut in ten reaches; only its low end
says much. It is neither the probability of a bad join nor a severity that listeners have confirmed. The reference was read from 24 kHz
decodes and this tool reads 32 kHz; Beat This! resamples both to 22.05 kHz. beat_window: the seconds read before and after the seam,
always one of the reference's windows.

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
REFERENCE = MODELS / 'beat_reference.json'  # natural cuts in real music, per window: research/2026-12-18/experiments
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


def beat_breaks(pairs):
    """rhythm_break of (left, right) audio pairs at published_measures.RATE, the seam between them, each side tracked by itself as
    published_measures.grids does (Beat This! final0, no DBN): for --beat-short cuts, whose two sides need not be the same length."""
    import os
    import torch
    import published_measures as pm
    os.environ.setdefault('TORCH_HOME', str(c.ROOT.parent / 'final/third_party/torch'))
    sys.path.append(str(c.ROOT.parent / 'final/.venv-prep/Lib/site-packages'))  # where Beat This! is, as in published_measures.grids
    from beat_this.inference import Audio2Beats
    track, out = Audio2Beats(checkpoint_path='final0', device='cuda', dbn=False), []
    with torch.inference_mode():
        for pair in pairs:
            odds = [torch.sigmoid(track.spect2frames(track.signal2spect(np.ascontiguousarray(x, dtype=np.float32), pm.RATE))[0]).double().cpu().numpy()
                    for x in pair]
            out.append(pm.rhythm_break(*odds))
    return out


SHORT_WINDOWS = ((8, 4), (6, 6), (4, 4))  # (s before, s after) of models/beat_reference.json that --beat-short reads, in this order


def short_window(before, after):
    """The first window of SHORT_WINDOWS that fits a seam with `before` and `after` seconds of audio, or None (a side under 4 s). It is
    measured exactly, so beat_p compares the seam with natural cuts read the same way; a short side before the seam never gets (8, 4)."""
    for window in SHORT_WINDOWS:
        if before >= window[0] and after >= window[1]:
            return window
    return None


def plan_cut(t, n_y, n_yb, need, beat_short, sr, rate):
    """How a cut at t seconds is read: 'full' (a seam score, and with --beat the beat rule on `need` s a side), a --beat-short window
    (s before, s after), or None (skipped). n_y: samples at the scorer's rate sr; n_yb: samples at the beat rule's rate (None without
    --beat). The full context has to fit at both rates, so a seam time that rounds to another sample at 32 kHz, or a resampled clip one
    sample short, never gives a shorter or shifted beat window: such a cut gets a short window (--beat-short) or is skipped."""
    k = round(t * sr)
    fits = need * sr <= k <= n_y - need * sr
    if n_yb is None:
        return 'full' if fits else None
    kb = round(t * rate)
    if fits and need * rate <= kb <= n_yb - need * rate:
        return 'full'
    return short_window(kb / rate, (n_yb - kb) / rate) if beat_short else None


def short_pair(y, k, window, rate):
    """Exactly window[0] s before and window[1] s after sample k of y (at `rate`): the two sides --beat-short tracks."""
    left, right = y[k - window[0] * rate:k], y[k:k + window[1] * rate]
    assert k >= window[0] * rate and len(left) == window[0] * rate and len(right) == window[1] * rate, (k, len(y), window)
    return left, right


def beat_p(breaks, windows):
    """(1 + the natural cuts in real music whose rhythm_break is at least the seam's) / (1 + their number), at each seam's window."""
    ref = json.loads(REFERENCE.read_text(encoding='utf-8'))['windows']
    return [(1 + int(np.sum(np.asarray(ref[w]) >= round(float(x), 4)))) / (1 + len(ref[w])) for x, w in zip(breaks, windows)]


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
    parser.add_argument('--beat-short', action='store_true', help='with --beat: a cut with 4 to 8 s on a side gets the beat rule alone, no seam score')
    parser.add_argument('--sides-only', action='store_true', help='score from the two 4 s sides alone (clips with less than 8 s on a side)')
    args = parser.parse_args()
    if args.beat_short and not args.beat:
        parser.error('--beat-short needs --beat')
    if args.beat_short and args.sides_only:
        parser.error('--beat-short is for full mode: with --sides-only every cut needs only 4 s a side')
    cuts = [json.loads(line) for line in args.cuts.read_text(encoding='utf-8').splitlines() if line.strip()]
    need = c.SIDE if args.sides_only else c.CONTEXT
    n = need * c.SR
    RATE = None
    if args.beat:
        from published_measures import RATE
    lefts, rights, low, kept, notes, clips, pairs, read = [], [], [], [], {}, [], [], []
    for i, cut in enumerate(cuts):
        y, _ = librosa.load(cut['wav'], sr=c.SR, mono=True)
        t = float(cut['t'])
        yb = librosa.load(cut['wav'], sr=RATE, mono=True)[0] if args.beat else None
        plan = plan_cut(t, len(y), None if yb is None else len(yb), need, args.beat_short, c.SR, RATE)
        if plan is None:
            k = round(t * c.SR)
            if n <= k <= len(y) - n:
                notes[i] = f'needs {need} s of audio on each side of the seam at the 32 kHz the beat rule reads too (it is a sample short there)'
            elif args.beat_short:
                notes[i] = 'needs 4 s of audio on each side of the seam for --beat-short (8 s for a seam score)'
            else:
                notes[i] = f'needs {need} s of audio on each side of the seam' + ('' if args.sides_only else ' (or use --sides-only; --beat-short '
                                                                                                        'gives a cut with 4 s a side the beat rule alone)')
            continue
        if plan != 'full':
            pairs.append(short_pair(yb, round(t * RATE), plan, RATE))
            read.append((i, f'{plan[0]},{plan[1]}'))
            notes[i] = f'beat rule only, on {plan[0]} s before and {plan[1]} s after the seam: no seam score'
            continue
        k = round(t * c.SR)
        left, right, lo = sides_only(y, k) if args.sides_only else score_seams.rendered(y, k)
        lefts.append(left)
        rights.append(right)
        low.append(lo)
        kept.append(i)
        if args.beat:
            kb = round(t * RATE)
            clip = yb[kb - need * RATE:kb + need * RATE]
            assert len(clip) == 2 * need * RATE, (cut['id'], len(clip))
            clips.append(clip)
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
            columns['beat_p'] = beat_p(columns['rhythm_break'], [f'{need},{need}'] * len(kept))
    beat = {}  # --beat-short cuts: index -> (rhythm_break, beat_p, window)
    if read:
        breaks = beat_breaks(pairs)
        beat = {i: (b, p, w) for (i, w), b, p in zip(read, breaks, beat_p(breaks, [w for _, w in read]))}
    at = {i: j for j, i in enumerate(kept)}
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        names = [args.scorer] + [a for a in args.also if a != args.scorer]
        w = csv.writer(f)
        beat_head = ['rhythm_break', 'beat_ok', 'beat_p', 'beat_window'] if args.beat else []
        w.writerow(['id', 'score'] + names[1:] + ['rms_jump_db'] + beat_head + ['mode', 'note'])
        mode = 'sides-only' if args.sides_only else 'full'
        for i, cut in enumerate(cuts):
            if i in beat:
                b, p, window = beat[i]
                w.writerow([cut['id'], ''] + [''] * (len(names) - 1) + [''] + [f'{b:.2f}', int(b <= score_seams.BROKEN), f'{p:.3f}', window]
                           + [mode, notes[i]])
                continue
            if i not in at:
                w.writerow([cut['id'], ''] + [''] * (len(names) - 1) + [''] + [''] * len(beat_head) + [mode, notes[i]])
                continue
            j = at[i]
            row = [cut['id']] + [f'{columns[name][j]:.4f}' for name in names] + [f'{low[j][6]:.2f}']
            if args.beat:
                row += [f"{columns['rhythm_break'][j]:.2f}", int(columns['rhythm_break'][j] <= score_seams.BROKEN), f"{columns['beat_p'][j]:.3f}",
                        f'{need},{need}']
            w.writerow(row + [mode, ''])
    print(f"{len(kept)} of {len(cuts)} cuts scored with {names}, mode {'sides-only' if args.sides_only else 'full'}"
          + (f'; {len(beat)} more with the beat rule alone (--beat-short)' if args.beat_short else '') + f' -> {args.out}')


if __name__ == '__main__':
    main()
