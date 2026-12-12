"""After the review: how does the strict beat rule (score_cuts.py --beat) behave when it reads 4 s a side (--sides-only) instead of 8 s?
D3: real seams (AB) and natural cuts inside A (A_int), per method. The 8 s numbers should reproduce the evaluation's AB pass rates.
Nothing is tuned or chosen on it. usage: python beat_sides_check.py <module1-gpu folder>"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'research/2026-12-04/cross-era-module1/prototype')]
import cross_era_training as c  # noqa: E402
import score_seams  # noqa: E402
import scorer_v3 as v3  # noqa: E402
from published_measures import RATE, grids  # noqa: E402

if __name__ == '__main__':
    import librosa
    rows = [r for r in c.read_json(v3.D3 / 'seams.json') if r['kind'] in ('AB', 'A_int')]
    audio, clips = {}, {8: [], 4: []}
    for r in rows:
        key = (r['song'], r['method'], r['cand'])
        if key not in audio:
            audio = {key: librosa.load(v3.D3_AUDIO / r['song'] / r['method'] / f"cand{r['cand']}.wav", sr=RATE, mono=True)[0]}
        y, k = audio[key], round(r['t'] * RATE)
        assert k >= 8 * RATE and k + 8 * RATE <= len(y), r['id']
        for s in clips:
            clips[s].append(y[k - s * RATE:k + s * RATE])
    ok = {s: np.array([-v <= score_seams.BROKEN for v in grids(clips[s])['same_tempo']]) for s in clips}
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['kind'], r['method']].append(i)
    print(f'{len(rows)} cuts; pass rate of the strict beat rule with 8 s / 4 s a side, and agreement between the two')
    for (kind, method), idx in sorted(groups.items()):
        a, b = ok[8][idx], ok[4][idx]
        print(f'  {kind:5s} {method}: n {len(idx):3d}  8 s {a.mean():.3f}  4 s {b.mean():.3f}  same decision {np.mean(a == b):.3f}  '
              f'(pass at 8 s, fail at 4 s: {np.sum(a & ~b)}; fail at 8 s, pass at 4 s: {np.sum(~a & b)})')
