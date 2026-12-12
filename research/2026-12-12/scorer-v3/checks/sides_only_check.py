"""After the review (2026-12-12 ~22:15): how far do `score_cuts.py --sides-only` scores (features from the two 4 s sides alone) move from the
full-context scores, on D3's cuts (AB, A_int, AB_lm), for v1 and v3? Same cached MERT frames (the 4 s sides are identical), only the low
features differ. Measures agreement; nothing is tuned or chosen on it."""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'research/2026-12-04/cross-era-module1/prototype')]
import cross_era_training as c  # noqa: E402
import identity_blind as ib  # noqa: E402
import scorer_v3 as v3  # noqa: E402
import score_cuts  # noqa: E402

KINDS = ('AB', 'A_int', 'AB_lm')


def job(item):
    import librosa
    (song, method, cand), rows, total = item
    y, _ = librosa.load(v3.D3_AUDIO / song / method / f'cand{cand}.wav', sr=c.SR, mono=True)
    n = int(total * c.SR)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    near, ctx, out = c.SIDE * c.SR, c.CONTEXT * c.SR, {}
    for r in rows:
        k, z = round(r['t'] * c.SR), y
        if r['kind'] == 'AB_lm':  # as scorer_v3.d3_job
            z = y.copy()
            z[k:k + ctx] *= np.sqrt(np.mean(y[k - near:k] ** 2) / max(np.mean(y[k:k + near] ** 2), 1e-12))
        out[r['id']] = [float(x) for x in score_cuts.sides_only(z, k)[2]]
    return out


if __name__ == '__main__':
    meta = c.read_json(v3.D3_AUDIO / 'seams.json')
    rows = [r for r in c.read_json(v3.D3 / 'seams.json') if r['kind'] in KINDS]
    by_file = defaultdict(list)
    for r in rows:
        by_file[r['song'], r['method'], r['cand']].append(r)
    low = {}
    with ProcessPoolExecutor(12) as pool:
        for part in pool.map(job, [(key, rs, meta[key[0]]['total']) for key, rs in by_file.items()], chunksize=4):
            low.update(part)
    models = {'v1': v3.SCORERS['v1']['folder'], 'v3': v3.SCORERS['v3']['folder']}
    cal = c.read_json(v3.OUT / 'calibration.json')['heads']
    scale = dict(v1=ib.frozen_scaling(), v3=cal['v3'])
    keep = lambda r: r['kind'] in KINDS  # noqa: E731
    rows_s, zs = ib.score_cached(models, (v3.D3,), keep, low_of=lambda r: low[r['id']])
    rows_f, zf = ib.score_cached(models, (v3.D3,), keep)
    assert [r['id'] for r in rows_s] == [r['id'] for r in rows_f]
    S = json.load(open(v3.OUT / 'scores.json', encoding='utf-8'))['d3']
    stored = {n: {r['id']: s for r, s in zip(S['rows'], S['scores'][n])} for n in models}
    at = {(r['song'], r['method'], r['cand'], r['kind']): i for i, r in enumerate(rows_s)}
    songs = sorted({r['song'] for r in rows_s})
    for n in models:
        full, side = ib.ensemble(zf[n], scale[n]), ib.ensemble(zs[n], scale[n])
        again = max(abs(full[i] - stored[n][r['id']]) for i, r in enumerate(rows_f))
        ab = [i for i, r in enumerate(rows_s) if r['kind'] == 'AB']
        within, top = [], []
        for x in songs:
            for m in v3.D3_METHODS:
                idx = [at[x, m, k, 'AB'] for k in range(1, 6) if (x, m, k, 'AB') in at]
                within.append(ib.spearman(full[idx], side[idx]))
                top.append(int(np.argmax(full[idx]) == np.argmax(side[idx])))

        def wins(s, a, b, m):
            p = [(s[at[x, m, k, a]], s[at[x, m2, k, b]]) for x in songs for k in range(1, 6) for m2 in [m if a != b else 'M0']
                 if (x, m, k, a) in at and (x, m2, k, b) in at]
            return round(float(np.mean([(u > v) + .5 * (u == v) for u, v in p])), 3)
        print(f'{n}: full scores reproduced (max diff {again:.4f}); AB cuts: Spearman(full, sides-only) = {ib.spearman(full[ab], side[ab]):.3f}, '
              f'mean |difference| = {np.mean(np.abs(full[ab] - side[ab])):.3f} SD; within song x method (5 candidates): mean Spearman '
              f'{np.nanmean(within):.3f}, same top candidate {np.mean(top):.3f} of {len(top)} groups')
        for name, s in (('full', full), ('sides-only', side)):
            print(f'   {name:10s} A_int>AB M0 {wins(s, "A_int", "AB", "M0")} M1 {wins(s, "A_int", "AB", "M1")} | M1>M0 AB {wins(s, "AB", "AB", "M1")} '
                  f'AB_lm {wins(s, "AB_lm", "AB_lm", "M1")}')
