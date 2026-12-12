r"""Owner's check of the paired challenge, written apart from tools/paired_challenge.py: recount every matched-pair win from the stored
scores with plain loops, redo the primary interval with another seed, and score a sample of rows through the teammates' CLI code path
(score_cuts.network_score with the scaling shipped in models/) to confirm the ensemble path.

  ..\final\.venv\Scripts\python.exe research\2026-12-12\scorer-v3\checks\challenge_check.py   (from module1-gpu/)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'research/2026-12-04/cross-era-module1/prototype')]
OUT = ROOT / 'outputs/scorer_v3_20261212/challenge'
rows = json.loads((OUT / 'rows.json').read_text(encoding='utf-8'))
scores = json.loads((OUT / 'scores.json').read_text(encoding='utf-8'))
res = json.loads((OUT / 'challenge.json').read_text(encoding='utf-8'))
fails = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  ({detail})' if detail else ''))
    if not ok:
        fails.append(name)


# 1. structure: every fault row has its G; seven versions per pair; scores for every row
pairs = defaultdict(dict)
for i, r in enumerate(rows):
    pairs[r['anchor_id'], r['partner_type']][r['version']] = i
check('seven versions per anchor-partner pair', all(len(v) == 7 for v in pairs.values()), f'{len(pairs)} pairs')
check('a score per row for every scorer and input', all(len(v) == len(rows) for v in scores.values()), f'{len(scores)} columns')

# 2. recount the wins (key faults: both filters) and compare with challenge.json
worst = 0.
for col, s in scores.items():
    for side in ('right', 'left'):
        rates = []
        for f in ('key', 'tempo', 'off'):
            w = n = 0
            for p, v in pairs.items():
                r = rows[v[f'{side}_{f}']]
                if f == 'key' and not (r['keep_key_right'] and r['keep_key_left']):
                    continue
                a, b = s[v['G']], s[v[f'{side}_{f}']]
                w += 1. if a > b else .5 if a == b else 0.
                n += 1
            rates.append(w / n)
            worst = max(worst, abs(w / n - res['all_pairs']['both']['scorers'][col][side][f]['win']))
        worst = max(worst, abs(np.mean(rates) - res['all_pairs']['both']['scorers'][col][side]['macro']['win']))
check('every win rate recounted from the stored scores', worst < .003, f'largest gap {worst:.4f} (stored scores are rounded to 1e-5)')

# 3. the primary difference and its interval with another seed and more draws
anchors = sorted({a for a, _ in pairs})


def per_anchor(col, side):
    out = {a: {f: [0., 0] for f in ('key', 'tempo', 'off')} for a in anchors}
    for (a, t), v in pairs.items():
        for f in ('key', 'tempo', 'off'):
            r = rows[v[f'{side}_{f}']]
            if f == 'key' and not (r['keep_key_right'] and r['keep_key_left']):
                continue
            x, y = scores[col][v['G']], scores[col][v[f'{side}_{f}']]
            out[a][f][0] += 1. if x > y else .5 if x == y else 0.
            out[a][f][1] += 1
    return out


def macro_of(stats, idx):
    return np.mean([sum(stats[anchors[i]][f][0] for i in idx) / sum(stats[anchors[i]][f][1] for i in idx) for f in ('key', 'tempo', 'off')])


v3l, v1l = per_anchor('v3 full', 'left'), per_anchor('v1 full', 'left')
point = macro_of(v3l, range(len(anchors))) - macro_of(v1l, range(len(anchors)))
rng = np.random.default_rng(12345)
draws = []
for _ in range(4000):
    idx = rng.integers(0, len(anchors), len(anchors))
    draws.append(macro_of(v3l, idx) - macro_of(v1l, idx))
lo, hi = np.percentile(draws, [2.5, 97.5])
prim = res['primary']
check('primary point estimate', abs(point - prim['diff']) < .003, f'{point:.4f} vs {prim["diff"]}')
check('primary interval with another seed', abs(lo - prim['ci'][0]) < .015 and abs(hi - prim['ci'][1]) < .015, f'[{lo:.4f}, {hi:.4f}] vs {prim["ci"]}')
check('primary reading follows the rule', prim['reading'] == ('survives' if prim['ci'][0] > 0 else 'collapses'), prim['reading'])

# 4. the teammates' CLI path gives the same scores (v1, v3; full input) on a sample of rows
import torch  # noqa: E402
import cross_era_training as c  # noqa: E402
import identity_blind as ib  # noqa: E402
import score_cuts  # noqa: E402
pick = list(range(0, len(rows), 7))[:256]
apart, joint = ib.read_frames(OUT, 'frames.f16', c.FRAMES), ib.read_frames(OUT, 'joint.f16', 2 * c.FRAMES)
frames = dict(joint=np.array(joint[pick]), apart=np.concatenate([np.array(apart[[rows[i]['left'] for i in pick]]), np.array(apart[[rows[i]['right'] for i in pick]])], axis=1))
for name in ('v1', 'v3'):
    got = score_cuts.network_score(*score_cuts.load_scorer(name), frames, [rows[i]['low'] for i in pick])
    gap = float(np.max(np.abs(got - np.array([scores[f'{name} full'][i] for i in pick]))))
    check(f'{name}: the CLI path gives the stored scores', gap < .002, f'max gap {gap:.5f} on {len(pick)} rows')
torch.cuda.empty_cache()

# 5. levels: the eight level features of a fault version against its G (clamped input sets them equal)
for side in ('right', 'left'):
    gaps = [abs(rows[v[f'{side}_{f}']]['low'][8] - rows[v['G']]['low'][8]) for v in pairs.values() for f in ('key', 'tempo', 'off')]
    print(f'info: {side}-side faults, |level gap over 3.9 s| against G: mean {np.mean(gaps):.2f} dB, 95th percentile {np.percentile(gaps, 95):.2f} dB')

print('ALL PASS' if not fails else f'FAILED: {fails}')
