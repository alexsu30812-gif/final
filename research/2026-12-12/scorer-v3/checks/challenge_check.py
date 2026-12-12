r"""Owner's check of the paired challenge, written apart from tools/paired_challenge.py: recount the matched-pair wins of every table in
challenge.json (key rules both / own / all, and the same-era and other-era tables) from the stored scores with plain loops, redo the
primary interval with another seed (4,000 draws), and score every row, for v1 and v3 and all three inputs, through the teammates' CLI
code path (score_cuts.network_score with the scaling shipped in models/), with the clamped level features rebuilt here.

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
FAULTS, SIDES = ('key', 'tempo', 'off'), ('right', 'left')
LEVEL = [0, 6, 7, 8, 9, 10, 11, 12]  # rms jump, the three window jumps and their sizes, |rms jump| (with_levels' order)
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


def key_ok(r, rule):
    if rule == 'all':
        return True
    if rule == 'own':
        return r['keep_key_right'] if r['side'] == 'right' else r['keep_key_left']
    return r['keep_key_right'] and r['keep_key_left']


def rate(col, side, f, rule, ptype=None):
    w = n = 0
    for (a, t), v in pairs.items():
        if ptype and t != ptype:
            continue
        r = rows[v[f'{side}_{f}']]
        if f == 'key' and not key_ok(r, rule):
            continue
        x, y = scores[col][v['G']], scores[col][v[f'{side}_{f}']]
        w += 1. if x > y else .5 if x == y else 0.
        n += 1
    return w / n


# 2. recount every win rate, macro and difference to v1 in every table of challenge.json
tables = [(f'all_pairs/{rule}', res['all_pairs'][rule], rule, None) for rule in ('both', 'own', 'all')] + \
         [(f'{t}_era_partner', res[f'{t}_era_partner'], 'both', t) for t in ('same', 'cross')]
for name, table, rule, ptype in tables:
    worst, cells = 0., 0
    for col in scores:
        for side in SIDES:
            rates = [rate(col, side, f, rule, ptype) for f in FAULTS]
            for f, v in zip(FAULTS, rates):
                worst = max(worst, abs(v - table['scorers'][col][side][f]['win']))
                cells += 1
            worst = max(worst, abs(np.mean(rates) - table['scorers'][col][side]['macro']['win']))
    for key, d in table['minus_v1'].items():
        scorer, inp, side = key.split(' ')
        mine = np.mean([rate(f'{scorer.split("-")[0]} {inp}', side, f, rule, ptype) for f in FAULTS]) - \
            np.mean([rate(f'v1 {inp}', side, f, rule, ptype) for f in FAULTS])
        worst = max(worst, abs(mine - d['diff']))
    check(f'{name}: every win rate, macro and difference to v1 recounted', worst < .003, f'{cells} cells, largest gap {worst:.4f} (stored scores are rounded to 1e-5)')

# 3. the primary difference and its interval with another seed (4,000 draws)
anchors = sorted({a for a, _ in pairs})


def per_anchor(col, side):
    out = {a: {f: [0., 0] for f in FAULTS} for a in anchors}
    for (a, t), v in pairs.items():
        for f in FAULTS:
            r = rows[v[f'{side}_{f}']]
            if f == 'key' and not key_ok(r, 'both'):
                continue
            x, y = scores[col][v['G']], scores[col][v[f'{side}_{f}']]
            out[a][f][0] += 1. if x > y else .5 if x == y else 0.
            out[a][f][1] += 1
    return out


def macro_of(stats, idx):
    return np.mean([sum(stats[anchors[i]][f][0] for i in idx) / sum(stats[anchors[i]][f][1] for i in idx) for f in FAULTS])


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

# 4. the teammates' CLI path gives the stored scores for every row (G and fault rows), v1 and v3, all three inputs
import torch  # noqa: E402
import cross_era_training as c  # noqa: E402
import identity_blind as ib  # noqa: E402
import score_cuts  # noqa: E402
apart, joint = ib.read_frames(OUT, 'frames.f16', c.FRAMES), ib.read_frames(OUT, 'joint.f16', 2 * c.FRAMES)
g_low = {k: rows[v['G']]['low'] for k, v in pairs.items()}


def clamped(r):
    low = list(r['low'])
    for i in LEVEL:
        low[i] = g_low[r['anchor_id'], r['partner_type']][i]
    return low


low_of = dict(full=lambda r: r['low'], clamped=clamped, sides_only=lambda r: r['low4'])
for name in ('v1', 'v3'):
    heads = score_cuts.load_scorer(name)
    for inp, f in low_of.items():
        got = []
        for lo_ in range(0, len(rows), 256):
            part = rows[lo_:lo_ + 256]
            frames = dict(joint=np.array(joint[lo_:lo_ + 256]),
                          apart=np.concatenate([np.array(apart[[r['left'] for r in part]]), np.array(apart[[r['right'] for r in part]])], axis=1))
            got.append(score_cuts.network_score(*heads, frames, [f(r) for r in part]))
        gap = float(np.max(np.abs(np.concatenate(got) - np.array(scores[f'{name} {inp}']))))
        check(f'{name} {inp}: the CLI path gives the stored scores', gap < .002, f'max gap {gap:.5f} on all {len(rows)} rows')
torch.cuda.empty_cache()

# 5. levels: the 3.9 s level feature of a fault version against its G (information; clamped input sets the eight level features equal)
for side in ('right', 'left'):
    gaps = [abs(rows[v[f'{side}_{f}']]['low'][8] - rows[v['G']]['low'][8]) for v in pairs.values() for f in FAULTS]
    print(f'info: {side}-side faults, |level gap over 3.9 s| against G: mean {np.mean(gaps):.2f} dB, 95th percentile {np.percentile(gaps, 95):.2f} dB')

print('ALL PASS' if not fails else f'FAILED: {fails}')
