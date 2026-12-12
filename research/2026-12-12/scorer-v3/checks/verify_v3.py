"""Independent recomputation of scorer_v3's gate numbers from scores.json (written by evaluate), with code that shares nothing with
scorer_v3.py / identity_blind.py: AUCs by brute force, Spearman from scipy, D3 pairs re-derived from row ids."""
import json
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

out_dir = sys.argv[1]
S = json.load(open(f'{out_dir}/scores.json', encoding='utf-8'))
E = json.load(open(f'{out_dir}/evaluation.json', encoding='utf-8'))
SC = ['v1', 'v2', 'n4', 'v3']
problems = []


def close(name, mine, theirs, tol=2e-4):
    ok = abs(mine - theirs) <= tol
    if not ok:
        problems.append((name, mine, theirs))
    return ok


def auc(good, bad):
    g, b = np.asarray(good, float)[:, None], np.asarray(bad, float)[None, :]
    return float(((g > b).mean() + (g >= b).mean()) / 2)


def per_kind(rows, z, era=None):
    pos_of = lambda k: 'natural_moved' if k.startswith('f_') else 'partner_moved' if k.startswith('partner_') else 'natural'  # noqa: E731
    good, bad = defaultdict(list), defaultdict(list)
    for r, v in zip(rows, z):
        if r.get('production_view') == 'both' or (era and r.get('era3') != era):
            continue
        unit = (r['anchor_id'], (r.get('partner_type') or 'cross') if r['kind'].startswith('partner_') else None)
        if r['label']:
            good[unit, r['kind']].append(v)
        else:
            bad[r['kind']].append((unit, v))
    res = {}
    for kind, items in bad.items():
        units = {u for u, _ in items}
        res[kind] = auc([v for u in units for v in good[u, pos_of(kind)]], [v for _, v in items])
    return res


T1W = ['f_key', 'f_tempo', 'f_off', 'd_loud', 'a_beats', 'a_half']
T1B = ['partner_key', 'partner_tempo', 'partner_off']

# FMA
F = S['fma_test']
raw = [i for i, r in enumerate(F['rows']) if not r['levelled']]
lev = [i for i, r in enumerate(F['rows']) if r['levelled']]
mine = {}
for n in SC:
    z = np.array(F['scores'][n])
    pk = per_kind([F['rows'][i] for i in raw], z[raw])
    pl = per_kind([F['rows'][i] for i in lev], z[lev])
    t1 = np.mean([pk[k] for k in T1W + T1B])
    close(f'{n} fma t1_macro', t1, E['fma_test']['scorers'][n]['t1_macro'])
    for k in T1W + T1B:
        close(f'{n} fma {k}', pk[k], E['fma_test']['scorers'][n]['per_kind'][k])
    eras = {e: np.mean([v for k, v in per_kind([F['rows'][i] for i in raw], z[raw], e).items() if k in T1W]) for e in ('pre2000', '2000s', '2010s')}
    for e, v in eras.items():
        close(f'{n} fma era {e}', v, E['fma_test']['scorers'][n]['per_era_within_macro'][e])
    nat = {e: [z[i] for i in raw if F['rows'][i]['era3'] == e and F['rows'][i]['kind'] == 'natural'] for e in eras}
    for a, b in (('pre2000', '2010s'), ('pre2000', '2000s'), ('2000s', '2010s')):
        w = float(np.mean([(x > y) + .5 * (x == y) for x in nat[a] for y in nat[b]]))
        close(f'{n} natural {a}>{b}', w, E['fma_test']['scorers'][n]['natural_era_win'][f'{a}>{b}'])
    drop = np.mean([pk[k] for k in T1W + T1B if k != 'd_loud']) - np.mean([pl[k] for k in T1W + T1B if k != 'd_loud'])
    close(f'{n} levelled drop', drop, E['fma_test']['scorers'][n]['levelled_drop'])
    mine[n] = dict(t1=t1, eras=eras, drop=drop)

# D3
D = S['d3']
idx = {(r['song'], r['method'], r['cand'], r['kind']): i for i, r in enumerate(D['rows'])}
songs = sorted({r['song'] for r in D['rows']})
for n in SC + ['neg_seam_z', 'neg_seam_dB']:
    s = np.array(D['scores'][n])
    for m in ('M0', 'M1', 'M8'):
        pairs = [(s[idx[x, m, k, 'A_int']], s[idx[x, m, k, 'AB']]) for x in songs for k in range(1, 6) if (x, m, k, 'A_int') in idx and (x, m, k, 'AB') in idx]
        w = float(np.mean([(a > b) + .5 * (a == b) for a, b in pairs]))
        close(f'{n} d3 A_int>AB {m}', w, E['d3'][n][f'A_int_over_AB_{m}']['win'])
    for kind in ('AB', 'AB_lm'):
        pairs = [(s[idx[x, 'M1', k, kind]], s[idx[x, 'M0', k, kind]]) for x in songs for k in range(1, 6) if (x, 'M1', k, kind) in idx and (x, 'M0', k, kind) in idx]
        w = float(np.mean([(a > b) + .5 * (a == b) for a, b in pairs]))
        close(f'{n} d3 M1>M0 {kind}', w, E['d3'][n][f'M1_over_M0_{kind}']['win'])
    rhos = []
    for x in songs:
        for m in ('M0', 'M1', 'M8'):
            ii = [idx[x, m, k, 'AB'] for k in range(1, 6) if (x, m, k, 'AB') in idx]
            a, b = s[ii], -np.array([D['rows'][i]['ltas_ab'] for i in ii])
            if len(ii) > 2 and np.std(a) > 0 and np.std(b) > 0:
                rhos.append(spearmanr(a, b)[0])
    close(f'{n} d3 tone rho', float(np.mean(rhos)), E['d3'][n]['tone_toward_B_rho']['mean'])

# listening batch
B = S['batch']
groups = defaultdict(list)
for j, sp in enumerate(B['song_part']):
    groups[tuple(sp)].append(j)
for n in SC:
    s, l = np.array(B['scores'][n]), np.array(B['ltas_rri'])
    rho = [spearmanr(s[g], l[g])[0] if np.std(s[g]) > 0 and np.std(l[g]) > 0 else 0. for g in groups.values()]
    close(f'{n} batch c2a', float(np.mean(rho)), E['listening_batch'][n]['c2a_mean_rho'])
    e = np.array(B['eq_scores'][n])
    close(f'{n} batch eq', float(np.mean((e[:, 0] > e[:, 1]) + .5 * (e[:, 0] == e[:, 1]))), E['listening_batch'][n]['eq_toward_wins'])

# Music4All test: v1's 8 within-recording kinds (T1's "no worse than v1 - .03")
M = S['music4all_test']
WITHIN8 = ['a_beats', 'a_half', 'd_loud', 'd_skip', 'd_fade', 'f_key', 'f_tempo', 'f_off']
m4 = {}
for n in SC:
    pk = per_kind(M['rows'], np.array(M['scores'][n]))
    m4[n] = float(np.mean([pk[k] for k in WITHIN8]))
    close(f'{n} music4all within macro', m4[n], E['music4all_test'][n]['within_macro'])
    for k in T1B:
        close(f'{n} music4all {k}', pk[k], E['music4all_test'][n]['per_kind'][k])

# every gate again, from the numbers recomputed here (T5's two logistic baselines are taken from evaluation.json)
d3 = {}
for n in SC:
    s = np.array(D['scores'][n])
    w = {}
    for m in ('M0', 'M1'):
        p = [(s[idx[x, m, k, 'A_int']], s[idx[x, m, k, 'AB']]) for x in songs for k in range(1, 6) if (x, m, k, 'A_int') in idx and (x, m, k, 'AB') in idx]
        w['A_int_' + m] = float(np.mean([(a > b) + .5 * (a == b) for a, b in p]))
    for kind in ('AB', 'AB_lm'):
        p = [(s[idx[x, 'M1', k, kind]], s[idx[x, 'M0', k, kind]]) for x in songs for k in range(1, 6) if (x, 'M1', k, kind) in idx and (x, 'M0', k, kind) in idx]
        w['M1_' + kind] = float(np.mean([(a > b) + .5 * (a == b) for a, b in p]))
    rr = []
    for x in songs:
        for m in ('M0', 'M1', 'M8'):
            ii = [idx[x, m, k, 'AB'] for k in range(1, 6) if (x, m, k, 'AB') in idx]
            a, b = s[ii], -np.array([D['rows'][i]['ltas_ab'] for i in ii])
            if len(ii) > 2 and np.std(a) > 0 and np.std(b) > 0:
                rr.append(spearmanr(a, b)[0])
    w['rho'] = float(np.mean(rr))
    d3[n] = w
base = E['fma_test']['baselines']
for n in SC:
    f = E['fma_test']['scorers'][n]
    z = np.array(F['scores'][n])
    pk = per_kind([F['rows'][i] for i in raw], z[raw])
    bs, l = np.array(B['scores'][n]), np.array(B['ltas_rri'])
    c2a = float(np.mean([spearmanr(bs[g], l[g])[0] if np.std(bs[g]) > 0 and np.std(l[g]) > 0 else 0. for g in groups.values()]))
    e = np.array(B['eq_scores'][n])
    eq = float(np.mean((e[:, 0] > e[:, 1]) + .5 * (e[:, 0] == e[:, 1])))
    nat = {e3: [z[i] for i in raw if F['rows'][i]['era3'] == e3 and F['rows'][i]['kind'] == 'natural'] for e3 in ('pre2000', '2000s', '2010s')}
    era_win = [float(np.mean([(x > y) + .5 * (x == y) for x in nat[a] for y in nat[b]])) for a, b in (('pre2000', '2010s'), ('pre2000', '2000s'), ('2000s', '2010s'))]
    gates = dict(
        T1=all(pk[k] >= .80 for k in ('f_key', 'f_tempo', 'f_off', 'd_loud')) and all(pk[k] >= .70 for k in ('a_beats', 'a_half') + tuple(T1B)) and m4[n] >= m4['v1'] - .03,
        T2=max(mine[n]['eras'].values()) - min(mine[n]['eras'].values()) <= .05 and all(.40 <= v <= .60 for v in era_win),
        T3=d3[n]['A_int_M0'] >= .75 and d3[n]['A_int_M1'] >= .55 and d3[n]['M1_AB'] > .5 and d3[n]['M1_AB_lm'] > .5,
        T4=abs(d3[n]['rho']) < .20 and c2a < .20 and eq <= .60,
        T5=base['artifact_only_logistic']['t1_macro'] <= .60 and mine[n]['t1'] - base['low_only_logistic']['t1_macro'] >= .05 and mine[n]['drop'] <= .03)
    for g, v in gates.items():
        if bool(v) != E['gates'][n][g]:
            problems.append((f'{n} {g} gate', bool(v), E['gates'][n][g]))
    print(n, {g: bool(v) for g, v in gates.items()}, 'passed', sum(map(bool, gates.values())))
print('checked; problems:', problems if problems else 'none')
