r"""Paired partner challenge (Codex round 1, Part D): plan research/2026-12-12/scorer-v3/CHALLENGE.md, written before the run.

Frozen heads (v1, v2, n4, v3), valid split, clean view. Per valid anchor and each of its two partners (same era, other era; drawn exactly as
scorer_v3.partner_job): one good seam G (v3's partner_moved) and six bad ones with a musical fault on one side only, the other side being
G's very audio. Right side, as v3's training rows: the partner moved the other way in key or tempo, or started 1/4-3/4 of a beat late.
Left side, new: the anchor moved the other way in key or tempo, or ending 1/4-3/4 of a beat late. Every side of every version goes through
the same stretcher with a move of the same size; every right side is at the anchor's own continuation level over 4 s (as v3), every left
side at G's left level over 4 s. Matched-pair wins (score G > score fault) by scorer, fault and side, with intervals resampling anchors,
for three inputs to the same heads: full, the eight level features clamped to G's, and the low features of score_cuts.py --sides-only.
Nothing is trained, tuned or thresholded; no test rows and no one's answers are read.

From module1-gpu/ with ..\final\.venv\Scripts\python.exe:
  tools\paired_challenge.py build   the seams, their MERT frames and low features   -> outputs/scorer_v3_20261212/challenge
  tools\paired_challenge.py score   the four scorers, three inputs, the statistics  -> .../challenge/challenge.json and scores.json
"""
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'research/2026-12-04/cross-era-module1/prototype')]
import cross_era_training as c  # noqa: E402
import identity_blind as ib  # noqa: E402
import key_tempo_seams as key_tempo  # noqa: E402
import scorer_v3 as v3  # noqa: E402

OUT = v3.OUT / 'challenge'
FAULTS = ('key', 'tempo', 'off')
SIDES = ('right', 'left')
INPUTS = ('full', 'clamped', 'sides_only')
V3_KIND = dict(G='partner_moved', right_key='partner_key', right_tempo='partner_tempo', right_off='partner_off')


def job(args):
    import audio_features as audio
    import score_cuts
    a, p, ptype, meta, spot, drawn = args
    g, phase = c.rng_for('key and tempo', a['source_id']), meta['defects']['phase']
    semitones, jump = int(g.choice(np.arange(1, 7), p=[.25, .25, .15, .15, .1, .1])), float(g.uniform(.05, .12))  # partner_job's draw
    pitch, tempo = g.choice([-1, 1]) * semitones / 2, g.choice([-1, 1]) * np.log(1 + jump) / 2
    flipped, late = str(g.choice(['left', 'right'])), float(g.uniform(.25, .75))
    if (semitones, round(jump, 3), round(late, 2), flipped) != (drawn['semitones'], drawn['jump'], drawn['late'], drawn['flipped']):
        raise RuntimeError(f"{a['source_id']}: the key_tempo draw is not reproduced")
    load = lambda s: np.load(key_tempo.RUN / 'clips' / f'{s}.npy').astype(np.float32)  # noqa: E731
    y, yp = load(a['source_id']), load(p['source_id'])
    at, at_p, match = a['points'][spot] + phase * a['period'], p['points'][spot] + phase * p['period'], p['period'] / a['period']
    near, k = c.SIDE * c.SR, round(at * c.SR)
    level = float(np.sqrt(np.mean(y[k:k + near] ** 2)))
    base = dict(anchor_id=a['source_id'], partner=p['source_id'], partner_type=ptype, era=c.era(a['cell']), semitones=semitones,
                jump=round(jump, 3), late=round(late, 2))
    waves, keys, rows = [], {}, []

    def store(x):
        h = hashlib.sha1(x.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(x)
        return keys[h]
    try:
        lefts = dict(G=key_tempo.moved(y, at, 'left', pitch, float(np.exp(tempo))),
                     key=key_tempo.moved(y, at, 'left', -pitch, float(np.exp(tempo))),
                     tempo=key_tempo.moved(y, at, 'left', pitch, float(np.exp(-tempo))),
                     off=key_tempo.moved(y, at + late * a['period'], 'left', pitch, float(np.exp(tempo))))
        rights = dict(G=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(tempo))),
                      key=key_tempo.moved(yp, at_p, 'right', -pitch, float(match * np.exp(tempo))),
                      tempo=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(-tempo))),
                      off=key_tempo.moved(yp, at_p + late * p['period'], 'right', pitch, float(match * np.exp(tempo))))
        if min(np.sqrt(np.mean(x[:near] ** 2)) for x in rights.values()) < 1e-5 or min(np.sqrt(np.mean(x[-near:] ** 2)) for x in lefts.values()) < 1e-5:
            raise ValueError('silent side')
        rights = {f: (x * (level / np.sqrt(np.mean(x[:near] ** 2)))).astype(np.float32) for f, x in rights.items()}  # as partner_job
        target = np.sqrt(np.mean(lefts['G'][-near:] ** 2))
        lefts = {f: x if f == 'G' else (x * (target / np.sqrt(np.mean(x[-near:] ** 2)))).astype(np.float32) for f, x in lefts.items()}
        end, start = ib.chroma(lefts['G'][-near:]), ib.chroma(rights['G'][:near])
        keep = dict(right=bool(float(end @ ib.chroma(rights['key'][:near])) < float(end @ start)),  # partner_job's key filter
                    left=bool(float(ib.chroma(lefts['key'][-near:]) @ start) < float(end @ start)))  # the same, judged on the left
        versions = dict(G=(lefts['G'], rights['G']))
        for side in SIDES:
            for f in FAULTS:
                versions[f'{side}_{f}'] = (lefts['G'], rights[f]) if side == 'right' else (lefts[f], rights['G'])
        for name, (lc, rc) in versions.items():
            left, right = audio.render_sides(lc[-near:], rc[:near])
            low, _ = audio.low_features(left, right, lc, rc)
            low4 = score_cuts.sides_only(np.concatenate([lc[-near:], rc[:near]]), near)[2]
            rows.append(dict(base, version=name, side=None if name == 'G' else name.split('_')[0], fault=None if name == 'G' else name.split('_')[1],
                             left=store(left), right=store(right), low=c.with_levels(low, left, right), low4=[float(v) for v in low4],
                             keep_key_right=keep['right'], keep_key_left=keep['left']))
    except ValueError as e:
        return dict(base, rejected=str(e))
    return dict(base, rows=rows, waves=np.stack(waves))


def build():
    if (OUT / 'rows.json').exists():
        raise SystemExit('challenge/rows.json exists; refusing to overwrite')
    OUT.mkdir(parents=True, exist_ok=True)
    begun, run = time.monotonic(), key_tempo.RUN
    meta, first = c.read_json(run / 'anchors.json'), {r['anchor_id']: r for r in reversed(c.read_json(run / 'seams.json'))}
    sources = {r['source_id']: r for r in c.read_json(run / 'sources.json') if 'rejected' not in r}
    drawn = {r['anchor_id']: r for r in c.read_json(key_tempo.OUT / 'seams.json') if r['kind'] == 'natural_moved' and r['production_view'] == 'clean'}
    jobs, counts = [], Counter()
    for s, m in meta.items():
        a = sources[s]
        if a['split'] != 'valid':
            continue
        counts['valid anchors'] += 1
        if s not in drawn:
            counts['no key_tempo draw (rejected there)'] += 1
            continue
        for ptype, role in v3.PTYPES.items():
            partner = m['partners'][role]
            if partner['tempo_gap'] > .06:
                counts[f'{ptype} partner tempo gap over 6 %'] += 1
            else:
                jobs.append((a, sources[partner['source_id']], ptype, m, first[s]['boundary_type'], drawn[s]))
    encoder, rows, offset = c.Encoder(), [], 0
    with ProcessPoolExecutor(12) as pool, open(OUT / 'frames.f16', 'wb') as frames, open(OUT / 'joint.f16', 'wb') as joint:
        for n, item in enumerate(pool.map(job, jobs)):
            if 'rejected' in item:
                counts[f"rejected: {item['rejected'][:60]}"] += 1
                continue
            f = encoder.apart(item['waves'])
            f.tofile(frames)
            encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
            rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
            offset += len(f)
            if (n + 1) % 40 == 0:
                print(f'{n + 1} of {len(jobs)} anchor-partner pairs, {time.monotonic() - begun:.0f} s', flush=True)
    c.write_json(OUT / 'rows.json', rows)
    # G and the right-side faults must be v3's own valid rows (clean view): same draw, same code path
    stored = {(r['anchor_id'], r['partner_type'], r['kind']): r for r in c.read_json(v3.PARTNERS / 'seams.json')
              if r['split'] == 'valid' and r['production_view'] == 'clean'}
    gaps = [float(np.max(np.abs(np.array(r['low']) - stored[r['anchor_id'], r['partner_type'], V3_KIND[r['version']]]['low'])))
            for r in rows if r['version'] in V3_KIND and (r['anchor_id'], r['partner_type'], V3_KIND[r['version']]) in stored]
    mine_key = {(r['anchor_id'], r['partner_type']) for r in rows if r['version'] == 'right_key' and r['keep_key_right']}
    v3_key = {(a, t) for (a, t, k) in stored if k == 'partner_key'}
    pairs = {(r['anchor_id'], r['partner_type']) for r in rows}
    report = dict(counts=dict(sorted(counts.items())), pairs=len(pairs), anchors=len({a for a, _ in pairs}), rows=dict(Counter(r['version'] for r in rows)),
                  unique_sides=offset, key_kept=dict(right=sum(r['keep_key_right'] for r in rows if r['version'] == 'G'),
                                                     left=sum(r['keep_key_left'] for r in rows if r['version'] == 'G'),
                                                     both=sum(r['keep_key_right'] and r['keep_key_left'] for r in rows if r['version'] == 'G')),
                  reproduced_v3_rows=len(gaps), v3_rows_expected=sum(1 for (a, t, k) in stored if (a, t) in pairs and k in V3_KIND.values()),
                  max_low_feature_gap_to_v3_rows=max(gaps) if gaps else None, key_filter_same_as_v3=mine_key == {x for x in v3_key if x in pairs},
                  seconds=round(time.monotonic() - begun))
    c.write_json(OUT / 'build_report.json', report)
    print(json.dumps(report, indent=1))


def scores_of(rows):
    """{(scorer, input): ensemble scores in row order}, as scorer_v3.evaluate scales them (v1: its frozen scaling; v2, n4, v3: R_cal)."""
    import torch
    apart, joint = ib.read_frames(OUT, 'frames.f16', c.FRAMES), ib.read_frames(OUT, 'joint.f16', 2 * c.FRAMES)
    assert len(joint) == len(rows), (len(joint), len(rows))
    cal = c.read_json(v3.OUT / 'calibration.json')['heads']
    scale = dict(v1=ib.frozen_scaling(), v2=cal['v2'], n4=cal['n4'], v3=cal['v3'])
    g_low = {(r['anchor_id'], r['partner_type']): r['low'] for r in rows if r['version'] == 'G'}

    def clamped(r):
        low = list(r['low'])
        for i in ib.LEVEL:
            low[i] = g_low[r['anchor_id'], r['partner_type']][i]
        return low
    low_of = dict(full=lambda r: r['low'], clamped=clamped, sides_only=lambda r: r['low4'])
    out = {}
    for n in v3.SCORERS:
        hs = ib.heads(v3.SCORERS[n]['folder'])
        for inp in INPUTS:
            low, z = torch.tensor(np.array([low_of[inp](r) for r in rows], dtype=np.float32)).cuda(), {}
            for key, s in hs.items():
                part = []
                for lo in range(0, len(rows), 128):
                    if s['spec']['input'] == 'joint':
                        x = torch.from_numpy(np.array(joint[lo:lo + 128])).cuda().float()
                    else:
                        x = torch.cat([torch.from_numpy(np.array(apart[[r[k] for r in rows[lo:lo + 128]]])).cuda().float() for k in ('left', 'right')], 1)
                    part.append(ib.run_head(s, x, low[lo:lo + 128]))
                z[key] = np.concatenate(part)
            out[n, inp] = ib.ensemble(z, scale[n])
    return out


def tables(rows, net, keep_pair=lambda r: True, n_boot=10000, seed=0):
    """Per scorer and input: wins by side and fault, the macro per side, and paired differences; intervals resample anchors."""
    g = {(r['anchor_id'], r['partner_type']): i for i, r in enumerate(rows) if r['version'] == 'G'}
    anchors = sorted({r['anchor_id'] for r in rows})
    at = {a: j for j, a in enumerate(anchors)}
    cells = [(s, f) for s in SIDES for f in FAULTS]

    def key_ok(r, rule):
        return rule == 'all' or (rule == 'own' and r[f"keep_key_{r['side']}"]) or (rule == 'both' and r['keep_key_right'] and r['keep_key_left'])
    out = {}
    for rule in ('both', 'own', 'all'):
        sums = {k: np.zeros((len(anchors), len(cells))) for k in net}
        cnts = np.zeros((len(anchors), len(cells)))
        for i, r in enumerate(rows):
            if r['version'] == 'G' or not keep_pair(r) or (r['fault'] == 'key' and not key_ok(r, rule)):
                continue
            j, cell = at[r['anchor_id']], cells.index((r['side'], r['fault']))
            gi = g[r['anchor_id'], r['partner_type']]
            cnts[j, cell] += 1
            for k, v in net.items():
                sums[k][j, cell] += 1. if v[gi] > v[i] else .5 if v[gi] == v[i] else 0.
        idx = np.random.default_rng(seed).integers(0, len(anchors), size=(n_boot, len(anchors)))
        boot_rate = {k: s[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1e-9) for k, s in sums.items()}  # [n_boot, cells]
        point = {k: s.sum(0) / np.maximum(cnts.sum(0), 1e-9) for k, s in sums.items()}
        q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
        side_cols = {s: [cells.index((s, f)) for f in FAULTS] for s in SIDES}
        res = dict(pairs_per_cell={f'{s}_{f}': int(cnts[:, cells.index((s, f))].sum()) for s, f in cells}, scorers={})
        for k in net:
            name = f'{k[0]} {k[1]}'
            res['scorers'][name] = {s: dict({f: dict(win=round(float(point[k][cells.index((s, f))]), 4), ci=q(boot_rate[k][:, cells.index((s, f))])) for f in FAULTS},
                                         macro=dict(win=round(float(point[k][side_cols[s]].mean()), 4), ci=q(boot_rate[k][:, side_cols[s]].mean(1))))
                                 for s in SIDES}
            res['scorers'][name]['right_minus_left'] = dict(diff=round(float(point[k][side_cols['right']].mean() - point[k][side_cols['left']].mean()), 4),
                                                         ci=q(boot_rate[k][:, side_cols['right']].mean(1) - boot_rate[k][:, side_cols['left']].mean(1)))
        diffs = {}
        for (n, inp) in net:
            if n == 'v1':
                continue
            for s in SIDES:
                a_, b_ = boot_rate[n, inp][:, side_cols[s]].mean(1), boot_rate['v1', inp][:, side_cols[s]].mean(1)
                diffs[f'{n}-v1 {inp} {s}'] = dict(diff=round(float(point[n, inp][side_cols[s]].mean() - point['v1', inp][side_cols[s]].mean()), 4), ci=q(a_ - b_))
        res['minus_v1'] = diffs
        out[rule] = res
    return out


def score():
    rows = c.read_json(OUT / 'rows.json')
    net = scores_of(rows)
    c.write_json(OUT / 'scores.json', {f'{n} {inp}': [round(float(v), 5) for v in s] for (n, inp), s in net.items()})
    # the same path must give v3's own stored valid rows their scores (G and the right-side faults are those rows)
    stored_rows, zs = ib.score_cached({n: v3.SCORERS[n]['folder'] for n in ('v1', 'v3')}, (v3.PARTNERS,),
                                      lambda r: r['split'] == 'valid' and r['production_view'] == 'clean')
    cal = c.read_json(v3.OUT / 'calibration.json')['heads']
    stored = dict(v1=ib.ensemble(zs['v1'], ib.frozen_scaling()), v3=ib.ensemble(zs['v3'], cal['v3']))
    where = {(r['anchor_id'], r['partner_type'], r['kind']): i for i, r in enumerate(stored_rows)}
    same = {n: [abs(float(net[n, 'full'][i]) - float(stored[n][where[r['anchor_id'], r['partner_type'], V3_KIND[r['version']]]]))
                for i, r in enumerate(rows) if r['version'] in V3_KIND and (r['anchor_id'], r['partner_type'], V3_KIND[r['version']]) in where] for n in stored}
    g_low = {(r['anchor_id'], r['partner_type']): r['low'] for r in rows if r['version'] == 'G'}
    out = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), plan='research/2026-12-12/scorer-v3/CHALLENGE.md', build=c.read_json(OUT / 'build_report.json'),
               same_as_stored_v3_rows={n: dict(rows=len(v), max_abs_score_gap=round(max(v), 5)) for n, v in same.items()},
               level_gap_db={f'{s}_{f}': dict((name, round(float(np.mean([abs(r['low'][i] - g_low[r['anchor_id'], r['partner_type']][i])
                                                                          for r in rows if r['version'] == f'{s}_{f}'])), 3))
                                              for name, i in (('rms_jump_0.4s', 6), ('jump_1.5s', 7), ('jump_3.9s', 8)))
                             for s in SIDES for f in FAULTS},
               keyed_by=['scorer', 'input'], key_rule=dict(both='key faults that pass the filter on both sides (primary)', own='each side its own filter', all='no filter'))
    flat = {(n, inp): v for (n, inp), v in net.items()}
    out['all_pairs'] = tables(rows, flat)
    for ptype in ('same', 'cross'):
        out[f'{ptype}_era_partner'] = tables(rows, flat, keep_pair=lambda r, t=ptype: r['partner_type'] == t)['both']
    t = out['all_pairs']['both']
    prim = t['minus_v1']['v3-v1 full left']
    out['primary'] = dict(quantity='v3 - v1, macro matched-pair win, left side, full input, key faults passing both filters', **prim,
                          reading='survives' if prim['ci'][0] > 0 else 'collapses')
    c.write_json(OUT / 'challenge.json', out)
    print(json.dumps(out['primary'], indent=1))
    for inp in INPUTS:
        print(f'\n{inp}: macro win right / left (key: both filters)')
        for n in v3.SCORERS:
            s = t['scorers'][f'{n} {inp}']
            print(f"  {n}: right {s['right']['macro']['win']:.3f} {s['right']['macro']['ci']}  left {s['left']['macro']['win']:.3f} {s['left']['macro']['ci']}  "
                  + '  '.join(f"{side[0]}{f} {s[side][f]['win']:.2f}" for side in SIDES for f in FAULTS))


if __name__ == '__main__':
    {'build': build, 'score': score}[sys.argv[1]]()
