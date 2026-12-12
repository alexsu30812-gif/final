r"""Bad seams in the wrong key, at another tempo or off the beat, for the cross-era scorer.

known_faults.py: the scorer does not hear a new part a semitone off (.46 of 1; .5 = chance) and hardly one half a beat off
(.59). No seam it was trained on is out of key, and its other songs are picked for like chroma. So every anchor of that run
(same point, same two views) gets four seams, both sides of each through the same stretcher (Rubber Band, formants kept):
  natural_moved  both sides moved alike: up or down by half of 1-6 semitones, faster or slower by half of 5-12 %   label 1
  f_key          one side moved the other way in pitch, so the key jumps by 1-6 semitones                          label 0
  f_tempo        one side moved the other way in tempo, so the tempo jumps by 5-12 %                               label 0
  f_off          natural_moved, the right side 1/4 to 3/4 of a beat late                                           label 0
Every side of every kind is moved equally far in pitch and tempo, so traces of the stretcher are no cue. Each side keeps the
level it had. Ageing comes after the move.
For the test only, without any processing: b_clash, the b partner chosen for the least like chroma instead of the most. Both
are other songs, so a scorer that hears harmony ranks b_same_era above it.
Nothing here is tuned on the listener's answers.
Result, mean of the three networks against natural_moved of the same test recording: f_key .95 (one semitone .89), f_tempo .95, f_off .89; the old kinds
stay (joint_attention .889 -> .887). ACE-Step's parts: compare_measures.py.

From module1-gpu/ with ..\final\.venv\Scripts\python.exe:
  tools\key_tempo_seams.py build
  tools\key_tempo_seams.py train        the old run's seams + these                        -> outputs/key_tempo_20261207
  tools\key_tempo_seams.py train_all    + the simulated generator faults                   -> outputs/all_faults_20261207
"""
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cross_era_training as c
import generator_faults as g_faults

RUN, OUT, ALL = g_faults.RUN, c.ROOT / 'outputs/key_tempo_20261207', c.ROOT / 'outputs/all_faults_20261207'
MARGIN = .25  # s of the recording past the seam, so that neither the stretcher nor the ageing chain starts at the seam


def moved(y, at, side, semitones, rate, age=None):
    """8 s on one side of `at` (s) after the move; rate > 1 is faster."""
    import pedalboard
    n, m, k = round(c.CONTEXT * rate * c.SR) + round(MARGIN * c.SR), round(MARGIN * c.SR), round(at * c.SR)
    lo, hi = (k - n, k + m) if side == 'left' else (k - m, k + n)
    if lo < 0 or hi > len(y):
        raise ValueError('short context')
    x = np.ascontiguousarray(y[lo:hi], dtype=np.float32)
    z = np.asarray(pedalboard.time_stretch(x, c.SR, stretch_factor=rate, pitch_shift_in_semitones=semitones, high_quality=False)).reshape(-1)
    if age:
        z = c.age(z, age)
    seam, whole, near = round((k - lo) / rate), c.CONTEXT * c.SR, c.SIDE * c.SR
    z = z[seam - whole:seam] if side == 'left' else z[seam:seam + whole]
    was = y[k - round(near * rate):k] if side == 'left' else y[k:k + round(near * rate)]
    now = z[-near:] if side == 'left' else z[:near]
    return (z * np.sqrt(np.mean(was ** 2) / np.mean(now ** 2))).astype(np.float32)


def seams(job):
    """The eight seams of one anchor; for a test anchor with a clashing partner also that one, unprocessed."""
    import audio_features as audio
    a, meta, spot, on_beat, clash = job
    g, age, phase = c.rng_for('key and tempo', a['source_id']), meta['age'], meta['defects']['phase']
    load = lambda s: np.load(RUN / 'clips' / f'{s}.npy').astype(np.float32)  # noqa: E731
    at, y = a['points'][spot] + phase * a['period'], load(a['source_id'])
    semitones, jump = int(g.choice(np.arange(1, 7), p=[.25, .25, .15, .15, .1, .1])), float(g.uniform(.05, .12))
    pitch, tempo = g.choice([-1, 1]) * semitones / 2, g.choice([-1, 1]) * np.log(1 + jump) / 2
    flipped, late = str(g.choice(['left', 'right'])), float(g.uniform(.25, .75))
    moves = dict(natural_moved=(1, 1, 0), f_key=(-1, 1, 0), f_tempo=(1, -1, 0), f_off=(1, 1, late))
    waves, keys, rows, made = [], {}, [], {}

    def store(x):
        h = hashlib.sha1(x.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(x)
        return keys[h]

    def add(kind, view, lc, rc, **more):
        left, right = audio.render_sides(lc[-c.SIDE * c.SR:], rc[:c.SIDE * c.SR])
        low, _ = audio.low_features(left, right, lc, rc)
        rows.append(dict(id=f"{a['source_id']}_{kind}_{view}", split=a['split'], anchor_id=a['source_id'], content_id=f"{a['source_id']}_{kind}", production_view=view, kind=kind,
                         label=int(kind == 'natural_moved'), boundary_type=spot, domain='real', on_beat=on_beat, era=c.era(a['cell']), cell=a['cell'], aged_side=age['side'],
                         partner=None, left=store(left), right=store(right), low=c.with_levels(low, left, right), artifact=audio.artifact_features(left, right).tolist(), **more))
    try:
        for view in ('clean', 'aged'):
            for kind, (p, t, off) in moves.items():
                take = {}
                for side in ('left', 'right'):
                    flip = side == flipped
                    key = (side, p if flip else 1, t if flip else 1, off if side == 'right' else 0, view == 'aged' and age['side'] == side)
                    if key not in made:
                        made[key] = moved(y, at + key[3] * a['period'], side, pitch * key[1], float(np.exp(tempo * key[2])), age if key[4] else None)
                    take[side] = made[key]
                add(kind, view, take['left'], take['right'], semitones=semitones, jump=round(jump, 3), late=round(late, 2), flipped=flipped)
        if clash:
            k, j, n = round(at * c.SR), round((clash['points'][spot] + phase * clash['period']) * c.SR), c.CONTEXT * c.SR
            rc, natural = load(clash['source_id'])[j:j + n], y[k:k + n]
            if len(rc) < n or k < n:
                raise ValueError('short context')
            add('b_clash', 'clean', y[k - n:k], rc * np.sqrt(np.mean(natural[:c.SIDE * c.SR] ** 2) / np.mean(rc[:c.SIDE * c.SR] ** 2)), chroma=round(clash['like'], 3))
            rows[-1]['partner'] = clash['source_id']
    except ValueError as e:
        return dict(source_id=a['source_id'], rejected=str(e))
    return dict(source_id=a['source_id'], rows=rows, waves=np.stack(waves))


def clashes(sources, first, pool):
    """Per test anchor the same-era recording with the least like chroma, else chosen like partners() does: tempo within 6 %, genre family."""
    test = [r for r in sources.values() if r['split'] == 'test']
    chroma, out = {}, {}
    for spot in ('boundary', 'interior'):
        chroma.update({(r['source_id'], spot): v for r, v in zip(test, pool.map(c.clip_chroma, [(r, str(RUN / 'clips'), spot) for r in test], chunksize=8))})
    for a in test:
        if a['source_id'] not in first:
            continue
        spot = first[a['source_id']]['boundary_type']
        near = [r for r in test if r['group'] != a['group'] and c.era(r['cell']) == c.era(a['cell']) and abs(r['period'] / a['period'] - 1) <= .06]
        near = [r for r in near if c.family(r['genres']) == c.family(a['genres'])] or near
        if len(near) > 1:
            like = [float(chroma[a['source_id'], spot] @ chroma[r['source_id'], spot]) for r in near]
            out[a['source_id']] = dict(near[int(np.argmin(like))], like=min(like))
    return out


def build():
    if (OUT / 'seams.json').exists():
        raise SystemExit('seams.json exists; refusing to overwrite')
    OUT.mkdir(parents=True, exist_ok=True)
    begun, meta = time.monotonic(), c.read_json(RUN / 'anchors.json')
    first = {r['anchor_id']: r for r in reversed(c.read_json(RUN / 'seams.json'))}
    sources = {r['source_id']: r for r in c.read_json(RUN / 'sources.json') if 'rejected' not in r}
    encoder, rows, rejected, offset = c.Encoder(), [], Counter(), 0
    with ProcessPoolExecutor(10) as pool, open(OUT / 'frames.f16', 'wb') as frames, open(OUT / 'joint.f16', 'wb') as joint:
        clash = clashes(sources, first, pool)
        jobs = [(sources[s], m, first[s]['boundary_type'], first[s]['on_beat'], clash.get(s)) for s, m in meta.items()]
        for lo in range(0, len(jobs), 64):
            for item in pool.map(seams, jobs[lo:lo + 64]):
                if 'rejected' in item:
                    rejected[item['rejected'][:60]] += 1
                    continue
                f = encoder.apart(item['waves'])
                f.tofile(frames)
                encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                offset += len(f)
            print(f'{min(lo + 64, len(jobs))} of {len(jobs)} anchors, {time.monotonic() - begun:.0f} s', flush=True)
    c.write_json(OUT / 'seams.json', rows)
    print(dict(sorted(Counter(f"{r['split']} {r['kind']}" for r in rows if r['production_view'] == 'clean').items())), 'rejected', dict(rejected), f'{time.monotonic() - begun:.0f} s')


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build()
    else:
        out, folders = (OUT, (RUN, OUT)) if sys.argv[1] == 'train' else (ALL, (RUN, g_faults.OUT, OUT))
        out.mkdir(parents=True, exist_ok=True)
        g_faults.train(out, folders, '_key_tempo' if out == OUT else '_all_faults', balance_each=True)
