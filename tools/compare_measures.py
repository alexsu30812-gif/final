r"""Every automatic measure on the same three sets of seams: ours, simple distances, and those of other papers.

  ..\final\.venv\Scripts\python.exe tools\compare_measures.py listener|generated|real|all

listener   the one listener's clear choices (listener_agreement.py): how many went to the seam the measure prefers
generated  ACE-Step's own new parts with plain faults (known_faults.py): how often the good one scores higher
real       the cross-era run's test recordings, clean view: each bad kind against the natural seam of the same recording (f_ kinds: natural_moved),
           and "harmony": the b partner with the most like chroma against the one with the least, both unprocessed
Per set of models also the mean of its joint_attention, joint_mlp and apart_attention scores ("mean"), and that mean with the beat rule of score_seams.py:
a seam that no one beat grid at the same tempo runs through comes after all others ("mean, on beat"). From 2026-12-08 to 12/10 the one grid could go to
half or double time ("key+tempo mean, 12/8 rule"), and a pilot listener scored such seams lowest. Until 12/8 the rule was beat grids more than .1 beat apart;
it threw out 44 % of the listening batch's modern R&B takes, many only because the tracker was unsure, and did not hear a new tempo.
Result (real = mean of the ten bad kinds; generated = other song, half a beat off, a semitone off against its control, rules failed; listener of 44):
                              real  other  half   key  failed  listener
  MusicGen surprise, 0.5 s     .73    .97   .73   .85     .66        29   22-33 with other windows from the join on, mostly 25-29
  MusicGen surprise, LoopGen's .74    .60   .70   .55     .59        18
  MERT distance                .75    .96   .52   .91     .64        22
  chroma, one beat             .63    .68   .46   .60     .54        30   20-31 with other windows and chromas
  Audiobox, MuQ-Eval       .46-.70 .31-.72 .51-.66 .18-.44 .50-.63  13-25
  old main scorer              .92    .87   .59   .35     .64        19
  key+tempo mean               .93    .98   .52   .96     .66        18
  key+tempo mean, on beat      .94   1.00   .99   .91     .69        21   the scorer to use, rule of 12/10
  key+tempo mean, 12/8 rule    .94   1.00   .99   .95     .68        19   half and double time allowed; with the rule until 12/8 .92 .97 .97 .92 .67 22
  that beat rule by itself     .73   1.00   .99   .49     .56        22   real: half a beat .91, new tempo .92, natural seams thrown out 18-19 %
  the 12/8 rule by itself      .73   1.00   .99   .48     .55      20.5   real: half a beat .92, new tempo .95, natural seams thrown out 8-9 %
So ours is the best at telling that something is plainly wrong, and no measure is shown to follow the listener's choices between two fair seams.
The 12/10 rule costs some of the semitone test (.95 -> .91): it throws out 5 % of the unshifted controls (12/8: 1 %) against 2 % of the shifted parts (0 %).
The beat rule's .99 is partly by construction: the good takes had passed a check with the same beat tracker.
"harmony" stays near chance for every network (.47-.63): between two wrong songs it does not matter to them.
.5 is chance everywhere. Nothing is fitted here. Writes outputs/compare_measures_20261207/<set>.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cross_era_training as c
import score_seams
from seam_baselines import measures

OUT = c.ROOT / 'outputs/compare_measures_20261207'
MODELS = dict(cross_era_full_20261207='old', generator_faults_20261207='faults', key_tempo_20261207='key+tempo', all_faults_20261207='all')


def everything(lefts, rights, low, clips, joins):
    from published_measures import published
    scores = dict(measures(lefts, rights, low), **published(clips, joins))
    for folder, name in MODELS.items():
        z = {k: v.mean(0) for k, v in score_seams.score(lefts, rights, low, c.ROOT / 'outputs' / folder).items()}
        scores.update({f'{name} {k}': v for k, v in z.items()}, **{f'{name} mean': score_seams.final(z, np.zeros(len(low))), f'{name} mean, on beat': score_seams.final(z, -scores['same_tempo'])})
        if name == 'key+tempo':
            scores[f'{name} mean, 12/8 rule'] = score_seams.final(z, -scores['one_grid'])
    return scores


def rendered(y):
    """The scorers' two 4 s sides and low features of a 24 kHz clip with the seam in the middle."""
    return score_seams.rendered(y, len(y) // 2)


def listener():
    import librosa
    from listener_agreement import agreement, questions, sides
    asked = list(questions())
    seams, lefts, rights, low = sides(asked)
    boundary, clips = {s: q[4] for q in asked for s in q[1:3]}, []
    for path, seconds, gain in seams:
        y, k = librosa.load(path, sr=32000, mono=True)[0] * gain, round(seconds * 32000)
        clips.append(y[k - 8 * 32000:k + 8 * 32000])
    scores = everything(lefts, rights, low, clips, [0 if boundary[s] == 'entry' else -.25 for s in seams])
    return {k: agreement(asked, dict(zip(seams, map(float, v)))) for k, v in scores.items()}


def generated():
    import librosa
    import known_faults
    rows, clips = known_faults.build()
    lefts, rights, low = map(np.array, zip(*(rendered(librosa.resample(y, orig_sr=32000, target_sr=c.SR)) for y in clips)))
    out = known_faults.results(rows, everything(lefts, rights, low, clips, [r['join'] for r in rows]))
    return {k: {t: dict(mean=round(float(np.mean(list(x.values()))), 2), **x) for t, x in v.items()} for k, v in out.items()}


def real_job(job):
    import key_tempo_seams as moved
    *old, new = job
    return c.seams(tuple(old)), moved.seams(new)


def real():
    import librosa
    import key_tempo_seams as moved
    run, saved = moved.RUN, {}
    stored, meta = c.read_json(run / 'seams.json'), c.read_json(run / 'anchors.json')
    sources = {r['source_id']: r for r in c.read_json(run / 'sources.json') if 'rejected' not in r}
    for r in stored:
        saved.setdefault(r['anchor_id'], {})[r['kind'], r['production_view']] = r
    test = [s for s in meta if sources[s]['split'] == 'test']
    rows, lefts, rights = [], [], []
    with ProcessPoolExecutor(10) as pool:
        clash, jobs = moved.clashes(sources, {s: saved[s]['natural', 'clean'] for s in saved}, pool), []
        for s in test:
            r = saved[s]['natural', 'clean']
            jobs.append((sources[s], {k: sources[p['source_id']] for k, p in meta[s]['partners'].items()}, next(k for k, _ in saved[s] if k.startswith('d_')), r['boundary_type'], r['on_beat'],
                         str(run / 'clips'), (sources[s], meta[s], r['boundary_type'], r['on_beat'], clash.get(s))))
        for s, items in zip(test, pool.map(real_job, jobs)):
            for item in items:
                for r in item.get('rows', []):
                    if r['production_view'] == 'clean':
                        if r['kind'] in ('natural', 'b_same_era'):  # the stored run, made again
                            assert np.allclose(r['low'], saved[s][r['kind'], 'clean']['low'], atol=1e-3), s
                        rows.append(r)
                        lefts.append(item['waves'][r['left']])
                        rights.append(item['waves'][r['right']])
    lefts, rights = np.stack(lefts), np.stack(rights)
    clips = [librosa.resample(np.concatenate(x), orig_sr=c.SR, target_sr=32000) for x in zip(lefts, rights)]
    scores = everything(lefts, rights, np.array([r['low'] for r in rows]), clips, [0] * len(rows))
    at, out = {(r['anchor_id'], r['kind']): i for i, r in enumerate(rows)}, {}
    pairs = {k: [(at[a, 'natural_moved' if k.startswith('f_') else 'natural'], i) for (a, kind), i in at.items() if kind == k] for k in sorted({r['kind'] for r in rows if not r['label']} - {'b_clash'})}
    pairs['harmony'] = [(at[a, 'b_same_era'], i) for (a, kind), i in at.items() if kind == 'b_clash' and (a, 'b_same_era') in at]
    for name, z in scores.items():
        out[name] = {k: round(float(np.mean([(z[i] > z[j]) + .5 * (z[i] == z[j]) for i, j in p])), 2) for k, p in pairs.items()}
    return dict(out, pairs={k: len(p) for k, p in pairs.items()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('listener', 'generated', 'real') if sys.argv[1] == 'all' else sys.argv[1:]:
        out = dict(listener=listener, generated=generated, real=real)[name]()
        (OUT / f'{name}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
        print('\n' + name)
        for k, v in out.items():
            print(f'  {k:30}', '  '.join(f"{t} {x['mean'] if isinstance(x, dict) else x}" for t, x in v.items()), flush=True)


if __name__ == '__main__':
    main()
