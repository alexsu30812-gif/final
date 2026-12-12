r"""How trained seam scorers agree with the one listener's ratings of generated seams, all rounds so far.

  ..\final\.venv\Scripts\python.exe tools\listener_agreement.py outputs/cross_era_full_20261207 [more model folders]

Rounds: first (2 songs, 17 clear choices of 20), length (3 songs, 12 questions), redo (the same 3 songs, 12), and
match (18). Choices are within a song, so chance is half. liked/bad: AUC of chosen seams over
seams of "both bad" questions. Scores are means over a system's seeds. Writes listener_agreement.json in each folder.
"""
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

import cross_era_training as c
import score_seams

OUTPUTS = c.ROOT / 'outputs'
FIRST, LENGTH, REDO, MATCH = (OUTPUTS / d for d in ('english_blind_pilot_20261206', 'english_length_pilot_20261207', 'english_redo_20261207', 'english_match_20261207'))


def ratings(path):
    return csv.DictReader(open(path, encoding='utf-8-sig'))


def questions():
    """(round, seam A, seam B, answer, entry or exit); a seam is (path, seconds, gain)."""
    lines = [json.loads(x) for x in (FIRST / 'candidate_features.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    at = {(r['candidate_id'], r['boundary']): (FIRST / f"candidates/{r['candidate_id']}.wav", r['seam_seconds'], r['pool_gain']) for r in lines}
    for r in map(json.loads, (next(FIRST.glob('human_ratings_*')) / 'interpreted_ratings.jsonl').read_text(encoding='utf-8').splitlines()):
        yield 'first', at[r['candidate_a'], r['boundary']], at[r['candidate_b'], r['boundary']], r['interpreted_preference'], r['boundary']
    place = {k['id']: (LENGTH / k['path'], s['retained_range_seconds']) for s in c.read_json(LENGTH / 'generation_manifest.json')['sources'] for k in s['candidates']}
    key = {q['question_id']: q for q in c.read_json(LENGTH / 'analyst_key.json')['questions']}
    for r in ratings(next(LENGTH.glob('human_ratings_*')) / 'ratings_original.csv'):
        q = key[r['question_id']]
        yield 'length', *((place[q['candidate_' + x]][0], place[q['candidate_' + x]][1][q['boundary'] == 'exit'], 1.) for x in 'ab'), r['preference'], q['boundary']
    for name, folder in (('redo', REDO), ('match', MATCH)):
        for file in folder.glob('ratings_L-*.csv'):
            seams = {s['id']: (c.ROOT / s['path'], s['seam'], 1.) for s in c.read_json(folder / 'seams.json')}
            key = {q['question_id']: q for q in c.read_json(folder / 'analyst_key.json')['questions']}
            for r in ratings(file):
                q, (new, old) = key[r['question_id']], (seams[f"{r['question_id']}_{x}"] for x in ('new', 'old'))
                if q.get('test') != 'repeat':  # asked twice to see how steady the answers are
                    yield name, *((new, old) if q['new_is'] == 'A' else (old, new)), r['preference'], q['boundary']


def agreement(asked, score):
    """Clear choices that went to the seam with the higher score, per round and in all; score = {seam: number}."""
    right, gaps, liked, bad, half = {}, [], [], [], lambda g: float(sum((x > 0) + (x == 0) / 2 for x in g))  # a tie is half right
    for name in dict.fromkeys(q[0] for q in asked):
        clear = [(a, b) if p == 'A' else (b, a) for r, a, b, p, _ in asked if r == name and p in ('A', 'B')]
        gaps += (g := [score[a] - score[b] for a, b in clear])
        right[name] = f'{half(g):g}/{len(g)}'
        liked += [score[a] for a, _ in clear]
        bad += [score[s] for r, a, b, p, _ in asked if r == name and p not in ('A', 'B', 'tie') for s in (a, b)]
    k, m = half(gaps), len(gaps)
    return dict(right, all=f'{k:g}/{m}', chance_of_this_or_more=round(sum(comb(m, i) for i in range(int(np.ceil(k)), m + 1)) / 2 ** m, 3), liked_over_bad_auc=round(half([x - y for x in liked for y in bad]) / max(len(liked) * len(bad), 1), 2))


def sides(asked):
    """Every rated seam once, its rendered 4 s sides at 24 kHz mono, and the 15 low features."""
    import audio_features as audio
    import librosa
    seams = sorted({s for q in asked for s in q[1:3]}, key=str)
    lefts, rights, low, n, side = [], [], [], c.CONTEXT * c.SR, c.SIDE * c.SR
    for path, seconds, gain in seams:
        y, k = librosa.load(path, sr=c.SR, mono=True)[0] * gain, round(seconds * c.SR)
        left, right = audio.render_sides(y[k - side:k], y[k:k + side])
        low.append(c.with_levels(audio.low_features(left, right, y[k - n:k], y[k:k + n])[0], left, right))
        lefts.append(left)
        rights.append(right)
    return seams, np.stack(lefts), np.stack(rights), np.array(low)


def main():
    asked = list(questions())
    seams, lefts, rights, low = sides(asked)
    for folder in map(Path, sys.argv[1:]):
        out = {}
        for system, z in score_seams.score(lefts, rights, low, c.ROOT / folder).items():
            out[system] = dict(agreement(asked, dict(zip(seams, z.mean(0)))),
                               each_seed=[sum(v[seams.index(a)] > v[seams.index(b)] for a, b in [(a, b) if p == 'A' else (b, a) for _, a, b, p, _ in asked if p in ('A', 'B')]) for v in z])
            print(folder.name, system, json.dumps(out[system], default=int))
        (c.ROOT / folder / 'listener_agreement.json').write_text(json.dumps(out, indent=1, default=int), encoding='utf-8')


if __name__ == '__main__':
    main()
