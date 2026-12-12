"""Round trip of the teammates' CLI (tools/score_cuts.py, exported heads in models/) against the evaluation's cached-frame scores:
D3 AB cuts with v3 and v1 (scores.json), and the 256 modern listening-batch takes with v1 (the frozen batch scores, 'key+tempo mean').
Prints only summaries (max |difference|, Spearman), never per-take batch scores (they would show the frozen picks)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(sys.argv[1])
PY = sys.argv[2]
WORK = Path(sys.argv[3])
WORK.mkdir(parents=True, exist_ok=True)
OUT = ROOT / 'outputs/scorer_v3_20261212'


def run(cuts, scorer, also):
    p_cuts, p_out = WORK / f'cuts_{scorer}.jsonl', WORK / f'scores_{scorer}.csv'
    p_cuts.write_text(''.join(json.dumps(c) + '\n' for c in cuts), encoding='utf-8')
    subprocess.run([PY, '-X', 'utf8', str(ROOT / 'tools/score_cuts.py'), '--cuts', str(p_cuts), '--out', str(p_out), '--scorer', scorer] +
                   (['--also'] + also if also else []), check=True, cwd=ROOT)
    import csv
    with open(p_out, encoding='utf-8') as f:
        return {r['id']: r for r in csv.DictReader(f)}


S = json.load(open(OUT / 'scores.json', encoding='utf-8'))
D = S['d3']
ab = [i for i, r in enumerate(D['rows']) if r['kind'] == 'AB']
d3_meta = json.load(open(OUT / 'd3/seams.json', encoding='utf-8'))
t_of = {r['id']: r['t'] for r in d3_meta}
cuts = [dict(id=D['rows'][i]['id'], wav=str(ROOT / 'data/local/d3_20261212/d3' / D['rows'][i]['song'] / D['rows'][i]['method'] / f"cand{D['rows'][i]['cand']}.wav"),
             t=t_of[D['rows'][i]['id']]) for i in ab]
got = run(cuts, 'v3', ['v1'])
for name, col in (('v3', 'score'), ('v1', 'v1')):
    mine = np.array([float(got[D['rows'][i]['id']][col]) for i in ab])
    theirs = np.array([D['scores'][name][i] for i in ab])
    print(f'D3 AB, {name}: {len(ab)} cuts, max |CLI - evaluation| = {np.max(np.abs(mine - theirs)):.4f}, Spearman = {spearmanr(mine, theirs)[0]:.5f}')

B = S['batch']
seams = {r['id']: r for r in json.load(open(ROOT / 'outputs/listening_batch_20261208/seams.json', encoding='utf-8'))}
frozen = {r['id']: r for r in json.load(open(ROOT / 'outputs/listening_batch_20261208/scores.json', encoding='utf-8'))}
cuts = [dict(id=i, wav=str(ROOT / seams[i]['path']), t=8.0) for i in B['ids']]
got = run(cuts, 'v1', [])
mine = np.array([float(got[i]['score']) for i in B['ids']])
theirs = np.array([frozen[i]['key+tempo mean'] for i in B['ids']])
print(f'listening batch, v1: {len(mine)} takes, max |CLI - frozen batch score| = {np.max(np.abs(mine - theirs)):.4f}, Spearman = {spearmanr(mine, theirs)[0]:.5f}')
