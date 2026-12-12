"""After the review: run the teammates' CLI end to end with --sides-only (tools/score_cuts.py, exported heads) on D3's 360 AB cuts and
compare with the cached-frame sides-only scores that sides_only_check.py measures (same low features from score_cuts.sides_only).
Checks that the numbers in MODULE1_SCORER.md's sides-only table describe what the CLI really writes. Prints summaries only.
usage: python sides_cli_check.py <module1-gpu folder> <python.exe> <work folder>"""
import csv
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import sides_only_check as so  # same folder; reads sys.argv[1] as the module1-gpu folder

ROOT, PY, WORK = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
c, ib, v3 = so.c, so.ib, so.v3

if __name__ == '__main__':
    WORK.mkdir(parents=True, exist_ok=True)
    meta = c.read_json(v3.D3_AUDIO / 'seams.json')
    rows = [r for r in c.read_json(v3.D3 / 'seams.json') if r['kind'] == 'AB']
    cuts = [dict(id=r['id'], wav=str(v3.D3_AUDIO / r['song'] / r['method'] / f"cand{r['cand']}.wav"), t=r['t']) for r in rows]
    p_cuts, p_out = WORK / 'cuts_sides.jsonl', WORK / 'scores_sides.csv'
    p_cuts.write_text(''.join(json.dumps(x) + '\n' for x in cuts), encoding='utf-8')
    subprocess.run([PY, '-X', 'utf8', str(ROOT / 'tools/score_cuts.py'), '--cuts', str(p_cuts), '--out', str(p_out), '--scorer', 'v3',
                    '--also', 'v1', '--sides-only'], check=True, cwd=ROOT)
    with open(p_out, encoding='utf-8') as f:
        got = {r['id']: r for r in csv.DictReader(f)}
    skipped = [i for i, r in got.items() if r['note']]

    by_file = defaultdict(list)
    for r in rows:
        by_file[r['song'], r['method'], r['cand']].append(r)
    low = {}
    with ProcessPoolExecutor(12) as pool:
        for part in pool.map(so.job, [(key, rs, meta[key[0]]['total']) for key, rs in by_file.items()], chunksize=4):
            low.update(part)
    models = {'v1': v3.SCORERS['v1']['folder'], 'v3': v3.SCORERS['v3']['folder']}
    scale = dict(v1=ib.frozen_scaling(), v3=c.read_json(v3.OUT / 'calibration.json')['heads']['v3'])
    rows_s, zs = ib.score_cached(models, (v3.D3,), lambda r: r['kind'] == 'AB', low_of=lambda r: low[r['id']])
    print(f'CLI --sides-only: {len(got)} cuts written, {len(skipped)} skipped')
    for n, col in (('v3', 'score'), ('v1', 'v1')):
        cached = ib.ensemble(zs[n], scale[n])
        cli = np.array([float(got[r['id']][col]) for r in rows_s])
        print(f'D3 AB, {n}: {len(cli)} cuts, max |CLI sides-only - cached sides-only| = {np.max(np.abs(cli - cached)):.4f}, '
              f'Spearman = {ib.spearman(cli, cached):.5f}')
