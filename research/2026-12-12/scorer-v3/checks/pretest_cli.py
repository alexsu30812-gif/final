"""Before the freeze: run tools/score_cuts.py with v1's heads (copied to a scratch models folder, as `scorer_v3.py export` would) on 24
listening-batch takes, and compare with the frozen batch scores ('key+tempo mean') and the 12/10 beat rule ('same_tempo').
Prints only max |difference| (per-take batch scores would show the frozen picks)."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT, WORK = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'research/2026-12-04/cross-era-module1/prototype')]
import identity_blind as ib  # noqa: E402
import score_cuts  # noqa: E402

models = WORK / 'models'
d = models / 'seam_scorer_v1'
d.mkdir(parents=True, exist_ok=True)
scale = ib.frozen_scaling()
for p in sorted(ib.V1.glob('*_s*.pt')):
    if p.stem in scale:
        shutil.copy2(p, d / p.name)
(d / 'scaling.json').write_text(json.dumps(dict(scorer='v1', scaling=scale)), encoding='utf-8')
score_cuts.MODELS = models

batch = json.load(open(ROOT / 'outputs/listening_batch_20261208/scores.json', encoding='utf-8'))
seams = {r['id']: r for r in json.load(open(ROOT / 'outputs/listening_batch_20261208/seams.json', encoding='utf-8'))}
modern = [r for r in batch if r['kind'] == 'modern'][::11][:24]
cuts = WORK / 'cuts.jsonl'
cuts.write_text(''.join(json.dumps(dict(id=r['id'], wav=str(ROOT / seams[r['id']]['path']), t=8.0)) + '\n' for r in modern), encoding='utf-8')
out = WORK / 'scores.csv'
sys.argv = ['score_cuts.py', '--cuts', str(cuts), '--out', str(out), '--scorer', 'v1', '--beat']
score_cuts.main()
with open(out, encoding='utf-8') as f:
    got = {r['id']: r for r in csv.DictReader(f)}
diff = max(abs(float(got[r['id']]['score']) - r['key+tempo mean']) for r in modern)
beat = max(abs(float(got[r['id']]['rhythm_break']) + r['same_tempo']) for r in modern)
ok = sum(int(got[r['id']]['beat_ok']) == int(-r['same_tempo'] <= 2) for r in modern)
print(f'{len(modern)} takes: max |CLI score - frozen key+tempo mean| = {diff:.4f}; max |rhythm_break + same_tempo| = {beat:.3f}; beat_ok agrees on {ok}/{len(modern)}')
print('columns:', list(next(iter(got.values())).keys()))
