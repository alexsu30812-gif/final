"""Checks for the beat parts of tools/score_cuts.py that need no GPU: the --beat-short window, the audio it reads, full or short at both
sample rates, and beat_p against models/beat_reference.json (ties, rounding, both ends, the window).   python tools/test_score_cuts.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_cuts as sc  # noqa: E402

PASSED = []


def check(name, ok):
    assert ok, name
    PASSED.append(name)


# 1. the window --beat-short reads: the first of (8, 4), (6, 6), (4, 4) that fits
cases = {(8, 4): (8, 4), (30, 7.99): (8, 4), (30, 5.99): (8, 4), (12, 4): (8, 4), (7.99, 30): (6, 6), (6, 6): (6, 6), (7, 6.5): (6, 6),
         (5.99, 30): (4, 4), (7, 5): (4, 4), (4, 4): (4, 4), (3.99, 30): None, (30, 3.99): None, (3, 3): None}
for (before, after), want in cases.items():
    check(f'window for {before} s before, {after} s after: {want}', sc.short_window(before, after) == want)
grid = [x / 4 for x in range(16, 64)]
check('a short side before the seam never gets (8, 4)', all(sc.short_window(b, a) != (8, 4) for b in grid if b < 8 for a in grid))
check('the window always fits the audio', all(w is None or (b >= w[0] and a >= w[1]) for b in grid for a in grid for w in [sc.short_window(b, a)]))
ref = json.loads(sc.REFERENCE.read_text(encoding='utf-8'))['windows']
check('every window --beat-short or a full run reads has a reference', {f'{L},{R}' for L, R in sc.SHORT_WINDOWS} | {'8,8', '4,4'} <= set(ref))

# 2. the audio it reads: exactly that window
rate, y = 10, np.arange(200.)
left, right = sc.short_pair(y, 120, (8, 4), rate)
check('short_pair reads exactly 8 s before and 4 s after', len(left) == 80 and len(right) == 40 and left[0] == 40 and left[-1] == 119
      and right[0] == 120 and right[-1] == 159)
for k, window in ((70, (8, 4)), (170, (6, 6))):
    try:
        sc.short_pair(y, k, window, rate)
    except AssertionError:
        PASSED.append(f'short_pair refuses a window that does not fit (k {k}, {window})')
    else:
        raise AssertionError(f'short_pair read a window that does not fit: k {k}, {window}')

# 3. full or short: the context has to fit at the scorer's 24 kHz and at the beat rule's 32 kHz (Codex round 2, R2-1)
SR, RATE = 24000, 32000
plan = lambda t, n_y, n_yb, need=8, short=True: sc.plan_cut(t, n_y, n_yb, need, short, SR, RATE)  # noqa: E731
check('a seam with 8 s a side at both rates is full', plan(10., 20 * SR, 20 * RATE) == 'full' and plan(8., 16 * SR, 16 * RATE) == 'full')
check('without --beat only the 24 kHz context counts', plan(7.99998, 20 * SR, None) == 'full' and plan(7.9, 20 * SR, None) is None)
check('t = 7.99998: full at 24 kHz, one sample short at 32 kHz -> a short window, or skipped without --beat-short',
      round(7.99998 * SR) == 8 * SR and round(7.99998 * RATE) == 8 * RATE - 1
      and plan(7.99998, 20 * SR, 20 * RATE) == (6, 6) and plan(7.99998, 20 * SR, 20 * RATE, short=False) is None)
check('a resampled clip one sample short at the end -> (8, 4), or skipped', plan(12., 20 * SR, 20 * RATE - 1) == (8, 4)
      and plan(12., 20 * SR, 20 * RATE - 1, short=False) is None)
check('sides-only (4 s): the same rule, no short windows', plan(3.99998, 12 * SR, 12 * RATE, need=4, short=False) is None
      and plan(6., 12 * SR, 12 * RATE, need=4, short=False) == 'full')
check('under 4 s a side: skipped even with --beat-short', plan(3., 20 * SR, 20 * RATE) is None and plan(17.5, 20 * SR, 20 * RATE) is None)
bad = []
for t in [8 + d / 10 ** e for d in (-3, -2, -1, 0, 1, 2, 3) for e in (4, 5, 6)] + [x / 8 for x in range(0, 161)]:
    for n_y, n_yb in ((20 * SR, 20 * RATE), (20 * SR - 1, 20 * RATE - 1), (20 * SR + 1, 20 * RATE + 2), (16 * SR, 16 * RATE - 1)):
        got = plan(t, n_y, n_yb)
        k, kb = round(t * SR), round(t * RATE)
        if got == 'full' and not (8 * SR <= k <= n_y - 8 * SR and 8 * RATE <= kb <= n_yb - 8 * RATE):
            bad.append((t, n_y, n_yb, got))
        if isinstance(got, tuple):
            try:
                sc.short_pair(np.zeros(n_yb), kb, got, RATE)
            except AssertionError:
                bad.append((t, n_y, n_yb, got))
check('every full plan has the whole window at both rates, every short plan can be read exactly', not bad)

# 4. beat_p against the reference
for w, values in ref.items():
    v = np.asarray(values)
    check(f'{w}: 597 natural cuts, sorted, at 4 decimals', len(v) == 597 and np.all(np.diff(v) >= 0) and np.all(np.round(v, 4) == v))
for w in ref:
    n = len(ref[w])
    top = max(ref[w])
    check(f'{w}: no break gives 1, a break above every natural cut gives 1/{n + 1}',
          sc.beat_p([0.], [w]) == [1.] and sc.beat_p([top + 1], [w]) == [1 / (n + 1)])
    check(f'{w}: the largest natural break counts itself (ties count)', sc.beat_p([top], [w]) == [(1 + ref[w].count(top)) / (n + 1)])
w = '8,8'
values = sorted(set(ref[w]))
v = next(a for a, b in zip(values, values[1:]) if a > 2 and b - a > .0002)  # a break with no other value within .0001 above it
at = sc.beat_p([v], [w])[0]
check('ties count: beat_p at a reference value includes it', at == (1 + sum(x >= v for x in ref[w])) / 598)
check('beat_p compares at 4 decimals: .00004 below a reference value still counts it', sc.beat_p([v - .00004], [w])[0] == at)
check('.00006 above a reference value no longer counts it', sc.beat_p([v + .00006], [w])[0] == at - ref[w].count(v) / 598)
check('the window matters: a break of 15 is rarer at 4, 4 than at 8, 8', sc.beat_p([15.], ['4,4'])[0] < sc.beat_p([15.], ['8,8'])[0])
check('one beat_p per seam, each at its own window', sc.beat_p([15., 15.], ['8,8', '4,4']) == sc.beat_p([15.], ['8,8']) + sc.beat_p([15.], ['4,4']))

print(f'all {len(PASSED)} checks pass')
