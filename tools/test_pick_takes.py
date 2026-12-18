"""Checks for tools/pick_takes.py on made-up score files.   python tools/test_pick_takes.py"""
import contextlib
import csv
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_takes  # noqa: E402

DIR = Path(tempfile.mkdtemp(prefix='pick_takes_'))
PASSED = []


def m1(name, rows, beat=True, extra=()):
    """rows: (id, score, rms_jump_db, rhythm_break, mode[, note]), as tools/score_cuts.py writes them."""
    path = DIR / name
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'score'] + list(extra) + ['rms_jump_db'] + (['rhythm_break', 'beat_ok'] if beat else []) + ['mode', 'note'])
        for r in rows:
            cut, score, step, brk, mode = r[:5]
            note = r[5] if len(r) > 5 else ''
            more = ['' if score == '' else score] * len(extra)
            ok = [] if not beat else (['', ''] if score == '' else [brk, int(float(brk) <= 2)])
            w.writerow([cut, score] + more + ['' if score == '' else step] + ok + [mode, note])
    return path


def m3(name, head, rows):
    path = DIR / name
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    return path


def run(*argv):
    out = DIR / 'picks.csv'
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        pick_takes.main([str(a) for a in argv] + ['--out', str(out)])
    with open(out, encoding='utf-8') as f:
        return {r['take']: r for r in csv.DictReader(f)}, text.getvalue()


def refused(*argv, says):
    try:
        run(*argv)
    except SystemExit as e:
        assert says in str(e), (says, str(e))
        PASSED.append(f'refused: {says}')
        return
    raise AssertionError(f'not refused: {argv}')


def check(name, ok):
    assert ok, name
    PASSED.append(name)


# 1. the gate, then the score; a B where no take passes
f = m1('gate.csv', [('B1/c0', .5, 1, 0, 'full'), ('B1/c1', .9, 1, 3.5, 'full'), ('B1/c2', .7, 1, 1, 'full'), ('B1/c3', .1, 1, 2, 'full'),
                    ('B2/c0', .2, 1, 5, 'full'), ('B2/c1', .4, 1, 4, 'full')])
r, text = run('--m1', f, '--rank', 'score')
check('the best score that passes is picked', r['B1/c2']['picked'] == '1' and r['B1/c2']['status'] == 'picked')
check('a take that fails the beat rule is out', r['B1/c1']['status'] == 'out: beat check' and r['B1/c1']['place'] == '')
check('2.0 still passes (rhythm_break <= 2)', r['B1/c3']['status'] == 'kept' and r['B1/c3']['place'] == '3')
check('places follow the score', r['B1/c0']['place'] == '2')
check('no take passes: all kept, best score picked', r['B2/c1']['picked'] == '1' and r['B2/c0']['status'] == 'kept'
      and r['B2/c0']['b_note'].startswith('no take passes'))
check('the summary counts the gate', 'beat gate: 1 takes out, 1 B with no passing take' in text)
check('listen marks the takes that fail the beat rule', r['B1/c2']['listen'] == '0' and r['B1/c1']['listen'] == '1' and r['B2/c1']['listen'] == '1')
check('with the gate the summary counts the flagged picks', 'listen: 1 of 2 picks fail the beat check' in text)
r, text = run('--m1', f, '--rank', 'score', '--no-gate')
check('--no-gate ranks every take', r['B1/c1']['picked'] == '1')
check('flag-only: a failing pick is flagged, with how many other takes pass',
      r['B1/c1']['listen'] == '1' and r['B1/c0']['b_note'] == 'the pick fails the beat check: listen (3 other takes pass)'
      and r['B2/c1']['b_note'] == 'the pick fails the beat check: listen (0 other takes pass)')
check('flag-only: the summary counts flagged picks and those with another passing take',
      'listen: 2 of 2 picks fail the beat check, 1 of them with another take that passes' in text)

# 2. two columns, a lower-is-better one from --m3, weights
f = m1('two.csv', [('B3/a', 3, 0, 0, 'full'), ('B3/b', 2, 0, 0, 'full'), ('B3/c', 1, 0, 0, 'full')])
g = m3('two_m3.csv', ['id', 'era_gap'], [('B3/a', 5), ('B3/b', 1), ('B3/c', 3)])
r, _ = run('--m1', f, '--m3', g, '--rank', 'score', 'era_gap', '--lower', 'era_gap')
check('mean ranks: a 2, b 1.5, c 2.5', [r[t]['mean_rank'] for t in ('B3/a', 'B3/b', 'B3/c')] == ['2', '1.5', '2.5'] and r['B3/b']['picked'] == '1')
check('lower is better ranks the smallest first', r['B3/b']['rank_era_gap'] == '1' and r['B3/a']['rank_era_gap'] == '3')
r, _ = run('--m1', f, '--m3', g, '--rank', 'score', 'era_gap', '--lower', 'era_gap', '--weight', 'score=3')
check('a weight moves the pick', r['B3/a']['picked'] == '1' and r['B3/a']['mean_rank'] == '1.5')

# 3. ties
f = m1('ties.csv', [('B4/x', 1, 0, 0, 'full'), ('B4/y', 0, 0, 0, 'full'), ('B5/p', 1, 0, 0, 'full'), ('B5/q', 1, 0, 0, 'full'),
                    ('B5/r', 0, 0, 0, 'full')])
g = m3('ties_m3.csv', ['id', 'h'], [('B4/x', 0), ('B4/y', 1), ('B5/p', 0), ('B5/q', 0), ('B5/r', 0)])
r, _ = run('--m1', f, '--m3', g, '--rank', 'score', 'h')
check('equal mean rank: the first ranked column decides', r['B4/x']['picked'] == '1')
check('equal values share the mean rank', r['B5/p']['rank_score'] == '1.5' and r['B5/q']['rank_score'] == '1.5' and r['B5/r']['rank_score'] == '3')
check('a full tie goes to the lower take id', r['B5/p']['picked'] == '1')
r, _ = run('--m1', f, '--m3', g, '--rank', 'h', 'score')
check('the column order sets the tie-break', r['B4/y']['picked'] == '1')

# 4. takes with two seams; a skipped cut
f = m1('seams.csv', [('B6/t1@in', .9, -5, 0, 'full'), ('B6/t1@out', .1, 2, 0, 'full'), ('B6/t2@in', .5, 0, 0, 'full'),
                     ('B6/t2@out', .4, 0, 3, 'full'), ('B6/t3@in', .3, 1, 0, 'full'), ('B6/t3@out', .3, -1, 0, 'full'),
                     ('B7/t1', '', '', '', 'full', 'needs 8 s of audio on each side of the seam (or use --sides-only)'),
                     ('B7/t2', .2, 0, 0, 'full')])
r, _ = run('--m1', f, '--rank', 'score')
check('a take is as good as its worst seam', r['B6/t1']['score'] == '0.1' and r['B6/t3']['picked'] == '1' and r['B6/t1']['seams'] == '2')
check('the largest level step is kept with its sign', r['B6/t1']['rms_jump_db'] == '-5')
check('beat_ok needs every seam', r['B6/t2']['status'] == 'out: beat check' and r['B6/t2']['beat_ok'] == '0')
check('a skipped cut puts its take out', r['B7/t1']['status'].startswith('out: cut B7/t1 skipped (needs 8 s') and r['B7/t2']['picked'] == '1')

# 5. --m3 rows: missing, extra, a template id
f = m1('m3rows.csv', [('B8/c1', .5, 0, 0, 'full'), ('B8/c2', .4, 0, 0, 'full'), ('B8/c3', .3, 0, 0, 'full')])
g = m3('m3rows_m3.csv', ['b_id', 'seed', 'reranker'], [('B8', 1, .1), ('B8', 3, .9), ('B9', 1, .5)])
r, text = run('--m1', f, '--m3', g, '--m3-id', '{b_id}/c{seed}', '--rank', 'reranker')
check('a template builds the take id', r['B8/c3']['picked'] == '1' and r['B8/c3']['reranker'] == '0.9')
check('a take without a --m3 row is out', r['B8/c2']['status'] == 'out: no --m3 row')
check('extra --m3 rows are reported', "1 --m3 rows match no take in --m1, for example 'B9/c1'" in text)
g2 = m3('m3gap.csv', ['id', 'reranker'], [('B8/c1', ''), ('B8/c2', .2), ('B8/c3', .1)])
r, _ = run('--m1', f, '--m3', g2, '--rank', 'reranker')
check('an empty number puts the take out', r['B8/c1']['status'] == 'out: no reranker' and r['B8/c2']['picked'] == '1')

# 6. sides-only mode
f = m1('short.csv', [('B10/c1', .9, 0, 5, 'sides-only'), ('B10/c2', .1, 0, 0, 'sides-only')])
refused('--m1', f, '--rank', 'score', says='sides-only mode')
refused('--m1', f, '--rank', 'rhythm_break', '--lower', 'rhythm_break', says='sides-only mode')
g = m3('short_m3.csv', ['id', 'h'], [('B10/c1', 1), ('B10/c2', 0)])
r, text = run('--m1', f, '--m3', g, '--rank', 'h')
check('sides-only: Module 3 ranks, no gate, the flags are written', r['B10/c1']['picked'] == '1' and r['B10/c1']['beat_ok'] == '0'
      and r['B10/c1']['score'] == '0.9' and 'no beat gate' in text)

# 7. what is refused
refused('--m1', m1('mixed.csv', [('B/c1', 1, 0, 0, 'full'), ('B/c2', 1, 0, 0, 'sides-only')]), '--rank', 'score', says='different modes')
refused('--m1', m1('flat.csv', [('c1', 1, 0, 0, 'full')]), '--rank', 'score', says='names no B')
refused('--m1', m1('twice.csv', [('B/c1', 1, 0, 0, 'full'), ('B/c1', 2, 0, 0, 'full')]), '--rank', 'score', says='appears twice')
f = m1('ok.csv', [('B/c1', 1, 0, 0, 'full'), ('B/c2', 2, 0, 0, 'full')], extra=('v1',))
refused('--m1', f, '--rank', 'nope', says='no such column')
refused('--m1', f, '--rank', 'beat_ok', says='the gate')
refused('--m1', f, '--rank', 'score', 'score', says='twice')
refused('--m1', f, '--rank', 'score', '--weight', 'v1=2', says='not in --rank')
refused('--m1', f, '--rank', 'score', '--weight', 'score=0', says='positive')
refused('--m1', f, '--rank', 'score', '--lower', 'v1', says='not in --rank')
refused('--m1', f, '--m3', m3('both.csv', ['id', 'score'], [('B/c1', 1)]), '--rank', 'score', says='both files')
refused('--m1', f, '--m3', m3('noid.csv', ['take', 'h'], [('B/c1', 1)]), '--rank', 'h', says="no column 'id'")
refused('--m1', f, '--m3', m3('dup.csv', ['id', 'h'], [('B/c1', 1), ('B/c1', 2)]), '--rank', 'h', says='a second row')
refused('--m1', m3('notm1.csv', ['id', 'h'], [('B/c1', 1)]), '--rank', 'h', says='not a scores.csv')
r, _ = run('--m1', f, '--rank', 'v1')
check('another scorer column can rank', r['B/c2']['picked'] == '1')

# 8. no beat_ok column: no gate, and the summary says so
f = m1('nobeat.csv', [('B/c1', 1, 0, 0, 'full'), ('B/c2', 2, 0, 0, 'full')], beat=False)
r, text = run('--m1', f, '--rank', 'score')
check('without beat_ok there is no gate', r['B/c2']['picked'] == '1' and 'no beat_ok column' in text)
check('without beat_ok listen is empty and not counted', r['B/c2']['listen'] == '' and 'listen:' not in text)

# 9. cuts that got the beat rule alone (score_cuts.py --beat-short) and beat_p
def m1b(name, rows, mode='full'):
    """rows: (id, score, rms_jump_db, rhythm_break, beat_p, window, note); an empty score with a rhythm_break is a --beat-short cut."""
    path = DIR / name
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'score', 'rms_jump_db', 'rhythm_break', 'beat_ok', 'beat_p', 'beat_window', 'mode', 'note'])
        for cut, score, step, brk, p, window, note in rows:
            w.writerow([cut, score, step, brk, '' if brk == '' else int(float(brk) <= 2), p, window, mode, note])
    return path


ONLY = 'beat rule only (8 s before, 4 s after the seam): no seam score'
SHORT_ROWS = [('B11/t1@out', '', '', 6, .2, '8,4', ONLY), ('B11/t2@out', '', '', 0, 1, '8,4', ONLY), ('B12/t1@in', '', '', 1, .8, '6,6', ONLY),
              ('B17/t1@out', '', '', 7, .1, '8,4', ONLY)]
FULL_ROWS = [('B11/t1@in', .5, 1, 0, .9, '8,8', ''), ('B11/t2@in', .3, -2, 0, .95, '8,8', ''), ('B12/t2@in', .2, 0, 0, 1, '8,8', ''),
             ('B13/t1@in', .4, 0, 0, 1, '8,8', ''), ('B13/t1@out', '', '', '', '', '', 'needs 8 s of audio on each side of the seam'),
             ('B16/t1@in', .6, 0, 4, .1, '8,8', ''), ('B16/t2@in', .5, 0, 0, 1, '8,8', ''),
             ('B17/t1@in', .7, 0, 5, .05, '8,8', ''), ('B17/t2@in', .1, 0, 0, 1, '8,8', '')]
f = m1b('short_out.csv', FULL_ROWS + SHORT_ROWS)
f0 = m1b('short_left_out.csv', FULL_ROWS)
g = m3('short_out_m3.csv', ['id', 'h'], [('B11/t1', 1), ('B11/t2', 0), ('B12/t1', 1), ('B12/t2', 0), ('B13/t1', 1), ('B16/t1', 1),
                                          ('B16/t2', 0), ('B17/t1', 1), ('B17/t2', 0)])
r, text = run('--m1', f, '--m3', g, '--rank', 'h', '--no-gate')
check('a beat-only cut keeps its take', r['B11/t1']['status'] == 'picked' and r['B11/t1']['beat_only_seams'] == '1' and r['B11/t1']['seams'] == '2')
check('a failing beat-only cut flags the take, in its own columns', r['B11/t1']['listen'] == '1' and r['B11/t1']['short_beat_ok'] == '0'
      and r['B11/t1']['short_rhythm_break'] == '6' and r['B11/t1']['short_beat_p'] == '0.2')
check('beat_ok, rhythm_break and beat_p come only from the seams with a seam score', r['B11/t1']['beat_ok'] == '1'
      and r['B11/t1']['rhythm_break'] == '0' and r['B11/t1']['beat_p'] == '0.9' and r['B11/t2']['beat_p'] == '0.95')
check('seam scores come only from the cuts that have one', r['B11/t1']['score'] == '0.5' and r['B11/t1']['rms_jump_db'] == '1')
check('listen_p is the lowest beat_p over every seam, scored or beat-only', r['B11/t1']['listen_p'] == '0.2' and r['B11/t2']['listen_p'] == '0.95'
      and r['B16/t1']['listen_p'] == '0.1' and r['B12/t1']['listen_p'] == '0.8')
check('b_note says a beat-only seam of the pick fails', r['B11/t1']['b_note'] == 'a beat-only seam of the pick fails the beat rule: listen')
check('a failing scored seam keeps the old note', r['B16/t1']['b_note'] == 'the pick fails the beat check: listen (1 other takes pass)'
      and r['B16/t1']['short_beat_ok'] == '')
check('a scored and a beat-only failure give both notes', r['B17/t1']['b_note']
      == 'the pick fails the beat check: listen (1 other takes pass); a beat-only seam of the pick fails the beat rule: listen')
check('a take with only beat-only cuts is out', r['B12/t1']['status'] == 'out: no seam with a seam score (beat rule only)'
      and r['B12/t2']['picked'] == '1' and r['B12/t1']['short_beat_ok'] == '1')
check('a skipped cut still puts its take out', r['B13/t1']['status'].startswith('out: cut B13/t1@out skipped (needs 8 s'))
check('the summary counts beat-only flags apart', 'listen: 3 of 4 picks fail the beat check' in text
      and '2 of the 3 on a beat-only seam (flag only)' in text)
r, text = run('--m1', f, '--m3', g, '--rank', 'score')
check('the gate ignores beat-only cuts: a take whose short outro fails still passes it', r['B11/t1']['status'] == 'picked'
      and r['B11/t1']['listen'] == '1' and r['B16/t1']['status'] == 'out: beat check' and r['B16/t2']['picked'] == '1'
      and r['B17/t1']['status'] == 'out: beat check' and 'listen: 1 of 4 picks fail the beat check' in text)
for argv in (('--rank', 'score'), ('--rank', 'score', '--no-gate'), ('--m3', g, '--rank', 'h'), ('--m3', g, '--rank', 'h', '--no-gate'),
             ('--m3', g, '--rank', 'score', 'h', '--weight', 'h=2'), ('--rank', 'beat_p', '--no-gate'), ('--rank', 'rhythm_break', '--lower', 'rhythm_break')):
    a, _ = run('--m1', f, *argv)
    b, _ = run('--m1', f0, *argv)
    same = all((a[t]['picked'], a[t]['place'], a[t]['status'], a[t]['mean_rank']) == (b[t]['picked'], b[t]['place'], b[t]['status'], b[t]['mean_rank'])
               for t in b)
    extra = set(a) - set(b)
    check(f'beat-only cuts cannot change the pick: {" ".join(map(str, argv[-3:]))[-40:]}',
          same and extra == {'B12/t1'} and a['B12/t1']['picked'] == '0')
r, _ = run('--m1', f, '--rank', 'beat_p', '--no-gate')
check('beat_p can rank in full mode (higher = less unusual), from scored seams only', r['B11/t2']['picked'] == '1'
      and r['B11/t2']['rank_beat_p'] == '1' and r['B12/t2']['picked'] == '1')
for col in ('short_beat_p', 'short_rhythm_break', 'short_beat_ok'):
    refused('--m1', f, '--rank', col, '--no-gate', says='beat-only seams')
refused('--m1', f, '--rank', 'listen_p', '--no-gate', says='a column of its own')
clash = m3('clash_m3.csv', ['id', 'listen_p', 'rank_h', 'status'], [('B11/t1', .1, 1, 'x'), ('B11/t2', .9, 2, 'y')])
for col in ('listen_p', 'rank_h', 'status'):
    refused('--m1', f, '--m3', clash, '--rank', col, '--no-gate', says='a column of its own')
r, _ = run('--m1', f0, '--rank', 'score')
check('no short_ columns when no cut is beat-only', 'short_beat_ok' not in r['B11/t1'] and r['B11/t1']['beat_only_seams'] == '0')
refused('--m1', m1b('short_sides.csv', [('B14/c1', .9, 0, 5, .1, '4,4', ''), ('B14/c2', .1, 0, 0, 1, '4,4', '')], mode='sides-only'),
        '--rank', 'beat_p', says='sides-only mode')
f = m1('old.csv', [('B15/c1', .5, 0, 0, 'full'), ('B15/c2', '', '', '', 'full', 'needs 8 s of audio on each side of the seam')])
r, _ = run('--m1', f, '--rank', 'score')
check('an older scores.csv (no beat_p) reads as before', r['B15/c1']['picked'] == '1' and r['B15/c2']['status'].startswith('out: cut B15/c2 skipped')
      and r['B15/c1']['beat_only_seams'] == '0' and 'beat_p' not in r['B15/c1'])

print(f'all {len(PASSED)} checks pass ({DIR})')
