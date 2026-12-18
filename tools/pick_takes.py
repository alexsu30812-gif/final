r"""Pick one take per B from Module 1's seam scores and, if given, Module 3's numbers: the last step of the merged pipeline.

  python tools/pick_takes.py --m1 scores.csv --rank score --out picks.csv
  python tools/pick_takes.py --m1 scores.csv --m3 m3.csv --m3-id "{b_id}/{take}" --rank score m3_score --weight m3_score=2 --out picks.csv
  python tools/pick_takes.py --m1 scores.csv --m3 m3.csv --m3-id "{song}/{cand}" --rank m3_score --no-gate --out picks.csv
      flag-only, the use the D3 integration analysis supports (12/17): Module 3 picks, Module 1 flags a pick that fails the beat rule

--m1      scores.csv from tools/score_cuts.py (run it with --beat for the beat gate). Cut ids name the B and the take: "B/take", or
          "B/take@seam" when a take has more than one seam (for example "B07/c3@in" and "B07/c3@out"). The B is everything before the
          last "/" of the take id.
--m3      optional: a CSV with one row per take, holding Module 3's numbers (harmony RRI, era, the reranker score, ...).
--m3-id   the --m3 column that holds the take id "B/take", or a template built from its columns, such as "{b_id}/c{seed}". Default: id.
--rank    the columns that rank the takes, from either file. Higher is better, except for the columns listed in --lower.
--weight  COLUMN=W, a weight for a ranked column (default 1 each). How much the seam counts against Module 3's numbers is a team decision.
--no-gate rank every take, without the beat gate.

For each B:
  1. A take is out if one of its cuts was skipped (score_cuts.py's note says why), if no cut of it has a seam score, or if it lacks a
     ranked number. A cut that got the beat rule alone (score_cuts.py --beat-short: 4 to 8 s on a side, no seam score) is not skipped,
     but it cannot change the pick: it never enters the gate or the ranking, and its beat values go to the short_ columns and to listen
     only. So the picks are the same as with those cuts left out of cuts.jsonl.
  2. Beat gate (in full mode, when scores.csv has beat_ok and --no-gate is not given): a take stays only if every one of its seams
     passes the beat rule. If no take of the B passes, every take stays and b_note says so.
  3. Each ranked column ranks the takes that are left (1 = best; equal values share the mean rank). The take with the lowest weighted
     mean rank is picked. Ties go to the better value of the first ranked column, then of the next, then to the lower take id.
  With --rank score alone, this picks the highest score among the takes that pass the beat rule, and the highest score when none does.
A take with several seams is as good as its worst seam, over the seams that have a seam score (8 s a side): its scores are their
minimum, rms_jump_db the step with the largest size, rhythm_break their maximum, beat_ok needs every one of them, and beat_p is their
minimum (the most unusual break). Beat-only seams are summed up apart, in short_rhythm_break (maximum), short_beat_ok (all must pass)
and short_beat_p (minimum); these columns flag, and --rank refuses them.
A failed beat check flags a join to listen to; it is not proof of a broken join (about 30% of natural cuts in real music fail it too,
MODULE1_SCORER.md). listen_p, the lowest of beat_p and short_beat_p (lower = rarer among natural cuts), says which flags to listen to
first; it is written out only and cannot rank.

Scores compare only within one scorer and one mode, so a file must hold one mode. In sides-only mode (4 s a side) the seam scores and the
beat rule only flag takes for a listen (MODULE1_SCORER.md). There the tool refuses to rank by them, uses no beat gate, and still writes
them out. The columns are then ranked by Module 3's numbers alone.

picks.csv: one row per take, each B's takes in pick order. Columns: b, take, picked (1 = the pick), place, status (picked, kept, or out:
the reason), listen (1 = a seam of the take, scored or beat-only, fails the beat rule: listen before using it; empty without beat_ok),
listen_p (the lowest beat_p over all its seams, scored or beat-only; empty without beat_p), mean_rank, the ranked columns and their rank_ columns, Module 1's other numbers (the short_ columns when some cut is beat-only), seams,
beat_only_seams (how many got the beat rule alone), mode, b_note. Without the gate (--no-gate, or sides-only), b_note says when the pick
fails the beat rule and how many other takes pass it; it also says when a beat-only seam of the pick fails. Needs only Python 3.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

GATE_COLUMN = 'beat_ok'
BEAT_COLUMNS = ('rhythm_break', 'beat_ok', 'beat_p')
BEAT_WORST = (('rhythm_break', max), (GATE_COLUMN, min), ('beat_p', min))
SHORT_COLUMNS = tuple('short_' + c for c in BEAT_COLUMNS)  # beat-only seams (score_cuts.py --beat-short): flags, never gate or rank
OWN_COLUMNS = ('b', 'take', 'picked', 'place', 'status', 'listen', 'listen_p', 'mean_rank', 'seams', 'beat_only_seams', 'mode', 'b_note')


def number(value, where):
    """A float, or None for an empty cell or nan."""
    text = (value or '').strip()
    if text == '' or text.lower() == 'nan':
        return None
    try:
        return float(text)
    except ValueError:
        raise SystemExit(f'{where}: {value!r} is not a number') from None


def take_of(cut_id):
    """'B/take@seam' or 'B/take' -> ('B', 'B/take')."""
    take = cut_id
    last = cut_id.rsplit('/', 1)[-1]
    if '@' in last:
        take = cut_id[:cut_id.rindex('@')]
    b = take.rpartition('/')[0]
    if not b:
        raise SystemExit(f'cut id {cut_id!r} names no B: use "B/take", or "B/take@seam" for a take with several seams')
    return b, take


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f'{path}: no rows')
    return list(rows[0].keys()), rows


def read_m1(path):
    """Module 1's cuts grouped into takes. Returns the scorer columns, whether beat_ok is there, the mode, and {take: dict}."""
    head, rows = read_csv(path)
    missing = {'id', 'score', 'mode'} - set(head)
    if missing:
        raise SystemExit(f'{path}: not a scores.csv from tools/score_cuts.py (no {", ".join(sorted(missing))} column)')
    scorers = head[head.index('score'):head.index('rms_jump_db')] if 'rms_jump_db' in head else ['score']
    modes = sorted({r['mode'] for r in rows})
    if len(modes) > 1:
        raise SystemExit(f'{path}: cuts scored in different modes ({", ".join(modes)}); scores compare only within one mode')
    cuts, seen = defaultdict(list), set()
    for r in rows:
        if r['id'] in seen:
            raise SystemExit(f'{path}: cut id {r["id"]!r} appears twice')
        seen.add(r['id'])
        cuts[take_of(r['id'])].append(r)
    takes = {}
    for (b, take), rs in cuts.items():
        t = dict(b=b, take=take, seams=len(rs), beat_only=0, values={}, out='')
        scored = [r for r in rs if number(r['score'], f'{path}, {r["id"]}, score') is not None]
        beat_only = [r for r in rs if r not in scored and 'rhythm_break' in head and number(r['rhythm_break'], f'{path}, {r["id"]}, rhythm_break') is not None]
        skipped = [r for r in rs if r not in scored and r not in beat_only]
        if skipped:
            note = skipped[0].get('note', '') or 'no score'
            t['out'] = f'out: cut {skipped[0]["id"]} skipped ({note})'
            takes[take] = t
            continue
        t['beat_only'] = len(beat_only)
        # Everything that can gate or rank comes from the seams with a seam score; --beat-short seams only fill the short_ columns.
        for col in scorers:
            got = [number(r[col], f'{path}, {r["id"]}, {col}') for r in scored]
            t['values'][col] = None if not got or None in got else min(got)
        if 'rms_jump_db' in head:
            steps = [number(r['rms_jump_db'], f'{path}, {r["id"]}, rms_jump_db') for r in scored]
            t['values']['rms_jump_db'] = None if not steps or None in steps else max(steps, key=abs)
        for prefix, seams in (('', scored), ('short_', beat_only)):
            if not seams:
                continue
            for col, worst in BEAT_WORST:
                if col in head:
                    got = [number(r[col], f'{path}, {r["id"]}, {col}') for r in seams]
                    t['values'][prefix + col] = None if None in got else worst(got)
        if not scored:
            t['out'] = 'out: no seam with a seam score (beat rule only)'
        takes[take] = t
    return scorers, GATE_COLUMN in head, modes[0], takes


def read_m3(path, idspec):
    """{take id: row}; idspec is a column name or a template such as '{b_id}/c{seed}'."""
    head, rows = read_csv(path)
    if '{' not in idspec and idspec not in head:
        raise SystemExit(f'{path}: no column {idspec!r} for the take id (set --m3-id to a column or a template like "{{b_id}}/{{take}}")')
    out = {}
    for i, r in enumerate(rows, 2):
        try:
            key = idspec.format_map(r) if '{' in idspec else r[idspec]
        except KeyError as e:
            raise SystemExit(f'{path}: --m3-id {idspec!r} names a column it does not have: {e}') from None
        if key in out:
            raise SystemExit(f'{path}, line {i}: a second row for take {key!r}')
        out[key] = r
    return head, out


def ranks(values, higher):
    """1 = best; equal values share the mean of their ranks."""
    order = sorted(range(len(values)), key=lambda i: -values[i] if higher else values[i])
    out, i = [0.] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            out[k] = (i + j) / 2 + 1
        i = j + 1
    return out


def pick(args):
    scorers, has_gate, mode, takes = read_m1(args.m1)
    m3_head, m3 = read_m3(args.m3, args.m3_id) if args.m3 else ([], {})
    m1_columns = scorers + [c for c in ('rms_jump_db',) + BEAT_COLUMNS + SHORT_COLUMNS if any(c in t['values'] for t in takes.values())]
    if len(set(args.rank)) < len(args.rank):
        raise SystemExit('--rank names a column twice')
    lower, weights = set(args.lower), {}
    for item in args.weight:
        col, _, w = item.partition('=')
        if col not in args.rank:
            raise SystemExit(f'--weight {item}: {col!r} is not in --rank')
        weights[col] = number(w, f'--weight {item}')
        if weights[col] is None or weights[col] <= 0:
            raise SystemExit(f'--weight {item}: the weight must be a positive number')
    for col in lower:
        if col not in args.rank:
            raise SystemExit(f'--lower {col}: not in --rank')
    source = {}
    for col in args.rank:
        if col == GATE_COLUMN:
            raise SystemExit(f'{GATE_COLUMN} is the gate, not a ranking column')
        if col in SHORT_COLUMNS:
            raise SystemExit(f'--rank {col}: beat-only seams (score_cuts.py --beat-short) only flag takes for a listen; they cannot rank '
                             'or gate')
        if col in OWN_COLUMNS or col.startswith('rank_'):
            raise SystemExit(f'--rank {col}: picks.csv writes a column of its own with this name; rename it in the --m3 file')
        here = [name for name, cols in (('--m1', m1_columns), ('--m3', m3_head)) if col in cols]
        if not here:
            raise SystemExit(f'--rank {col}: no such column in --m1 ({", ".join(m1_columns)})' + (f' or --m3 ({", ".join(m3_head)})' if args.m3 else ''))
        if len(here) > 1:
            raise SystemExit(f'--rank {col}: both files have this column; rename it in the --m3 file')
        source[col] = here[0]
    if mode == 'sides-only':
        flagged = [col for col in args.rank if source[col] == '--m1' and (col in scorers or col in BEAT_COLUMNS)]
        if flagged:
            raise SystemExit(f'--rank {" ".join(flagged)}: in sides-only mode (4 s a side) the seam scores and the beat rule only flag takes '
                             'for a listen (MODULE1_SCORER.md). Rank by Module 3\'s numbers, or score the cuts with 8 s a side.')
    gate = has_gate and mode == 'full' and not args.no_gate
    notes = []
    if not has_gate and not args.no_gate:
        notes.append('no beat_ok column (run score_cuts.py with --beat): no beat gate')
    if has_gate and mode != 'full':
        notes.append('sides-only mode: no beat gate; beat_ok is written out as a flag')

    for t in takes.values():
        if t['out']:
            continue
        row = m3.get(t['take'])
        for col in args.rank:
            if source[col] == '--m3':
                if row is None:
                    t['out'] = 'out: no --m3 row'
                    break
                t['values'][col] = number(row[col], f'{args.m3}, {t["take"]}, {col}')
            if t['values'].get(col) is None:
                t['out'] = f'out: no {col}'
                break
    unmatched = sorted(set(m3) - set(takes))

    by_b = defaultdict(list)
    for t in takes.values():
        by_b[t['b']].append(t)
    counts = defaultdict(int)
    for b, ts in by_b.items():
        ts.sort(key=lambda t: t['take'])
        live = [t for t in ts if not t['out']]
        note = ''
        if gate and live:
            passing = [t for t in live if t['values'][GATE_COLUMN] == 1]
            if passing:
                for t in live:
                    if t not in passing:
                        t['out'] = 'out: beat check'
                        counts['beat'] += 1
                live = passing
            else:
                note = 'no take passes the beat check: all kept'
                counts['none pass'] += 1
        if not live:
            note = note or 'no take left'
            counts['no pick'] += 1
        for col in args.rank:
            for t, r in zip(live, ranks([t['values'][col] for t in live], col not in lower)):
                t['rank_' + col] = r
        total = sum(weights.get(col, 1.) for col in args.rank)
        for t in live:
            t['mean_rank'] = sum(weights.get(col, 1.) * t['rank_' + col] for col in args.rank) / total
        better = lambda t: [t['mean_rank']] + [(-1 if col not in lower else 1) * t['values'][col] for col in args.rank] + [t['take']]  # noqa: E731
        live.sort(key=better)
        for place, t in enumerate(live, 1):
            t['place'], t['status'] = place, 'picked' if place == 1 else 'kept'
        if live:
            full_fail = has_gate and live[0]['values'].get(GATE_COLUMN) == 0
            short_fail = live[0]['values'].get('short_' + GATE_COLUMN) == 0
            counts['listen'] += full_fail or short_fail
            counts['listen, beat-only'] += short_fail
            if full_fail and not gate:
                alt = sum(t['values'].get(GATE_COLUMN) == 1 for t in live[1:])
                counts['listen, another passes'] += bool(alt)
                note = note or f'the pick fails the beat check: listen ({alt} other takes pass)'
            if short_fail:
                said = 'a beat-only seam of the pick fails the beat rule: listen'
                note = f'{note}; {said}' if note else said
        for t in ts:
            t['b_note'] = note
            t.setdefault('status', t['out'])
        counts['takes'] += len(ts)
        counts['out'] += sum(bool(t['out']) and t['out'] != 'out: beat check' for t in ts)

    others = [c for c in m1_columns if c not in args.rank]
    head = (['b', 'take', 'picked', 'place', 'status', 'listen', 'listen_p', 'mean_rank'] + list(args.rank) + ['rank_' + c for c in args.rank] + others
            + ['seams', 'beat_only_seams', 'mode', 'b_note'])
    assert len(set(head)) == len(head), f'picks.csv would repeat a column: {head}'
    fmt = lambda v: '' if v is None else f'{v:.6g}' if isinstance(v, float) else v  # noqa: E731
    def listen(t):
        flags = [v for v in (t['values'].get(GATE_COLUMN), t['values'].get('short_' + GATE_COLUMN)) if v is not None]
        return int(any(v != 1 for v in flags)) if flags else ''

    def listen_p(t):
        ps = [v for v in (t['values'].get('beat_p'), t['values'].get('short_beat_p')) if v is not None]
        return fmt(min(ps)) if ps else ''
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(head)
        for b in sorted(by_b):
            for t in sorted(by_b[b], key=lambda t: (t.get('place', 10 ** 9), t['take'])):
                w.writerow([b, t['take'], int(t.get('place') == 1), t.get('place', ''), t['status'], listen(t), listen_p(t), fmt(t.get('mean_rank'))]
                           + [fmt(t['values'].get(c)) for c in args.rank] + [fmt(t.get('rank_' + c)) for c in args.rank]
                           + [fmt(t['values'].get(c)) for c in others] + [t['seams'], t['beat_only'], mode, t['b_note']])
    picked = len(by_b) - counts['no pick']
    print(f'{len(by_b)} B, {counts["takes"]} takes, mode {mode}; ranked by '
          + ', '.join(f'{c} ({"lower" if c in lower else "higher"} better, weight {weights.get(c, 1.):g})' for c in args.rank))
    print(f'picked {picked} of {len(by_b)} B' + (f'; beat gate: {counts["beat"]} takes out, {counts["none pass"]} B with no passing take (all kept)' if gate else '; no beat gate')
          + f'; out for other reasons: {counts["out"]} takes -> {args.out}')
    if has_gate:
        short = any(t['beat_only'] for t in takes.values())
        print(f'listen: {counts["listen"]} of {picked} picks fail the beat check'
              + ('' if gate else f', {counts["listen, another passes"]} of them with another take that passes')
              + (f'; {counts["listen, beat-only"]} of the {counts["listen"]} on a beat-only seam (flag only)' if short else ''))
    for n in notes:
        print('note:', n)
    if unmatched:
        print(f'note: {len(unmatched)} --m3 rows match no take in --m1, for example {unmatched[0]!r}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--m1', type=Path, required=True, help="scores.csv from tools/score_cuts.py")
    parser.add_argument('--m3', type=Path, help="Module 3's numbers, one row per take")
    parser.add_argument('--m3-id', default='id', help='column or template for the take id in --m3 (default: id)')
    parser.add_argument('--rank', nargs='+', required=True, help='columns that rank the takes')
    parser.add_argument('--lower', nargs='*', default=[], help='ranked columns where lower is better')
    parser.add_argument('--weight', nargs='*', default=[], help='COLUMN=W (default 1 each)')
    parser.add_argument('--no-gate', action='store_true', help='rank every take, without the beat gate')
    parser.add_argument('--out', type=Path, required=True)
    return pick(parser.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
