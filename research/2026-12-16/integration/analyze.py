r"""Module 1 x Module 3 integration analysis: blocks B0-B4 of EXPERIMENT_PLAN.md (version 3.3).

  python analyze.py selftest
  python analyze.py d3 --out NEW_DIR [--controls CSV]          (after M1: stops when the D3 control measurements are not there)
  python analyze.py table --m1 M1.csv --m3 M3.csv --pool METHOD [--m3-pool METHOD] --songs SONGS --out NEW_DIR
                          [--controls CSV --control-cuts CUTS.json] [--m3-picks CSV]
  python analyze.py compare --m1 M1.csv --baseline METHOD --methods METHOD [METHOD ...] --songs SONGS --out NEW_DIR

Every run writes into a new, empty directory: status.json says "running" first, and the result package (the JSON, SUMMARY.md and
the final status.json) is written only after every check has passed, so a failed attempt never leaves results behind.
Group labels (cross / same, one a song) give extra blocks under by_group; they never replace the whole pool's block "all".
The control cuts are checked against their approved manifest (D3: controls.frozen_d3(); D5: the controls.py build JSON): the same ids,
the manifest's method = the measured method = the pool, songs, cands, kinds, times (blank on ineligible cuts) and eligibility.
Group labels may come from both Module 1 (the table, or the frozen 12/12 build on D3) and Module 3; they must agree take by take.

Per take (one join, the in-join c0): Module 1's v3 score, rhythm_break (the beat rule fails above 2), beat_ok (tools/score_cuts.py decides
it at full precision; its CSV keeps 2 decimals of rhythm_break), seam_z and seam_dB; Module 3's rri_sel, rri_progr, rri_prod, shift_ft and
shift_ft2. Module 3's score is rri_sel - max(0, -shift_ft) / 10. SONGS is the predefined song manifest: one id a line, or a seams.json.

Inputs are checked before anything is computed (B0). A failed check stops the run; status.json then says "stop and investigate" and why:
an empty manifest; duplicate takes; songs other than the manifest's; takes other than cand1-cand5; a group label other than cross / same, or
two labels for one song; a missing or non-finite picking or decision number (v3,
rhythm_break, rri_sel, shift_ft, shift_ft2, rri_progr); Module 1 and Module 3 listing different takes; a 2-decimal rhythm_break within .005
of 2 without beat_ok; beat_ok against rhythm_break; Module 3's own picks not reproduced; tools/pick_takes.py picking otherwise than this
file; an incomplete control manifest; a stored beat decision the controls do not reproduce. rri_prod, seam_z and seam_dB are reported
with their n.

Picking rules (one song's takes; "feasible" = the takes that pass the beat rule, or every take when none does):
  R  random take: the pool mean
  A  Module 3 alone: the highest Module 3 score among all takes, then the lower take id
  B  beat rule, then Module 3: the highest Module 3 score among the feasible takes, then the lower take id
  D  beat rule, then Module 3's top two (descending Module 3 score, then ascending take id); between them descending v3, then descending
     Module 3 score, then ascending take id (a two-stage rerank that can pass over Module 3's best take)
  C  beat rule, then the mean rank of v3, rri_sel and older (lower better; Module 3's clipped age penalty), as tools/pick_takes.py
     --rank score rri_sel older --lower older: ties by the better v3, then rri_sel, then older, then the lower take id
  E  beat rule, then the highest v3, then the lower take id (Module 1 alone)

Every number is a mean over songs; intervals are 95 % percentile bootstrap intervals over songs (10,000 resamples, seed 20261216).
Cost evidence, B against A, on the song means of shift_ft2 (budget -0.5 model years) and rri_progr (budget -0.05):
  noninferior    both interval lower bounds within the budgets
  inconclusive   both point estimates within the budgets, an interval crosses
  do not adopt   a point estimate beyond its budget
Operational status, with BC (the control cuts' credibility condition, controls.py):
  stop and investigate                              invalid inputs, a failed B0 or reproduction check
  do not adopt automatic filtering (flag-only)      cost evidence "do not adopt"
  provisional demonstration or flag-only            cost evidence "inconclusive"; or "noninferior" with BC missing or failed
  eligible for the declared demonstration policy    cost evidence "noninferior" and BC passed
No rescued song (on every song A already passes, or every take fails) = an inactive gate: no incremental selection benefit shown.
"""
import argparse
import csv
import itertools
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
import pick_takes  # noqa: E402

BEAT_LIMIT, ROUNDED = 2.0, 0.005
ERA_MARGIN, HARMONY_MARGIN, A_INT_LIMIT = -0.5, -0.05, 0.20
CANDS = tuple(f'cand{k}' for k in range(1, 6))
PICKING = ('v3', 'rhythm_break', 'rri_sel', 'shift_ft')
DECISION = ('shift_ft2', 'rri_progr')
AUX = ('rri_prod', 'seam_z', 'seam_dB')
METRICS = ['shift_ft2', 'rri_progr', 'rri_prod', 'seam_z', 'seam_dB', 'beat_fail', 'v3_rank', 'm3_rank']
RULES = ['A', 'B', 'D', 'C', 'E']
KINDS = ('AB', 'A_int', 'B_int', 'BA')
STRATA = ('cross', 'same')
CONTROL_COLUMNS = ['id', 'method', 'song', 'cand', 'kind', 't', 'status', 'rhythm_break', 'one_grid_break', 'abs_log2_period_ratio',
                   'stored_beat_ok']
SEED, RESAMPLES = 20261216, 10000
D3_SONGS = ROOT / 'data/local/d3_20261212/d3/seams.json'
D3_CONTROLS = ROOT / 'outputs/integration_20261216/d3_controls.csv'
STOP = 'stop and investigate'
NO = 'do not adopt automatic filtering (flag-only)'
PROVISIONAL = 'provisional demonstration or flag-only'
ELIGIBLE = 'eligible for the declared demonstration policy'


class Stop(Exception):
    """Invalid inputs or a failed check: nothing is decided."""


def num(x):
    """A finite float, else nan."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def read_unique(path, key):
    """A CSV's rows by key; a duplicate key stops."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        k = key(r)
        if k in out:
            raise Stop(f'{path}: duplicate row {k}')
        out[k] = r
    return out


def read_songs(path):
    """The predefined song manifest: one song id a line (# for comments), or the keys of a seams.json."""
    path = Path(path)
    if path.suffix == '.json':
        return sorted(json.loads(path.read_text(encoding='utf-8')))
    return sorted(x.strip() for x in path.read_text(encoding='utf-8').splitlines() if x.strip() and not x.lstrip().startswith('#'))


def beat_flag(text):
    """beat_ok as written by score_cuts.py: 1 or 0; None when the column is empty or absent."""
    text = (text or '').strip()
    if text == '':
        return None
    if text not in ('0', '1'):
        raise Stop(f'beat_ok {text!r} is not 0 or 1')
    return int(text)


def beat_decision(rb, beat_ok, where):
    """True = the take passes the beat rule. beat_ok, when given, decides (checked against the 2-decimal rhythm_break wherever that is
    unambiguous); without it the stored rhythm_break decides, and must not lie within ROUNDED of the limit."""
    if beat_ok is not None:
        if beat_ok not in (0, 1):
            raise Stop(f'{where}: beat_ok {beat_ok!r} is not 0 or 1')
        if abs(rb - BEAT_LIMIT) > ROUNDED and beat_ok != int(rb <= BEAT_LIMIT):
            raise Stop(f'{where}: beat_ok {beat_ok} disagrees with rhythm_break {rb}')
        return bool(beat_ok)
    if abs(rb - BEAT_LIMIT) <= ROUNDED:
        raise Stop(f'{where}: rhythm_break {rb} lies within {ROUNDED} of {BEAT_LIMIT}; 2 decimals cannot decide the beat rule')
    return rb <= BEAT_LIMIT


def m3_score(t):
    return t['rri_sel'] - max(0.0, -t['shift_ft']) / 10


def agreed_label(where, *labels):
    """One take's group label from the sources that give one: every nonblank label must be the same; '' when none gives one."""
    got = {(x or '').strip() for x in labels} - {''}
    if len(got) > 1:
        raise Stop(f'{where}: Module 1 and Module 3 give different group labels {sorted(got)}')
    return got.pop() if got else ''


def song_groups(labels):
    """{song: label} from (song, label) pairs, one per take: one label a song, all from STRATA; None when no take has a label."""
    by = {}
    for s, g in labels:
        by.setdefault(s, set()).add((g or '').strip())
    out = {}
    for s, gs in by.items():
        if len(gs) != 1:
            raise Stop(f'{s}: takes carry different group labels {sorted(gs)}')
        out[s] = gs.pop()
    if set(out.values()) == {''}:
        return None
    if not set(out.values()) <= set(STRATA):
        raise Stop(f'group labels {sorted(set(out.values()) - set(STRATA))} are not among {STRATA}')
    return out


def validate(takes, songs):
    """B0 input checks (any failure stops); returns the missing counts of the auxiliary numbers, which are reported with their n."""
    if not songs:
        raise Stop('the song manifest is empty')
    keys = Counter((t['song'], t['cand']) for t in takes)
    dup = sorted(k for k, n in keys.items() if n > 1)
    if dup:
        raise Stop(f'duplicate takes {dup[:5]}')
    have = {t['song'] for t in takes}
    if have != set(songs):
        raise Stop(f'songs differ from the manifest: missing {sorted(set(songs) - have)}, not in it {sorted(have - set(songs))}')
    for s in songs:
        got = tuple(sorted(c for (x, c) in keys if x == s))
        if got != CANDS:
            raise Stop(f'{s}: takes {got}, want {CANDS}')
    for t in takes:
        bad = [c for c in PICKING + DECISION if math.isnan(t[c])]
        if bad:
            raise Stop(f"{t['song']} {t['cand']}: no finite {', '.join(bad)}")
    return {c: sum(1 for t in takes if math.isnan(t[c])) for c in AUX}


def finish(takes):
    """Add the derived columns to every (validated) take."""
    for t in takes:
        t['m3'] = m3_score(t)
        t['older'] = max(0.0, -t['shift_ft']) / 10
        t['passes'] = beat_decision(t['rhythm_break'], t.get('beat_ok'), f"{t['song']} {t['cand']}")
        t['take'] = f"{t['song']}/{t['cand']}"
    return takes


def by_song(takes):
    out = {}
    for t in takes:
        out.setdefault(t['song'], []).append(t)
    return {k: sorted(v, key=lambda t: t['take']) for k, v in sorted(out.items())}


def pool(takes, songs):
    """Validated takes by song, and the auxiliary missing counts."""
    missing = validate(takes, songs)
    return by_song(finish(takes)), missing


def rule_pick(rule, ts):
    """The take a rule picks among one song's takes."""
    feasible = [t for t in ts if t['passes']] or ts
    if rule == 'A':
        return sorted(ts, key=lambda t: (-t['m3'], t['take']))[0]
    if rule == 'B':
        return sorted(feasible, key=lambda t: (-t['m3'], t['take']))[0]
    if rule == 'D':
        top = sorted(feasible, key=lambda t: (-t['m3'], t['take']))[:2]
        return sorted(top, key=lambda t: (-t['v3'], -t['m3'], t['take']))[0]
    if rule == 'C':
        cols = [('v3', 1), ('rri_sel', 1), ('older', -1)]           # +1: higher is better, -1: lower is better
        rk = {c: pick_takes.ranks([t[c] for t in feasible], sign > 0) for c, sign in cols}
        mean = [sum(rk[c][i] for c, _ in cols) / len(cols) for i in range(len(feasible))]
        order = sorted(range(len(feasible)), key=lambda i: (mean[i],) + tuple(-sign * feasible[i][c] for c, sign in cols) + (feasible[i]['take'],))
        return feasible[order[0]]
    if rule == 'E':
        return sorted(feasible, key=lambda t: (-t['v3'], t['take']))[0]
    raise ValueError(rule)


def within_rank(ts, t, col):
    """1 = the best of the song's takes on col (higher is better)."""
    r = pick_takes.ranks([x[col] for x in ts], True)
    return r[ts.index(t)]


def metrics_of(ts, t):
    return dict(shift_ft2=t['shift_ft2'], rri_progr=t['rri_progr'], rri_prod=t['rri_prod'], seam_z=t['seam_z'], seam_dB=t['seam_dB'],
                beat_fail=0.0 if t['passes'] else 1.0, v3_rank=within_rank(ts, t, 'v3'), m3_rank=within_rank(ts, t, 'm3'))


def pool_mean(ts):
    rows = [metrics_of(ts, t) for t in ts]
    out = {}
    for m in METRICS:
        x = [r[m] for r in rows if not math.isnan(r[m])]
        out[m] = float(np.mean(x)) if x else math.nan
    return out


def boot(values):
    """Mean and 95 % bootstrap interval over songs, nan dropped and counted: (mean, lo, hi, n, dropped)."""
    values = list(values)
    x = np.asarray([v for v in values if not math.isnan(float(v))], float)
    if len(x) == 0:
        return dict(mean=math.nan, lo=math.nan, hi=math.nan, n=0, dropped=len(values))
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), n=int(len(x)), dropped=len(values) - int(len(x)))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return math.nan
    return float(spearmanr(a[ok], b[ok]).statistic)


def analyse(songs, groups=None):
    """Blocks B1-B3 on {song: [takes]}; groups = {song: group label} for the split by group."""
    picks = {s: {r: rule_pick(r, ts) for r in RULES} for s, ts in songs.items()}
    per = {s: {r: metrics_of(ts, picks[s][r]) for r in RULES} for s, ts in songs.items()}
    pools = {s: pool_mean(ts) for s, ts in songs.items()}

    def block(keys):
        out = {'n_songs': len(keys), 'R': {m: boot([pools[s][m] for s in keys]) for m in METRICS}}
        for r in RULES:
            out[r] = {m: boot([per[s][r][m] for s in keys]) for m in METRICS}
        out['delta_vs_A'] = {}
        for r in RULES[1:]:
            changed = [s for s in keys if picks[s][r]['take'] != picks[s]['A']['take']]
            out['delta_vs_A'][r] = {'changed_songs': len(changed), 'changed': sorted(changed)}
            for m in METRICS:
                out['delta_vs_A'][r][m] = boot([per[s][r][m] - per[s]['A'][m] for s in keys])
                out['delta_vs_A'][r][m + '_changed_only'] = boot([per[s][r][m] - per[s]['A'][m] for s in changed])
        rescued = sorted(s for s in keys if not picks[s]['A']['passes'] and any(t['passes'] for t in songs[s]))
        out['counts'] = dict(A_passes=sum(1 for s in keys if picks[s]['A']['passes']), A_fails_B_rescues=len(rescued),
                             all_fail=sum(1 for s in keys if not any(t['passes'] for t in songs[s])),
                             invalid=0)                             # validate() stops on any invalid take
        assert sum(out['counts'].values()) == len(keys)
        out['rescued'] = rescued
        out['gate_active'] = bool(rescued)
        out['B_changed_songs'] = [dict(song=s, A=picks[s]['A']['take'], B=picks[s]['B']['take'],
                                       **{m: per[s]['B'][m] - per[s]['A'][m] for m in ('shift_ft2', 'rri_progr', 'rri_prod', 'seam_z', 'seam_dB')})
                                  for s in keys if picks[s]['B']['take'] != picks[s]['A']['take']]
        out['picked_cand'] = {r: {c: sum(1 for s in keys if picks[s][r]['cand'] == c) for c in CANDS} for r in RULES}
        return out

    keys = sorted(songs)
    res = {'all': block(keys), 'by_group': {}}
    if groups:
        for g in sorted(set(groups.values())):
            res['by_group'][g] = block([s for s in keys if groups.get(s) == g])
    # B2: G6 and B-likeness, within song
    pairs = {'v3~shift_ft2': ('v3', 'shift_ft2'), 'pass~shift_ft2': ('passes', 'shift_ft2'), 'v3~rri_progr': ('v3', 'rri_progr'),
             'pass~rri_progr': ('passes', 'rri_progr'), 'v3~rri_prod': ('v3', 'rri_prod'), 'pass~rri_prod': ('passes', 'rri_prod')}
    res['within_song_spearman'] = {}
    for name, (a, b) in pairs.items():
        rho = [spearman([float(t[a]) for t in songs[s]], [float(t[b]) for t in songs[s]]) for s in keys]
        res['within_song_spearman'][name] = dict(boot(rho), per_song={s: r for s, r in zip(keys, rho)},
                                                 undefined=sum(1 for r in rho if math.isnan(r)))
    res['within_song_spearman']['songs_all_pass'] = sum(1 for s in keys if all(t['passes'] for t in songs[s]))
    res['within_song_spearman']['songs_all_fail'] = sum(1 for s in keys if not any(t['passes'] for t in songs[s]))
    g6 = res['within_song_spearman']['v3~shift_ft2']
    res['G6_v3'] = dict(point_within=bool(abs(g6['mean']) < 0.2), interval_within=bool(g6['lo'] > -0.2 and g6['hi'] < 0.2))
    # B3: takes needed, on this fixed pool of five seeds
    all_takes = [t for s in keys for t in songs[s]]
    res['beat_fail_rate'] = float(np.mean([0.0 if t['passes'] else 1.0 for t in all_takes]))
    res['fail_rate_by_cand'] = {c: float(np.mean([0.0 if t['passes'] else 1.0 for t in all_takes if t['cand'] == c])) for c in CANDS}
    res['share_with_a_passing_take'] = {}
    k_pass = {s: sum(t['passes'] for t in songs[s]) for s in keys}
    for n in range(1, len(CANDS) + 1):
        per_song = [1 - math.comb(len(CANDS) - k_pass[s], n) / math.comb(len(CANDS), n) for s in keys]
        shares = [np.mean([any(t['passes'] for t in songs[s] if t['cand'] in sub) for s in keys]) for sub in itertools.combinations(CANDS, n)]
        assert abs(np.mean(per_song) - np.mean(shares)) < 1e-9
        res['share_with_a_passing_take'][n] = boot(per_song)
    covered = sum(1 for s in keys if k_pass[s] > 0)
    res['songs_with_a_passing_take'] = dict(songs=covered, of=len(keys), zero_pass=len(keys) - covered,
                                            one_sided_95_lower=float(beta.ppf(0.05, covered, len(keys) - covered + 1)) if covered else 0.0)
    res['picks'] = {s: {r: picks[s][r]['take'] for r in RULES} for s in keys}
    return res


def decide(res, bc_state, n_manifest):
    """The cost evidence of B against A and the operational status (see the top); both endpoints must cover every manifest song."""
    a = res['all']
    era, harm = a['delta_vs_A']['B']['shift_ft2'], a['delta_vs_A']['B']['rri_progr']
    if not (a['n_songs'] == era['n'] == harm['n'] == n_manifest):
        raise Stop(f"a decision endpoint does not cover every manifest song ({era['n']}, {harm['n']} of {n_manifest})")
    within = era['mean'] >= ERA_MARGIN and harm['mean'] >= HARMONY_MARGIN
    bounds = era['lo'] >= ERA_MARGIN and harm['lo'] >= HARMONY_MARGIN
    cost = 'noninferior' if within and bounds else 'inconclusive' if within else 'do not adopt'
    status = NO if cost == 'do not adopt' else PROVISIONAL if cost == 'inconclusive' or bc_state != 'pass' else ELIGIBLE
    rescued = a['counts']['A_fails_B_rescues']
    return dict(cost_evidence=cost, bc=bc_state, operational_status=status, gate_active=rescued > 0,
                benefit=f'{rescued} rescued songs' if rescued else 'none shown: the gate is inactive (B picks what A picks on every song)',
                era_budget=ERA_MARGIN, harmony_budget=HARMONY_MARGIN, era=era, harmony=harm)


def check_with_pick_takes(songs, workdir):
    """B0: tools/pick_takes.py must pick what rule_pick picks for A, B, C and E."""
    workdir = Path(workdir)
    m1, m3 = workdir / 'm1.csv', workdir / 'm3.csv'
    with open(m1, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'score', 'rhythm_break', 'beat_ok', 'mode', 'note'])
        for ts in songs.values():
            for t in ts:
                w.writerow([t['take'] + '@in', repr(t['v3']), repr(t['rhythm_break']), 1 if t['passes'] else 0, 'full', ''])
    with open(m3, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'm3_score', 'rri_sel', 'older'])
        for ts in songs.values():
            for t in ts:
                w.writerow([t['take'], repr(t['m3']), repr(t['rri_sel']), repr(t['older'])])
    runs = {'A': ['--no-gate', '--rank', 'm3_score'], 'B': ['--rank', 'm3_score'], 'C': ['--rank', 'score', 'rri_sel', 'older', '--lower', 'older'],
            'E': ['--rank', 'score']}
    out = {}
    for rule, extra in runs.items():
        path = workdir / f'picks_{rule}.csv'
        pick_takes.main(['--m1', str(m1), '--m3', str(m3)] + extra + ['--out', str(path)])
        with open(path, encoding='utf-8') as f:
            got = {r['b']: r['take'] for r in csv.DictReader(f) if r['picked'] == '1'}
        want = {s: rule_pick(rule, ts)['take'] for s, ts in songs.items()}
        out[f'pick_takes_{rule}'] = dict(same=sum(got.get(s) == want[s] for s in want), songs=len(want),
                                         differ=sorted(s for s in want if got.get(s) != want[s]))
    return out


def reproduce_picks(songs, path):
    """B0: Module 3's own picks (a CSV of song and picked, picked ending in /candK) against rule A."""
    theirs = {s: r['picked'].strip().split('/')[-1] for s, r in read_unique(path, lambda r: r['song']).items()}
    ours = {s: rule_pick('A', ts)['cand'] for s, ts in songs.items()}
    return dict(same=sum(ours[s] == theirs.get(s) for s in ours), songs=len(ours), differ=sorted(s for s in ours if ours[s] != theirs.get(s)))


def enforce(checks):
    """B0 agreement: every check must agree on every song, or the run stops."""
    bad = [f"{name}: {v['same']} of {v['songs']} (differ {v['differ'][:5]})" for name, v in checks.items() if v['same'] != v['songs']]
    if bad:
        raise Stop('B0 failed: ' + '; '.join(bad))


def load_d3():
    """D3, M1 pool, in-join: Module 1 from the frozen 12/12 evaluation, Module 3 from the Module 3 owner's rerank_cands.csv."""
    s = json.load(open(ROOT / 'outputs/scorer_v3_20261212/scores.json', encoding='utf-8'))['d3']
    rows, sc = s['rows'], s['scores']
    raw = {r['id']: r for r in json.load(open(ROOT / 'outputs/scorer_v3_20261212/d3/seams.json', encoding='utf-8'))}  # seam values unrounded
    m1, g1 = {}, {}
    for i, r in enumerate(rows):
        if r['kind'] == 'AB' and r['method'] == 'M1':
            key = (r['song'], f"cand{r['cand']}")
            if key in m1:
                raise Stop(f'scores.json: duplicate M1 AB row {key}')
            g1[key] = raw[r['id']].get('group')
            m1[key] = dict(v3=num(sc['v3'][i]), rhythm_break=num(r['rhythm_break']), beat_ok=None,
                           seam_z=num(raw[r['id']]['seam_z']), seam_dB=num(raw[r['id']]['seam_dB']))
    m3 = {k: r for k, r in read_unique(ROOT / 'data/local/p3_repo_20261216/rerank_cands.csv', lambda r: (r['song'], r['method'], r['cand'])).items()
          if k[1] == 'M1'}
    m3 = {(s, c): r for (s, _, c), r in m3.items()}
    if set(m1) != set(m3):
        raise Stop(f'Module 1 and Module 3 list different D3 M1 takes: {sorted(set(m1) ^ set(m3))[:5]}')
    takes = [dict(song=s, method='M1', cand=c, **m1[(s, c)], **{x: num(m3[(s, c)][x]) for x in ['rri_sel', 'rri_progr', 'rri_prod', 'shift_ft', 'shift_ft2']})
             for (s, c) in sorted(m1)]
    groups = song_groups((s, agreed_label(f'{s} {c}', g1[(s, c)], m3[(s, c)].get('group'))) for (s, c) in sorted(m3))
    songs, missing = pool(takes, read_songs(D3_SONGS))
    return songs, groups, missing


def load_tables(m1_csv, m3_csv, pool_name, m3_pool, songs_list):
    """The table mode's inputs: Module 1's table (pipeline.py table) and Module 3's per-take table, one pool."""
    a = {(s, c): r for (s, m, c), r in read_unique(m1_csv, lambda r: (r['song'], r['method'], r['cand'])).items() if m == pool_name}
    b = {(s, c): r for (s, m, c), r in read_unique(m3_csv, lambda r: (r['song'], r['method'], r['cand'])).items() if m == m3_pool}
    if not a:
        raise Stop(f'no takes of method {pool_name!r} in {m1_csv}')
    if set(a) != set(b):
        raise Stop(f'Module 1 and Module 3 list different {pool_name} takes: {sorted(set(a) ^ set(b))[:5]}')
    takes = [dict(song=s, method=pool_name, cand=c, **{x: num(a[(s, c)].get(x)) for x in ['v3', 'rhythm_break', 'seam_z', 'seam_dB']},
                  beat_ok=beat_flag(a[(s, c)].get('beat_ok')), **{x: num(b[(s, c)].get(x)) for x in ['rri_sel', 'rri_progr', 'rri_prod', 'shift_ft', 'shift_ft2']})
             for (s, c) in sorted(a)]
    groups = song_groups((s, agreed_label(f'{s} {c}', a[(s, c)].get('group'), b[(s, c)].get('group'))) for (s, c) in sorted(b))
    songs, missing = pool(takes, songs_list)
    return songs, groups, missing


def controls(path, manifest, method, songs, picks, rescued):
    """BC on the pool's control cuts (controls.py run), checked against the approved manifest (D3: controls.frozen_d3(); D5: the
    controls.py build JSON): the same ids, method, songs, cands, kinds, times and eligibility, nothing else; then the pool checks and
    the AB reproduction (any failure stops); flag rates by kind; the credibility condition on the matched AB / A_int takes;
    octave-compatible flags; the A picks the gate removed; c1 of the c0 picks."""
    rows = read_unique(path, lambda r: r['id'])
    if not rows or not set(CONTROL_COLUMNS) <= set(next(iter(rows.values()))):
        raise Stop(f"{path}: no rows, or columns missing: {sorted(set(CONTROL_COLUMNS) - set(next(iter(rows.values())))) if rows else CONTROL_COLUMNS}")
    want = {}
    for m in manifest:
        if m['id'] in want:
            raise Stop(f"the control manifest lists {m['id']} twice")
        want[m['id']] = m
    if set(rows) != set(want):
        raise Stop(f'the measured control cuts are not the approved manifest: missing {sorted(set(want) - set(rows))[:5]}, '
                   f'extra {sorted(set(rows) - set(want))[:5]}')
    for i, r in rows.items():
        m = want[i]
        if not (r['method'] == m.get('method') == method) or any(str(r[k]) != str(m[k]) for k in ('song', 'cand', 'kind', 'status')):
            raise Stop(f"{i}: method (measured {r['method']!r}, approved {m.get('method')!r}, pool {method!r}), song, cand, kind or "
                       'eligibility differs from the approved manifest')
        if r['kind'] not in KINDS or not (r['status'] == 'ok' or r['status'].startswith('ineligible:')):
            raise Stop(f"{i}: kind {r['kind']!r} or status {r['status']!r} unknown")
        if r['status'] == 'ok':
            if math.isnan(num(r['t'])) or math.isnan(num(m['t'])) or abs(num(r['t']) - num(m['t'])) > 1e-6:
                raise Stop(f"{i}: time {r['t']} is not the approved {m['t']}")
            if any(math.isnan(num(r[k])) for k in ('rhythm_break', 'one_grid_break', 'abs_log2_period_ratio')):
                raise Stop(f'{i}: no beat-rule values')
        elif str(r['t']).strip() or str(m['t']).strip():
            raise Stop(f"{i}: an ineligible cut with a time (measured {r['t']!r}, approved {m['t']!r})")
    rows = list(rows.values())
    takes = {(s, t['cand']): t for s, ts in songs.items() for t in ts}
    by = {k: {(r['song'], r['cand']): r for r in rows if r['kind'] == k} for k in KINDS}
    ok = lambda r: r['status'] == 'ok'                              # noqa: E731
    for kind in ('AB', 'A_int', 'BA'):                              # one record a take, eligible or not
        if set(by[kind]) != set(takes) or sum(r['kind'] == kind for r in rows) != len(takes):
            raise Stop(f'controls: the {kind} records are not one a pool take')
    if not all(ok(r) for r in by['AB'].values()):
        raise Stop('controls: an AB cut is not eligible')
    if sum(r['kind'] == 'B_int' for r in rows) != len(songs):
        raise Stop('controls: the B_int records are not one a pool song')
    b_songs = [s for s, _ in by['B_int']]
    if sorted(b_songs) != sorted(songs) or not set(by['B_int']) <= set(takes):
        raise Stop('controls: the B_int records are not one a pool song, on a pool take')
    flag = lambda r: num(r['rhythm_break']) > BEAT_LIMIT           # noqa: E731
    flag1 = lambda r: num(r['one_grid_break']) > BEAT_LIMIT        # noqa: E731
    differ = []
    for k, r in by['AB'].items():                                   # reproduction: the stored decision against the recomputed one
        stored = beat_flag(r['stored_beat_ok'])
        if stored is None:
            raise Stop(f"{r['id']}: no stored beat decision; the AB reproduction cannot be checked")
        if takes[k]['passes'] != bool(stored):
            raise Stop(f"{r['id']}: the analysis input and the controls' stored decision differ")
        if bool(stored) == flag(r):
            differ.append(r['id'])
    if differ:
        raise Stop(f'controls: {len(differ)} stored AB decisions not reproduced: {differ[:5]}')
    out = {}
    for kind, rs in by.items():
        good = [r for r in rs.values() if ok(r)]
        per_song = {}
        for r in good:
            per_song.setdefault(r['song'], []).append(r)
        nf, oc = sum(map(flag, good)), sum(1 for r in good if flag(r) and not flag1(r))
        out[kind] = dict(cuts=len(good), ineligible=len(rs) - len(good), songs=len(per_song), flagged=nf, flagged_one_grid=sum(map(flag1, good)),
                         octave_compatible=oc, octave_share_of_flags=oc / nf if nf else math.nan,
                         flag_rate=boot([float(np.mean([flag(r) for r in v])) for v in per_song.values()]),
                         flag_rate_one_grid=boot([float(np.mean([flag1(r) for r in v])) for v in per_song.values()]))
    matched = sorted(k for k in takes if ok(by['A_int'][k]))
    ms = sorted({s for s, _ in matched})
    ab = {s: float(np.mean([flag(by['AB'][k]) for k in matched if k[0] == s])) for s in ms}
    ai = {s: float(np.mean([flag(by['A_int'][k]) for k in matched if k[0] == s])) for s in ms}
    a, c = boot(ab.values()), boot(ai.values())
    cond = dict(matched_takes=len(matched), takes=len(takes), matched_songs=len(ms), songs=len(songs), ab_flag_rate=a, a_int_flag_rate=c,
                ab_lo_above_a_int_hi=bool(a['lo'] > c['hi']), a_int_at_most_20pct=bool(c['mean'] <= A_INT_LIMIT),
                supplement_paired_ab_minus_a_int=boot([ab[s] - ai[s] for s in ms]))
    cond['ok'] = cond['ab_lo_above_a_int_hi'] and cond['a_int_at_most_20pct']
    out['credible'] = cond
    removed = [by['AB'][(s, picks[s]['A'].split('/')[-1])] for s in rescued]
    nr, ocr = sum(map(flag, removed)), sum(1 for r in removed if flag(r) and not flag1(r))
    out['gate_removed_A_picks'] = dict(songs=len(removed), flagged=nr, octave_compatible=ocr, octave_share=ocr / nr if nr else math.nan)
    out['c1_of_c0_picks'] = {}
    for rule in RULES:
        got = [by['BA'][(s, p[rule].split('/')[-1])] for s, p in picks.items()]
        good = [r for r in got if ok(r)]
        out['c1_of_c0_picks'][rule] = dict(songs=len(picks), with_full_c1_context=len(good), ineligible=len(got) - len(good),
                                           c1_flagged=sum(map(flag, good)))
    return out, ('pass' if cond['ok'] else 'fail')


def compare(m1_csv, baseline, methods, songs):
    """B4: methods against a baseline on the same song and cand, manifest songs only: beat pass rates, v3 win share (ties 0.5), seam_z
    and seam_dB differences. A missing value leaves its pair out of that comparison and is counted; it is never a loss or a failure."""
    rows = read_unique(m1_csv, lambda r: (r['song'], r['method'], r['cand']))
    wanted = [baseline] + list(methods)
    odd = sorted({c for (s, m, c) in rows if m in wanted and s in songs and c not in CANDS})
    if odd:
        raise Stop(f'{m1_csv}: candidates {odd} are not among {CANDS}')

    def decision(r):
        """beat_ok when valid (checked against an unambiguous rhythm_break when both are there), else the unambiguous rhythm_break,
        else None (left out and counted)."""
        ok, rb = beat_flag(r.get('beat_ok')), num(r.get('rhythm_break'))
        if ok is not None:
            if not math.isnan(rb) and abs(rb - BEAT_LIMIT) > ROUNDED and ok != int(rb <= BEAT_LIMIT):
                raise Stop(f"{r['song']} {r['method']} {r['cand']}: beat_ok {ok} disagrees with rhythm_break {rb}")
            return bool(ok)
        return None if math.isnan(rb) or abs(rb - BEAT_LIMIT) <= ROUNDED else rb <= BEAT_LIMIT
    take = {m: {(s, c): r for (s, mm, c), r in rows.items() if mm == m and s in songs} for m in wanted}
    out = {'manifest_songs': len(songs), 'outside_manifest': sorted({s for s, _, _ in rows if s not in songs}), 'methods': {}}
    for m, rs in take.items():
        dec = {k: decision(r) for k, r in rs.items()}
        per = []
        for s in songs:
            d = [v for (x, _), v in dec.items() if x == s and v is not None]
            if d:
                per.append(float(np.mean(d)))
        out['methods'][m] = dict(takes=len(rs), expected=len(CANDS) * len(songs), songs=len({s for s, _ in rs}),
                                 no_beat_decision=sum(v is None for v in dec.values()), no_v3=sum(math.isnan(num(r.get('v3'))) for r in rs.values()),
                                 pass_rate=boot(per))
    for m in methods:
        mine, base = take[m], take[baseline]
        both = sorted(set(mine) & set(base))
        store = {'v3_win_share': {}, 'seam_z_diff': {}, 'seam_dB_diff': {}, 'pass_diff': {}}
        lost = Counter()
        for k in both:
            r, q = mine[k], base[k]
            a, b = num(r.get('v3')), num(q.get('v3'))
            if math.isnan(a) or math.isnan(b):
                lost['pairs_without_v3'] += 1
            else:
                store['v3_win_share'].setdefault(k[0], []).append(1.0 if a > b else 0.5 if a == b else 0.0)
            for col in ('seam_z', 'seam_dB'):
                a2, b2 = num(r.get(col)), num(q.get(col))
                if math.isnan(a2) or math.isnan(b2):
                    lost[f'pairs_without_{col}'] += 1
                else:
                    store[f'{col}_diff'].setdefault(k[0], []).append(a2 - b2)
            da, db = decision(r), decision(q)
            if da is None or db is None:
                lost['pairs_without_beat'] += 1
            else:
                store['pass_diff'].setdefault(k[0], []).append(float(da) - float(db))
        out[f'{m}_vs_{baseline}'] = dict(matched_pairs=len(both), only_in_method=len(set(mine) - set(base)), only_in_baseline=len(set(base) - set(mine)),
                                         **{x: int(lost[x]) for x in ('pairs_without_v3', 'pairs_without_seam_z', 'pairs_without_seam_dB', 'pairs_without_beat')},
                                         **{name: dict(boot([float(np.mean(v)) for v in per.values()]), valid_pairs=sum(len(v) for v in per.values()))
                                            for name, per in store.items()})
    return out


def fmt(x, d=2):
    return 'nan' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def ci(b, d=2):
    return f"{fmt(b['mean'], d)} [{fmt(b['lo'], d)}, {fmt(b['hi'], d)}] (n {b['n']})"


def summary(res, title):
    """The compact result package (EXPERIMENT_PLAN.md, 結果包)."""
    a, d = res['all'], res['decision_B']
    cnt = a['counts']
    lines = [f'# {title}', '', f"- Inputs: valid, {a['n_songs']} songs x {len(CANDS)} takes; auxiliary numbers missing: {res['aux_missing']}",
             f"- B0: " + ', '.join(f"{k} {v['same']}/{v['songs']}" for k, v in res['B0'].items()),
             f"- Counts: A already passes {cnt['A_passes']}; A fails, B rescues {cnt['A_fails_B_rescues']}; every take fails {cnt['all_fail']}; invalid {cnt['invalid']}",
             f"- B - A, shift_ft2 (model years, budget {ERA_MARGIN}): {ci(d['era'])}",
             f"- B - A, rri_progr (budget {HARMONY_MARGIN}): {ci(d['harmony'], 3)}",
             f"- Cost evidence: **{d['cost_evidence']}**; BC: **{d['bc']}**; operational status: **{d['operational_status']}**; benefit: {d['benefit']}",
             '', '## Rescued songs (B - A)', '', '| song | A | B | shift_ft2 | rri_progr | rri_prod | seam_z | seam_dB |', '|---|---|---|---|---|---|---|---|']
    for r in a['B_changed_songs']:
        lines.append(f"| {r['song']} | {r['A'].split('/')[-1]} | {r['B'].split('/')[-1]} | {fmt(r['shift_ft2'])} | {fmt(r['rri_progr'], 3)} | "
                     f"{fmt(r['rri_prod'], 3)} | {fmt(r['seam_z'])} | {fmt(r['seam_dB'])} |")
    for g, blk in res.get('by_group', {}).items():
        x = blk['delta_vs_A']['B']
        lines.append(f"- Group {g} (descriptive, {blk['n_songs']} songs): B - A shift_ft2 {ci(x['shift_ft2'])}; rri_progr {ci(x['rri_progr'], 3)}; "
                     f"rescued {blk['counts']['A_fails_B_rescues']}")
    lines += ['', '## Exploratory rules, minus A', '']
    for r in RULES[1:]:
        x = a['delta_vs_A'][r]
        lines.append(f"- {r}: {x['changed_songs']} songs changed; shift_ft2 {ci(x['shift_ft2'])}; rri_progr {ci(x['rri_progr'], 3)}; "
                     f"rri_prod {ci(x['rri_prod'], 3)}; seam_z {ci(x['seam_z'])}")
    lines += ['', '## Controls (BC)', '']
    if 'controls' in res:
        c = res['controls']
        for k in KINDS:
            x = c[k]
            lines.append(f"- {k}: {x['flagged']} of {x['cuts']} cuts flagged ({x['ineligible']} ineligible); per-song flag rate "
                         f"{ci(x['flag_rate'])}; one-grid flags {x['flagged_one_grid']}; octave-compatible {x['octave_compatible']} "
                         f"(share of flags {fmt(x['octave_share_of_flags'])})")
        q = c['credible']
        lines += [f"- Condition on {q['matched_takes']} of {q['takes']} matched takes: AB lower bound {fmt(q['ab_flag_rate']['lo'])} above A_int "
                  f"upper bound {fmt(q['a_int_flag_rate']['hi'])}: {q['ab_lo_above_a_int_hi']}; A_int {fmt(q['a_int_flag_rate']['mean'])} <= "
                  f"{A_INT_LIMIT}: {q['a_int_at_most_20pct']}; supplement, paired AB - A_int {ci(q['supplement_paired_ab_minus_a_int'])}",
                  f"- A picks the gate removed: {c['gate_removed_A_picks']}",
                  '- Limits: control cuts sit on estimated beats, the in-join on a fixed splice; internal cuts are not section changes; generated A can '
                  'change rhythm for real; one_grid uses the same tracker, so an octave-compatible flag may be a real switch or a tracker octave error.']
    else:
        lines.append('- missing (operational status at most provisional)')
    g6 = res['within_song_spearman']['v3~shift_ft2']
    lines += ['', '## Takes needed (this pool of five seeds) and G6', '',
              '- Share of songs with a passing take, N = 1..5: ' + '; '.join(f"{n}: {ci(v)}" for n, v in res['share_with_a_passing_take'].items()),
              f"- Songs with a passing take: {res['songs_with_a_passing_take']}",
              f"- G6, within-song Spearman v3 ~ shift_ft2: {ci(g6)}; undefined {g6['undefined']}; {res['G6_v3']}"]
    return '\n'.join(lines) + '\n'


def write(res, out_dir, name, title):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{name}.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'SUMMARY.md').write_text(summary(res, title), encoding='utf-8')
    (out_dir / 'status.json').write_text(json.dumps(dict(operational_status=res['decision_B']['operational_status'],
                                                         cost_evidence=res['decision_B']['cost_evidence'], bc=res['decision_B']['bc']), indent=1), encoding='utf-8')
    print('->', out_dir / f'{name}.json', '; status:', res['decision_B']['operational_status'])


def finish_run(songs, groups, missing, b0, out, control, name, title):
    """control = (CSV, approved manifest, method), or None: BC missing."""
    enforce(b0)
    res = analyse(songs, groups)
    res['B0'], res['aux_missing'] = b0, missing
    bc_state = 'missing'
    if control:
        res['controls'], bc_state = controls(control[0], control[1], control[2], songs, res['picks'], res['all']['rescued'])
    res['decision_B'] = decide(res, bc_state, len(songs))
    write(res, out, name, title)


def fresh(out):
    """A new, empty output directory, with status "running" until the result package is written."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty: give every attempt a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'status.json').write_text(json.dumps(dict(operational_status='running'), indent=1), encoding='utf-8')
    return out


# ---- self-test: small cases with known answers ------------------------------------------------------------------------------------------

def mk(song, k, **kw):
    t = dict(song=song, method='X', cand=f'cand{k}', v3=0.0, rhythm_break=0.5, beat_ok=None, seam_z=0.0, seam_dB=0.0, rri_sel=0.0,
             rri_progr=0.0, rri_prod=0.0, shift_ft=0.0, shift_ft2=0.0)
    t.update(kw)
    return t


def expect_stop(fn, *args):
    """The case must stop; with ANALYZE_SHOW_STOPS=1 in the environment the reason is printed (to check each case stops for its own reason)."""
    try:
        fn(*args)
    except Stop as e:
        if os.environ.get('ANALYZE_SHOW_STOPS'):
            print('  stop:', e)
        return True
    raise AssertionError(f'{fn.__name__} did not stop')


def selftest():
    import controls as ctl
    # 1. a random pool: invariants, groups kept apart from "all", pick_takes.py agreement
    rng = np.random.default_rng(7)
    takes = []
    for s in range(40):
        for c in range(1, 6):
            takes.append(mk(f's{s:02d}', c, v3=float(rng.normal()), rhythm_break=float(rng.choice([0.5, 1.5, 3.0, 8.0])) if s % 10 else 9.0,
                            seam_z=float(rng.normal()), seam_dB=float(rng.normal(10, 3)), rri_sel=float(rng.normal(.3, .2)),
                            rri_progr=float(rng.normal(.2, .2)), rri_prod=float(rng.normal(.2, .2)), shift_ft=float(rng.normal(-4, 4)),
                            shift_ft2=float(rng.normal(-3, 4))))
    songs, missing = pool(takes, [f's{s:02d}' for s in range(40)])
    res = analyse(songs, {s: ('cross' if int(s[1:]) % 2 else 'same') for s in songs})
    assert res['all']['n_songs'] == 40 and set(res['by_group']) == {'cross', 'same'}
    assert sum(b['n_songs'] for b in res['by_group'].values()) == 40
    for s, ts in songs.items():
        p = {r: next(t for t in ts if t['take'] == res['picks'][s][r]) for r in RULES}
        if any(t['passes'] for t in ts):
            assert all(p[r]['passes'] for r in 'BDCE'), s
        else:
            assert p['B']['take'] == p['A']['take'], s
        assert p['A']['m3'] == max(t['m3'] for t in ts)
    want = sum(1 for ts in songs.values() if all(t['rhythm_break'] > 2 for t in ts))
    cnt = res['all']['counts']
    assert cnt['all_fail'] == want >= 4 and len(res['all']['rescued']) == cnt['A_fails_B_rescues'], cnt
    assert len(res['all']['B_changed_songs']) == res['all']['delta_vs_A']['B']['changed_songs'] == cnt['A_fails_B_rescues']
    assert res['within_song_spearman']['songs_all_fail'] == want and res['within_song_spearman']['pass~shift_ft2']['undefined'] >= want
    assert res['share_with_a_passing_take'][5]['mean'] >= res['share_with_a_passing_take'][1]['mean']
    with tempfile.TemporaryDirectory() as d:
        chk = check_with_pick_takes(songs, d)
    assert all(v['same'] == v['songs'] for v in chk.values()), chk
    # 2. decisive ties and the gate, with known picks (m3 = rri_sel when shift_ft = 0)
    small = [mk('tie', k, rri_sel=r, v3=v) for k, r, v in zip(range(1, 6), [.5, .5, .4, .3, .2], [.1, .9, .5, .95, 0])]
    small += [mk('tieC', k, rri_sel=r, v3=v) for k, r, v in zip(range(1, 6), [.1, .9, .5, 0, -.1], [.9, .1, .5, 0, -.1])]
    small += [mk('tieD', k, rri_sel=r, v3=v) for k, r, v in zip(range(1, 6), [.1, .2, .7, .7, .0], [.9, .9, .3, .3, .0])]
    small += [mk('tieE', k, rri_sel=r, v3=v) for k, r, v in zip(range(1, 6), [.9, .1, .2, .3, .1], [.1, .8, .2, .3, .8])]
    small += [mk('gate', k, rri_sel=r, rhythm_break=b) for k, r, b in zip(range(1, 6), [.9, .8, .7, .6, .5], [3.0, 1.0, 5.0, 1.0, 1.0])]
    small += [mk('allfail', k, rri_sel=r, rhythm_break=4.0) for k, r in zip(range(1, 6), [.1, .9, .3, .2, .4])]
    # by hand: tie C = cand2 (mean ranks 2.83, 2.17, 3, 2.67, 4.33); tieC C: cand1-3 tie at 7/3, v3 decides; tieD C = cand2 (2.5);
    # tieD D: cand3 and cand4 tie on Module 3 and v3, the lower id; tieE D: Module 3's top two are cand1 and cand4, cand4 has the higher v3
    known = {'tie': dict(A=1, B=1, D=2, C=2, E=4), 'tieC': dict(A=2, B=2, D=3, C=1, E=1), 'tieD': dict(A=3, B=3, D=3, C=2, E=1),
             'tieE': dict(A=1, B=1, D=4, E=2), 'gate': dict(A=1, B=2, D=2), 'allfail': dict(A=2, B=2, D=2)}
    ssongs, _ = pool(small, sorted(known))
    for s, want_picks in known.items():
        for r, k in want_picks.items():
            got = rule_pick(r, ssongs[s])['cand']
            assert got == f'cand{k}', (s, r, got, k)
    with tempfile.TemporaryDirectory() as d:
        chk2 = check_with_pick_takes(ssongs, d)
    assert all(v['same'] == v['songs'] for v in chk2.values()), chk2
    sres = analyse(ssongs)
    assert sres['all']['rescued'] == ['gate'] and sres['all']['counts']['all_fail'] == 1 and sres['by_group'] == {}, sres['all']['counts']
    # 3. invalid inputs and group labels stop
    base = [mk('a', k) for k in range(1, 6)] + [mk('b', k) for k in range(1, 6)]
    bad = [dict(t) for t in base]
    bad[3]['shift_ft2'] = math.nan
    expect_stop(validate, bad, ['a', 'b'])                            # a missing decision endpoint
    bad = [dict(t) for t in base]
    bad[4]['rri_progr'] = num('inf')
    expect_stop(validate, bad, ['a', 'b'])                            # a non-finite one becomes nan
    expect_stop(validate, [dict(t) for t in base[:-1]], ['a', 'b'])  # a missing take
    expect_stop(validate, [dict(t) for t in base] + [dict(base[0])], ['a', 'b'])  # a duplicate take
    expect_stop(validate, [dict(t) for t in base], ['a', 'b', 'c'])  # a manifest song missing
    expect_stop(validate, [dict(t) for t in base], ['a'])            # a song outside the manifest
    expect_stop(validate, [], [])                                     # an empty manifest
    assert validate([dict(t, seam_z=math.nan) for t in base], ['a', 'b'])['seam_z'] == 10  # auxiliary: counted, not a stop
    expect_stop(song_groups, [('a', 'all'), ('a', 'all')])            # a reserved or unknown label
    expect_stop(song_groups, [('a', 'cross'), ('a', 'same')])         # two labels in one song
    expect_stop(song_groups, [('a', 'cross'), ('b', '')])             # a song without a label among labelled songs
    assert song_groups([('a', ''), ('b', None)]) is None and song_groups([('a', 'cross'), ('a', 'cross')]) == {'a': 'cross'}
    assert agreed_label('x', 'cross', '') == 'cross' and agreed_label('x', None, ' same ') == 'same' and agreed_label('x', '', None) == ''
    expect_stop(agreed_label, 'x', 'cross', 'same')                  # two sources, two labels
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'dup.csv'
        path.write_text('song,method,cand,v3\na,X,cand1,1\na,X,cand1,2\n', encoding='utf-8')
        expect_stop(read_unique, path, lambda r: (r['song'], r['method'], r['cand']))
        m1, m3 = Path(d) / 'm1.csv', Path(d) / 'm3.csv'
        m1.write_text('song,method,cand,v3,rhythm_break,beat_ok,seam_z,seam_dB\n' + ''.join(f'a,X,cand{k},.1,.5,1,0,0\n' for k in range(1, 6)), encoding='utf-8')
        m3.write_text('song,method,cand,rri_sel,rri_progr,rri_prod,shift_ft,shift_ft2\n' + ''.join(f'a,X,cand{k},.1,.1,.1,0,0\n' for k in range(1, 5)), encoding='utf-8')
        expect_stop(load_tables, m1, m3, 'X', 'X', ['a'])           # Module 3 lacks a take
        m3.write_text('song,method,cand,group,rri_sel,rri_progr,rri_prod,shift_ft,shift_ft2\n' +
                      ''.join(f'a,X,cand{k},{"all" if k == 5 else "cross"},.1,.1,.1,0,0\n' for k in range(1, 6)), encoding='utf-8')
        expect_stop(load_tables, m1, m3, 'X', 'X', ['a'])           # a group label "all" (and two labels in one song)
        m1.write_text('song,method,cand,group,v3,rhythm_break,beat_ok,seam_z,seam_dB\n' + ''.join(f'a,X,cand{k},cross,.1,.5,1,0,0\n' for k in range(1, 6)), encoding='utf-8')
        m3.write_text('song,method,cand,group,rri_sel,rri_progr,rri_prod,shift_ft,shift_ft2\n' + ''.join(f'a,X,cand{k},same,.1,.1,.1,0,0\n' for k in range(1, 6)), encoding='utf-8')
        expect_stop(load_tables, m1, m3, 'X', 'X', ['a'])           # the two tables give different labels
        m3.write_text('song,method,cand,rri_sel,rri_progr,rri_prod,shift_ft,shift_ft2\n' + ''.join(f'a,X,cand{k},.1,.1,.1,0,0\n' for k in range(1, 6)), encoding='utf-8')
        assert load_tables(m1, m3, 'X', 'X', ['a'])[1] == {'a': 'cross'}   # one table's labels are enough
    expect_stop(enforce, {'module3': dict(same=23, songs=24, differ=['x'])})
    enforce({'module3': dict(same=24, songs=24, differ=[])})
    # 4. the beat rule around 2
    assert beat_decision(1.99, None, 'x') is True and beat_decision(2.01, None, 'x') is False
    expect_stop(beat_decision, 2.0, None, 'x')                       # 2 decimals: 2.00 could be 1.996 or 2.004
    expect_stop(beat_decision, 2.004, None, 'x')
    assert beat_decision(2.0, 0, 'x') is False and beat_decision(2.0, 1, 'x') is True
    expect_stop(beat_decision, 1.5, 0, 'x')                          # beat_ok against an unambiguous rhythm_break
    assert float(ctl.fmt(2.00004)) > BEAT_LIMIT and float(f'{2.00004:.4f}') == BEAT_LIMIT  # the controls keep full precision
    # 5. cost evidence and operational status
    def fake(era, harm, rescued=1):
        e, h = dict(zip(('mean', 'lo', 'hi'), era), n=2), dict(zip(('mean', 'lo', 'hi'), harm), n=2)
        return {'all': {'n_songs': 2, 'delta_vs_A': {'B': {'shift_ft2': e, 'rri_progr': h}}, 'counts': {'A_fails_B_rescues': rescued}}}
    assert decide(fake((-.1, -.3, .1), (-.01, -.03, .01)), 'pass', 2)['operational_status'] == ELIGIBLE
    assert decide(fake((-.1, -.3, .1), (-.01, -.03, .01)), 'missing', 2)['operational_status'] == PROVISIONAL
    assert decide(fake((-.1, -.3, .1), (-.01, -.03, .01)), 'fail', 2)['operational_status'] == PROVISIONAL
    assert decide(fake((-.1, -.7, .1), (-.01, -.03, .01)), 'pass', 2)['cost_evidence'] == 'inconclusive'
    assert decide(fake((-.1, -.7, .1), (-.01, -.03, .01)), 'pass', 2)['operational_status'] == PROVISIONAL
    assert decide(fake((-.6, -.9, -.2), (0, 0, 0)), 'pass', 2)['operational_status'] == NO
    assert decide(fake((0, -.3, .1), (-.06, -.1, 0)), 'pass', 2)['operational_status'] == NO
    x = decide(fake((0, 0, 0), (0, 0, 0), rescued=0), 'pass', 2)
    assert x['cost_evidence'] == 'noninferior' and not x['gate_active'] and x['benefit'].startswith('none shown')
    bad = fake((0, 0, 0), (0, 0, 0))
    bad['all']['delta_vs_A']['B']['rri_progr']['n'] = 1
    expect_stop(decide, bad, 'pass', 2)                               # an endpoint short of a song
    expect_stop(decide, fake((0, 0, 0), (0, 0, 0)), 'pass', 3)        # the pool short of a manifest song
    # 6. controls on the small pool, against their approved manifest
    picks = sres['picks']

    def control_rows():
        rows = []
        for s, ts in ssongs.items():
            for t in ts:
                rb = t['rhythm_break']
                og = 0.5 if (s, t['cand']) == ('gate', 'cand1') else rb      # the gate's removed A pick: octave-compatible
                rows.append(dict(id=f"{s}_{t['cand']}_AB", method='X', song=s, cand=t['cand'], kind='AB', t='10.0', status='ok', rhythm_break=repr(rb),
                                 one_grid_break=repr(og), abs_log2_period_ratio='1.0', stored_beat_ok='1' if t['passes'] else '0'))
                a_int = 3.0 if (s, t['cand']) == ('tie', 'cand1') else 0.2
                rows.append(dict(id=f"{s}_{t['cand']}_A_int", method='X', song=s, cand=t['cand'], kind='A_int', t='1.0', status='ok',
                                 rhythm_break=repr(a_int), one_grid_break=repr(a_int), abs_log2_period_ratio='0.0', stored_beat_ok=''))
                ok_ba = t['cand'] != 'cand5'
                rows.append(dict(id=f"{s}_{t['cand']}_BA", method='X', song=s, cand=t['cand'], kind='BA', t='20.0' if ok_ba else '',
                                 status='ok' if ok_ba else 'ineligible: less than 8 s after c1', rhythm_break='2.5' if ok_ba else '',
                                 one_grid_break='2.5' if ok_ba else '', abs_log2_period_ratio='0.0' if ok_ba else '', stored_beat_ok=''))
            rows.append(dict(id=f'{s}_B_int', method='X', song=s, cand='cand1', kind='B_int', t='15.0', status='ok', rhythm_break='0.1',
                             one_grid_break='0.1', abs_log2_period_ratio='0.0', stored_beat_ok=''))
        return rows

    def manifest_of(rows):
        return [{k: r[k] for k in ('id', 'method', 'song', 'cand', 'kind', 't', 'status')} for r in rows]

    def write_rows(d, rows):
        path = Path(d) / 'controls.csv'
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=CONTROL_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return path

    def run_controls(d, rows, manifest=None, method='X'):
        return controls(write_rows(d, rows), manifest_of(control_rows()) if manifest is None else manifest, method, ssongs, picks, sres['all']['rescued'])
    with tempfile.TemporaryDirectory() as d:
        c, state = run_controls(d, control_rows())
        n_fail = sum(1 for ts in ssongs.values() for t in ts if not t['passes'])
        assert c['AB']['flagged'] == n_fail and c['A_int']['flagged'] == 1 and c['credible']['matched_takes'] == 30, c['credible']
        assert c['gate_removed_A_picks'] == dict(songs=1, flagged=1, octave_compatible=1, octave_share=1.0) and c['AB']['octave_compatible'] == 1
        assert c['c1_of_c0_picks']['A']['songs'] == 6 and c['B_int']['cuts'] == 6 and c['BA']['ineligible'] == 6 and state in ('pass', 'fail')
        assert abs(c['credible']['a_int_flag_rate']['mean'] - 1 / 30) < 1e-12
        changed = []

        def change(i, **kw):
            rows = control_rows()
            rows[i].update(kw)
            return rows
        assert control_rows()[0]['id'] == 'allfail_cand1_AB' and control_rows()[0]['stored_beat_ok'] == '0'
        changed.append(change(0, rhythm_break='0.5'))                      # a stored failure the measurement does not reproduce
        changed.append(change(0, stored_beat_ok='1'))                      # a stored decision against the analysis input
        changed.append(change(0, stored_beat_ok=''))                       # no stored decision
        changed.append(change(1, status='ineligible: relabelled'))         # an A_int the manifest approved, relabelled
        changed.append(change(0, method='Y'))                              # another method's controls
        changed.append(change(0, t='10.5'))                                # another time
        changed.append(change(1, abs_log2_period_ratio=''))                # a missing value on an eligible cut
        changed.append(control_rows() + [dict(control_rows()[0], id='extra')])  # a cut outside the manifest
        for rows in changed:
            expect_stop(run_controls, d, rows)
        rows = control_rows()
        rows[0]['status'] = 'weird'                                        # a status that is neither ok nor ineligible
        expect_stop(run_controls, d, rows, manifest_of(rows))
        for drop in ('BA', 'B_int'):                                       # a take without a BA record, a song without a B_int record
            rows = [r for r in control_rows() if not (r['kind'] == drop and r['song'] == 'tie' and r['cand'] in ('cand2', 'cand1'))]
            expect_stop(run_controls, d, rows, manifest_of(rows))
        rows = control_rows()
        rows.append(dict(rows[-1], id='second_B_int', song='tie', cand='cand2'))  # two B_int for one song
        expect_stop(run_controls, d, rows, manifest_of(rows))
        rows = control_rows()
        rows.append(dict(rows[-1], id='same_B_int_again'))                 # the same song and cand twice, under another id
        expect_stop(run_controls, d, rows, manifest_of(rows))
        m = manifest_of(control_rows())
        m[0]['method'] = 'H2'                                              # a manifest of another method
        expect_stop(run_controls, d, control_rows(), m)
        expect_stop(run_controls, d, [dict(r, method='H2') for r in control_rows()], [dict(x, method='H2') for x in m])  # all relabelled
        rows = control_rows()
        i = next(i for i, r in enumerate(rows) if r['kind'] == 'BA' and r['status'] != 'ok')
        rows[i]['t'] = '20.0'                                              # an ineligible cut with a time
        expect_stop(run_controls, d, rows, manifest_of(rows))
    # 7. compare: matched pairs, missing values counted, never a loss or a failure; contradictions and odd candidates stop
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'm1.csv'

        def write_m1(extra=()):
            with open(path, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['song', 'method', 'cand', 'v3', 'rhythm_break', 'beat_ok', 'seam_z', 'seam_dB'])
                for s in range(6):
                    for c in range(1, 6):
                        w.writerow([f's{s}', 'H2', f'cand{c}', 0.1 * c, 3.0, '', 1.0, 5.0])
                        if (s, c) == (5, 5):
                            continue                                    # X lacks one take
                        w.writerow([f's{s}', 'X', f'cand{c}', '' if (s, c) == (0, 1) else 0.1 * c + 1, 1.0 if (s, c) != (1, 1) else '',
                                    '' if (s, c) != (1, 2) else 1, 1.5, 4.0])
                w.writerow(['zz', 'X', 'cand1', 1, 1, 1, 0, 0])        # outside the manifest
                w.writerows(extra)
        manifest6 = [f's{s}' for s in range(6)]
        write_m1()
        cmp = compare(path, 'H2', ['X'], manifest6)
        x = cmp['X_vs_H2']
        assert x['matched_pairs'] == 29 and x['only_in_baseline'] == 1 and x['pairs_without_v3'] == 1 and x['pairs_without_beat'] == 1, x
        assert x['v3_win_share']['mean'] == 1.0 and x['pass_diff']['mean'] == 1.0 and abs(x['seam_z_diff']['mean'] - 0.5) < 1e-12
        assert x['v3_win_share']['valid_pairs'] == 28 and x['pass_diff']['valid_pairs'] == 28 and x['seam_z_diff']['valid_pairs'] == 29
        assert cmp['outside_manifest'] == ['zz'] and cmp['methods']['X']['no_beat_decision'] == 1 and cmp['methods']['H2']['pass_rate']['mean'] == 0.0
        write_m1([['s0', 'Y', 'cand1', 1, 8.0, 1, 0, 0]])               # beat_ok 1 against rhythm_break 8
        expect_stop(compare, path, 'H2', ['X', 'Y'], manifest6)
        write_m1([['s0', 'X', 'cand6', 1, 1, 1, 0, 0]])                 # a candidate outside cand1-cand5
        expect_stop(compare, path, 'H2', ['X'], manifest6)
    # 8. a run writes into a new directory; a stopped run leaves a stop status and no results
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'busy').mkdir()
        (d / 'busy' / 'x').write_text('x', encoding='utf-8')
        try:
            fresh(d / 'busy')
            raise AssertionError('fresh() accepted a directory that is not empty')
        except SystemExit:
            pass
        songs_file, m1, m3 = d / 'songs.txt', d / 'm1.csv', d / 'm3.csv'
        songs_file.write_text('# test\na\nb\n', encoding='utf-8')
        m1.write_text('song,method,cand,group,v3,rhythm_break,beat_ok,seam_z,seam_dB\n' +
                      ''.join(f'{s},X,cand{k},cross,{.1 * k},{.5 if k % 2 else 3.0},{1 if k % 2 else 0},0,0\n' for s in 'ab' for k in range(1, 6)), encoding='utf-8')
        m3.write_text('song,method,cand,rri_sel,rri_progr,rri_prod,shift_ft,shift_ft2\n' +
                      ''.join(f'{s},X,cand{k},{.1 * k},.1,.1,0,0\n' for s in 'ab' for k in range(1, 6)), encoding='utf-8')
        args = ['table', '--m1', str(m1), '--m3', str(m3), '--pool', 'X', '--songs', str(songs_file), '--out']
        assert main(args + [str(d / 'ok')]) == 0
        st = json.loads((d / 'ok' / 'status.json').read_text(encoding='utf-8'))
        assert st['operational_status'] == PROVISIONAL and st['bc'] == 'missing' and (d / 'ok' / 'SUMMARY.md').exists() and (d / 'ok' / 'X.json').exists()
        m3.write_text(m3.read_text(encoding='utf-8').rsplit('\n', 2)[0] + '\n', encoding='utf-8')   # Module 3 loses b cand5
        assert main(args + [str(d / 'stop')]) == 2
        st = json.loads((d / 'stop' / 'status.json').read_text(encoding='utf-8'))
        assert st['operational_status'] == STOP and not (d / 'stop' / 'SUMMARY.md').exists() and not (d / 'stop' / 'X.json').exists()
        assert main(args[:-1] + ['--controls', str(m1), '--out', str(d / 'half')]) == 2  # --controls without --control-cuts
        assert main(['d3', '--out', str(d / 'noctl'), '--controls', str(d / 'none.csv')]) == 2   # M2 before M1: stops before reading D3
        st = json.loads((d / 'noctl' / 'status.json').read_text(encoding='utf-8'))
        assert st['operational_status'] == STOP and 'run M1' in st['reason'] and sorted(x.name for x in (d / 'noctl').iterdir()) == ['status.json']
        real = globals()['load_tables']

        def helper_exit(*a, **k):
            raise SystemExit('a helper exits')
        globals()['load_tables'] = helper_exit                     # a helper's SystemExit inside the run
        try:
            assert main(args + [str(d / 'exit')]) == 2
        finally:
            globals()['load_tables'] = real
        st = json.loads((d / 'exit' / 'status.json').read_text(encoding='utf-8'))
        assert st['operational_status'] == STOP and st['reason'] == 'SystemExit: a helper exits', st
    print('selftest ok: pick_takes.py agrees on the random pool', {k: v['same'] for k, v in chk.items()}, 'and the tie cases',
          {k: v['same'] for k, v in chk2.items()}, '; groups, stops, beat limit, status, controls manifest, compare, fresh outputs ok')


def main(argv):
    if not argv or argv[0] == 'selftest':
        return selftest()
    import controls as ctl
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='mode', required=True)
    d3 = sub.add_parser('d3')
    d3.add_argument('--out', required=True)
    d3.add_argument('--controls', default=str(D3_CONTROLS))
    t = sub.add_parser('table')
    for name in ('--m1', '--m3', '--pool', '--songs', '--out'):
        t.add_argument(name, required=True)
    for name in ('--m3-pool', '--controls', '--control-cuts', '--m3-picks'):
        t.add_argument(name)
    c = sub.add_parser('compare')
    for name in ('--m1', '--baseline', '--songs', '--out'):
        c.add_argument(name, required=True)
    c.add_argument('--methods', nargs='+', required=True)
    args = p.parse_args(argv)
    out = fresh(args.out)
    try:
        if args.mode == 'd3':
            if not Path(args.controls).exists():                   # M1 first (EXPERIMENT_PLAN.md, 執行順序): checked before any D3 input is read
                raise Stop(f'{args.controls}: no D3 control measurements; run M1 (controls.py run) before M2')
            songs, groups, missing = load_d3()
            b0 = dict(module3_reproduced=reproduce_picks(songs, ROOT / 'data/local/p3_repo_20261216/rerank_M1_score.csv'))
            b0.update(check_with_pick_takes(songs, out))
            finish_run(songs, groups, missing, b0, out, (args.controls, ctl.frozen_d3(), 'M1'), 'd3_M1', 'D3, M1 pool, in-join (development demonstration)')
        elif args.mode == 'table':
            control = None
            if args.controls or args.control_cuts:
                if not (args.controls and args.control_cuts and Path(args.controls).exists() and Path(args.control_cuts).exists()):
                    raise Stop('--controls and --control-cuts go together, and both files must exist')
                control = (args.controls, json.loads(Path(args.control_cuts).read_text(encoding='utf-8')), args.pool)
            songs, groups, missing = load_tables(args.m1, args.m3, args.pool, args.m3_pool or args.pool, read_songs(args.songs))
            b0 = check_with_pick_takes(songs, out)
            if args.m3_picks:
                b0['module3_reproduced'] = reproduce_picks(songs, args.m3_picks)
            finish_run(songs, groups, missing, b0, out, control, args.pool, f'{args.pool} pool, in-join')
        else:
            res = compare(args.m1, args.baseline, args.methods, read_songs(args.songs))
            path = out / f'compare_vs_{args.baseline}.json'
            path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
            (out / 'status.json').write_text(json.dumps(dict(operational_status='descriptive comparison written'), indent=1), encoding='utf-8')
            print('->', path)
    except (Exception, SystemExit) as e:                            # a Stop, a read or schema error, or a helper's exit: nothing is decided
        for x in [out / 'SUMMARY.md'] + [x for x in out.glob('*.json') if x.name != 'status.json']:
            x.unlink(missing_ok=True)
        reason = str(e) if isinstance(e, Stop) else f'{type(e).__name__}: {e}'
        (out / 'status.json').write_text(json.dumps(dict(operational_status=STOP, reason=reason), indent=1, ensure_ascii=False), encoding='utf-8')
        print('STOP:', reason)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
