r"""Beat-rule control cuts (EXPERIMENT_PLAN.md, BC): the same Beat This! rule on the real in-joins and on cuts with the same music on
both sides.

  python controls.py selftest                  CPU: the acceptance check of a run on made-up measurements
  python controls.py dry                       D3 M1 with the frozen 12/12 cut times: list the cuts, load nothing
  python controls.py check-build               CPU: rebuild the D3 M1 cut times by the 12/12 rule and compare them with the frozen ones
  python controls.py build --root DIR --method M --songs SONGS --out CUTS.json
                                               CPU: the cut times of any set laid out as DIR/<song>/<method>/candK.wav + DIR/seams.json
  python controls.py run [--cuts CUTS.json --root DIR --method M --stored scores.csv] [--out CSV]
                                               GPU: Beat This! on every cut. Without --cuts: D3 M1, the frozen 12/12 times and decisions.
                                               --stored: tools/score_cuts.py's scores.csv of the same takes (ids <song>/candK@in), whose
                                               beat_ok is the stored decision every AB cut must reproduce.
                                               The CSV is written only when the run is accepted: one finite measurement per approved
                                               cut and every AB decision reproduced. Otherwise it goes to <CSV stem>.failed.csv, for
                                               the investigation, and the run exits 1. A run refuses to start when CSV exists.

Cuts, 8 s of audio on each side, by the rule of tools/scorer_v3.py d3_job (which built the frozen 12/12 D3 cuts):
  AB     the real in-join c0 (pre-chorus -> B), every take
  A_int  the estimated beat nearest c0 - 9 s inside [8 s, c0 - 8 s] (both sides generated audio), every take; ineligible if none
  B_int  the estimated beat nearest the middle of B inside [c0 + 8 s, c1 - 8 s] (both sides the old recording), one a song: the lowest
         cand with one (B is the same recording in every take); ineligible when B is shorter than 16 s or has no beat there
  BA     the out-join c1 (B -> outro), every take; ineligible when fewer than 8 s follow c1; descriptive only
Estimated beats: audio_features.estimate_grid (librosa) on 8 s each side of the target, as scorer_v3.snap. AB is the splice wherever it
falls; A_int and B_int sit on estimated beats, inside a section.
Per cut, as tools/published_measures.grids computes them, at full precision (repr): rhythm_break (= -same_tempo; over 2 the beat rule
fails), one_grid_break (= -one_grid: the same, but a grid at half or double tempo on one side also counts as one grid) and
abs_log2_period_ratio (|log2| of the ratio of the two sides' strongest beat periods: a size, no direction; near 1 = half or double time).
Over 2 on rhythm_break but not on one_grid_break = octave-compatible: a half/double-time switch, or the tracker hearing one side at the
other octave; the tracker alone cannot tell which.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))

FROZEN = ROOT / 'outputs/scorer_v3_20261212/d3/seams.json'
D3_ROOT = ROOT / 'data/local/d3_20261212/d3'
OUT = ROOT / 'outputs/integration_20261216/d3_controls.csv'
CONTEXT = 8
KINDS = ('AB', 'A_int', 'B_int', 'BA')
CANDS = range(1, 6)
COLUMNS = ['id', 'method', 'song', 'cand', 'kind', 't', 'status', 'rhythm_break', 'one_grid_break', 'abs_log2_period_ratio', 'stored_beat_ok']


def fmt(x):
    """Full precision: a value just over 2 stays over 2 when read back."""
    return repr(float(x))


def cut(song, method, k, kind, t, status='ok', stored=''):
    return dict(id=f'{song}_{method}_c{k}_{kind}', method=method, song=song, cand=f'cand{k}', kind=kind, t=t, status=status, stored_beat_ok=stored,
                rhythm_break='', one_grid_break='', abs_log2_period_ratio='')


def read_songs(path):
    path = Path(path)
    if path.suffix == '.json':
        return sorted(json.loads(path.read_text(encoding='utf-8')))
    return sorted(x.strip() for x in path.read_text(encoding='utf-8').splitlines() if x.strip() and not x.lstrip().startswith('#'))


def stored_from_12_12(rb):
    """The 12/12 decision from its 2-decimal rhythm_break; '' where 2 decimals cannot decide (then the run stops in analyze.py)."""
    if rb is None:
        return ''
    return '' if abs(rb - 2) <= 0.005 else ('1' if rb <= 2 else '0')


def frozen_d3():
    """D3 M1 with the frozen 12/12 times: AB, A_int and BA of every take (ineligible where 12/12 has none), one B_int a song."""
    rows = [r for r in json.load(open(FROZEN, encoding='utf-8')) if r['method'] == 'M1' and r['kind'] in KINDS]
    have = {(r['song'], r['cand'], r['kind']): r for r in rows}
    if len(have) != len(rows):
        raise SystemExit('12/12 lists a cut twice')
    out = []
    for s in sorted({r['song'] for r in rows}):
        for k in CANDS:
            for kind in ('AB', 'A_int', 'BA'):
                r = have.get((s, k, kind))
                if r is None:
                    if kind == 'AB':
                        raise SystemExit(f'12/12 has no AB for {s} cand{k}')
                    out.append(cut(s, 'M1', k, kind, '', 'ineligible: none in the 12/12 build'))
                else:
                    out.append(cut(s, 'M1', k, kind, r['t'], stored=stored_from_12_12(r.get('rhythm_break')) if kind == 'AB' else ''))
        b = [have[(s, k, 'B_int')] for k in CANDS if (s, k, 'B_int') in have]
        out.append(cut(s, 'M1', b[0]['cand'], 'B_int', b[0]['t']) if b else cut(s, 'M1', 1, 'B_int', '', 'ineligible: none in the 12/12 build'))
    return out


def load_meta(root, songs):
    """root/seams.json, checked for every manifest song: finite c0 < c1 <= total, c0 >= 8 s."""
    meta = json.loads((Path(root) / 'seams.json').read_text(encoding='utf-8'))
    for s in songs:
        if s not in meta:
            raise SystemExit(f'{root}/seams.json has no {s}')
        m = meta[s]
        c0, c1, total = (float(m[k]) for k in ('c0', 'c1', 'total'))
        if not (CONTEXT <= c0 < c1 <= total):
            raise SystemExit(f'{s}: seams c0 {c0}, c1 {c1}, total {total} out of order')
    return meta


def build(root, method, songs):
    """The cut times of a set by the 12/12 rule (scorer_v3.d3_job): AB = c0; BA = c1 when 8 s follow; A_int and B_int by scorer_v3.snap
    on the audio cut or padded to `total`, as there."""
    import librosa
    import numpy as np
    import cross_era_training as c
    import scorer_v3
    root, meta, out = Path(root), load_meta(root, songs), []
    for s in songs:
        m = meta[s]
        c0, c1 = float(m['c0']), float(m['c1'])
        b_int = None
        for k in CANDS:
            path = root / s / method / f'cand{k}.wav'
            if not path.exists():
                raise SystemExit(f'missing {path}')
            y = librosa.load(path, sr=c.SR, mono=True)[0]
            total = int(float(m['total']) * c.SR)
            y = y[:total] if len(y) >= total else np.pad(y, (0, total - len(y)))
            T = len(y) / c.SR
            if c0 + CONTEXT > T:
                raise SystemExit(f'{s} cand{k}: less than {CONTEXT} s after c0')
            out.append(cut(s, method, k, 'AB', round(c0, 3)))
            t = scorer_v3.snap(y, c0 - 9, 8, c0 - 8)
            out.append(cut(s, method, k, 'A_int', round(t, 3)) if t is not None else
                       cut(s, method, k, 'A_int', '', 'ineligible: no estimated beat in [8 s, c0 - 8 s]'))
            out.append(cut(s, method, k, 'BA', round(c1, 3)) if c1 + CONTEXT <= T else cut(s, method, k, 'BA', '', 'ineligible: less than 8 s after c1'))
            if b_int is None:
                t = scorer_v3.snap(y, (c0 + c1) / 2, c0 + 8, c1 - 8)
                if t is not None:
                    b_int = cut(s, method, k, 'B_int', round(t, 3))
        out.append(b_int or cut(s, method, 1, 'B_int', '', 'ineligible: B shorter than 16 s or no estimated beat in [c0 + 8 s, c1 - 8 s]'))
    return out


def check_build():
    """The builder against the frozen 12/12 D3 M1 cuts: the same cuts eligible, the same times within 1.5 ms."""
    frozen = {(x['song'], x['cand'], x['kind']): x for x in frozen_d3()}
    built = {(x['song'], x['cand'], x['kind']): x for x in build(D3_ROOT, 'M1', sorted({k[0] for k in frozen}))}
    diffs = []
    for key in sorted(set(frozen) | set(built)):
        a, b = frozen.get(key), built.get(key)
        if a is None or b is None:
            diffs.append((key, 'only in ' + ('the build' if a is None else '12/12')))
        elif (a['status'] == 'ok') != (b['status'] == 'ok'):
            diffs.append((key, a['status'], b['status']))
        elif a['status'] == 'ok' and abs(float(a['t']) - float(b['t'])) > 0.0015:
            diffs.append((key, a['t'], b['t']))
    count = lambda xs: dict(Counter(f"{x['kind']} {'ok' if x['status'] == 'ok' else 'ineligible'}" for x in xs.values()))  # noqa: E731
    print('12/12:', count(frozen))
    print('build:', count(built))
    print('differences:', len(diffs), diffs[:10])
    return not diffs


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def accept(todo, live, g):
    """Fill the measurements of the approved cuts (live) from Beat This! (g) and list what keeps the run from being accepted: arrays not
    one value a cut, a value that is not finite, an AB cut without a stored decision (0 or 1), a stored decision the measurement does
    not reproduce. Ineligible cuts keep blank values."""
    problems = []
    lengths = [len(g[k]) for k in ('same_tempo', 'one_grid', 'tempo_level')]
    if lengths != [len(live)] * 3:
        problems.append(f'measurements {lengths} for {len(live)} cuts')
    else:
        for x, st, og, tl in zip(live, g['same_tempo'], g['one_grid'], g['tempo_level']):
            x.update(rhythm_break=fmt(-st), one_grid_break=fmt(-og), abs_log2_period_ratio=fmt(-tl))
        bad = [x['id'] for x in live if not all(math.isfinite(num(x[k])) for k in ('rhythm_break', 'one_grid_break', 'abs_log2_period_ratio'))]
        if bad:
            problems.append(f'{len(bad)} cuts without finite values {bad[:5]}')
    ab = [x for x in todo if x['kind'] == 'AB']
    unstored = [x['id'] for x in ab if x['stored_beat_ok'] not in ('0', '1')]
    differ = [x['id'] for x in ab if x['stored_beat_ok'] in ('0', '1') and not (math.isfinite(num(x['rhythm_break'])) and
                                                                                 (x['stored_beat_ok'] == '1') == (num(x['rhythm_break']) <= 2))]
    print(f'AB reproduction: {len(ab) - len(unstored) - len(differ)} of {len(ab)} stored decisions reproduced; '
          f'{len(unstored)} without a stored decision; {len(differ)} not reproduced {differ[:5]}')
    if not ab:
        problems.append('no AB cut')
    if unstored or differ:
        problems.append(f'AB reproduction: {len(unstored)} without a stored decision, {len(differ)} not reproduced')
    return problems


def run(todo, root, method, out, stored_csv=None):
    """Beat This! on every cut the manifest approved (eligibility comes from the manifest only: an approved cut short of 8 s a side
    stops); then the acceptance (accept()). The CSV is written to out only when the run is accepted; otherwise to <stem>.failed.csv."""
    import librosa
    import published_measures as pm
    out = Path(out)
    if out.exists():
        raise SystemExit(f'{out} exists: move it away before a new run (a run never replaces an accepted measurement)')
    todo = [dict(x) for x in todo]
    if any(x['method'] != method for x in todo):
        raise SystemExit(f'the manifest is not for method {method}')
    if stored_csv:
        with open(stored_csv, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        stored = {r['id']: (r.get('beat_ok') or '').strip() for r in rows}
        if len(stored) != len(rows):
            raise SystemExit(f'{stored_csv}: an id listed twice')
        for x in todo:
            if x['kind'] == 'AB':
                x['stored_beat_ok'] = stored.get(f"{x['song']}/{x['cand']}@in", '')
    live, clips = [], []
    for x in todo:
        if x['status'] != 'ok':
            continue
        y = librosa.load(Path(root) / x['song'] / method / f"{x['cand']}.wav", sr=pm.RATE, mono=True)[0]
        k = round(float(x['t']) * pm.RATE)
        a, b = k - CONTEXT * pm.RATE, k + CONTEXT * pm.RATE
        if a < 0 or b > len(y):
            raise SystemExit(f"{x['id']}: the manifest approved it, but less than {CONTEXT} s lie on a side")
        live.append(x)
        clips.append(y[a:b])
    g = pm.grids(clips)
    problems = accept(todo, live, g)
    path = out if not problems else out.with_name(out.stem + '.failed.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for x in todo:
            w.writerow({k: x[k] for k in COLUMNS})
    print(len(live), 'cuts measured,', len(todo) - len(live), 'ineligible ->', path)
    if problems:
        print('NOT ACCEPTED:', '; '.join(problems))
        return 1
    print('accepted')
    return 0


def selftest():
    """accept() on made-up measurements: one accepted run, then each defect must keep the run from acceptance."""
    def case():
        todo = [cut('s', 'X', 1, 'AB', 10.0, stored='1'), cut('s', 'X', 2, 'AB', 10.0, stored='0'), cut('s', 'X', 1, 'A_int', 1.0),
                cut('s', 'X', 1, 'BA', '', 'ineligible: less than 8 s after c1')]
        live = [x for x in todo if x['status'] == 'ok']
        g = dict(same_tempo=[-0.5, -3.0, -0.1], one_grid=[-0.5, -1.0, -0.1], tempo_level=[0.0, -1.0, 0.0])
        return todo, live, g
    todo, live, g = case()
    assert accept(todo, live, g) == [] and todo[0]['rhythm_break'] == '0.5' and todo[1]['abs_log2_period_ratio'] == '1.0'
    assert todo[3]['rhythm_break'] == '' and todo[3]['t'] == ''
    defects = []
    todo, live, g = case()
    g['one_grid'] = g['one_grid'][:2]                      # one value short
    defects.append((todo, live, g))
    todo, live, g = case()
    g['same_tempo'][0] = math.nan                          # a stored pass with no finite value: neither finite nor reproduced
    defects.append((todo, live, g))
    todo, live, g = case()
    g['tempo_level'][2] = math.inf                         # an A_int value that is not finite
    defects.append((todo, live, g))
    todo, live, g = case()
    todo[1]['stored_beat_ok'] = ''                         # an AB without a stored decision
    defects.append((todo, live, g))
    todo, live, g = case()
    g['same_tempo'][1] = -1.0                              # a stored failure measured as a pass
    defects.append((todo, live, g))
    for todo, live, g in defects:
        assert accept(todo, live, g), (todo, g)
    todo, live, g = case()
    assert accept(todo[2:], live[2:], dict(same_tempo=[-0.1], one_grid=[-0.1], tempo_level=[0.0])) == ['no AB cut']
    print('selftest ok: accepted once; short arrays, non-finite values, a missing or unreproduced stored decision and no AB cut are not accepted')
    return 0


def main(argv):
    if argv and argv[0] == 'selftest':
        return selftest()
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='mode', required=True)
    sub.add_parser('dry')
    sub.add_parser('check-build')
    b = sub.add_parser('build')
    for name in ('--root', '--method', '--songs', '--out'):
        b.add_argument(name, required=True)
    r = sub.add_parser('run')
    r.add_argument('--cuts')
    r.add_argument('--root')
    r.add_argument('--method')
    r.add_argument('--stored')
    r.add_argument('--out', default=str(OUT))
    args = p.parse_args(argv)
    if args.mode == 'dry':
        todo = frozen_d3()
        print(len(todo), 'cuts', dict(Counter(f"{x['kind']} {'ok' if x['status'] == 'ok' else 'ineligible'}" for x in todo)))
        print('AB stored decisions:', dict(Counter(x['stored_beat_ok'] for x in todo if x['kind'] == 'AB')))
    elif args.mode == 'check-build':
        return 0 if check_build() else 1
    elif args.mode == 'build':
        todo = build(args.root, args.method, read_songs(args.songs))
        Path(args.out).write_text(json.dumps(todo, indent=1), encoding='utf-8')
        print(len(todo), 'cuts', dict(Counter(f"{x['kind']} {'ok' if x['status'] == 'ok' else 'ineligible'}" for x in todo)), '->', args.out)
    elif args.cuts:
        if not (args.root and args.method and args.stored):
            raise SystemExit('run --cuts needs --root, --method and --stored')
        return run(json.loads(Path(args.cuts).read_text(encoding='utf-8')), args.root, args.method, args.out, args.stored)
    else:
        return run(frozen_d3(), D3_ROOT, 'M1', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
