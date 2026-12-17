r"""Module 1's inputs for analyze.py from a set laid out as ROOT/<song>/<method>/cand1-5.wav with ROOT/seams.json
({song: {"c0", "c1", "total", "group"}}): the layout of the Module 3 owner's D3 export, asked for D5 too (EXPERIMENT_PLAN.md, M3-M5).

  python pipeline.py selftest
  python pipeline.py cuts  --root DIR --method M --songs SONGS --out cuts_M.jsonl
        tools/score_cuts.py input: the in-join c0 of every take (rounded to 1 ms, as the 12/12 build and controls.py), id <song>/candK@in
  python tools\score_cuts.py --cuts cuts_M.jsonl --out scores_M.csv --scorer v3 --beat          (GPU; full mode, 8 s a side)
  python pipeline.py seams --root DIR --method M --songs SONGS --out seams_M.csv
        CPU: seam_z and seam_dB at c0 as the 12/12 D3 build computed them (tools/scorer_v3.py seam_stats: the Module 3 owner's measure)
  python pipeline.py table --root DIR --methods M [M ...] --songs SONGS --dir DIR --out m1_table.csv
        analyze.py's Module 1 table (song, method, cand, group, v3, rhythm_break, beat_ok, seam_z, seam_dB) from DIR/scores_M.csv and
        DIR/seams_M.csv. Stops on: score ids that are not exactly the manifest takes (or repeat), a cut skipped, noted or not scored in
        full mode, a v3 that is not finite, beat_ok other than 0 / 1, seam rows that repeat, name another method or miss a take.
        A seam value left empty stays empty (an auxiliary number: analyze.py reports it as missing).
  python pipeline.py check-d3
        CPU: the seams on D3 M1 against the stored 12/12 seam_z and seam_dB; the D3 Module 1 table made from the stored 12/12 values
        through analyze.py's table loader against its d3 loader (prints agreement only, no results)
  python pipeline.py check-scores --scores scores_M1.csv
        after cuts + score_cuts.py on D3 M1: the score file valid as above, v3 within .001 of the stored 12/12 v3 and beat_ok equal to the
        stored decision on every take (agreement only)
  python pipeline.py fingerprint [FILE ...]
        sha256 and size of the code, scorer heads, Beat This! and MERT checkpoints, frozen inputs, the D3 M1 audio (one combined hash)
        and any FILE given (the M1 outputs); the package versions and the git commit. For M1_ACCEPTANCE.md (EXPERIMENT_PLAN.md, M1)
  python pipeline.py check-table --dir DIR
        after check-scores and seams on D3 M1 (DIR holds scores_M1.csv and seams_M1.csv): the real path, table -> analyze.py's table
        loader, against the d3 loader: the same takes, beat decisions, seam values and Module 3 values (a value missing on both paths
        counts as the same), v3 within .001, and the same picks of rules A and B (agreement only)
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / 'tools')]
import controls  # noqa: E402

CANDS = range(1, 6)
TABLE = ['song', 'method', 'cand', 'group', 'v3', 'rhythm_break', 'beat_ok', 'seam_z', 'seam_dB']
P3_M3 = ROOT / 'data/local/p3_repo_20261216/rerank_cands.csv'


def cuts(root, method, songs, out):
    meta = controls.load_meta(root, songs)
    lines = []
    for s in songs:
        for k in CANDS:
            wav = Path(root) / s / method / f'cand{k}.wav'
            if not wav.exists():
                raise SystemExit(f'missing {wav}')
            lines.append(json.dumps(dict(id=f'{s}/cand{k}@in', wav=str(wav), t=round(float(meta[s]['c0']), 3))))
    Path(out).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(len(lines), 'cuts ->', out)


def seam_rows(root, method, songs):
    """seam_z, seam_dB at c0 of every take, as scorer_v3.d3_job: 24 kHz mono, cut or padded to `total`, resampled to 22.05 kHz."""
    import librosa
    import numpy as np
    import cross_era_training as c
    import scorer_v3
    meta, out = controls.load_meta(root, songs), []
    for s in songs:
        m = meta[s]
        for k in CANDS:
            y = librosa.load(Path(root) / s / method / f'cand{k}.wav', sr=c.SR, mono=True)[0]
            total = int(float(m['total']) * c.SR)
            y = y[:total] if len(y) >= total else np.pad(y, (0, total - len(y)))
            (z, db), = scorer_v3.seam_stats(librosa.resample(y, orig_sr=c.SR, target_sr=22050), 22050, [m['c0'], m['c1']], [m['c0']])
            out.append(dict(song=s, method=method, cand=f'cand{k}', seam_z=float(z), seam_dB=float(db)))
    return out


def write_csv(path, rows, columns):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: repr(r[k]) if isinstance(r[k], float) else r[k] for k in columns})


def finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def read_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def valid_scores(rows, songs, name):
    """score_cuts.py's rows for the manifest takes, by id; stops unless every take is there once, scored in full mode, unnoted, with a
    finite v3 and beat_ok 0 or 1."""
    ids = [r.get('id') for r in rows]
    want = {f'{s}/cand{k}@in' for s in songs for k in CANDS}
    if len(ids) != len(set(ids)) or set(ids) != want:
        raise SystemExit(f'{name}: ids are not exactly the manifest takes (repeats {len(ids) - len(set(ids))}, '
                         f'missing {sorted(want - set(ids))[:3]}, extra {sorted(set(ids) - want)[:3]})')
    for r in rows:
        if r.get('mode') != 'full' or (r.get('note') or '').strip() or not finite(r.get('score')) or (r.get('beat_ok') or '').strip() not in ('0', '1'):
            raise SystemExit(f"{name} {r['id']}: skipped, noted, not full mode, or no finite v3 / beat_ok 0 or 1")
    return {r['id']: r for r in rows}


def valid_seams(rows, songs, method, name):
    """seam rows by (song, cand): one a take, for this method, nothing else."""
    keys = [(r.get('song'), r.get('method'), r.get('cand')) for r in rows]
    want = {(s, method, f'cand{k}') for s in songs for k in CANDS}
    if len(keys) != len(set(keys)) or set(keys) != want:
        raise SystemExit(f'{name}: rows are not exactly one a take of method {method} (repeats {len(keys) - len(set(keys))}, '
                         f'missing {sorted(want - set(keys))[:3]}, extra {sorted(set(keys) - want)[:3]})')
    return {(r['song'], r['cand']): r for r in rows}


def table(root, methods, songs, folder, out):
    meta, rows = controls.load_meta(root, songs), []
    for m in methods:
        sc = valid_scores(read_rows(Path(folder) / f'scores_{m}.csv'), songs, f'scores_{m}.csv')
        se = valid_seams(read_rows(Path(folder) / f'seams_{m}.csv'), songs, m, f'seams_{m}.csv')
        for s in songs:
            for k in CANDS:
                r, q = sc[f'{s}/cand{k}@in'], se[(s, f'cand{k}')]
                rows.append(dict(song=s, method=m, cand=f'cand{k}', group=meta[s].get('group', ''), v3=r['score'], rhythm_break=r['rhythm_break'],
                                 beat_ok=r['beat_ok'].strip(), seam_z=q.get('seam_z', ''), seam_dB=q.get('seam_dB', '')))
    write_csv(out, rows, TABLE)
    print(len(rows), 'takes ->', out)


def check_d3():
    """The pipeline on D3 M1 against the stored 12/12 values (agreement only)."""
    import analyze
    stored = {(r['song'], f"cand{r['cand']}"): r for r in json.load(open(ROOT / 'outputs/scorer_v3_20261212/d3/seams.json', encoding='utf-8'))
              if r['method'] == 'M1' and r['kind'] == 'AB'}
    songs = analyze.read_songs(analyze.D3_SONGS)
    got = {(r['song'], r['cand']): r for r in seam_rows(controls.D3_ROOT, 'M1', songs)}
    dz = max(abs(got[k]['seam_z'] - stored[k]['seam_z']) for k in stored)
    ddb = max(abs(got[k]['seam_dB'] - stored[k]['seam_dB']) for k in stored)
    seams_ok = set(got) == set(stored) and dz <= 1e-6 and ddb <= 1e-6
    print(f'seams: {len(got)} takes, max |diff| seam_z {dz:.2e}, seam_dB {ddb:.2e} ->', 'agree' if seams_ok else 'DIFFER')
    d3_songs, d3_groups, _ = analyze.load_d3()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'm1_table.csv'
        rows = [dict(song=t['song'], method='M1', cand=t['cand'], group=d3_groups[t['song']], v3=t['v3'], rhythm_break=t['rhythm_break'], beat_ok='',
                     seam_z=t['seam_z'], seam_dB=t['seam_dB']) for ts in d3_songs.values() for t in ts]
        write_csv(path, rows, TABLE)
        t_songs, t_groups, _ = analyze.load_tables(path, P3_M3, 'M1', 'M1', songs)
    same_takes = json.dumps(d3_songs, sort_keys=True) == json.dumps(t_songs, sort_keys=True) and d3_groups == t_groups
    same_res = json.dumps(analyze.analyse(d3_songs, d3_groups), sort_keys=True) == json.dumps(analyze.analyse(t_songs, t_groups), sort_keys=True)
    print('table loader against d3 loader: takes', 'agree' if same_takes else 'DIFFER', '; analysis', 'agrees' if same_res else 'DIFFERS')
    return seams_ok and same_takes and same_res


def check_scores(path):
    """tools/score_cuts.py on D3 M1 (the D5 path) against the stored 12/12 v3 and beat decisions (agreement only)."""
    import analyze
    d3_songs, _, _ = analyze.load_d3()
    try:
        sc = valid_scores(read_rows(path), sorted(d3_songs), Path(path).name)
    except SystemExit as e:
        print('score file invalid:', e)
        return False
    takes = [t for ts in d3_songs.values() for t in ts]
    dv = max(abs(float(sc[f"{t['take']}@in"]['score']) - t['v3']) for t in takes)
    same = sum((sc[f"{t['take']}@in"]['beat_ok'].strip() == '1') == t['passes'] for t in takes)
    ok = dv <= 1e-3 and same == len(takes)
    print(f'score_cuts on D3 M1: {len(takes)} takes, valid; max |v3 diff| {dv:.2e}; beat decision same {same} of {len(takes)} ->', 'agree' if ok else 'DIFFER')
    return ok


def same(a, b):
    """Exactly equal, or missing on both paths (an auxiliary number may be missing; the picking and decision numbers never reach here
    missing: the loaders stop first)."""
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def check_table(folder):
    """The real D3 path: pipeline.table -> analyze.load_tables, against analyze.load_d3 (agreement only)."""
    import analyze
    songs = analyze.read_songs(analyze.D3_SONGS)
    out = Path(folder) / 'm1_table_D3_M1.csv'
    try:
        table(controls.D3_ROOT, ['M1'], songs, folder, out)
        t_songs, t_groups, _ = analyze.load_tables(out, P3_M3, 'M1', 'M1', songs)
    except (SystemExit, analyze.Stop) as e:
        print('table path stopped:', e)
        return False
    d_songs, d_groups, _ = analyze.load_d3()
    pairs = [(t, u) for s in songs for t, u in zip(d_songs[s], t_songs[s])]
    same_keys = all(t['take'] == u['take'] for t, u in pairs) and len(pairs) == sum(len(v) for v in d_songs.values()) and d_groups == t_groups
    same_beat = all(t['passes'] == u['passes'] for t, u in pairs)
    same_exact = all(same(t[c], u[c]) for t, u in pairs for c in ('seam_z', 'seam_dB', 'rri_sel', 'rri_progr', 'rri_prod', 'shift_ft', 'shift_ft2', 'm3'))
    dv = max(abs(t['v3'] - u['v3']) for t, u in pairs)
    same_picks = all(analyze.rule_pick(r, d_songs[s])['take'] == analyze.rule_pick(r, t_songs[s])['take'] for s in songs for r in ('A', 'B'))
    ok = same_keys and same_beat and same_exact and dv <= 1e-3 and same_picks
    print(f'table path on D3 M1: takes {same_keys}, beat decisions {same_beat}, seam and Module 3 values {same_exact}, '
          f'max |v3 diff| {dv:.2e}, picks A and B {same_picks} ->', 'agree' if ok else 'DIFFER')
    return ok


FINGERPRINT = ['research/2026-12-16/integration/' + x for x in ('analyze.py', 'controls.py', 'pipeline.py', 'd5_songs.txt', 'EXPERIMENT_PLAN.md')] + \
    ['tools/' + x for x in ('score_cuts.py', 'scorer_v3.py', 'published_measures.py', 'cross_era_training.py', 'pick_takes.py')] + \
    ['research/2026-12-04/cross-era-module1/prototype/' + x for x in ('audio_features.py', 'seam_scorer.py')] + \
    ['data/local/p3_repo_20261216/rerank_cands.csv', 'data/local/p3_repo_20261216/rerank_M1_score.csv', 'outputs/scorer_v3_20261212/scores.json',
     'outputs/scorer_v3_20261212/d3/seams.json', 'data/local/d3_20261212/d3/seams.json']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(extra):
    """Markdown lines: what M1 and M2 ran with (paths relative to module1-gpu where they lie inside it)."""
    import subprocess
    files = [ROOT / x for x in FINGERPRINT] + sorted((ROOT / 'models/seam_scorer_v3').glob('*'))
    files += [Path.home() / '.cache/torch/hub/checkpoints/beat_this-final0.ckpt']
    mert = ROOT.parent / 'final/checkpoints/hf-hub/models--m-a-p--MERT-v1-95M/snapshots/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5'
    files += [mert / x for x in ('pytorch_model.bin', 'config.json', 'modeling_MERT.py', 'preprocessor_config.json')] + [Path(x) for x in extra]

    def name(p):
        p = Path(p).resolve()
        for base, tag in ((ROOT, ''), (ROOT.parent, '../'), (Path.home(), '~/')):
            try:
                return tag + p.relative_to(base).as_posix()
            except ValueError:
                pass
        return p.name
    lines = ['| file | bytes | sha256 |', '|---|---|---|']
    for p in files:
        lines.append(f'| {name(p)} | {p.stat().st_size} | {sha256(p)} |' if Path(p).exists() else f'| {name(p)} | missing | |')
    wavs = sorted(controls.D3_ROOT.glob('*/M1/cand*.wav'))
    combined = hashlib.sha256(''.join(f'{w.relative_to(controls.D3_ROOT).as_posix()} {sha256(w)}\n' for w in wavs).encode()).hexdigest()
    lines.append(f'| D3 M1 audio ({len(wavs)} files: path and sha256 a line, hashed) | | {combined} |')
    versions = {'python': sys.version.split()[0]}
    for mod in ('numpy', 'librosa', 'soundfile', 'torch', 'transformers'):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception as e:                                       # noqa: BLE001 - a version line, not a check
            versions[mod] = f'not importable ({type(e).__name__})'
    git = lambda *a: subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()   # noqa: E731
    lines += ['', 'Packages: ' + ', '.join(f'{k} {v}' for k, v in versions.items()),
              f"Git: commit {git('rev-parse', 'HEAD')}; uncommitted changes in {len(git('status', '--porcelain').splitlines())} paths "
              '(the hashes above are what ran)']
    return lines


def selftest():
    """table() and the score checks on a made-up set: one success, then each defect must stop."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'seams.json').write_text(json.dumps({s: dict(c0=20.0, c1=36.0, total=44.0, group='cross') for s in 'ab'}), encoding='utf-8')
        songs = ['a', 'b']

        def scores(edit=None):
            rows = [dict(id=f'{s}/cand{k}@in', score=repr(.1 * k), rms_jump_db='0.5', rhythm_break='1.00' if k % 2 else '3.00',
                         beat_ok='1' if k % 2 else '0', mode='full', note='') for s in songs for k in CANDS]
            if edit:
                edit(rows)
            write_csv(d / 'scores_X.csv', rows, ['id', 'score', 'rms_jump_db', 'rhythm_break', 'beat_ok', 'mode', 'note'])

        def seams(edit=None):
            rows = [dict(song=s, method='X', cand=f'cand{k}', seam_z=repr(.5), seam_dB=repr(1.0)) for s in songs for k in CANDS]
            if edit:
                edit(rows)
            write_csv(d / 'seams_X.csv', rows, ['song', 'method', 'cand', 'seam_z', 'seam_dB'])

        def stops():
            try:
                table(d, ['X'], songs, d, d / 'table.csv')
            except SystemExit:
                return True
            raise AssertionError('table() did not stop')
        scores()
        seams(lambda rows: rows[0].update(seam_z=''))                 # an empty auxiliary value stays empty
        table(d, ['X'], songs, d, d / 'table.csv')
        out = read_rows(d / 'table.csv')
        assert len(out) == 10 and out[0]['seam_z'] == '' and out[1]['beat_ok'] == '0' and out[0]['group'] == 'cross' and out[0]['v3'] == repr(.1)
        bad_scores = [lambda r: r.append(dict(r[0])), lambda r: r.pop(), lambda r: r[0].update(mode='sides-only'),
                      lambda r: r[0].update(note='needs 8 s'), lambda r: r[0].update(score=''), lambda r: r[0].update(beat_ok=''),
                      lambda r: r[0].update(beat_ok='yes'), lambda r: r.append(dict(r[0], id='c/cand1@in'))]
        for edit in bad_scores:
            scores(edit)
            seams()
            assert stops()
        scores()
        for edit in [lambda r: r.append(dict(r[0])), lambda r: r.pop(), lambda r: r[0].update(method='Y'), lambda r: r.append(dict(r[0], cand='cand6'))]:
            seams(edit)
            assert stops()
    assert same(math.nan, math.nan) and same(1.5, 1.5) and not same(1.5, math.nan) and not same(1.5, 1.5 + 1e-12)
    print('selftest ok: table merge, empty auxiliary value kept, every score and seam defect stops, missing on both paths counts as the same')


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='mode', required=True)
    sub.add_parser('selftest')
    for name in ('cuts', 'seams'):
        x = sub.add_parser(name)
        for arg in ('--root', '--method', '--songs', '--out'):
            x.add_argument(arg, required=True)
    t = sub.add_parser('table')
    for arg in ('--root', '--songs', '--dir', '--out'):
        t.add_argument(arg, required=True)
    t.add_argument('--methods', nargs='+', required=True)
    sub.add_parser('check-d3')
    k = sub.add_parser('check-scores')
    k.add_argument('--scores', required=True)
    k = sub.add_parser('check-table')
    k.add_argument('--dir', required=True)
    f = sub.add_parser('fingerprint')
    f.add_argument('files', nargs='*')
    args = p.parse_args(argv)
    if args.mode == 'selftest':
        selftest()
    elif args.mode == 'cuts':
        cuts(args.root, args.method, controls.read_songs(args.songs), args.out)
    elif args.mode == 'seams':
        rows = seam_rows(args.root, args.method, controls.read_songs(args.songs))
        write_csv(args.out, rows, ['song', 'method', 'cand', 'seam_z', 'seam_dB'])
        print(len(rows), 'takes ->', args.out)
    elif args.mode == 'table':
        table(args.root, args.methods, controls.read_songs(args.songs), args.dir, args.out)
    elif args.mode == 'check-scores':
        return 0 if check_scores(args.scores) else 1
    elif args.mode == 'check-table':
        return 0 if check_table(args.dir) else 1
    elif args.mode == 'fingerprint':
        print('\n'.join(fingerprint(args.files)))
    else:
        return 0 if check_d3() else 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
