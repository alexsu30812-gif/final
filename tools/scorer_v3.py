r"""Scorer v3 (2026-12-12 evening): v1's recipe, with the identity contrasts replaced by musical contrasts between two recordings.

Why. v1 learned "the same recording goes on" from b_same_era / c_cross_era (another recording, matched for chroma, tempo, level and beat),
so on seams that join two recordings it rewards a new part for sounding like B (Module 3 counts that as era leakage). v2 only deleted those
rows: half of the preference went, a_beats got worse and the harmony between recordings did not improve (refine-logs of 2026-12-12).
A teammate ran the 12/05 pilot (on GitHub; its negatives are only a skip and half a beat) and asked for repaint-like faults: key clash,
tempo drift, level step, timbre. v1 already has key (f_key), tempo (f_tempo), level (d_loud) and beat faults inside one recording; what it
lacks are faults *between* two recordings, which is what every project seam is.
v3 = v2 + partner rows for the train and valid anchors: the anchor's left side next to another recording (b or c partner: other group,
tempo within 6 %, most like chroma, same beat phase, stretched to the anchor's beat and moved like it, at the level of the anchor's own
continuation) is a good seam (partner_moved); the same partner moved the other way in key (partner_key, only if that lowers the chroma
match), the other way in tempo (partner_tempo) or 1/4-3/4 of a beat late (partner_off) is a bad one. Both seams of a pair are two recordings,
so "sounds like the same recording" cannot tell them apart; half of the partners are from the other era, so era contrast sits on good
seams too. Both production views (clean, one side aged) as in v1.
n4 = the teammate guide's proposal (MODULE1_GUIDE.md, N4 "different song, same era" as a negative): v1's recipe without c_cross_era only.
Everything else is v1's: rows, loss, schedule, three systems x three seeds, epoch choice on the valid split.
Nothing here reads anyone's answers. Plan and pre-registered gates: research/2026-12-12/scorer-v3/PLAN.md.

From module1-gpu/ with ..\final\.venv\Scripts\python.exe:
  tools\scorer_v3.py partners   partner rows of the train and valid anchors, both views, b and c partner   -> outputs/scorer_v3_20261212/partners
  tools\scorer_v3.py train v3   v1's rows without b_same_era / c_cross_era, plus the partner rows            -> .../v3
  tools\scorer_v3.py train n4   v1's rows without c_cross_era                                               -> .../n4
  tools\scorer_v3.py fma        FMA era set, test split: seams of every kind, clean view                   -> .../fma_test
  tools\scorer_v3.py d3         D3 cuts (AB, BA, A_int, B_int; AB again loudness-matched), seam_z / seam_dB, LTAS -> .../d3
  tools\scorer_v3.py freeze     SHA-256 of the heads, the test data and the code                           -> .../freeze.json
  tools\scorer_v3.py evaluate   once: gates T1-T4 for v1, v2, n4, v3 and the baselines                     -> .../evaluation.json
"""
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import cross_era_training as c
import generator_faults as g_faults
import identity_blind as ib
import key_tempo_seams as key_tempo

OUT = c.ROOT / 'outputs/scorer_v3_20261212'
PARTNERS = OUT / 'partners'
FMA = OUT / 'fma_test'
D3 = OUT / 'd3'
FMA_AUDIO = c.ROOT / 'data/local/fma_era_20261212/fma_era'
FMA_CSV = c.ROOT / 'data/local/fma_era_20261212/fma_era_module1.csv'
D3_AUDIO = c.ROOT / 'data/local/d3_20261212/d3'
PTYPES = {'same': 'b_same_era', 'cross': 'c_cross_era'}
SCORERS = {'v1': dict(folder=ib.V1, drop=()), 'v2': dict(folder=ib.OUT / 'v2', drop=('b_same_era', 'c_cross_era')),
           'n4': dict(folder=OUT / 'n4', drop=('c_cross_era',)), 'v3': dict(folder=OUT / 'v3', drop=('b_same_era', 'c_cross_era'))}
FOLDERS = {'v3': (g_faults.RUN, key_tempo.OUT, PARTNERS), 'n4': (g_faults.RUN, key_tempo.OUT)}


def positive_of(kind):
    """The good kind a bad kind is compared with: f_ kinds against natural_moved, partner_ kinds against partner_moved, the rest against natural."""
    return 'natural_moved' if kind.startswith('f_') else 'partner_moved' if kind.startswith('partner_') else 'natural'


def families(rows, z):
    """g_faults.families extended to partner rows: AUC of each bad kind against the good seams of the same anchors (and, for partner kinds,
    the same partner) in the same views. Equal to g_faults.families when there are no partner rows (checked in `partners`)."""
    good, bad = defaultdict(list), defaultdict(list)
    for r, v in zip(rows, z):
        if r['production_view'] == 'both':
            continue
        unit = (r['anchor_id'], r.get('partner_type', 'cross') if r['kind'].startswith('partner_') else None)
        if r['label']:
            good[unit, r['kind']].append(v)
        else:
            bad[r['kind']].append((unit, v))
    out = {}
    for kind, items in sorted(bad.items()):
        g = np.array([v for u in {u for u, _ in items} for v in good[u, positive_of(kind)]])
        b = np.array([v for _, v in items])
        out[kind] = float(((g[:, None] > b).mean() + (g[:, None] >= b).mean()) / 2)
    return out


# ---- partner rows for training ------------------------------------------------------------------------------------------------------------

def partner_job(job):
    """The partner seams of one train or valid anchor with one of its partners, in both views. As identity_blind.control_job (which made the
    valid and test controls, clean view, c partner), plus the aged view: the anchor's ageing chain on its aged side, inside the stretcher's margin."""
    import audio_features as audio
    a, p, ptype, meta, spot, on_beat, drawn = job
    g, phase, age = c.rng_for('key and tempo', a['source_id']), meta['defects']['phase'], meta['age']
    semitones, jump = int(g.choice(np.arange(1, 7), p=[.25, .25, .15, .15, .1, .1])), float(g.uniform(.05, .12))  # key_tempo_seams.seams' draw
    pitch, tempo = g.choice([-1, 1]) * semitones / 2, g.choice([-1, 1]) * np.log(1 + jump) / 2
    flipped, late = str(g.choice(['left', 'right'])), float(g.uniform(.25, .75))
    if (semitones, round(jump, 3), round(late, 2), flipped) != (drawn['semitones'], drawn['jump'], drawn['late'], drawn['flipped']):
        raise RuntimeError(f"{a['source_id']}: the key_tempo draw is not reproduced")
    load = lambda s: np.load(key_tempo.RUN / 'clips' / f'{s}.npy').astype(np.float32)  # noqa: E731
    y, yp = load(a['source_id']), load(p['source_id'])
    at, at_p, match = a['points'][spot] + phase * a['period'], p['points'][spot] + phase * p['period'], p['period'] / a['period']
    near, k = c.SIDE * c.SR, round(at * c.SR)
    level = float(np.sqrt(np.mean(y[k:k + near] ** 2)))
    waves, keys, rows = [], {}, []

    def store(x):
        h = hashlib.sha1(x.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(x)
        return keys[h]

    def add(kind, view, lc, rc, label):
        left, right = audio.render_sides(lc[-near:], rc[:near])
        low, _ = audio.low_features(left, right, lc, rc)
        rows.append(dict(id=f"{a['source_id']}_{ptype}_{kind}_{view}", split=a['split'], anchor_id=a['source_id'], content_id=f"{a['source_id']}_{ptype}_{kind}",
                         production_view=view, kind=kind, label=label, boundary_type=spot, domain='real', on_beat=on_beat, era=c.era(a['cell']), cell=a['cell'],
                         aged_side=age['side'], partner=p['source_id'], partner_type=ptype, left=store(left), right=store(right), low=c.with_levels(low, left, right),
                         artifact=audio.artifact_features(left, right).tolist(), semitones=semitones, jump=round(jump, 3), late=round(late, 2),
                         tempo_gap=round(abs(match - 1), 4)))
    keep_key = None
    try:
        for view in ('clean', 'aged'):
            old = lambda side: age if view == 'aged' and age['side'] == side else None  # noqa: E731
            lc = key_tempo.moved(y, at, 'left', pitch, float(np.exp(tempo)), old('left'))
            rights = dict(partner_moved=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(tempo)), old('right')),
                          partner_key=key_tempo.moved(yp, at_p, 'right', -pitch, float(match * np.exp(tempo)), old('right')),
                          partner_tempo=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(-tempo)), old('right')),
                          partner_off=key_tempo.moved(yp, at_p + late * p['period'], 'right', pitch, float(match * np.exp(tempo)), old('right')))
            if min(np.sqrt(np.mean(x[:near] ** 2)) for x in rights.values()) < 1e-5:
                raise ValueError('silent partner')
            rights = {kind: (x * (level / np.sqrt(np.mean(x[:near] ** 2)))).astype(np.float32) for kind, x in rights.items()}
            if keep_key is None:  # decided on the clean view (as the controls), kept for the aged one
                end = ib.chroma(lc[-near:])
                keep_key = float(end @ ib.chroma(rights['partner_key'][:near])) < float(end @ ib.chroma(rights['partner_moved'][:near]))
            add('partner_moved', view, lc, rights['partner_moved'], 1)
            if keep_key:
                add('partner_key', view, lc, rights['partner_key'], 0)
            add('partner_tempo', view, lc, rights['partner_tempo'], 0)
            add('partner_off', view, lc, rights['partner_off'], 0)
    except ValueError as e:
        return dict(source_id=a['source_id'], split=a['split'], rejected=str(e))
    return dict(source_id=a['source_id'], rows=rows, waves=np.stack(waves), key_dropped=not keep_key)


def partners():
    if (PARTNERS / 'seams.json').exists():
        raise SystemExit('partners/seams.json exists; refusing to overwrite')
    PARTNERS.mkdir(parents=True, exist_ok=True)
    begun, run = time.monotonic(), key_tempo.RUN
    meta, first = c.read_json(run / 'anchors.json'), {r['anchor_id']: r for r in reversed(c.read_json(run / 'seams.json'))}
    sources = {r['source_id']: r for r in c.read_json(run / 'sources.json') if 'rejected' not in r}
    drawn = {r['anchor_id']: r for r in c.read_json(key_tempo.OUT / 'seams.json') if r['kind'] == 'natural_moved' and r['production_view'] == 'clean'}
    jobs, counts = [], Counter()
    for s, m in meta.items():
        a = sources[s]
        if a['split'] not in ('train', 'valid'):
            continue
        counts[a['split'] + ' anchors'] += 1
        if s not in drawn:
            counts[a['split'] + ' no key_tempo draw (rejected there)'] += 1
            continue
        for ptype, role in PTYPES.items():
            partner = m['partners'][role]
            if partner['tempo_gap'] > .06:
                counts[f"{a['split']} {ptype} partner tempo gap over 6 %"] += 1
            else:
                jobs.append((a, sources[partner['source_id']], ptype, m, first[s]['boundary_type'], first[s]['on_beat'], drawn[s]))
    encoder, rows, offset = c.Encoder(), [], 0
    with ProcessPoolExecutor(12) as pool, open(PARTNERS / 'frames.f16', 'wb') as frames, open(PARTNERS / 'joint.f16', 'wb') as joint:
        for lo in range(0, len(jobs), 64):
            for item in pool.map(partner_job, jobs[lo:lo + 64]):
                if 'rejected' in item:
                    counts[f"{item['split']} rejected: {item['rejected'][:50]}"] += 1
                    continue
                counts[item['rows'][0]['split'] + ' partner_key dropped (shift did not lower chroma similarity)'] += item['key_dropped']
                f = encoder.apart(item['waves'])
                f.tofile(frames)
                encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                offset += len(f)
            print(f'{min(lo + 64, len(jobs))} of {len(jobs)} anchor-partner pairs, {time.monotonic() - begun:.0f} s', flush=True)
    c.write_json(PARTNERS / 'seams.json', rows)
    # the valid c-partner rows of the clean view must be the controls' rows (identity_blind.controls, same draw and code path)
    control = {(r['anchor_id'], r['kind']): r for r in c.read_json(ib.CONTROLS / 'seams.json') if r['split'] == 'valid'}
    same = [max(abs(np.array(r['low']) - control[r['anchor_id'], r['kind']]['low'])) for r in rows
            if r['split'] == 'valid' and r['partner_type'] == 'cross' and r['production_view'] == 'clean' and (r['anchor_id'], r['kind']) in control]
    report = dict(counts=dict(sorted(counts.items())), rows=dict(sorted(Counter(f"{r['split']} {r['partner_type']} {r['kind']}" for r in rows if r['production_view'] == 'clean').items())),
                  unique_sides=offset, valid_cross_clean_rows_matching_controls=len(same), max_low_feature_gap_to_controls=float(max(same)) if same else None,
                  seconds=round(time.monotonic() - begun))
    c.write_json(PARTNERS / 'report.json', report)
    print(json.dumps(report, indent=1))


# ---- training ------------------------------------------------------------------------------------------------------------------------------

def train(name):
    """identity_blind.train (v1's recipe: generator_faults.train with balance_each) for v3 or n4: its own rows and dropped kinds, and the
    epoch chosen by `families` (which also scores partner kinds) on the valid rows it trains on."""
    import seam_scorer as seam
    import torch
    from torch import nn
    out, folders, drop = SCORERS[name]['folder'], FOLDERS[name], SCORERS[name]['drop']
    if (out / 'report.json').exists():
        raise SystemExit('report.json exists; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    rows = ib.load_rows(folders)
    groups = [r['folder'] for r in rows]
    seam.LOW_NAMES = list(range(len(rows[0]['low'])))
    low = torch.tensor(np.array([r['low'] for r in rows], dtype=np.float32)).cuda()
    label = torch.tensor([r['label'] for r in rows], dtype=torch.float32).cuda()
    left, right = (np.array([r[k] for r in rows]) for k in ('left', 'right'))
    index = {s: [i for i, r in enumerate(rows) if r['split'] == s and r['production_view'] != 'both' and r['kind'] not in drop] for s in ('train', 'valid')}
    print(name, {s: dict(Counter(rows[i]['kind'] for i in v)) for s, v in index.items()}, flush=True)
    valid_logits, history = {}, {}
    for source in ('joint', 'apart'):  # one input in memory at a time
        frames = ib.bank(folders, source)
        home = frames.device
        take = lambda ids: frames[ids.to(home)].cuda()  # noqa: E731
        L, R = torch.tensor(left).cuda(), torch.tensor(right).cuda()
        for system, spec in ib.SYSTEMS.items():
            if spec['input'] != source:
                continue
            for seed in (7, 17, 27):
                started = time.monotonic()
                torch.manual_seed(seed)
                shuffle, keep = random.Random(seed), torch.tensor(index['train']).cuda()
                lm, ls = low[keep].mean(0), low[keep].std(0).clamp_min(1e-3)
                n, total, square = 0, 0, 0
                for part in (keep if source == 'joint' else torch.unique(torch.cat([L[keep], R[keep]]))).split(64):
                    x = take(part).double().reshape(-1, 768)
                    n, total, square = n + len(x), total + x.sum(0), square + (x ** 2).sum(0)
                fm, fs = (total / n).float(), (square / n - (total / n) ** 2).clamp_min(1e-6).sqrt().float()
                model = seam.Scorer(768, spec['arch'], spec['width']).cuda()

                def batch(ids):
                    x = (take(ids).float() - fm) / fs if source == 'joint' else torch.cat([(take(s[ids]).float() - fm) / fs for s in (L, R)], 1)
                    mask = torch.ones(len(ids), c.FRAMES, dtype=torch.bool, device='cuda')
                    return dict(left=x[:, :c.FRAMES], right=x[:, c.FRAMES:], left_mask=mask, right_mask=mask, low=(low[ids] - lm) / ls)

                @torch.no_grad()
                def score(ids):
                    model.eval()
                    return torch.cat([model(batch(p)) for p in torch.tensor(ids).cuda().split(128)]).cpu().numpy()
                optimizer, contents = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3), defaultdict(list)
                for i in index['train']:
                    contents[rows[i]['content_id']].append(i)
                contents, best = list(contents.values()), (-1, None, None)
                assert all(len(g) == 2 for g in contents), Counter(len(g) for g in contents)  # the view term pairs a content's clean and aged rows
                group, weight = torch.tensor(groups).cuda(), torch.ones(len(rows)).cuda()
                for n in set(groups):  # good and bad seams count the same within every folder
                    here, good = keep[group[keep] == n], label[keep[group[keep] == n]].sum()
                    weight[group == n] = (len(here) - good) / good
                for epoch in range(1, 21):
                    shuffle.shuffle(contents)
                    model.train()
                    for lo in range(0, len(contents), 32):
                        ids = torch.tensor([i for g in contents[lo:lo + 32] for i in g]).cuda()
                        z, y = model(batch(ids)), label[ids]
                        w = 1 + (weight[ids] - 1) * y
                        loss = (w * nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')).sum() / w.sum() + z.sigmoid().reshape(-1, 2).var(1, unbiased=False).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    value = np.mean(list(families([rows[i] for i in index['valid']], score(index['valid'])).values()))
                    if value > best[0]:
                        best = value, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best[2])
                key = f'{system}_s{seed}'
                torch.save(dict(state=best[2], spec=spec, recipe=c.RECIPE + '_' + name, best_epoch=best[1], seed=seed, frame_mean=fm, frame_std=fs, low_mean=lm, low_std=ls,
                                dropped=list(drop), folders=[d.name for d in folders]), out / f'{key}.pt')
                valid_logits[key] = score(index['valid'])
                history[key] = dict(best_epoch=best[1], valid=round(float(best[0]), 4), seconds=round(time.monotonic() - started))
                print(key, history[key], flush=True)
        del frames
        torch.cuda.empty_cache()
    valid = [rows[i] for i in index['valid']]
    c.write_json(out / 'valid_logits.json', dict(ids=[r['id'] for r in valid], logits={k: np.round(v, 5).tolist() for k, v in valid_logits.items()}))
    report = {system: {k: round(float(np.mean([families(valid, valid_logits[s])[k] for s in valid_logits if s.startswith(system + '_s')])), 3)
                       for k in families(valid, valid_logits[f'{system}_s7'])} for system in ib.SYSTEMS}
    c.write_json(out / 'report.json', dict(folders=[d.name for d in folders], dropped=list(drop), history=history, valid_auc=report))
    for system, v in report.items():
        print(system, json.dumps(v))


def check_families():
    """`families` must equal generator_faults.families on rows without partner kinds (v1's valid rows and stored valid criterion)."""
    rows = [r for r in ib.load_rows(ib.FOLDERS) if r['split'] == 'valid' and r['production_view'] != 'both']
    z = np.random.default_rng(0).standard_normal(len(rows))
    a, b = families(rows, z), g_faults.families(rows, z)
    assert a.keys() == b.keys() and max(abs(a[k] - b[k]) for k in a) < 1e-12, (a, b)
    print('families == generator_faults.families on', len(rows), 'valid rows:', len(a), 'kinds')


# ---- FMA era set, test split: an external test (artist-disjoint, three eras, CC audio) -------------------------------------------------------

ERA3 = ('pre2000', '2000s', '2010s')
T1_WITHIN = ('f_key', 'f_tempo', 'f_off', 'd_loud', 'a_beats', 'a_half')
T1_BETWEEN = ('partner_key', 'partner_tempo', 'partner_off')


def fma_sources():
    rows = []
    with open(FMA_CSV, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['split'] == 'test' and r['d3_exclude'] == '0':  # the guide's hard rule: every track of the D3 artists is out
                t = int(r['track_id'])
                rows.append(dict(source_id=f'fma{t:06d}', track_id=t, group=f"fma_artist_{r['artist_id']}", year=float(r['year']) if r['year'] else None,
                                 genres=r['genre'], era3=r['era'], split='test', local_mp3=str(FMA_AUDIO / f'{t:06d}.mp3')))
    return rows


def fma_extract(job):
    """cross_era_training.extract_one for a local mp3, with any decoding error as a rejection."""
    import io
    import soundfile as sf
    row, clips = job
    try:
        raw = Path(row['local_mp3']).read_bytes()
        try:
            sf.info(io.BytesIO(raw))
        except Exception:  # noqa: BLE001  libsndfile refuses a few FMA mp3s from memory (large ID3 tags) but reads them from the file
            y, sr = sf.read(row['local_mp3'], dtype='float32', always_2d=True)
            buffer = io.BytesIO()
            sf.write(buffer, y, sr, format='WAV', subtype='FLOAT')
            raw = buffer.getvalue()
        y, grid = c.to_clip(raw)
    except Exception as e:  # noqa: BLE001  (short or beatless clips, and mp3s the decoder refuses)
        return dict(row, rejected=f'{type(e).__name__}: {e}'[:120])
    np.save(Path(clips) / f"{row['source_id']}.npy", y.astype(np.float32))
    return dict(row, sha256=hashlib.sha256(raw).hexdigest(), **grid)


def fma_partners(sources, spots, chroma):
    """Per anchor one partner from another FMA era and artist: tempo within 6 % (no fallback), at most 3 uses, then the most like chroma at the
    anchor's kind of point (cross_era_training.partners for c_cross_era, with the three FMA eras)."""
    uses, out = Counter(), {}
    for i in sorted(range(len(sources)), key=lambda i: hashlib.sha256(sources[i]['source_id'].encode()).hexdigest()):
        a = sources[i]
        options = [j for j, r in enumerate(sources) if r['group'] != a['group'] and r['era3'] != a['era3']]
        free = [j for j in options if uses[j] < 3] or options
        near = [j for j in free if abs(sources[j]['period'] / a['period'] - 1) <= .06]
        if not near:
            continue
        like = {j: float(chroma[spots[i]][i] @ chroma[spots[i]][j]) for j in near}
        j = max(near, key=like.get)
        uses[j] += 1
        out[i] = dict(j=j, tempo_gap=abs(sources[j]['period'] / a['period'] - 1), chroma=like[j])
    return out


def fma_job(job):
    """Every kind of seam at one FMA anchor, clean view, each twice: as made, and 'levelled' (the right side scaled to the left's RMS over the
    4 s sides, for the guide's loudness check). Kinds and draws as v1's (cross_era_training.seams, key_tempo_seams.seams, control_job)."""
    import audio_features as audio
    a, p, spot, on_beat, clips = job
    load = lambda s: np.load(Path(clips) / f'{s}.npy').astype(np.float32)  # noqa: E731
    y = load(a['source_id'])
    g = c.rng_for('fma test', a['source_id'])
    loud, skip, fade = float(g.choice([-1, 1]) * g.uniform(3, 8)), float(g.uniform(.08, .25)), float(g.uniform(1.5, 2))
    phase, skipped = 0.0 if on_beat else float(g.uniform(.1, .9)), int(g.choice([5, 7]))
    semitones, jump = int(g.choice(np.arange(1, 7), p=[.25, .25, .15, .15, .1, .1])), float(g.uniform(.05, .12))
    pitch, tempo = g.choice([-1, 1]) * semitones / 2, g.choice([-1, 1]) * np.log(1 + jump) / 2
    flipped, late = str(g.choice(['left', 'right'])), float(g.uniform(.25, .75))
    period, point = a['period'], a['points'][spot] + phase * a['period']
    n, near, end = c.CONTEXT * c.SR, c.SIDE * c.SR, round(point * c.SR)
    waves, keys, rows = [], {}, []

    def store(x):
        h = hashlib.sha1(x.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(x)
        return keys[h]

    def add(kind, lc, rc, label, **more):
        if len(lc) < n or len(rc) < n:
            raise ValueError('short context')
        lc, rc = np.asarray(lc[-n:], dtype=np.float32), np.asarray(rc[:n], dtype=np.float32)
        for levelled in (False, True):
            r2 = (rc * np.sqrt(np.mean(lc[-near:] ** 2) / max(np.mean(rc[:near] ** 2), 1e-12))).astype(np.float32) if levelled else rc
            left, right = audio.render_sides(lc[-near:], r2[:near])
            low, _ = audio.low_features(left, right, lc, r2)
            tag = 'levelled' if levelled else 'clean'
            rows.append(dict(id=f"{a['source_id']}_{kind}_{tag}", split='test', anchor_id=a['source_id'], content_id=f"{a['source_id']}_{kind}", production_view=tag,
                             levelled=levelled, kind=kind, label=label, boundary_type=spot, domain='real', on_beat=on_beat, era3=a['era3'], genre=a['genres'],
                             partner=p['source_id'] if p and kind.startswith('partner_') else None, partner_type='cross' if kind.startswith('partner_') else None,
                             left=store(left), right=store(right), low=c.with_levels(low, left, right), artifact=audio.artifact_features(left, right).tolist(), **more))
    try:
        if end < n + round(skip * c.SR) or end + n + round((skipped + 1) * period * c.SR) > len(y):
            raise ValueError('short context')
        lc, natural = y[end - n:end], y[end:end + n]
        add('natural', lc, natural, 1)
        add('a_beats', lc, y[end + round(skipped * period * c.SR):][:n], 0, skipped=skipped)
        add('a_half', lc, y[end + round(period / 2 * c.SR):][:n], 0)
        add('d_loud', lc, natural * 10 ** (loud / 20), 0, loud_db=round(loud, 2))
        k = end - round(skip * c.SR)
        add('d_skip', y[k - n:k], natural, 0, skip_s=round(skip, 3))
        faded, m = lc.copy(), round(fade * c.SR)
        faded[-m:] *= 10 ** (np.linspace(0, -30, m) / 20)
        add('d_fade', faded, natural, 0, fade_s=round(fade, 3))
        made = {}
        for kind, (pp, tt, off) in dict(natural_moved=(1, 1, 0), f_key=(-1, 1, 0), f_tempo=(1, -1, 0), f_off=(1, 1, late)).items():
            take = {}
            for side in ('left', 'right'):
                flip = side == flipped
                key = (side, pp if flip else 1, tt if flip else 1, off if side == 'right' else 0)
                if key not in made:
                    made[key] = key_tempo.moved(y, point + key[3] * period, side, pitch * key[1], float(np.exp(tempo * key[2])))
                take[side] = made[key]
            add(kind, take['left'], take['right'], int(kind == 'natural_moved'), semitones=semitones, jump=round(jump, 3), late=round(late, 2), flipped=flipped)
        if p:
            yp = load(p['source_id'])
            at_p, match = p['points'][spot] + phase * p['period'], p['period'] / period
            level = float(np.sqrt(np.mean(y[end:end + near] ** 2)))
            lc = key_tempo.moved(y, point, 'left', pitch, float(np.exp(tempo)))
            rights = dict(partner_moved=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(tempo))),
                          partner_key=key_tempo.moved(yp, at_p, 'right', -pitch, float(match * np.exp(tempo))),
                          partner_tempo=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(-tempo))),
                          partner_off=key_tempo.moved(yp, at_p + late * p['period'], 'right', pitch, float(match * np.exp(tempo))))
            if min(np.sqrt(np.mean(x[:near] ** 2)) for x in rights.values()) < 1e-5:
                raise ValueError('silent partner')
            rights = {kind: (x * (level / np.sqrt(np.mean(x[:near] ** 2)))).astype(np.float32) for kind, x in rights.items()}
            end_chroma = ib.chroma(lc[-near:])
            keep_key = float(end_chroma @ ib.chroma(rights['partner_key'][:near])) < float(end_chroma @ ib.chroma(rights['partner_moved'][:near]))
            add('partner_moved', lc, rights['partner_moved'], 1, partner_era3=p['era3'])
            if keep_key:
                add('partner_key', lc, rights['partner_key'], 0, partner_era3=p['era3'])
            add('partner_tempo', lc, rights['partner_tempo'], 0, partner_era3=p['era3'])
            add('partner_off', lc, rights['partner_off'], 0, partner_era3=p['era3'])
    except ValueError as e:
        return dict(source_id=a['source_id'], rejected=str(e))
    return dict(source_id=a['source_id'], rows=rows, waves=np.stack(waves))


def fma():
    if (FMA / 'seams.json').exists():
        raise SystemExit('fma_test/seams.json exists; refusing to overwrite')
    clips = FMA / 'clips'
    clips.mkdir(parents=True, exist_ok=True)
    begun = time.monotonic()
    with ProcessPoolExecutor(16) as pool:
        done = list(pool.map(fma_extract, [(r, str(clips)) for r in fma_sources()], chunksize=4))
        c.write_json(FMA / 'sources.json', done)
        sources = [r for r in done if 'rejected' not in r]
        print('decoded', len(sources), 'rejected', dict(Counter(r['rejected'][:40] for r in done if 'rejected' in r)), f'{time.monotonic() - begun:.0f} s', flush=True)
        order = sorted(range(len(sources)), key=lambda i: hashlib.sha256(sources[i]['source_id'].encode()).hexdigest())
        spots, on_beat = {}, {}
        for turn, i in enumerate(order):  # kind of point and beat position alternate, as v1's anchors
            spots[i], on_beat[i] = ('boundary', 'interior')[turn % 2], turn // 2 % 2 == 0
        chroma = {s: list(pool.map(c.clip_chroma, [(r, str(clips), s) for r in sources], chunksize=8)) for s in ('boundary', 'interior')}
        spot_list = [spots[i] for i in range(len(sources))]
        match = fma_partners(sources, spot_list, chroma)
        jobs = [(sources[i], sources[match[i]['j']] if i in match else None, spots[i], on_beat[i], str(clips)) for i in range(len(sources))]
        encoder, rows, offset, rejected = c.Encoder(), [], 0, Counter()
        with open(FMA / 'frames.f16', 'wb') as frames, open(FMA / 'joint.f16', 'wb') as joint:
            for lo in range(0, len(jobs), 64):
                for item in pool.map(fma_job, jobs[lo:lo + 64]):
                    if 'rejected' in item:
                        rejected[item['rejected'][:60]] += 1
                        continue
                    f = encoder.apart(item['waves'])
                    f.tofile(frames)
                    encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                    rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                    offset += len(f)
                print(f'{min(lo + 64, len(jobs))} of {len(jobs)} anchors, {time.monotonic() - begun:.0f} s', flush=True)
    c.write_json(FMA / 'seams.json', rows)
    report = dict(sources=len(done), decoded=len(sources), anchors=len({r['anchor_id'] for r in rows}), rejected=dict(rejected), with_partner=len(match),
                  rows=dict(sorted(Counter(f"{r['era3']} {r['kind']}" for r in rows if not r['levelled']).items())), unique_sides=offset,
                  seconds=round(time.monotonic() - begun))
    c.write_json(FMA / 'report.json', report)
    print(json.dumps(report, indent=1))


# ---- D3: the team's generated test set (24 songs x M0 / M1 / M8 x 5 candidates) --------------------------------------------------------------

D3_METHODS = ('M0', 'M1', 'M8')


def seam_stats(y, sr, seams, at):
    """The teammates' hand-made seam measure (scripts/m3_ctx.py seam_stats as copied in m1_d3.py), at the times `at`: MFCC jump z against
    the jumps away from `seams`, and the |loudness step| in dB over 1 s."""
    import librosa
    M = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=512)
    fps, win, hop = sr / 512, 1.0, 0.5
    n = int((len(y) / sr - win) / hop) + 1
    F = np.array([M[1:, int(i * hop * fps):int((i * hop + win) * fps)].mean(1) for i in range(n)])
    ts = np.arange(2, len(F)) * hop
    d = np.array([np.linalg.norm(F[i] - F[i - 2]) for i in range(2, len(F))])
    away = np.ones(len(ts), bool)
    for s in seams:
        away &= np.abs(ts - s) > 1.5
    mu, sd = d[away].mean(), d[away].std() + 1e-9
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    tt = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    out = []
    for s in at:
        i = np.argmin(abs(ts - s))
        lo, hi = (tt > s - 1) & (tt < s), (tt > s) & (tt < s + 1)
        out.append((float((d[i] - mu) / sd), float(abs(20 * np.log10((rms[hi].mean() + 1e-9) / (rms[lo].mean() + 1e-9))))))
    return out


def snap(y, t, lo, hi):
    """m1_d3.snap: the estimated beat nearest to t inside [lo, hi], from 8 s on each side of t; None if there is none."""
    import audio_features as audio
    a, b = max(0, int((t - 8) * c.SR)), min(len(y), int((t + 8) * c.SR))
    try:
        beats = np.asarray(audio.estimate_grid(y[a:b])['beats_seconds']) + a / c.SR
    except ValueError:
        return None
    beats = beats[(beats >= lo) & (beats <= hi)]
    return float(beats[np.argmin(abs(beats - t))]) if len(beats) else None


def d3_job(job):
    """The cuts of one D3 file (m1_d3.cuts), each rendered as score_seams.py renders a generated seam; AB once more with B's side at A's level."""
    import librosa
    import score_seams
    song, s, method, cand = job
    y, _ = librosa.load(D3_AUDIO / song / method / f'cand{cand}.wav', sr=c.SR, mono=True)
    total = int(s['total'] * c.SR)
    y = y[:total] if len(y) >= total else np.pad(y, (0, total - len(y)))
    c0, c1, T = s['c0'], s['c1'], len(y) / c.SR
    cuts = {'AB': c0}
    if c1 + 8 <= T:
        cuts['BA'] = c1
    t = snap(y, c0 - 9, 8, c0 - 8)
    if t is not None:
        cuts['A_int'] = t
    t = snap(y, (c0 + c1) / 2, c0 + 8, c1 - 8)
    if t is not None:
        cuts['B_int'] = t
    stats = dict(zip(cuts, seam_stats(librosa.resample(y, orig_sr=c.SR, target_sr=22050), 22050, [c0, c1], list(cuts.values()))))
    n, near, k0 = c.CONTEXT * c.SR, c.SIDE * c.SR, round(c0 * c.SR)
    edge = round(.3 * c.SR)
    ltas = ib.ltas_distance(y[:k0 - edge], y[k0 + edge:round(c1 * c.SR) - edge], c.SR)
    waves, keys, rows = [], {}, []

    def store(x):
        h = hashlib.sha1(x.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(x)
        return keys[h]
    for kind, t in list(cuts.items()) + [('AB_lm', c0)]:
        k = round(t * c.SR)
        if k < n or k + n > len(y):
            continue
        z = y
        if kind == 'AB_lm':
            z = y.copy()
            z[k:k + n] *= np.sqrt(np.mean(y[k - near:k] ** 2) / max(np.mean(y[k:k + near] ** 2), 1e-12))
        left, right, low = score_seams.rendered(z, k)
        base = 'AB' if kind == 'AB_lm' else kind
        rows.append(dict(id=f'{song}_{method}_c{cand}_{kind}', split='test', song=song, group=s['group'], bench=s['bench'], method=method, cand=cand, kind=kind,
                         label=None, production_view='clean', t=round(t, 3), seam_z=stats[base][0], seam_dB=stats[base][1], ltas_ab=round(ltas, 4),
                         left=store(np.asarray(left, dtype=np.float32)), right=store(np.asarray(right, dtype=np.float32)), low=[float(x) for x in low]))
    return dict(rows=rows, waves=np.stack(waves))


def d3():
    import librosa
    from published_measures import RATE, grids
    if (D3 / 'seams.json').exists():
        raise SystemExit('d3/seams.json exists; refusing to overwrite')
    D3.mkdir(parents=True, exist_ok=True)
    begun, meta = time.monotonic(), c.read_json(D3_AUDIO / 'seams.json')
    jobs = [(song, s, m, k) for song, s in meta.items() for m in D3_METHODS for k in range(1, 6) if (D3_AUDIO / song / m / f'cand{k}.wav').exists()]
    encoder, rows, offset = c.Encoder(), [], 0
    with ProcessPoolExecutor(12) as pool, open(D3 / 'frames.f16', 'wb') as frames, open(D3 / 'joint.f16', 'wb') as joint:
        for lo in range(0, len(jobs), 48):
            for item in pool.map(d3_job, jobs[lo:lo + 48]):
                f = encoder.apart(item['waves'])
                f.tofile(frames)
                encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                offset += len(f)
            print(f'{min(lo + 48, len(jobs))} of {len(jobs)} files, {time.monotonic() - begun:.0f} s', flush=True)
    ab = [i for i, r in enumerate(rows) if r['kind'] == 'AB']  # the strict beat rule of score_seams.py on the real seams (descriptive)
    clips = []
    for i in ab:
        r = rows[i]
        y = librosa.load(D3_AUDIO / r['song'] / r['method'] / f"cand{r['cand']}.wav", sr=RATE, mono=True)[0]
        k = round(r['t'] * RATE)
        clips.append(y[k - c.CONTEXT * RATE:k + c.CONTEXT * RATE])
    same_tempo = grids(clips)['same_tempo']
    for i, v in zip(ab, same_tempo):
        rows[i]['rhythm_break'] = round(float(-v), 2)
    c.write_json(D3 / 'seams.json', rows)
    report = dict(files=len(jobs), rows=dict(Counter(f"{r['method']} {r['kind']}" for r in rows)), unique_sides=offset, seconds=round(time.monotonic() - begun))
    c.write_json(D3 / 'report.json', report)
    print(json.dumps(report, indent=1))


# ---- freeze, then the one evaluation -----------------------------------------------------------------------------------------------------------

CODE = [c.ROOT / 'tools' / n for n in ('scorer_v3.py', 'score_cuts.py', 'identity_blind.py', 'cross_era_training.py', 'key_tempo_seams.py', 'generator_faults.py',
                                       'score_seams.py', 'compare_measures.py', 'listening_batch.py', 'published_measures.py')] + \
       [c.ROOT / 'research/2026-12-04/cross-era-module1/prototype' / n for n in ('seam_scorer.py', 'audio_features.py')] + \
       [c.ROOT / 'research/2026-12-12/scorer-v3/PLAN.md']


def freeze():
    """R_cal scaling of n4 and v3 (v2's rows: identity_blind.R_CAL), then SHA-256 of every head, the scaling, the test data and the code."""
    if (OUT / 'freeze.json').exists():
        raise SystemExit('freeze.json exists; refusing to overwrite')
    rows, z = ib.score_cached({n: SCORERS[n]['folder'] for n in ('n4', 'v3')}, ib.FOLDERS, ib.R_CAL)
    heads = dict(v2=c.read_json(ib.OUT / 'calibration.json')['heads']['v2'], **{n: ib.scaling(v) for n, v in z.items()})
    c.write_json(OUT / 'calibration.json', dict(rows=len(rows), note='each head in SDs of its logits on R_cal (v1 valid rows, within-recording kinds, both views)', heads=heads))
    files = sorted(p for n in SCORERS for p in SCORERS[n]['folder'].glob('*_s*.pt')) + \
        [OUT / 'calibration.json', PARTNERS / 'seams.json', FMA / 'seams.json', D3 / 'seams.json', ib.CONTROLS / 'seams.json'] + [p for p in CODE if p.exists()]
    c.write_json(OUT / 'freeze.json', dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), sha256={str(p.relative_to(c.ROOT)).replace('\\', '/'): ib.sha256(p) for p in files}))
    print('frozen', len(files), 'files')


def win_rate(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.mean((a > b) + .5 * (a == b))) if len(a) else float('nan')


def boot(per_unit, n=10000, seed=0):
    """2.5 / 97.5 percentiles of the mean of per-unit (sum, count) pairs, resampling units."""
    s, k = np.array([x[0] for x in per_unit], dtype=float), np.array([x[1] for x in per_unit], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n, len(s)))
    v = s[idx].sum(1) / k[idx].sum(1)
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def macro(fam, kinds):
    return float(np.mean([fam[k] for k in kinds if k in fam]))


def evaluate():
    import librosa
    import listening_batch as lb
    from compare_measures import rendered
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if (OUT / 'evaluation.json').exists():
        raise SystemExit('evaluation.json exists; refusing to overwrite')
    frozen = c.read_json(OUT / 'freeze.json')
    changed = [f for f, h in frozen['sha256'].items() if ib.sha256(c.ROOT / f) != h]
    assert not changed, f'changed since the freeze: {changed}'
    cal = c.read_json(OUT / 'calibration.json')['heads']
    models = {n: SCORERS[n]['folder'] for n in SCORERS}
    scale = dict(v1=ib.frozen_scaling(), v2=cal['v2'], n4=cal['n4'], v3=cal['v3'])
    net = lambda z: {n: ib.ensemble(z[n], scale[n]) for n in SCORERS}  # noqa: E731
    out = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), plan='research/2026-12-12/scorer-v3/PLAN.md', scorers=list(SCORERS))
    t1_kinds = T1_WITHIN + T1_BETWEEN

    # Music4All test split (v1's test anchors and the frozen between-recording controls): descriptive, and T1's "no worse than v1" condition
    rows_m, zm = ib.score_cached(models, ib.FOLDERS, lambda r: r['split'] == 'test' and r['production_view'] != 'both')
    rows_c, zc = ib.score_cached(models, (ib.CONTROLS,), lambda r: r['split'] == 'test' and r['kind'] in ('partner_moved',) + T1_BETWEEN)
    nm, nc = net(zm), net(zc)
    m4 = {}
    for n in SCORERS:
        fam = families(rows_m + rows_c, np.concatenate([nm[n], nc[n]]))
        clean = {r['anchor_id'] + r['kind']: v for r, v in zip(rows_m, nm[n]) if r['production_view'] == 'clean'}
        pairs = [(clean[a + 'b_same_era'], clean[a + 'b_clash']) for a in {r['anchor_id'] for r in rows_m} if a + 'b_clash' in clean and a + 'b_same_era' in clean]
        m4[n] = dict(per_kind={k: round(v, 4) for k, v in fam.items()}, within_macro=round(macro(fam, ib.WITHIN), 4), between_macro=round(macro(fam, T1_BETWEEN), 4),
                     harmony_same_era_over_clash=dict(pairs=len(pairs), win=round(win_rate(*zip(*pairs)), 4)))
    out['music4all_test'] = m4

    # FMA test split: T1 (faults), T2 (eras), T5 (shortcuts)
    rows_f, zf = ib.score_cached(models, (FMA,), lambda r: True)
    nf = net(zf)
    raw = np.array([i for i, r in enumerate(rows_f) if not r['levelled']])
    lev = np.array([i for i, r in enumerate(rows_f) if r['levelled']])
    R = [rows_f[i] for i in raw]
    train_rows = [r for r in ib.load_rows(ib.FOLDERS) if r['split'] == 'train' and r['production_view'] != 'both' and r['kind'] not in ('b_same_era', 'c_cross_era')]
    baseline = {}
    for name, key in (('low_only_logistic', 'low'), ('artifact_only_logistic', 'artifact')):
        fit = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=5000)).fit(
            np.array([r[key] for r in train_rows]), np.array([r['label'] for r in train_rows]))
        fam = families(R, fit.decision_function(np.array([r[key] for r in R])))
        baseline[name] = dict(per_kind={k: round(v, 4) for k, v in fam.items()}, t1_macro=round(macro(fam, t1_kinds), 4))
    fm = {}
    for n in SCORERS:
        fam = families(R, nf[n][raw])
        famlev = families([rows_f[i] for i in lev], nf[n][lev])
        per_era = {e: families([r for r in R if r['era3'] == e], np.array([v for r, v in zip(R, nf[n][raw]) if r['era3'] == e])) for e in ERA3}
        natural = {e: np.array([v for r, v in zip(R, nf[n][raw]) if r['era3'] == e and r['kind'] == 'natural']) for e in ERA3}
        era_pairs = {f'{a}>{b}': win_rate(np.repeat(natural[a], len(natural[b])), np.tile(natural[b], len(natural[a]))) for a, b in (('pre2000', '2010s'), ('pre2000', '2000s'), ('2000s', '2010s'))}
        fm[n] = dict(per_kind={k: round(v, 4) for k, v in fam.items()}, t1_macro=round(macro(fam, t1_kinds), 4), within_macro=round(macro(fam, T1_WITHIN), 4),
                     between_macro=round(macro(fam, T1_BETWEEN), 4),
                     per_era_within_macro={e: round(macro(per_era[e], T1_WITHIN), 4) for e in ERA3}, natural_era_win={k: round(v, 4) for k, v in era_pairs.items()},
                     levelled_per_kind={k: round(v, 4) for k, v in famlev.items()},
                     levelled_drop=round(macro(fam, tuple(k for k in t1_kinds if k != 'd_loud')) - macro(famlev, tuple(k for k in t1_kinds if k != 'd_loud')), 4))
    out['fma_test'] = dict(rows=dict(Counter(f"{r['era3']} {r['kind']}" for r in R)), baselines=baseline, scorers=fm)

    # D3: T3 (natural cuts, M1 against M0) and T4a (does the score follow A's tone balance toward B?)
    rows_d, zd = ib.score_cached(models, (D3,), lambda r: True)
    sd = dict(net(zd), neg_seam_z=-np.array([r['seam_z'] for r in rows_d]), neg_seam_dB=-np.array([r['seam_dB'] for r in rows_d]))
    at = {(r['song'], r['method'], r['cand'], r['kind']): i for i, r in enumerate(rows_d)}
    songs = sorted({r['song'] for r in rows_d})
    d3_out = {}
    for n, s in sd.items():
        res = {}
        for m in D3_METHODS:
            both = lambda x, k: (x, m, k, 'A_int') in at and (x, m, k, 'AB') in at  # noqa: E731
            per = [(sum((s[at[x, m, k, 'A_int']] > s[at[x, m, k, 'AB']]) + .5 * (s[at[x, m, k, 'A_int']] == s[at[x, m, k, 'AB']]) for k in range(1, 6) if both(x, k)),
                    sum(both(x, k) for k in range(1, 6))) for x in songs]
            res[f'A_int_over_AB_{m}'] = dict(win=round(sum(p[0] for p in per) / sum(p[1] for p in per), 4), ci_songs=boot([p for p in per if p[1]], seed=1))
        for kind in ('AB', 'AB_lm'):
            per = [(sum((s[at[x, 'M1', k, kind]] > s[at[x, 'M0', k, kind]]) + .5 * (s[at[x, 'M1', k, kind]] == s[at[x, 'M0', k, kind]]) for k in range(1, 6)
                        if (x, 'M1', k, kind) in at and (x, 'M0', k, kind) in at), sum((x, 'M1', k, kind) in at and (x, 'M0', k, kind) in at for k in range(1, 6))) for x in songs]
            res[f'M1_over_M0_{kind}'] = dict(win=round(sum(p[0] for p in per) / sum(p[1] for p in per), 4), ci_songs=boot([p for p in per if p[1]], seed=2))
        rhos, per_song = [], defaultdict(list)
        for x in songs:
            for m in D3_METHODS:
                idx = [at[x, m, k, 'AB'] for k in range(1, 6) if (x, m, k, 'AB') in at]
                ltas = np.array([rows_d[i]['ltas_ab'] for i in idx])
                rho = ib.spearman(s[idx], -ltas) if len(idx) > 2 else float('nan')
                if np.isfinite(rho):
                    rhos.append(rho)
                    per_song[x].append(rho)
        res['tone_toward_B_rho'] = dict(mean=round(float(np.mean(rhos)), 4), groups=len(rhos), ci_songs=boot([(sum(v), len(v)) for v in per_song.values()], seed=3))
        res['B_int_mean'] = {g: round(float(np.mean([s[i] for i, r in enumerate(rows_d) if r['kind'] == 'B_int' and r['group'] == g and r['method'] == 'M0'])), 4) for g in ('cross', 'same')}
        d3_out[n] = res
    d3_out['beat_rule_pass_AB'] = {m: round(float(np.mean([r['rhythm_break'] <= 2 for r in rows_d if r['kind'] == 'AB' and r['method'] == m])), 3) for m in D3_METHODS}
    out['d3'] = d3_out

    # the listening batch: T4b (C2a: within-seam rho with Module 3's tone-balance RRI) and T4c (EQ renders toward / away from B, level features held)
    batch = c.read_json(lb.OUT / 'scores.json')
    seams_of = {r['id']: r for r in c.read_json(lb.OUT / 'seams.json')}
    rri = c.read_json(lb.OUT / 'production_rri.json')
    modern = [i for i, r in enumerate(batch) if r['kind'] == 'modern']
    frames, low, _, _ = ib.batch_frames([c.ROOT / seams_of[batch[i]['id']]['path'] for i in modern])
    nb = net(ib.batch_logits(models, frames, low))
    again = float(np.max(np.abs(nb['v1'] - np.array([batch[i]['key+tempo mean'] for i in modern]))))
    assert again < .02, f'frozen v1 is not reproduced on the listening batch ({again})'
    groups = defaultdict(list)
    for j, i in enumerate(modern):
        groups[batch[i]['song'], batch[i]['part']].append(j)
    ltas = np.array([rri[batch[i]['id']]['ltas'] for i in modern])
    made = c.read_json(ib.RENDERS / 'renders.json')
    plain = np.array([rendered(librosa.resample(lb.read(c.ROOT / seams_of[m['id']]['path']).mean(1), orig_sr=lb.SR, target_sr=c.SR))[2] for m in made])
    frames_eq, low_eq, _, _ = ib.batch_frames([ib.RENDERS / f"{m['id']}_{side}.wav" for m in made for side in ('toward', 'away')])
    low_eq = np.array(low_eq, dtype=np.float64)
    for j in range(len(made)):
        low_eq[2 * j, ib.LEVEL] = low_eq[2 * j + 1, ib.LEVEL] = plain[j, ib.LEVEL]
    ne = {n: v.reshape(-1, 2) for n, v in net(ib.batch_logits(models, frames_eq, low_eq)).items()}
    batch_out = dict(v1_frozen_reproduced_max_diff=round(again, 4))
    for n in SCORERS:
        rho = {key: ib.spearman(nb[n][g], ltas[g]) for key, g in groups.items()}
        per_song = defaultdict(list)
        for (song, _), v in rho.items():
            per_song[song].append(0. if np.isnan(v) else v)
        by_song_eq = defaultdict(list)
        for m, v in zip(made, ne[n]):
            by_song_eq[m['song']].append(float((v[0] > v[1]) + .5 * (v[0] == v[1])))
        batch_out[n] = dict(c2a_mean_rho=round(float(np.mean([0. if np.isnan(v) else v for v in rho.values()])), 4), c2a_ci_songs=boot([(sum(v), len(v)) for v in per_song.values()], seed=4),
                            eq_toward_wins=round(win_rate(ne[n][:, 0], ne[n][:, 1]), 4), eq_ci_songs=boot([(sum(v), len(v)) for v in by_song_eq.values()], seed=5))
    out['listening_batch'] = batch_out

    # the gates of PLAN.md, as written before any of the above existed
    gates = {}
    for n in SCORERS:
        f, d, b = fm[n], d3_out[n], batch_out[n]
        gates[n] = dict(
            T1=bool(all(f['per_kind'][k] >= .80 for k in ('f_key', 'f_tempo', 'f_off', 'd_loud')) and all(f['per_kind'][k] >= .70 for k in ('a_beats', 'a_half') + T1_BETWEEN)
                    and m4[n]['within_macro'] >= m4['v1']['within_macro'] - .03),
            T2=bool(max(f['per_era_within_macro'].values()) - min(f['per_era_within_macro'].values()) <= .05 and all(.40 <= v <= .60 for v in f['natural_era_win'].values())),
            T3=bool(d['A_int_over_AB_M0']['win'] >= .75 and d['A_int_over_AB_M1']['win'] >= .55 and d['M1_over_M0_AB']['win'] > .5 and d['M1_over_M0_AB_lm']['win'] > .5),
            T4=bool(abs(d['tone_toward_B_rho']['mean']) < .20 and b['c2a_mean_rho'] < .20 and b['eq_toward_wins'] <= .60),
            T5=bool(baseline['artifact_only_logistic']['t1_macro'] <= .60 and f['t1_macro'] - baseline['low_only_logistic']['t1_macro'] >= .05 and f['levelled_drop'] <= .03))
    passed = {n: sum(g.values()) for n, g in gates.items()}
    default = 'v3' if all(gates['v3'].values()) else max(SCORERS, key=lambda n: (passed[n], fm[n]['t1_macro']))
    out['gates'], out['gates_passed'], out['recommended_default'] = gates, passed, default
    # every score behind the numbers, for an independent recomputation
    keep = ('id', 'kind', 'label', 'anchor_id', 'partner_type', 'production_view', 'levelled', 'era3', 'song', 'group', 'method', 'cand', 'ltas_ab', 'rhythm_break')
    slim = lambda rows: [{k: r[k] for k in keep if k in r} for r in rows]  # noqa: E731
    c.write_json(OUT / 'scores.json', dict(
        music4all_test=dict(rows=slim(rows_m + rows_c), scores={n: np.round(np.concatenate([nm[n], nc[n]]), 5).tolist() for n in SCORERS}),
        fma_test=dict(rows=slim(rows_f), scores={n: np.round(nf[n], 5).tolist() for n in SCORERS}),
        d3=dict(rows=slim(rows_d), scores={n: np.round(v, 5).tolist() for n, v in sd.items()}),
        batch=dict(ids=[batch[i]['id'] for i in modern], song_part=[[batch[i]['song'], batch[i]['part']] for i in modern], ltas_rri=ltas.tolist(),
                   scores={n: np.round(nb[n], 5).tolist() for n in SCORERS},
                   eq_pairs=[dict(id=m['id'], song=m['song']) for m in made], eq_scores={n: np.round(ne[n], 5).tolist() for n in SCORERS})))
    c.write_json(OUT / 'evaluation.json', out)
    print(json.dumps(dict(gates=gates, recommended_default=default), indent=1))
    for n in SCORERS:
        print(n, 'FMA T1', fm[n]['t1_macro'], 'eras', fm[n]['per_era_within_macro'], fm[n]['natural_era_win'], '| D3', {k: v['win'] if isinstance(v, dict) and 'win' in v else v for k, v in d3_out[n].items()},
              '| batch', batch_out[n])


def export():
    """After the evaluation: v1, v3 and the recommended default into models/seam_scorer_<name>/ (heads and scaling) for tools/score_cuts.py."""
    import shutil
    ev, cal = c.read_json(OUT / 'evaluation.json'), c.read_json(OUT / 'calibration.json')['heads']
    scale = dict(v1=ib.frozen_scaling(), v2=cal['v2'], n4=cal['n4'], v3=cal['v3'])
    for n in sorted({'v1', 'v3', ev['recommended_default']}):
        d = c.ROOT / 'models' / f'seam_scorer_{n}'
        d.mkdir(parents=True, exist_ok=True)
        for p in sorted(SCORERS[n]['folder'].glob('*_s*.pt')):
            if p.stem in scale[n]:
                shutil.copy2(p, d / p.name)
        c.write_json(d / 'scaling.json', dict(scorer=n, source=str(SCORERS[n]['folder'].relative_to(c.ROOT)).replace('\\', '/'),
                                              note='per head (mean, SD) of the logits that 0 and 1 stand for; v1: its synthetic test seams, others: R_cal',
                                              scaling=scale[n]))
    (c.ROOT / 'models' / 'default.txt').write_text(ev['recommended_default'] + '\n', encoding='utf-8')
    print('exported', sorted({'v1', 'v3', ev['recommended_default']}), 'default', ev['recommended_default'])


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    command = sys.argv[1]
    if command == 'train':
        train(sys.argv[2])
    else:
        {'partners': partners, 'check_families': check_families, 'fma': fma, 'd3': d3, 'freeze': freeze, 'evaluate': evaluate, 'export': export}[command]()
