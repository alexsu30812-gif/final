"""The cross-era scorer with simulated faults of the song generator as extra bad seams.

The scorer of cross_era_training.py ranks splices of real recordings well, but not the generated seams one listener
rated (15 of 33 choices). Those seams keep beat and key; what differs is the singer, the voice's level against the
band, an instrument that drops out, a word cut off. None of its bad seams look like that. So every anchor of that run
(same point, same two views) gets, from its Hybrid Demucs stems:
  natural_remix  both sides with the same change of the voice's level                          label 1
  e_balance      that change on one side only: +4..12 or -6..-15 dB                            label 0
  e_drop         drums, bass or the other instruments 30 dB down on one side                   label 0
  e_singer       one side sung by the b partner's singer, at the old voice's level             label 0
  e_cut          one side's voice gone while the other side sings up to the seam               label 0
natural_remix has the same Demucs traces as e_balance, so those are no cue. A changed side gets the level back that it
had, so loudness is none either. A fault is made only where it can be heard: the voice must be within 15 dB of the
mix, the instrument within 20 dB.
Nothing here was tuned on the listener's answers; they are only scored at the end.

From module1-gpu/ with ..\\final\\.venv\\Scripts\\python.exe:
  tools\\generator_faults.py stems     Demucs on the run's clips -> stems/ (mono, 24 kHz, float16)
  tools\\generator_faults.py build     the extra seams and their MERT frames, next to the old run's
  tools\\generator_faults.py train     old and new seams together; report.json
"""
import functools
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import cross_era_training as c

RUN = c.ROOT / 'outputs/cross_era_full_20261207'
OUT = c.ROOT / 'outputs/generator_faults_20261207'
STEMS = ('drums', 'bass', 'other', 'vocals')
FAULTS = ('e_balance', 'e_drop', 'e_singer', 'e_cut')
db = lambda y: 10 * np.log10(np.mean(np.square(y, dtype=np.float64)) + 1e-12)  # noqa: E731


def stems():
    os.environ.setdefault('TORCH_HOME', str(c.ROOT.parent / 'final/third_party/torch'))
    import torch
    import torchaudio
    (OUT / 'stems').mkdir(parents=True, exist_ok=True)
    net = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model().eval().cuda()
    order, names, begun = [net.sources.index(s) for s in STEMS], sorted(c.read_json(RUN / 'anchors.json')), time.monotonic()
    partners = {p['partners']['b_same_era']['source_id'] for p in c.read_json(RUN / 'anchors.json').values()}
    names = sorted({*names, *partners})
    for i, name in enumerate(names):
        path = OUT / 'stems' / f'{name}.npy'
        if path.exists():
            continue
        y = np.load(RUN / 'clips' / f'{name}.npy').astype(np.float32)
        x = torchaudio.functional.resample(torch.from_numpy(y).cuda(), c.SR, 44100).repeat(2, 1)
        mean, std = x.mean(), x.std()
        with torch.inference_mode():
            v = net(((x - mean) / std)[None])[0][order].mean(1) * std
        v = torchaudio.functional.resample(v, 44100, c.SR).cpu().numpy()
        v = np.pad(v, ((0, 0), (0, max(0, len(y) - v.shape[1]))))[:, :len(y)]
        np.save(path, v.astype(np.float16))
        if i % 200 == 0:
            print(i, 'of', len(names), f'{time.monotonic() - begun:.0f} s', flush=True)
    print('stems of', len(names), 'recordings', f'{time.monotonic() - begun:.0f} s')


def faults(job):
    """The extra seams of one anchor, made like cross_era_training.seams makes the natural one."""
    import audio_features as audio
    a, partner, meta, spot, on_beat = job
    load = functools.lru_cache(lambda s: np.load(RUN / 'clips' / f'{s}.npy').astype(np.float32))
    parts = functools.lru_cache(lambda s: dict(zip(STEMS, np.load(OUT / 'stems' / f'{s}.npy').astype(np.float32))))
    g, age, phase = c.rng_for('generator faults', a['source_id']), meta['age'], meta['defects']['phase']
    start_of = lambda r: r['points'][spot] + phase * r['period']  # noqa: E731
    k, kp, n, side = round(start_of(a) * c.SR), round(start_of(partner) * c.SR), c.CONTEXT * c.SR, c.SIDE * c.SR
    mix, own = load(a['source_id']), parts(a['source_id'])
    voice, changed = own['vocals'], str(g.choice(['left', 'right']))
    rest = mix - voice
    boost = float(g.uniform(4, 12) if g.random() < .6 else -g.uniform(6, 15))
    spans = dict(left=slice(k - side, k), right=slice(k, k + side))
    sings = {s: db(voice[w]) > db(mix[w]) - 15 for s, w in spans.items()}
    near = round(.4 * c.SR)
    edge = dict(left=db(voice[k - near:k]) > db(voice[spans['left']]) - 6, right=db(voice[k:k + near]) > db(voice[spans['right']]) - 6)
    there = [s for s in STEMS[:3] if db(own[s][spans[changed]]) > db(mix[spans[changed]]) - 20]
    other = 'right' if changed == 'left' else 'left'
    made = {'natural_remix': rest + voice * 10 ** (boost / 20)} if any(sings.values()) else {}
    if sings[changed]:
        made['e_balance'] = made['natural_remix']
        if sings[other] and edge[other]:
            made['e_cut'] = rest
        theirs = parts(partner['source_id'])['vocals']
        here = slice(kp - side, kp) if changed == 'left' else slice(kp, kp + side)
        if kp >= n and len(theirs) >= kp + n and db(theirs[here]) > db(load(partner['source_id'])[here]) - 15:
            moved = np.zeros_like(mix)
            moved[k - n:k + n] = theirs[kp - n:kp + n]
            made['e_singer'] = rest + moved * 10 ** ((db(voice[spans[changed]]) - db(moved[spans[changed]])) / 20)
    if there:
        gone = str(g.choice(there))
        made['e_drop'] = mix - own[gone] * (1 - 10 ** (-30 / 20))
    aged, waves, keys, rows = functools.lru_cache(lambda kind: c.age(made[kind] if kind else mix, age)), [], {}, []

    def store(y):
        h = hashlib.sha1(y.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(y)
        return keys[h]
    try:
        for view in ('clean', 'aged'):
            for kind, y in made.items():
                take = {}
                for s in ('left', 'right'):
                    which = kind if kind == 'natural_remix' or s == changed else None
                    old = view == 'aged' and age['side'] == s
                    take[s], was = (aged(which), aged(None)) if old else (made[which] if which else mix, mix)
                    if which:  # the level the side had
                        take[s] = take[s] * 10 ** ((db(was[spans[s]]) - db(take[s][spans[s]])) / 20)
                lc, rc = take['left'][k - n:k].astype(np.float32), take['right'][k:k + n].astype(np.float32)
                if len(lc) < n or len(rc) < n:
                    raise ValueError('short context')
                left, right = audio.render_sides(lc[-side:], rc[:side])
                low, _ = audio.low_features(left, right, lc, rc)
                rows.append(dict(id=f"{a['source_id']}_{kind}_{view}", split=a['split'], anchor_id=a['source_id'], content_id=f"{a['source_id']}_{kind}", production_view=view, kind=kind,
                                 label=int(kind == 'natural_remix'), boundary_type=spot, domain='real', on_beat=on_beat, era=c.era(a['cell']), cell=a['cell'], aged_side=age['side'],
                                 partner=partner['source_id'] if kind == 'e_singer' else None, left=store(left), right=store(right), low=c.with_levels(low, left, right),
                                 artifact=audio.artifact_features(left, right).tolist(), changed=changed, boost=round(boost, 1) if kind in ('e_balance', 'natural_remix') else None))
    except ValueError as e:
        return dict(source_id=a['source_id'], rejected=str(e))
    return dict(source_id=a['source_id'], rows=rows, waves=np.stack(waves) if waves else np.zeros((0, side), np.float32))


def build():
    if (OUT / 'seams.json').exists():
        raise SystemExit('seams.json exists; refusing to overwrite')
    begun, old, meta = time.monotonic(), c.read_json(RUN / 'seams.json'), c.read_json(RUN / 'anchors.json')
    first = {r['anchor_id']: r for r in reversed(old)}
    sources = {r['source_id']: r for r in c.read_json(RUN / 'sources.json') if 'rejected' not in r}
    jobs = [(sources[s], sources[m['partners']['b_same_era']['source_id']], m, first[s]['boundary_type'], first[s]['on_beat']) for s, m in meta.items()]
    encoder, rows, rejected, offset = c.Encoder(), [], [], 0
    with ProcessPoolExecutor(8) as pool, open(OUT / 'frames.f16', 'wb') as frames, open(OUT / 'joint.f16', 'wb') as joint:
        for lo in range(0, len(jobs), 64):
            for item in pool.map(faults, jobs[lo:lo + 64]):
                if 'rejected' in item or not item['rows']:
                    rejected.append(item['source_id'])
                    continue
                f = encoder.apart(item['waves'])
                f.tofile(frames)
                encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                offset += len(f)
            print(f'{min(lo + 64, len(jobs))} of {len(jobs)} anchors, {time.monotonic() - begun:.0f} s', flush=True)
    c.write_json(OUT / 'seams.json', rows)
    print(dict(sorted(Counter(f"{r['split']} {r['kind']}" for r in rows if r['production_view'] == 'clean').items())), 'rejected', len(rejected), f'{time.monotonic() - begun:.0f} s')


def train(out=OUT, folders=(RUN, OUT), recipe='_generator_faults', balance_each=False):
    """joint and apart models on the seams of all folders (the first is the old run), scored on their test seams.
    balance_each: good and bad seams count the same within every folder, not only over all of them."""
    import seam_scorer as seam
    import torch
    from torch import nn
    if (out / 'report.json').exists():
        raise SystemExit('report.json exists; refusing to overwrite')
    read = lambda d, name, t: np.memmap(d / name, dtype=np.float16, mode='r').reshape(-1, t, 768)  # noqa: E731
    rows, shift, groups = [], 0, []
    for n, d in enumerate(folders):
        new = c.read_json(d / 'seams.json')
        rows += [dict(r, left=r['left'] + shift, right=r['right'] + shift) for r in new]
        groups += [n if balance_each else 0] * len(new)
        shift += len(read(d, 'frames.f16', c.FRAMES))
    seam.LOW_NAMES = list(range(len(rows[0]['low'])))
    low = torch.tensor(np.array([r['low'] for r in rows], dtype=np.float32)).cuda()
    label = torch.tensor([r['label'] for r in rows], dtype=torch.float32).cuda()
    left, right = (np.array([r[k] for r in rows]) for k in ('left', 'right'))
    index = {s: [i for i, r in enumerate(rows) if r['split'] == s and r['production_view'] != 'both'] for s in ('train', 'valid', 'test')}
    index['test'] += [i for i, r in enumerate(rows) if r['split'] == 'test' and r['production_view'] == 'both']
    systems = {'joint_attention': dict(arch='cross_attention', width=64, input='joint'), 'joint_mlp': dict(arch='mean_mlp', width=108, input='joint'),
               'apart_attention': dict(arch='cross_attention', width=64, input='apart')}
    logits, history = {}, {}
    for source in ('joint', 'apart'):  # one input in GPU memory at a time
        t = 2 * c.FRAMES if source == 'joint' else c.FRAMES
        files = [read(d, 'joint.f16' if source == 'joint' else 'frames.f16', t) for d in folders]
        n = sum(map(len, files))
        home = 'cuda' if n * t * 768 * 2 < 11.5e9 else 'cpu'  # a 16 GB card
        bank, at = torch.empty(n, t, 768, dtype=torch.half, device=home), 0
        for f in files:
            for lo in range(0, len(f), 512):
                part = torch.from_numpy(np.array(f[lo:lo + 512]))
                bank[at:at + len(part)] = part.to(home)
                at += len(part)
        take = lambda ids: bank[ids.to(home)].cuda()  # noqa: E731
        L, R = torch.tensor(left).cuda(), torch.tensor(right).cuda()
        for name, spec in systems.items():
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
                group, weight = torch.tensor(groups).cuda(), torch.ones(len(rows)).cuda()
                for n in set(groups):  # good and bad seams count the same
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
                key = f'{name}_s{seed}'
                torch.save(dict(state=best[2], spec=spec, recipe=c.RECIPE + recipe, best_epoch=best[1], seed=seed, frame_mean=fm, frame_std=fs, low_mean=lm, low_std=ls), out / f'{key}.pt')
                logits[key], history[key] = score(index['test']), dict(best_epoch=best[1], valid=round(float(best[0]), 4), seconds=round(time.monotonic() - started))
                print(key, history[key], flush=True)
        del bank
        torch.cuda.empty_cache()
    test, report = [rows[i] for i in index['test']], {}
    before = c.read_json(RUN / 'test_logits.json')
    at = dict(zip(before['ids'], range(len(before['ids']))))
    for name in systems:
        keys = [k for k in logits if k.startswith(name + '_s')]
        report[name] = {k: round(float(np.mean([families(test, logits[s])[k] for s in keys])), 3) for k in families(test, logits[keys[0]])}
        ids = [r['id'] for r in test if r['id'] in at]
        report[name]['mean old kinds, old scorer -> this one'] = [round(float(np.mean([np.mean([v for k, v in families([r for r in test if r['id'] in at], z).items()]) for z in zs])), 3) for zs in (
            [np.array(before['logits'][s])[[at[i] for i in ids]] for s in keys], [logits[s][[i for i, r in enumerate(test) if r['id'] in at]] for s in keys])]
        print(name, json.dumps(report[name]))
    c.write_json(out / 'report.json', dict(folders=[d.name for d in folders], history=history, test_auc=report))
    c.write_json(out / 'test_logits.json', dict(ids=[r['id'] for r in test], logits={k: np.round(v, 5).tolist() for k, v in logits.items()}))


def families(rows, z):
    """AUC of each bad kind against the good seams of the same anchors and views; f_ kinds (key_tempo_seams.py) against natural_moved,
    made the same way, and the others against the rest."""
    good, bad = defaultdict(list), defaultdict(list)
    for r, v in zip(rows, z):
        if r['production_view'] == 'both':
            continue
        (good if r['label'] else bad)[(r['anchor_id'], r['kind'] == 'natural_moved') if r['label'] else r['kind']].append((r['anchor_id'], v))
    out = {}
    for kind, items in sorted(bad.items()):
        g = np.array([v for a in {a for a, _ in items} for _, v in good[a, kind.startswith('f_')]])
        b = np.array([v for _, v in items])
        out[kind] = float(((g[:, None] > b).mean() + (g[:, None] >= b).mean()) / 2)
    return out


if __name__ == '__main__':
    {'stems': stems, 'build': build, 'train': train}[sys.argv[1]]()
